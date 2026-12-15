"""Project the clean ScuterData tables onto the hexagon map of a world model, in time and space.

    python -m scm.projection --world private/worldmodel-milan-v0.1/world_model.npz \\
        --clean ../ScuterData/clean --output private/projection-milan-v0.1

Every layer is aligned to the world model: cell index `i` is the position of the H3 cell in
`world_model["cells"]`, time is 288 five-minute slots for weekday (0) and weekend (1), and
bands follow `scm.models.flows` (4 bands x day type). Where the observed data are thin, the
estimate is shrunk towards the world model's own layer (its demand prior) with a stated
pseudo-count, so every cell keeps a value and every value says where it came from.

Layers written to `projection.npz`:
  demand     lam_obs [2, 288, C], od_obs [8, C, C], trip_distance_obs_m [C, C]
  time       day_dates, day_type, day_factor, day_rides, day_available_vehicles,
             factor_month [12], factor_rain, factor_holiday
  operations swap_rate_slot [2, 288], swap_cell_share [C], swap_minutes_q [9],
             relocation_od [C, C], relocation_daily, task_daily_by_type (in report)
  damage     damage_rate [C], not_found_rate [C], repair_days_q [9]
  zones      zone_ids [Z], zone_cell [Z], zone_cells (list in report), zone versions in report
  energy     volt_drop_per_km_q [9]

Also written: `world_model_observed.npz`, the world model with lam_base, od and trip_distance_m
replaced by the observed layers, loadable by FleetTwin like the original.

All outputs are built from real cells and rides: write them under private/.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h3
import numpy as np
import pandas as pd

from scm.models.flows import BAND_START_HOURS, BANDS_PER_DAY, SLOTS

TZ = "Europe/Rome"
QUANTILES = np.linspace(0.05, 0.95, 9)
K_SPACE = 50.0      # pseudo-rides pulling a band's spatial share towards the world-model prior
K_OD = 5.0          # pseudo-trips per origin pulling a destination row towards the prior
K_RATE = 30.0       # pseudo-ride-ends pulling a cell's damage rate towards the city rate
MIN_OD_DISTANCE_OBS = 3


# ----------------------------------------------------------------------------------- helpers
def day_type(dates: pd.Series, holidays: pd.Series | None = None) -> np.ndarray:
    """0 = weekday, 1 = weekend or public holiday."""
    d = pd.to_datetime(dates)
    weekend = d.dt.day_of_week >= 5
    if holidays is not None:
        weekend = weekend | holidays.astype("string").fillna("").str.len().gt(0).to_numpy()
    return weekend.astype(int).to_numpy()


def slot_of(local: pd.Series) -> np.ndarray:
    return (local.dt.hour * 60 + local.dt.minute).to_numpy() // 5


def band_of(slot: np.ndarray, dtype: np.ndarray) -> np.ndarray:
    hours = slot * 5 / 60
    return BANDS_PER_DAY * dtype + np.searchsorted(BAND_START_HOURS, hours, side="right") - 1


def smooth_circular(x: np.ndarray, weights=(1, 2, 3, 2, 1)) -> np.ndarray:
    half = len(weights) // 2
    return sum(w * np.roll(x, k - half, axis=-1) for k, w in enumerate(weights)) / sum(weights)


def quantiles(values) -> np.ndarray:
    v = np.asarray(pd.Series(values).dropna(), float)
    return np.quantile(v, QUANTILES) if len(v) else np.full(len(QUANTILES), np.nan)


def local_time(col: pd.Series) -> pd.Series:
    return pd.to_datetime(col, utc=True, format="ISO8601").dt.tz_convert(TZ)


class CellIndex:
    """Maps H3 cells (any resolution >= the world's) to world-model cell indices; -1 if outside."""

    def __init__(self, cells):
        self.cells = [str(c) for c in cells]
        self.index = {c: i for i, c in enumerate(self.cells)}
        self.res = h3.get_resolution(self.cells[0])

    def __call__(self, values) -> np.ndarray:
        out = np.full(len(values), -1, dtype=np.int64)
        for k, v in enumerate(values):
            if isinstance(v, str) and v:
                c = v if h3.get_resolution(v) == self.res else h3.cell_to_parent(v, self.res)
                out[k] = self.index.get(c, -1)
        return out


# ------------------------------------------------------------------------------------ layers
def demand_layer(rides, days, world, idx, report):
    C = len(idx.cells)
    ok = rides[rides.is_clean].copy()
    ok["o"] = idx(ok.h3_origin.tolist())
    ok["d"] = idx(ok.h3_dest.tolist())
    inside = ok[(ok.o >= 0) & (ok.d >= 0)].copy()
    report["demand"] = {"clean_rides": len(ok), "rides_inside_map": len(inside),
                        "rides_outside_map": int(len(ok) - len(inside))}
    local = local_time(inside.start_utc)
    inside["slot"] = slot_of(local)
    dmap = dict(zip(days.date.astype(str), days.day_type))
    inside["dtype"] = inside.date_local.astype(str).map(dmap).astype(int)
    inside["band"] = band_of(inside.slot.to_numpy(), inside.dtype.to_numpy())

    n_days = np.array([(days.day_type == 0).sum(), (days.day_type == 1).sum()])
    volume = np.array([(inside.dtype == t).sum() for t in (0, 1)]) / n_days
    counts = np.zeros((2, SLOTS))
    np.add.at(counts, (inside.dtype, inside.slot), 1)
    profile = smooth_circular(counts + 0.1)
    profile /= profile.sum(axis=1, keepdims=True)

    prior_lam = world["lam_base"]                      # [2, 288, C]
    bands = world["od_band_by_slot"]                   # [2, 288]
    prior_share = np.zeros((2 * BANDS_PER_DAY, C))
    for t in (0, 1):
        for b in range(2 * BANDS_PER_DAY):
            sel = bands[t] == b
            if sel.any():
                prior_share[b] += prior_lam[t, sel].sum(axis=0)
    prior_share /= np.maximum(prior_share.sum(axis=1, keepdims=True), 1e-12)
    obs = np.zeros_like(prior_share)
    np.add.at(obs, (inside.band, inside.o), 1)
    n_b = obs.sum(axis=1, keepdims=True)
    share = (obs + K_SPACE * prior_share) / (n_b + K_SPACE)

    lam = np.empty((2, SLOTS, C))
    for t in (0, 1):
        lam[t] = volume[t] * profile[t][:, None] * share[bands[t]]

    od_counts = np.zeros((2 * BANDS_PER_DAY, C, C))
    np.add.at(od_counts, (inside.band, inside.o, inside.d), 1)
    prior_od = world["od"]
    od = (od_counts + K_OD * prior_od) / (od_counts.sum(axis=2, keepdims=True) + K_OD)

    dist = world["trip_distance_m"].astype(float).copy()
    g = inside.groupby(["o", "d"]).distance_km.agg(["median", "size"])
    g = g[g["size"] >= MIN_OD_DISTANCE_OBS]
    dist[g.index.get_level_values(0), g.index.get_level_values(1)] = g["median"].to_numpy() * 1000

    report["demand"].update({
        "daily_mean_weekday": round(float(volume[0]), 2), "daily_mean_weekend": round(float(volume[1]), 2),
        "days_weekday": int(n_days[0]), "days_weekend_or_holiday": int(n_days[1]),
        "cells_with_observed_starts": int((obs.sum(axis=0) > 0).sum()),
        "od_pairs_with_observed_distance": int(len(g)),
        "prior_weight": {"spatial_pseudo_rides_per_band": K_SPACE, "od_pseudo_trips_per_origin": K_OD},
        "duration_median_min": round(float(inside.duration_min.median()), 2),
    })
    cell_starts = obs.sum(axis=0) / len(days)
    return {"lam_obs": lam, "od_obs": od, "trip_distance_obs_m": dist,
            "observed_starts_per_day": cell_starts}, inside


def time_layer(daily, volume_by_type, report):
    d = daily.copy()
    d["date"] = pd.to_datetime(d.date)
    d["day_type"] = day_type(d.date, d.holiday)
    expected = np.where(d.day_type == 0, volume_by_type[0], volume_by_type[1])
    d["factor"] = d.rides_clean / expected
    # Explain the daily factor: month, rain, holiday (least squares on log factor, rain >= 1 mm).
    y = np.log(np.maximum(d.factor, 0.05))
    month = pd.get_dummies(d.date.dt.month, prefix="m").astype(float)
    X = pd.concat([month, (d.precip_mm.fillna(0) >= 1).astype(float).rename("rain"),
                   d.holiday.astype("string").fillna("").str.len().gt(0).astype(float).rename("holiday")], axis=1)
    coef, *_ = np.linalg.lstsq(X.to_numpy(), y.to_numpy(), rcond=None)
    c = dict(zip(X.columns, coef))
    factor_month = np.array([np.exp(c.get(f"m_{m}", 0.0)) for m in range(1, 13)])
    report["time"] = {
        "factor_rain": round(float(np.exp(c["rain"])), 3), "factor_holiday": round(float(np.exp(c["holiday"])), 3),
        "factor_month": {m: round(float(f), 3) for m, f in zip(range(1, 13), factor_month)},
        "note": "log(day factor) ~ month + rain(>=1 mm) + holiday; factors multiply lam_obs of the day type",
    }
    return {"day_dates": d.date.dt.strftime("%Y-%m-%d").to_numpy(), "day_type": d.day_type.to_numpy(),
            "day_factor": d.factor.to_numpy(), "day_rides": d.rides_clean.to_numpy(),
            "day_available_vehicles": d.available_vehicles.to_numpy(dtype=float),
            "factor_month": factor_month, "factor_rain": np.exp(c["rain"]),
            "factor_holiday": np.exp(c["holiday"])}


def operations_layer(swaps, tasks, rides, days, demand_share, idx, report):
    C = len(idx.cells)
    s = swaps.copy()
    local = local_time(s.start_utc)
    dmap = dict(zip(days.date.astype(str), days.day_type))
    s["dtype"] = local.dt.date.astype(str).map(dmap)
    s = s[s.dtype.notna()]
    s["dtype"] = s.dtype.astype(int)
    s["slot"] = slot_of(local_time(s.start_utc))
    n_days = np.array([(days.day_type == 0).sum(), (days.day_type == 1).sum()])
    rate = np.zeros((2, SLOTS))
    np.add.at(rate, (s.dtype, s.slot), 1)
    rate = smooth_circular(rate) / n_days[:, None]
    s["cell"] = idx(s.h3_last_ride.fillna("").tolist())
    obs = np.bincount(s.cell[s.cell >= 0], minlength=C).astype(float)
    swap_share = (obs + K_SPACE * demand_share) / (obs.sum() + K_SPACE)

    r = rides[rides.vehicle_id.notna()][["ride_id", "h3_dest"]].rename(columns={"ride_id": "prev_ride_id", "h3_dest": "prev_h3"})
    mv = rides[rides.moved_since_prev].merge(r, on="prev_ride_id", how="left")
    mv["from"], mv["to"] = idx(mv.prev_h3.fillna("").tolist()), idx(mv.h3_origin.fillna("").tolist())
    mv = mv[(mv["from"] >= 0) & (mv["to"] >= 0)]
    reloc = np.zeros((C, C))
    np.add.at(reloc, (mv["from"], mv["to"]), 1)

    t = tasks.copy()
    t["date"] = local_time(t.created_local).dt.date.astype(str)
    t["dtype"] = t.date.map(dmap)
    by_type = (t.dropna(subset=["dtype"]).groupby(["type", "dtype"]).size()
               .unstack(fill_value=0) / pd.Series({0: n_days[0], 1: n_days[1]}))
    report["operations"] = {
        "swap_visits": int(len(s)), "swap_visits_per_day": round(len(s) / len(days), 2),
        "swap_minutes_median": round(float(s.minutes.median()), 2),
        "moves_between_rides_on_map": int(len(mv)), "moves_per_day": round(len(mv) / len(days), 2),
        "moves_explained_by_task_share": round(float(mv.moved_by_task_id.notna().mean()), 3),
        "task_daily_by_type": {k: {"weekday": round(float(v[0]), 2), "weekend": round(float(v[1]), 2)}
                               for k, v in by_type.iterrows()},
        "batch_closed_task_share": round(float(t.done_in_batch.mean()), 3),
    }
    return {"swap_rate_slot": rate, "swap_cell_share": swap_share, "swap_minutes_q": quantiles(s.minutes),
            "swap_batteries_q": quantiles(s.batteries_inserted), "relocation_od": reloc,
            "relocation_daily": np.array(len(mv) / len(days))}


def damage_layer(damage, rides_inside, idx, report):
    C = len(idx.cells)
    ends = np.bincount(rides_inside.d, minlength=C).astype(float)
    out = {}
    for kind, key in (("damage", "damage_rate"), ("vehicle_not_found", "not_found_rate")):
        dm = damage[(damage.kind == kind) & damage.duplicate_of.isna()]
        cell = idx(dm.h3_last_ride.fillna("").tolist())
        n = np.bincount(cell[cell >= 0], minlength=C).astype(float)
        g = n.sum() / max(ends.sum(), 1)
        out[key] = (n + K_RATE * g) / (ends + K_RATE)
        report.setdefault("damage", {})[kind] = {
            "reports_on_map": int(n.sum()), "per_1000_ride_ends_city": round(1000 * g, 2),
            "cells_with_reports": int((n > 0).sum())}
    out["repair_days_q"] = quantiles(damage.days_to_repair_task)
    shares = damage[damage.kind == "damage"].component.value_counts(normalize=True).round(3)
    report["damage"]["component_share"] = shares.to_dict()
    report["damage"]["rate_note"] = f"reports per ride ending in the cell, shrunk to the city rate with {K_RATE:g} pseudo ride-ends"
    return out


def zones_energy_layer(zones, rides, idx, report):
    zid, zcell, zcells = [], [], {}
    for z in zones.drop_duplicates("zone_id", keep="last").itertuples():
        inner = z.geometry_wkt[z.geometry_wkt.index("((") + 2: z.geometry_wkt.rindex("))")]
        ring = [tuple(map(float, pt.split())) for pt in inner.split(",")]
        poly = h3.LatLngPoly([(lat, lon) for lon, lat in ring])
        covered = [c for c in h3.polygon_to_cells(poly, idx.res) if c in idx.index]
        centre = h3.latlng_to_cell(z.centroid_lat, z.centroid_lon, idx.res)
        zid.append(int(z.zone_id))
        zcell.append(idx.index.get(centre, -1))
        zcells[int(z.zone_id)] = sorted({idx.index[c] for c in covered} | ({idx.index[centre]} if centre in idx.index else set()))
    versions = [{"zone_id": int(v.zone_id), "name": v.zone_name, "bonus_pct": int(v.bonus_pct),
                 "from": str(v.first_seen_utc), "to": str(v.last_seen_utc)} for v in zones.itertuples()]
    ok = rides[rides.is_clean & rides.volt_drop.notna() & (rides.telemetry_points > 5) & (rides.distance_km > 0.5)]
    per_km = ok.volt_drop / ok.distance_km
    report["zones"] = {"zones": len(zid), "zone_cells": zcells, "versions": versions,
                       "rides_ending_in_zone": int(rides.end_bonus_zone_id.notna().sum())}
    report["energy"] = {"rides_with_voltage": int(len(ok)), "volt_drop_per_km_median": round(float(per_km.median()), 3),
                        "note": "traction battery voltage (mqtt external_powersource_voltage), 8 Apr - 26 Oct 2026; "
                                "voltage to state-of-charge mapping not yet calibrated"}
    return {"zone_ids": np.array(zid), "zone_cell": np.array(zcell), "volt_drop_per_km_q": quantiles(per_km)}


# -------------------------------------------------------------------------------------- main
def project(world_path: Path, clean: Path) -> tuple[dict, dict]:
    world = dict(np.load(world_path, allow_pickle=False))
    idx = CellIndex(world["cells"])
    read = lambda name: pd.read_csv(clean / f"{name}.csv", low_memory=False)
    rides, tasks, damage = read("rides"), read("tasks"), read("damage")
    swaps, zones, daily = read("battery_swaps"), read("bonus_zones"), read("daily")
    days = pd.DataFrame({"date": pd.to_datetime(daily.date).dt.date})
    days["day_type"] = day_type(daily.date, daily.holiday)
    report = {"cells": len(idx.cells), "days": len(days),
              "window": [str(days.date.min()), str(days.date.max())],
              "day_type_rule": "weekend = Saturday, Sunday or Italian public holiday"}
    demand, inside = demand_layer(rides, days, world, idx, report)
    volume = np.array([report["demand"]["daily_mean_weekday"], report["demand"]["daily_mean_weekend"]])
    share = demand["observed_starts_per_day"] + 1e-9
    share = share / share.sum()
    layers = {**demand,
              **time_layer(daily, volume, report),
              **operations_layer(swaps, tasks, rides, days, share, idx, report),
              **damage_layer(damage, inside, idx, report),
              **zones_energy_layer(zones, rides, idx, report),
              "cells": world["cells"], "quantile_levels": QUANTILES}
    report["provenance"] = {
        "lam_obs, od_obs": "observed rides, shrunk to the world model prior where thin",
        "trip_distance_obs_m": "observed median where >= 3 rides on the pair, else world model",
        "day factors": "observed daily rides; month/rain/holiday factors fitted",
        "swaps": "derived from the battery audit log (Metabase), positions from last ride",
        "relocation_od": "observed: vehicle starts > 300 m from its previous ride end",
        "damage": "Atom damage reports, positions from last ride",
        "zones": "Metabase parking_bonus_areas", "energy": "Flespi telemetry voltage",
    }
    return layers, report


def observed_world(world_path: Path, layers: dict) -> dict:
    """Copy of the world model with the observed demand layers in place of the prior, same schema, so
    FleetTwin (`fleettwin.world_model.load_world_model`) can run on the observed city."""
    world = dict(np.load(world_path, allow_pickle=False))
    world["lam_base"] = layers["lam_obs"]
    world["od"] = layers["od_obs"]
    world["trip_distance_m"] = layers["trip_distance_obs_m"]
    source = json.loads(str(world["source_json"]))
    source.setdefault("layers", {})["demand"] = (
        "observed: clean ScuterData rides, shrunk to the OSM prior where thin (scm.projection)")
    world["source_json"] = np.array(json.dumps(source))
    return world


def geojson(layers, report):
    feats = []
    lam = layers["lam_obs"]
    for i, cell in enumerate(layers["cells"].tolist()):
        ring = [[lng, lat] for lat, lng in h3.cell_to_boundary(cell)]
        props = {"cell": cell, "index": i,
                 "starts_per_day_observed": round(float(layers["observed_starts_per_day"][i]), 3),
                 "starts_per_weekday_model": round(float(lam[0, :, i].sum()), 3),
                 "swap_share": round(float(layers["swap_cell_share"][i]), 4),
                 "relocations_in": int(layers["relocation_od"][:, i].sum()),
                 "relocations_out": int(layers["relocation_od"][i].sum()),
                 "damage_per_1000_ends": round(1000 * float(layers["damage_rate"][i]), 2),
                 "bonus_zone": ",".join(str(z) for z, cs in report["zones"]["zone_cells"].items() if i in cs)}
        feats.append({"type": "Feature", "properties": props,
                      "geometry": {"type": "Polygon", "coordinates": [ring + ring[:1]]}})
    return {"type": "FeatureCollection", "features": feats}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--world", required=True, type=Path, help="world_model.npz from scm.worldmodel")
    ap.add_argument("--clean", required=True, type=Path, help="clean/ folder of the ScuterData repository")
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args(argv)
    if args.output.exists():
        raise FileExistsError("Choose a new output directory")
    layers, report = project(args.world, args.clean)
    args.output.mkdir(mode=0o700, parents=True)
    np.savez_compressed(args.output / "projection.npz", **layers)
    np.savez_compressed(args.output / "world_model_observed.npz", **observed_world(args.world, layers))
    (args.output / "projection_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str))
    (args.output / "cells_projection.geojson").write_text(json.dumps(geojson(layers, report)))
    print(json.dumps({k: report[k] for k in ("cells", "demand", "time", "operations", "energy")},
                     indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
