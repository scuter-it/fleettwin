"""Scenario engine: fitted behaviour formulas + a scenario spec -> a world model FleetTwin loads.

Output keeps world-model schema 3 (FleetTwin `load_world_model` reads it unchanged) and adds keys
FleetTwin ignores today but Track B can use:
  od_alts [J], od_utility_base [8, C, J], bonus_kappa, bonus_transform, bonus_pct [C]
      destination utility without the bonus and its coefficient: softmax(base + kappa * f(pct))
      reproduces `od` for any bonus setting chosen during an episode;
  damage_rate [C], not_found_rate [C]   reports per ride ending in the cell;
  latent_requests_hourly [2, 24, C]     the latent demand before the 5-minute split;
  service_area [C] bool;
  fine_rate [C], removal_rate [C]       fines on parked vehicles and police removals per ride end in the
                                        cell (when the clean data have fines.csv / removals.csv).

`build_days` adds a day axis to the same file, for multi-day runs on real or drawn calendar days:
  lam_days [D, 288, C]                  expected requests per 5-minute slot of each day (same units as lam_base);
  day_type [D]                          0 weekday, 1 weekend or holiday (selects the destination bands);
  day_dates [D], day_spec_json          the date and the weather/holiday spec of each day.

`export_formulas` keeps the formulas and drops the data they were fitted on (ride counts per cell and hour,
daily business figures): the file that may leave Scuter, e.g. for generating days on the cluster.

Scenario spec (YAML), every key optional:
  name: rainy_november
  month: 11                # season (mid-month day of year)
  rain: true               # rain day (precip_mm default 5 when true, 0 when false)
  precip_mm: 5.0
  temp_max_c: 12
  holiday: false
  strike: true             # local transport on strike: true = its usual hours, or "HH:MM-HH:MM;HH:MM-HH:MM"
  rail_strike: true        # a passenger rail strike (both keys need a model fitted with the strike terms)
  demand_scale: 1.0        # extra multiplier on latent demand (e.g. events, marketing)
  service_area: observed   # observed | all | list of cell indices
  bonus: observed_last     # observed_last | none | {cell_index: pct}
  features: {12: {university: 40}}   # override raw cell features (new quarter)
  world: path/to/other_city/world_model.npz   # transfer to another world model
  esagoni_chiusi: [881f99...]   # closed hexagons (H3 or cell index): no demand, no destinations, no start vehicles,
                                # no relocation into them (out of in_centre and bonus_pct), no event venue there
  observed_geography: 0.5  # 0..1, where demand falls: latent (0) to observed rides (1); default from the model.
                           # Superseded by `export --per-vehicle` (private behavior notes, 5 Dec 2026), which refuses it
  day_factor_sd: 0.26      # build_days / giornata only: lognormal factor with mean 1 per date (M4); default 0
  day_factor_seed: 0
"""

from __future__ import annotations

import dataclasses
import json
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from scm.behavior.data import Tables, band_of_hour, strike_hours
from scm.behavior.demand import DemandFormula, base_terms
from scm.behavior.destinations import N_BANDS, DestinationFormula
from scm.behavior.trips import EnergyFormula, IncidentFormula, TripFormula


@dataclass
class Fitted:
    demand: DemandFormula
    destinations: DestinationFormula
    trips: TripFormula
    damage: IncidentFormula
    not_found: IncidentFormula
    energy: EnergyFormula
    service: np.ndarray            # [C] bool, Milan service area
    last_bonus: np.ndarray         # [C] bonus % on the last observed day
    tables: Tables
    fine: IncidentFormula | None = None          # fines on parked vehicles per ride end (fines.csv)
    removal: IncidentFormula | None = None       # police removals per ride end (removals.csv)
    initial_by_month: np.ndarray | None = None   # [12, C] rentable vehicles at midnight, set by export_formulas
    demand_observed: DemandFormula | None = None  # same formula fitted without the exposure correction
    observed_geography: float | None = None       # default weight of demand_observed in where demand falls
    # Demand per vehicle (scm.behavior.per_vehicle), set by export_formulas(per_vehicle=...): `demand` is then the
    # requests of one available vehicle, FleetTwin draws Poisson(lam * n**vehicle_exponent) per cell, and the
    # factors carry the data per time band where rides are many (start: per cell; destinations: per zone pair).
    # With per_vehicle fitted on users (capture_q) vehicle_exponent stays None: `demand` is users per cell, each
    # finding one of the n vehicles of the cell with probability 1 - (1 - capture_q)**n, and the same factors
    # apply. capture_q = 1 is the per-cell schema (schema 3); below 1 the files are schema 4 with `capture_q`.
    capture_q: float | None = None
    vehicle_exponent: float | None = None
    start_factor: np.ndarray | None = None         # [8, C]
    dest_zone: np.ndarray | None = None            # [C] zone of each cell (H3 parent)
    dest_factor: np.ndarray | None = None          # [8, G, G] band, origin zone, destination zone
    per_vehicle_report: dict | None = None

    def save(self, path: Path):
        path.write_bytes(pickle.dumps(self))

    @staticmethod
    def load(path: Path) -> "Fitted":
        fit = pickle.loads(path.read_bytes())
        for f in dataclasses.fields(Fitted):      # pickles written before a field existed
            if not hasattr(fit, f.name):
                setattr(fit, f.name, None)
        return fit


# Columns of the observed calendar kept by export_formulas: date, weather, holidays (public facts) and the
# derived day columns. Ride counts, revenue, fleet and task figures are dropped.
CALENDAR_COLUMNS = ["date", "weekday", "holiday", "milan_patron_day", "temp_min_c", "temp_max_c", "precip_mm",
                    "wind_max_kmh", "weather_code", "weather_source", "day_type", "dow", "month", "is_holiday", "doy",
                    "strike_atm_hours", "strike_rail"]


def export_formulas(fit: Fitted, supply: dict | None = None, observed_geography: float | None = None,
                    device: str | None = None, cell_effect: float | None = None,
                    per_vehicle: dict | None = None) -> Fitted:
    """The fitted formulas without the data they were fitted on.

    Kept: every coefficient, the standardised cell features, the service area, the last bonus %, the observed
    calendar's weather and holidays (for `family` and `build_days`) and, from the supply rebuild, the mean
    rentable vehicles at midnight per month. Dropped: ride starts per cell and hour, and the daily business
    columns (rides, revenue, fleet, tasks). Scenarios built from the export equal those built from the full fit.

    With `observed_geography` (0..1, needs the full fit and the supply rebuild) the export also carries the
    demand formula fitted without the exposure correction, and that weight becomes the model's default in
    `hourly_demand`. The weight 0 gives the same numbers as an export without it.

    With `cell_effect` (ridge strength alpha_u > 0, needs the full fit and the supply rebuild) the demand
    formula is refitted with a per-cell intercept next to the cell features (problem M1): cells where vehicles
    stood without rides get less latent demand than their features suggest. Zero where a cell was never seen.

    With `per_vehicle` (the dict of scm.behavior.per_vehicle.fit_per_vehicle) the export gives demand per
    vehicle: that demand formula, theta and the start and destination factors. It excludes the two options
    above: the factors take the data per cell and band, and the observed geography weight is not used.
    A dict fitted on users (capture_q) has no theta: the export stays in the per-cell schema, with the factors.
    """
    t = fit.tables
    lite = dataclasses.replace(t, daily=t.daily[[c for c in CALENDAR_COLUMNS if c in t.daily.columns]].copy(),
                               starts=np.zeros((0, 24, len(t.cells)), np.float32))
    out = Fitted(**{f.name: getattr(fit, f.name) for f in dataclasses.fields(Fitted)})
    out.tables = lite
    if supply is not None:
        out.initial_by_month = np.stack([initial_vehicles(supply["vehicles"], supply["dates"], m)
                                         for m in range(1, 13)])
    if per_vehicle is not None:
        if observed_geography or cell_effect is not None:
            raise ValueError("per_vehicle replaces observed_geography and cell_effect")
        out.demand = per_vehicle["demand"]
        theta = per_vehicle["vehicle_exponent"]
        out.vehicle_exponent = None if theta is None else float(theta)
        q = per_vehicle.get("capture_q")
        out.capture_q = None if theta is not None or q is None else float(q)
        out.start_factor = np.asarray(per_vehicle["start_factor"], float)
        out.dest_zone = np.asarray(per_vehicle["dest_zone"], np.int64)
        out.dest_factor = np.asarray(per_vehicle["dest_factor"], float)
        out.per_vehicle_report = per_vehicle["report"]
        out.demand_observed, out.observed_geography = None, None
    if cell_effect is not None:
        if supply is None or not t.starts.size:
            raise ValueError("cell_effect needs fitted.pkl with its ride starts and supply.npz")
        d = fit.demand
        out.demand = d.like(alpha_u=float(cell_effect), device=device).fit(t, supply["present"])
    if observed_geography is not None:
        if not 0.0 <= observed_geography <= 1.0:
            raise ValueError("observed_geography must be between 0 and 1")
        if out.demand_observed is None:
            if supply is None or not t.starts.size:
                raise ValueError("observed_geography needs fitted.pkl with its ride starts and supply.npz")
            out.demand_observed = fit_observed_demand(fit, supply["present"], device)
        out.observed_geography = float(observed_geography)
    return out


def fit_observed_demand(fit: Fitted, present: np.ndarray, device: str | None = None) -> DemandFormula:
    """The demand formula of `fit` (same features, same strengths) fitted on every cell-hour with exposure 1:
    where rides were seen, whether or not vehicles were there."""
    d = fit.demand
    return d.like(device=device).fit(fit.tables, present, use_exposure=False)


def hourly_demand(fit: Fitted, t: Tables, frame: pd.DataFrame, z: np.ndarray, service: np.ndarray,
                  spec: dict) -> np.ndarray:
    """Latent requests per hour [D, 24, C] for the day rows of `frame`, times the spec's demand scale, zero
    outside `service`.

    `observed_geography` w (spec, else the model's default, else 0) moves where demand falls, not how much:
    each hour keeps its latent total over the service area and splits it across cells in proportion to
    exp((1 - w) * latent + w * observed) log-rates. w = 0 is the latent formula (corrected for where vehicles
    were), w = 1 the geography of the rides actually seen."""
    eta = fit.demand.log_rate(t, frame, z=z)
    hourly = np.exp(eta) * float(spec.get("demand_scale", 1.0))
    hourly[:, :, ~service] = 0.0
    w = spec.get("observed_geography", fit.observed_geography) or 0.0
    if fit.vehicle_exponent is not None or fit.start_factor is not None:
        # Demand per vehicle (or users per cell, when fitted with capture_q): the formula times the data factor
        # of the cell and band (only for the cells it was measured on: not for transfers or changed features).
        if w:
            raise ValueError("observed_geography is not used with the data factors per band (--per-vehicle)")
        if fit.start_factor is not None and z.shape == t.z.shape and np.array_equal(z, t.z):
            bands = band_of_hour(np.arange(24)[None, :], frame.day_type.to_numpy().astype(int)[:, None])
            hourly = hourly * fit.start_factor[bands]
        return hourly
    if w:
        if fit.demand_observed is None:
            raise ValueError("observed_geography > 0 needs a model exported with --observed-geography")
        mix = (1.0 - w) * eta + w * fit.demand_observed.log_rate(t, frame, z=z)
        mix = np.where(service[None, None, :], mix, -np.inf)
        share = np.exp(mix - logsumexp(mix, axis=2, keepdims=True))
        hourly = hourly.sum(axis=2, keepdims=True) * share
    return hourly


def day_factor(date: str, sd: float, seed: int = 0) -> float:
    """Multiplier with mean 1 on the whole demand of one date (problem M4): lognormal with log standard
    deviation `sd`, drawn from (seed, date), so the same date and seed always give the same factor."""
    z = np.random.default_rng([int(seed), int(str(date).replace("-", ""))]).standard_normal()
    return float(np.exp(sd * z - 0.5 * sd * sd))


def closed_cells(spec: dict, cells: list[str]) -> np.ndarray:
    """[C] bool, the hexagons the spec closes (`esagoni_chiusi`: H3 indices or cell positions): no demand,
    no destinations, no vehicles at the start, no relocation into them (`close_world_cells`)."""
    closed = np.zeros(len(cells), bool)
    pos = {c: i for i, c in enumerate(cells)}
    for c in spec.get("esagoni_chiusi") or []:
        if isinstance(c, str):
            if c not in pos:
                raise ValueError(f"esagoni_chiusi: {c} is not a cell of this city")
            closed[pos[c]] = True
        else:
            closed[int(c)] = True
    return closed


def close_world_cells(world: dict, closed: np.ndarray) -> dict:
    """The world keys that tell FleetTwin where vehicles may go, with the closed hexagons taken out.

    FleetTwin's relocation rules send a vehicle to the emptiest cell of a set: the centre (`in_centre`,
    relocation target 0) or the bonus zones (`bonus_pct` > 0, target 2; `build_scenario` zeroes it). A closed
    hexagon is always empty, so it would be the first pick. `event_cells` are the evening event's venues.
    Nothing changes when no hexagon is closed. The depot and workshop cannot be closed: repaired vehicles
    come back into service there.
    """
    if not closed.any():
        return {}
    for key in ("depot", "workshop"):
        if closed[int(world[key])]:
            raise ValueError(f"esagoni_chiusi: cell {int(world[key])} is the {key} and cannot be closed")
    in_centre = np.asarray(world["in_centre"], bool) & ~closed
    if not in_centre.any():
        raise ValueError("esagoni_chiusi closes every centre cell: the 'centre' relocation rule would have no target")
    events = np.asarray(world["event_cells"])
    events = events[~closed[events]]
    if not len(events):
        raise ValueError("esagoni_chiusi closes every event venue")
    return {"in_centre": in_centre, "event_cells": events}


def strike_columns(spec: dict) -> dict:
    """The strike of a day spec, as the calendar columns the demand formula reads. Keys of the spec, next to
    rain and holiday:
      strike: true | "HH:MM-HH:MM;HH:MM-HH:MM" | false   local transport on strike (true = ATM's usual hours,
                                                         08:45-15:00 and from 18:00)
      rail_strike: true                                  a passenger rail strike"""
    return {"strike_atm_hours": strike_hours(spec.get("strike")), "strike_rail": int(bool(spec.get("rail_strike")))}


def check_levers(fit: "Fitted", specs: list[dict]) -> None:
    """A spec that asks for a strike this model's demand formula has no term for is refused: the key would do
    nothing, without a word (a model fitted before the strikes)."""
    terms = set(base_terms(getattr(fit.demand, "time_terms", None)))
    for s in specs:
        if s.get("strike") and not terms & {"strike", "strike_evening", "strike_rest"}:
            raise ValueError("the spec asks for a strike: this model was fitted without the strike terms")
        if s.get("rail_strike") and "rail" not in terms:
            raise ValueError("the spec asks for a rail strike: this model has no rail strike term")


def scenario_day(spec: dict, dow: int, day_type: int) -> pd.DataFrame:
    month = int(spec.get("month", 6))
    rain = bool(spec.get("rain", False))
    precip = float(spec.get("precip_mm", 5.0 if rain else 0.0))
    holiday = bool(spec.get("holiday", False))
    if holiday:
        day_type = 1                                # public holidays behave as weekend days (as in fitting)
    doy = pd.Timestamp(2026, month, 15).day_of_year
    from scm.behavior.demand import seasonal_norm
    temp = float(spec.get("temp_max_c", seasonal_norm(np.array([doy]))[0]))
    return pd.DataFrame({
        "day_type": [day_type], "dow": [dow], "month": [month],
        "doy": [doy], "precip_mm": [precip], "temp_max_c": [temp], "is_holiday": [holiday],
        **{k: [v] for k, v in strike_columns(spec).items()},
    })


def transfer_features(t: Tables, raw: np.ndarray, names: list[str]) -> np.ndarray:
    """Standardise another city's raw features with Milan's statistics, so the same weights apply."""
    pos = {n: i for i, n in enumerate(names)}
    cols = np.zeros((raw.shape[0], len(t.feature_names)))
    for i, n in enumerate(t.feature_names):
        if n in pos:
            cols[:, i] = raw[:, pos[n]]
    shares = [i for i, n in enumerate(t.feature_names) if n.startswith(("cover_", "inside_")) or n == "centrality"]
    z = np.log1p(np.maximum(cols, 0))
    z[:, shares] = cols[:, shares]
    mu, sd = t.z_stats
    return ((z - mu) / np.where(sd > 1e-9, sd, 1))[:, t.z_keep]


def initial_vehicles(vehicles: np.ndarray, dates: np.ndarray, month: int, hour: int = 0) -> np.ndarray:
    """Mean rentable vehicles per cell at `hour` (local) over the observed days of `month`.

    vehicles is the [D, 24, C] hourly mean from the supply rebuild (supply.npz). FleetTwin starts
    its horizon at local midnight, so hour 0 gives where the fleet stood when a day began. Falls back
    to every observed day when the month has none.
    """
    months = pd.to_datetime(dates.astype(str)).month.to_numpy()
    days = months == month
    if not days.any():
        days = np.ones(len(dates), bool)
    return vehicles[days, hour, :].mean(axis=0).astype(np.float64)


def build_scenario(fit: Fitted, world_path: Path, spec: dict,
                   supply: dict | None = None) -> tuple[dict, dict]:
    t = fit.tables
    check_levers(fit, [spec])
    # The default temperature of a scenario day is the seasonal norm: use the fitted one, not the
    # module default, also for the first scenario built in a fresh process.
    from scm.behavior import demand as demand_module
    demand_module.SEASONAL_NORM[:] = fit.demand.seasonal_norm
    target = Path(spec["world"]) if spec.get("world") else world_path
    world = dict(np.load(target, allow_pickle=False))
    raw = world["features"].astype(float).copy()
    names = [str(n) for n in world["feature_names"]]
    for cell, values in (spec.get("features") or {}).items():
        for feat, value in values.items():
            raw[int(cell), names.index(feat)] = float(value)
    same_city = target == world_path and not spec.get("features")
    z = t.z if same_city else transfer_features(t, raw, names)
    C = z.shape[0]

    area = spec.get("service_area", "observed")
    if area == "observed":
        service = fit.service if same_city or target == world_path else np.ones(C, bool)
    elif area == "all":
        service = np.ones(C, bool)
    else:
        service = np.zeros(C, bool)
        service[list(area)] = True
    closed = closed_cells(spec, [str(c) for c in world["cells"]])
    service = service & ~closed

    # Latent demand: requests per hour for a representative weekday (Wednesday) and weekend day.
    hourly = np.zeros((2, 24, C))
    for dtype, dow in ((0, 2), (1, 5)):
        hourly[dtype] = hourly_demand(fit, t, scenario_day(spec, dow, dtype), z, service, spec)[0]
    lam = np.repeat(hourly / 12.0, 12, axis=1)             # [2, 288, C] per 5-minute slot

    # Destinations: base utility per band + bonus term, softmax over the service-area cells.
    alts = np.where(service)[0]
    dest = fit.destinations
    if not same_city or not np.array_equal(alts, dest.alts):
        dest = DestinationFormula(alts=alts, alpha=dest.alpha, use_bonus=dest.use_bonus,
                                  use_features=dest.use_features, bonus_transform=dest.bonus_transform,
                                  params=dest.params)
    saved_z, t.z = t.z, z
    saved_dist, t.trip_distance_m = t.trip_distance_m, world["trip_distance_m"].astype(float)
    try:
        base, kappa = dest.tables(t)                        # [8, C, J]
        if fit.dest_factor is not None and same_city:
            # zone-to-zone flows per band from the rides (scm.behavior.per_vehicle), the logit inside each zone
            zone = fit.dest_zone
            base = base + np.log(fit.dest_factor[:, zone[:, None], zone[alts][None, :]])
        trip_dist, trip_dur = fit.trips.tables(t, rain=float(bool(spec.get("rain", False))),
                                               temp=float(spec.get("temp_max_c", 20.0)))
    finally:
        t.z, t.trip_distance_m = saved_z, saved_dist
    bonus_spec = spec.get("bonus", "observed_last")
    pct = np.zeros(C)
    if bonus_spec == "observed_last" and same_city:
        pct = fit.last_bonus.copy()
    elif isinstance(bonus_spec, dict):
        for cell, value in bonus_spec.items():
            pct[int(cell)] = float(value)
    pct[closed] = 0.0                                       # no bonus zone in a closed hexagon (destinations skip it anyway)
    u = base + (kappa * dest.bonus_term(pct[alts]))[None, None, :] if dest.use_bonus else base
    p = np.exp(u - logsumexp(u, axis=2, keepdims=True))
    od = np.zeros((N_BANDS, C, C))
    od[:, :, alts] = p

    out = dict(world)
    out.update(close_world_cells(world, closed))
    start = _start(fit, supply, int(spec.get("month", 6))) if same_city else None
    if start is not None:
        start[closed] = 0.0
        out["initial_vehicles"] = start                # [C] mean rentable vehicles at local midnight
    out.update({
        "features": raw, "lam_base": lam, "od": od, "trip_distance_m": trip_dist, "trip_duration_s": trip_dur,
        "od_alts": alts, "od_utility_base": base, "bonus_kappa": np.array(kappa),
        "bonus_transform": np.array(dest.bonus_transform), "bonus_pct": pct,
        "damage_rate": fit.damage.rates(z), "not_found_rate": fit.not_found.rates(z),
        "volt_per_km": np.array(fit.energy.info["volt_per_km"]),
        "latent_requests_hourly": hourly, "service_area": service,
    })
    if fit.vehicle_exponent is not None:
        out["vehicle_exponent"] = np.array(float(fit.vehicle_exponent))   # FleetTwin: demand per vehicle
    if fit.capture_q is not None and fit.capture_q < 1.0:
        # Users caught with 1 - (1 - q)**n: schema 4, so a FleetTwin that reads schema 3 only refuses the file
        # instead of serving every user whenever a vehicle is there.
        out["schema_version"] = np.array(4)
        out["capture_q"] = np.array(float(fit.capture_q))
    for key, formula in (("fine_rate", fit.fine), ("removal_rate", fit.removal)):
        if formula is not None:
            out[key] = formula.rates(z)
    source = json.loads(str(world.get("source_json", "{}")))
    source.setdefault("layers", {})["demand"] = "learned: scm.behavior formulas fitted on clean ScuterData rides"
    source["scenario"] = spec
    out["source_json"] = np.array(json.dumps(source, default=str))
    summary = {"name": spec.get("name", "scenario"), "cells": int(C), "service_cells": int(service.sum()),
               "latent_requests_per_day": {"weekday": round(float(hourly[0].sum()), 1),
                                           "weekend": round(float(hourly[1].sum()), 1)},
               "bonus_cells": int((pct > 0).sum()), "transfer": not same_city, "closed_cells": int(closed.sum()),
               "observed_geography": float(spec.get("observed_geography", fit.observed_geography) or 0.0),
               "initial_vehicles": None if start is None else round(float(start.sum()), 1)}
    if fit.capture_q is not None:
        summary["capture_q"] = round(float(fit.capture_q), 3)
    if fit.vehicle_exponent is not None:
        summary["vehicle_exponent"] = round(float(fit.vehicle_exponent), 3)
        if start is not None:   # expected rides per day with the vehicles where they stand at midnight
            summary["rides_per_day_at_start"] = {
                kind: round(float((hourly[d] * np.power(start, fit.vehicle_exponent)[None, :]).sum()), 1)
                for d, kind in ((0, "weekday"), (1, "weekend"))}
    return out, summary


def family(fit: Fitted, n: int, seed: int) -> list[dict]:
    """Track A: n day specs drawn from the observed calendar (month, rain, temperature, holiday)."""
    rng = np.random.default_rng(seed)
    days = fit.tables.daily.iloc[rng.integers(0, len(fit.tables.daily), n)]
    return [{"name": f"day_{str(r.date)[:10]}", "date": str(r.date)[:10], "month": int(r.month),
             "precip_mm": float(r.precip_mm or 0),
             "rain": bool((r.precip_mm or 0) >= 1), "temp_max_c": float(r.temp_max_c),
             "holiday": bool(r.is_holiday)} for r in days.itertuples()]


def _start(fit: Fitted, supply: dict | None, month: int) -> np.ndarray | None:
    if supply is not None:
        return initial_vehicles(supply["vehicles"], supply["dates"], month)
    if fit.initial_by_month is not None:
        return fit.initial_by_month[month - 1].copy()
    return None


def calendar_days(fit: Fitted, start: str, end: str) -> list[dict]:
    """Day specs for the observed calendar days from start to end (inclusive): real date, weather, holiday
    and, for a model with the strike terms, the strike of that day."""
    d = fit.tables.daily
    date = pd.to_datetime(d.date)
    sel = d[(date >= pd.Timestamp(start)) & (date <= pd.Timestamp(end))]
    terms = set(base_terms(getattr(fit.demand, "time_terms", None)))
    with_strike = bool(terms & {"strike", "strike_evening", "strike_rest"}) and "strike_atm_hours" in d.columns
    with_rail = "rail" in terms and "strike_rail" in d.columns
    specs = []
    for r in sel.itertuples():
        spec = {"date": str(r.date)[:10], "holiday": bool(r.is_holiday)}
        if pd.notna(r.precip_mm):
            spec |= {"precip_mm": float(r.precip_mm), "rain": bool(r.precip_mm >= 1)}
        if pd.notna(r.temp_max_c):
            spec["temp_max_c"] = float(r.temp_max_c)
        if with_strike and strike_hours(r.strike_atm_hours):
            spec["strike"] = strike_hours(r.strike_atm_hours)
        if with_rail and r.strike_rail > 0:
            spec["rail_strike"] = True
        specs.append(spec)
    return specs


def day_frame(specs: list[dict], seasonal_norm_coef: np.ndarray) -> pd.DataFrame:
    """Rows for time_design from dated day specs: the date gives weekday, day of year and month; weekends and
    holidays are day type 1 (as in fitting); missing temperature = the fitted seasonal norm of the date;
    missing precipitation = 0 (5 mm when the spec only says rain)."""
    rows = []
    for spec in specs:
        dt = pd.Timestamp(spec["date"])
        holiday = bool(spec.get("holiday", False))
        rain = bool(spec.get("rain", False))
        w = 2 * np.pi * dt.day_of_year / 365.25
        norm = seasonal_norm_coef[0] + seasonal_norm_coef[1] * np.cos(w) + seasonal_norm_coef[2] * np.sin(w)
        rows.append({"day_type": int(dt.day_of_week >= 5 or holiday), "dow": dt.day_of_week, "month": dt.month,
                     "doy": dt.day_of_year, "precip_mm": float(spec.get("precip_mm", 5.0 if rain else 0.0)),
                     "temp_max_c": float(spec.get("temp_max_c", norm)), "is_holiday": holiday,
                     **strike_columns(spec)})
    return pd.DataFrame(rows)


def build_days(fit: Fitted, world_path: Path, spec: dict, days: list[dict],
               supply: dict | None = None) -> tuple[dict, dict]:
    """The scenario of `spec` plus the latent demand of each dated day in `days`, in one file.

    Geography, destinations and trip times come from `spec` (one per run, as FleetTwin uses them); the
    demand of day d uses its own date, weather and holiday, and the spec's demand scale, cell features
    and service area. Bonus zones only act on destinations, so they do not enter lam_days.
    """
    if not days:
        raise ValueError("No days to build")
    check_levers(fit, days)
    out, summary = build_scenario(fit, world_path, spec, supply)
    t = fit.tables
    target = Path(spec["world"]) if spec.get("world") else world_path
    same_city = target == world_path and not spec.get("features")
    names = [str(n) for n in out["feature_names"]]
    z = t.z if same_city else transfer_features(t, out["features"], names)
    frame = day_frame(days, fit.demand.seasonal_norm)
    hourly = hourly_demand(fit, t, frame, z, out["service_area"], spec)                             # [D, 24, C]
    sd = float(spec.get("day_factor_sd") or 0.0)
    if sd:
        seed = int(spec.get("day_factor_seed", 0))
        hourly = hourly * np.array([day_factor(d["date"], sd, seed) for d in days])[:, None, None]
    out["lam_days"] = np.repeat(hourly / 12.0, 12, axis=1)                                         # [D, 288, C]
    out["day_type"] = frame.day_type.to_numpy().astype(np.int64)
    out["day_dates"] = np.array([d["date"] for d in days])
    out["day_spec_json"] = np.array(json.dumps(days, default=str))
    start = _start(fit, supply, int(frame.month.iloc[0])) if same_city else None
    if start is not None:
        start[closed_cells(spec, [str(c) for c in out["cells"]])] = 0.0
        out["initial_vehicles"] = start                # the fleet at midnight of the first day's month
    per_day = hourly.sum(axis=(1, 2))
    summary |= {"days": len(days), "first_day": days[0]["date"], "last_day": days[-1]["date"],
                "latent_requests_per_day": {"mean": round(float(per_day.mean()), 1),
                                            "min": round(float(per_day.min()), 1),
                                            "max": round(float(per_day.max()), 1)}}
    return out, summary
