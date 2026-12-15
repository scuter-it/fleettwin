"""Where rentable vehicles were, cell by cell and 5 minutes by 5 minutes, rebuilt from the clean data.

The rule matches FleetTwin (`fleettwin/sim_reference.py`, rentals): a request in a cell can only be
served by a free, rentable vehicle in the same cell. So the exposure the demand model needs is the
share of time in which a cell held at least one rentable vehicle.

A vehicle is placed in a cell from the end of one ride to the start of its next ride:
- not moved in between: in the cell where the ride ended;
- moved (its next ride starts > 300 m away): in the end cell until the moving task was closed
  (`moved_by_task_id` -> `done_local`), then in the next start cell; without a task, the switch is
  put at the midpoint of the gap (counted in the report);
- a `workshop_return` closed inside the gap takes the vehicle out of service until the end of the
  gap or a later `deploy_*` closing, after which it stands in the next start cell;
- an `impound_recovery` closed inside the gap means the vehicle was impounded from the start of the
  gap until that closing.
Unknown and not modelled: battery below the rentable threshold, vehicles hidden or not found, the
time before a vehicle's first ride and after its last one in the window.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

TZ = "Europe/Rome"
SLOT_S = 300
OUT_OF_SERVICE = {"workshop_return"}
BACK_IN_SERVICE = {"deploy_after_maintenance", "deploy_new_vehicle"}
IMPOUND_END = {"impound_recovery"}


@dataclass
class Supply:
    t0: pd.Timestamp            # UTC start of slot 0 (local midnight of the first day)
    counts: np.ndarray          # [S, C] int16 rentable vehicles per 5-minute slot and cell
    slot_date: np.ndarray       # [S] local date of each slot (datetime64[D])
    slot_hour: np.ndarray       # [S] local hour of each slot
    report: dict

    def hourly(self, dates: np.ndarray):
        """present_share [D, 24, C] (share of the hour with >= 1 vehicle) and vehicles [D, 24, C]
        (mean count), for the local dates given (datetime64[D])."""
        D, C = len(dates), self.counts.shape[1]
        present = np.zeros((D, 24, C), np.float32)
        mean = np.zeros((D, 24, C), np.float32)
        n = np.zeros((D, 24), np.float32)
        day_index = {d: i for i, d in enumerate(dates)}
        di = np.array([day_index.get(d, -1) for d in self.slot_date])
        ok = di >= 0
        np.add.at(present, (di[ok], self.slot_hour[ok]), (self.counts[ok] > 0).astype(np.float32))
        np.add.at(mean, (di[ok], self.slot_hour[ok]), self.counts[ok].astype(np.float32))
        np.add.at(n, (di[ok], self.slot_hour[ok]), 1)
        n = np.maximum(n, 1)[..., None]
        return present / n, mean / n


def _ts(col: pd.Series) -> pd.Series:
    return pd.to_datetime(col, utc=True, format="ISO8601")


def build_supply(rides: pd.DataFrame, tasks: pd.DataFrame, cell_of, n_cells: int,
                 first_day: str, last_day: str) -> Supply:
    """`cell_of` maps a list of H3 strings to world-model cell indices (-1 outside the map)."""
    t0 = pd.Timestamp(first_day).tz_localize(TZ).tz_convert("UTC")
    t1 = (pd.Timestamp(last_day) + pd.Timedelta(days=1)).tz_localize(TZ).tz_convert("UTC")
    S = int((t1 - t0).total_seconds() // SLOT_S)
    slots_utc = t0 + pd.to_timedelta(np.arange(S) * SLOT_S, unit="s")
    local = slots_utc.tz_convert(TZ)
    slot_date = local.tz_localize(None).normalize().values.astype("datetime64[D]")
    slot_hour = local.hour.to_numpy()

    r = rides[rides.vehicle_id.notna()].copy()
    r = r[~r.quality.astype(str).str.contains("outside_area")]
    r["start"], r["end"] = _ts(r.start_utc), _ts(r.end_utc)
    r["o"], r["d"] = cell_of(r.h3_origin.fillna("").tolist()), cell_of(r.h3_dest.fillna("").tolist())
    r = r.sort_values(["vehicle_id", "start"])
    t = tasks[tasks.vehicle_id.notna() & tasks.done_local.notna()].copy()
    t["done"] = _ts(t.done_local)
    t_done = dict(zip(t.task_id, t.done))
    by_vehicle = {v: g.sort_values("done") for v, g in t.groupby("vehicle_id")}

    diff = np.zeros((S + 1, n_cells + 1), np.int32)     # last column = off the map

    def add(cell, a, b):
        if b <= a:
            return
        i = max(0, int((a - t0).total_seconds() // SLOT_S))
        j = min(S, int(np.ceil((b - t0).total_seconds() / SLOT_S)))
        if j > i:
            c = cell if cell >= 0 else n_cells
            diff[i, c] += 1
            diff[j, c] -= 1

    stats = {"gaps": 0, "moved_with_task": 0, "moved_midpoint": 0, "out_of_service_gaps": 0,
             "impounded_gaps": 0, "vehicle_hours_placed": 0.0}
    for vid, g in r.groupby("vehicle_id"):
        rows = g.to_dict("records")
        vt = by_vehicle.get(vid)
        for prev, nxt in zip(rows[:-1], rows[1:]):
            a, b = prev["end"], nxt["start"]
            if b <= a:
                continue
            stats["gaps"] += 1
            here, there = prev["d"], nxt["o"]
            inside = vt[(vt.done > a) & (vt.done < b)] if vt is not None else None
            if inside is not None and len(inside):
                imp = inside[inside.type.isin(IMPOUND_END)]
                oos = inside[inside.type.isin(OUT_OF_SERVICE)]
                if len(imp):
                    stats["impounded_gaps"] += 1
                    add(there, imp.done.iloc[0], b)
                    continue
                if len(oos):
                    stats["out_of_service_gaps"] += 1
                    w = oos.done.iloc[0]
                    add(here, a, w)
                    back = inside[inside.type.isin(BACK_IN_SERVICE) & (inside.done > w)]
                    if len(back):
                        add(there, back.done.iloc[0], b)
                    continue
            if bool(nxt.get("moved_since_prev")) and here != there:
                task = nxt.get("moved_by_task_id")
                m = t_done.get(int(task)) if pd.notna(task) else None
                if m is not None and a < m < b:
                    stats["moved_with_task"] += 1
                else:
                    m = a + (b - a) / 2
                    stats["moved_midpoint"] += 1
                add(here, a, m)
                add(there, m, b)
            else:
                add(here, a, b)
    counts = np.cumsum(diff[:S], axis=0)
    stats["vehicle_hours_placed"] = round(float(counts.sum() * SLOT_S / 3600), 1)
    stats["vehicle_hours_off_map"] = round(float(counts[:, n_cells].sum() * SLOT_S / 3600), 1)
    return Supply(t0=t0, counts=counts[:, :n_cells].astype(np.int16), slot_date=slot_date,
                  slot_hour=slot_hour, report=stats)


def daily_check(supply: Supply, daily: pd.DataFrame) -> dict:
    """Mean rentable vehicles on the map per day vs FleetIntel `available_vehicles`."""
    per_slot = supply.counts.sum(axis=1)
    frame = pd.DataFrame({"date": supply.slot_date, "n": per_slot}).groupby("date").n.mean()
    d = daily.assign(date=pd.to_datetime(daily.date).values.astype("datetime64[D]")).set_index("date")
    joined = pd.concat([frame.rename("rebuilt"), d.available_vehicles.rename("fleetintel")], axis=1).dropna()
    ratio = joined.rebuilt / joined.fleetintel
    return {"days": len(joined), "rebuilt_mean": round(float(joined.rebuilt.mean()), 1),
            "fleetintel_mean": round(float(joined.fleetintel.mean()), 1),
            "ratio_median": round(float(ratio.median()), 3),
            "ratio_p10_p90": [round(float(ratio.quantile(0.1)), 3), round(float(ratio.quantile(0.9)), 3)],
            "correlation": round(float(joined.rebuilt.corr(joined.fleetintel)), 3)}
