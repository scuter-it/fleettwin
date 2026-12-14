"""Analysis tables: cells (world-model features), days and hours (calendar, weather), ride counts and
supply exposure, all aligned to the world model's cell order."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from scm.models.flows import BAND_START_HOURS, BANDS_PER_DAY
from scm.profiler.osm import FUNCTIONS
from scm.projection.build import CellIndex, day_type, local_time

TZ = "Europe/Rome"


def standardise(x: np.ndarray, log: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    v = np.log1p(np.maximum(x, 0)) if log else x.astype(float)
    mu, sd = v.mean(axis=0), v.std(axis=0)
    keep = sd > 1e-9
    return (v[:, keep] - mu[keep]) / sd[keep], keep, np.stack([mu, sd])


@dataclass
class Tables:
    cells: list[str]
    index: CellIndex
    feature_names: list[str]
    features_raw: np.ndarray        # [C, F] world-model features
    z: np.ndarray                   # [C, F'] standardised log1p features (constant ones dropped)
    z_names: list[str]
    z_stats: np.ndarray             # [2, F] mean and sd used (for transfer to other cities)
    z_keep: np.ndarray              # [F] bool
    dates: np.ndarray               # [D] datetime64[D]
    daily: pd.DataFrame             # one row per date: day_type, weekday, month, holiday, weather
    starts: np.ndarray              # [D, 24, C] clean ride starts inside the map
    trip_distance_m: np.ndarray     # [C, C] from the world model
    latlng: np.ndarray              # [C, 2]


def band_of_hour(hour: np.ndarray, dtype: np.ndarray) -> np.ndarray:
    return BANDS_PER_DAY * dtype + np.searchsorted(BAND_START_HOURS, hour, side="right") - 1


def load_tables(world_path: Path, clean: Path) -> Tables:
    world = np.load(world_path, allow_pickle=False)
    idx = CellIndex(world["cells"])
    names = [str(n) for n in world["feature_names"]]
    raw = world["features"].astype(float)
    shares = [i for i, n in enumerate(names) if n.startswith(("cover_", "inside_")) or n == "centrality"]
    z_all = np.log1p(np.maximum(raw, 0))
    z_all[:, shares] = raw[:, shares]          # shares and km stay linear
    mu, sd = z_all.mean(axis=0), z_all.std(axis=0)
    keep = sd > 1e-9
    z = (z_all[:, keep] - mu[keep]) / sd[keep]

    daily = pd.read_csv(clean / "daily.csv")
    daily["date"] = pd.to_datetime(daily.date)
    daily["day_type"] = day_type(daily.date, daily.holiday)
    daily["dow"] = daily.date.dt.day_of_week
    daily["month"] = daily.date.dt.month
    daily["is_holiday"] = daily.holiday.astype("string").fillna("").str.len().gt(0)
    daily["doy"] = daily.date.dt.day_of_year
    dates = daily.date.values.astype("datetime64[D]")

    rides = pd.read_csv(clean / "rides.csv", low_memory=False)
    ok = rides[rides.is_clean].copy()
    ok["o"] = idx(ok.h3_origin.tolist())
    ok = ok[ok.o >= 0]
    loc = local_time(ok.start_utc)
    di = {d: i for i, d in enumerate(dates)}
    ok["d"] = loc.dt.tz_localize(None).dt.normalize().values.astype("datetime64[D]")
    ok["di"] = [di.get(x, -1) for x in ok.d]
    ok = ok[ok.di >= 0]
    starts = np.zeros((len(dates), 24, len(idx.cells)), np.float32)
    np.add.at(starts, (ok.di.to_numpy(), loc.loc[ok.index].dt.hour.to_numpy(), ok.o.to_numpy()), 1)
    return Tables(cells=idx.cells, index=idx, feature_names=names, features_raw=raw, z=z,
                  z_names=[n for n, k in zip(names, keep) if k], z_stats=np.stack([mu, sd]), z_keep=keep,
                  dates=dates, daily=daily, starts=starts,
                  trip_distance_m=world["trip_distance_m"].astype(float), latlng=world["cell_latlng"].astype(float))


def function_columns(t: Tables) -> list[int]:
    return [t.z_names.index(f) for f in FUNCTIONS if f in t.z_names]
