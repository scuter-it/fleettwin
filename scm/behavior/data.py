"""Analysis tables: cells (world-model features), days and hours (calendar, weather), ride counts and
supply exposure, all aligned to the world model's cell order.

A transport strike is a fact of the day like rain and holidays, and comes with ScuterData's daily.csv:
  strike_atm_hours   the hours in which Milan's local transport (ATM) was on strike, written
                     "08:45-15:00;18:00-24:00"; empty on the other days
  strike_rail        1 on a day with a passenger rail strike
A clean folder from before the strikes has neither column: the demand formula then has no strike terms and
every number stays as it was.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from scm.models.flows import BAND_START_HOURS, BANDS_PER_DAY
from scm.profiler.osm import FUNCTIONS
from scm.projection.build import CellIndex, day_type, local_time

TZ = "Europe/Rome"
ATM_BANDS = "08:45-15:00;18:00-24:00"       # ATM's strike hours when a whole-day strike is called in Milan
EVENING_FROM = 18
STRIKE_TERMS = ("strike", "strike_evening", "strike_rest", "rail")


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


def hour_shares(bands) -> np.ndarray:
    """[24] share of each local hour inside the bands, written "HH:MM-HH:MM;HH:MM-HH:MM" (24:00 = midnight).
    No bands (an empty cell of the calendar): zeros."""
    share = np.zeros(24)
    if not isinstance(bands, str) or not bands.strip():
        return share
    hours = np.arange(24)
    for part in bands.split(";"):
        start, _, end = part.strip().partition("-")
        try:
            a, b = (int(x[:2]) + int(x[3:5]) / 60 for x in (start, end))
        except ValueError:
            a = b = -1.0
        if not 0 <= a < b <= 24:
            raise ValueError(f"strike hours {part!r}: write HH:MM-HH:MM inside one day")
        share += np.clip(np.minimum(b, hours + 1) - np.maximum(a, hours), 0, None)
    return np.clip(share, 0, 1)


def strike_hours(value) -> str:
    """The hours of a strike as a day spec or the calendar gives them: True = ATM's usual hours, a string =
    those hours (checked), nothing or False = no strike ("")."""
    if value is True:
        return ATM_BANDS
    if isinstance(value, str) and value.strip():
        hour_shares(value)
        return value.strip()
    return ""


def strike_values(daily: pd.DataFrame, term: str) -> np.ndarray:
    """[D, 24] one strike term for the days of `daily`:
      strike           share of the hour in which ATM was on strike
      strike_evening   the same share for the hours from 18:00: with `strike`, what the evening band adds
      strike_rest      the other hours of a strike day (the guaranteed bands)
      rail             1 in every hour of a day with a rail strike and no ATM strike
    Days of a frame without the strike columns have no strike."""
    if term not in STRIKE_TERMS:
        raise ValueError(f"unknown term {term!r}: one of {', '.join(STRIKE_TERMS)}")
    D = len(daily)
    share = np.zeros((D, 24))
    if "strike_atm_hours" in daily.columns:
        for i, v in enumerate(daily["strike_atm_hours"]):
            if isinstance(v, str) and v.strip():
                share[i] = hour_shares(v)
    on = share.any(axis=1)
    if term == "strike":
        return share
    if term == "strike_evening":
        return np.where(np.arange(24)[None, :] >= EVENING_FROM, share, 0.0)
    if term == "strike_rest":
        return (1.0 - share) * on[:, None]
    rail = daily["strike_rail"].fillna(0).to_numpy(float) > 0 if "strike_rail" in daily.columns else np.zeros(D, bool)
    return np.repeat((rail & ~on).astype(float)[:, None], 24, axis=1)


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
