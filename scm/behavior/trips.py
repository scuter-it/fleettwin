"""Trip length and duration, damage and vehicle-not-found rates, battery use: small interpretable models.

- Trips: log(ride km) and log(ride minutes) ~ log(road km between the cells) + time band + weekend
  + rain + temperature (ridge). Exported as FleetTwin's `trip_distance_m [C, C]` and
  `trip_duration_s [9, C, C]` (9 equiprobable quantiles from the model's residuals).
- Incidents: damage and vehicle-not-found reports per ride ending in the cell ~ cell features
  (Poisson with the ride ends as exposure, ridge). Gives a rate for every cell, also unseen ones.
- Energy: traction-battery voltage drop ~ km, minutes, temperature; reported as volts per km.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import PoissonRegressor, Ridge

from scm.behavior.data import Tables, band_of_hour
from scm.projection.build import local_time

QUANT = (np.arange(9) + 0.5) / 9


def _ride_frame(t: Tables, rides: pd.DataFrame) -> pd.DataFrame:
    r = rides[rides.is_clean & (rides.distance_km > 0) & (rides.duration_min > 0)].copy()
    r["o"], r["d"] = t.index(r.h3_origin.tolist()), t.index(r.h3_dest.tolist())
    r = r[(r.o >= 0) & (r.d >= 0)]
    loc = local_time(r.start_utc)
    day = loc.dt.tz_localize(None).dt.normalize().values.astype("datetime64[D]")
    daily = t.daily.set_index(t.daily.date.values.astype("datetime64[D]"))
    r["dtype"] = daily.day_type.reindex(day).to_numpy()
    r["rain"] = (daily.precip_mm.reindex(day).fillna(0).to_numpy() >= 1).astype(float)
    r["temp"] = daily.temp_max_c.reindex(day).fillna(daily.temp_max_c.median()).to_numpy()
    r["band"] = band_of_hour(loc.dt.hour.to_numpy(), r.dtype.fillna(0).astype(int).to_numpy())
    r["road_km"] = t.trip_distance_m[r.o, r.d] / 1000
    return r.dropna(subset=["dtype"])


def _trip_design(road_km, band, rain, temp):
    X = [np.log1p(road_km)[:, None], np.eye(8)[band][:, 1:], rain[:, None], ((temp - 20) / 10)[:, None]]
    return np.hstack(X)


class TripFormula:
    def fit(self, t: Tables, rides: pd.DataFrame):
        r = _ride_frame(t, rides)
        X = _trip_design(r.road_km.to_numpy(), r.band.to_numpy(), r.rain.to_numpy(), r.temp.to_numpy())
        self.km = Ridge(alpha=1.0).fit(X, np.log(r.distance_km))
        self.minutes = Ridge(alpha=1.0).fit(X, np.log(r.duration_min))
        self.resid_q = np.quantile(np.log(r.duration_min) - self.minutes.predict(X), QUANT)
        self.info = {"rides": len(r), "km_coef_log_road_km": float(self.km.coef_[0]),
                     "minutes_coef_log_road_km": float(self.minutes.coef_[0]),
                     "rain_effect_on_minutes_pct": float(100 * (np.exp(self.minutes.coef_[8]) - 1)),
                     "r2_log_minutes": float(self.minutes.score(X, np.log(r.duration_min)))}
        return self

    def tables(self, t: Tables, band: int = 0, rain: float = 0.0, temp: float = 20.0):
        C = t.trip_distance_m.shape[0]
        road = t.trip_distance_m / 1000
        X = _trip_design(road.ravel(), np.full(C * C, band), np.full(C * C, rain), np.full(C * C, temp))
        dist_m = 1000 * np.exp(self.km.predict(X)).reshape(C, C)
        median_s = 60 * np.exp(self.minutes.predict(X)).reshape(C, C)
        return dist_m, np.maximum(median_s[None] * np.exp(self.resid_q)[:, None, None], 60.0)


class IncidentFormula:
    """Reports per ride end in a cell, as a function of the cell's features."""

    def fit(self, t: Tables, rides: pd.DataFrame, damage: pd.DataFrame, kind: str, alpha: float = 1.0):
        ends = np.bincount(t.index(rides[rides.is_clean].h3_dest.tolist()).clip(-1) + 1,
                           minlength=len(t.cells) + 1)[1:].astype(float)
        dm = damage[(damage.kind == kind) & damage.duplicate_of.isna()]
        cell = t.index(dm.h3_last_ride.fillna("").tolist())
        n = np.bincount(cell[cell >= 0], minlength=len(t.cells)).astype(float)
        use = ends > 0
        self.model = PoissonRegressor(alpha=alpha, max_iter=1000).fit(t.z[use], n[use] / ends[use],
                                                                       sample_weight=ends[use])
        self.info = {"kind": kind, "reports": int(n[use].sum()), "cells": int(use.sum()),
                     "per_1000_ends": float(1000 * n[use].sum() / ends[use].sum())}
        return self

    def rates(self, z: np.ndarray) -> np.ndarray:
        return self.model.predict(z)


class EnergyFormula:
    def fit(self, rides: pd.DataFrame, t: Tables):
        r = rides[rides.is_clean & rides.volt_drop.notna() & (rides.telemetry_points > 5) & (rides.distance_km > 0.5)]
        loc = local_time(r.start_utc)
        day = loc.dt.tz_localize(None).dt.normalize().values.astype("datetime64[D]")
        temp = t.daily.set_index(t.daily.date.values.astype("datetime64[D]")).temp_max_c.reindex(day).to_numpy()
        X = np.c_[r.distance_km, r.duration_min / 10, (np.nan_to_num(temp, nan=20) - 20) / 10]
        self.model = Ridge(alpha=1.0).fit(X, r.volt_drop)
        self.info = {"rides": len(r), "volt_per_km": float(self.model.coef_[0]),
                     "volt_per_10_min": float(self.model.coef_[1]),
                     "volt_per_10_degC_warmer": float(self.model.coef_[2]),
                     "r2": float(self.model.score(X, r.volt_drop))}
        return self
