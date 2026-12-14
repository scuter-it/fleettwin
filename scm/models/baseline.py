"""Fittable, geographically transferable rental baselines."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.linear_model import PoissonRegressor, Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from scm.mapper.city import pair_distances
from scm.profiler.osm import FEATURES

CIVIL_TZ = ZoneInfo("Europe/Rome")
QUARTERS = 96


def matrix(profiles, cells):
    return np.log1p([[profiles[cell][name] for name in FEATURES] for cell in cells])


def calendar(first: date, stop: date) -> list[date]:
    return [first + timedelta(days=offset) for offset in range((stop - first).days)]


def quarter_exposures(day: date) -> np.ndarray:
    # Account for nonexistent and repeated civil quarters on DST changeovers.
    edge = datetime.combine(day, time.min, CIVIL_TZ).timestamp()
    stop = datetime.combine(day + timedelta(days=1), time.min, CIVIL_TZ).timestamp()
    result = np.zeros(QUARTERS)
    while edge < stop:
        value = datetime.fromtimestamp(edge, CIVIL_TZ)
        result[value.hour * 4 + value.minute // 15] += 1
        edge += 900
    return result


def quarter_index(instant: datetime) -> int:
    local = instant.astimezone(CIVIL_TZ)
    return local.hour * 4 + local.minute // 15


def context(day, weather, fleet) -> np.ndarray:
    wx = weather.get(day, {})
    ft = fleet.get(day, {})
    terms = [wx.get("temperature_max_c"), wx.get("precipitation_mm"), ft.get("available_vehicles")]
    numeric = [np.nan if value is None else value for value in terms]
    weekday = [float(day.weekday() == weekday) for weekday in range(7)]
    return np.array(weekday + numeric + [float(value is None) for value in terms])


@dataclass
class DemandModel:
    scaler: StandardScaler
    spatial: PoissonRegressor
    neural: MLPRegressor | None
    context_scaler: StandardScaler
    daily: PoissonRegressor
    context_fill: np.ndarray
    quarter_rates: np.ndarray
    daily_mean: float

    @classmethod
    def fit(cls, trips, profiles, cells, days, weather, fleet, *, neural: bool = False):
        origins = Counter(row["origin_h3"] for row in trips)
        rates = np.array([origins[cell] for cell in cells], dtype=float)
        if not rates.sum() or not days:
            raise ValueError("Demand training requires rentals and calendar exposure")
        x_space = matrix(profiles, cells)
        scaler = StandardScaler().fit(x_space)
        x_space = scaler.transform(x_space)
        rates /= rates.mean()
        spatial = PoissonRegressor(alpha=0.7, max_iter=500).fit(x_space, rates)
        mlp = None
        if neural:
            mlp = MLPRegressor(
                hidden_layer_sizes=(12,), solver="lbfgs", alpha=5.0, random_state=17, max_iter=600
            ).fit(x_space, np.log1p(rates))

        daily_counts = Counter(row["service_date"] for row in trips)
        y = np.array([daily_counts[day] for day in days], dtype=float)
        daily_mean = float(y.mean())
        x_context = np.array([context(day, weather, fleet) for day in days])
        fill = np.array([
            np.median(col[~np.isnan(col)]) if (~np.isnan(col)).any() else 0
            for col in x_context.T
        ])
        x_context = np.where(np.isnan(x_context), fill, x_context)
        context_scaler = StandardScaler().fit(x_context)
        daily = PoissonRegressor(alpha=0.15, max_iter=500).fit(
            context_scaler.transform(x_context), y / daily_mean
        )

        counts = np.full((2, QUARTERS), 0.5)
        exposure = np.ones((2, QUARTERS))
        for row in trips:
            counts[int(row["service_date"].weekday() >= 5), quarter_index(row["started_at_utc"])] += 1
        for day in days:
            exposure[int(day.weekday() >= 5)] += quarter_exposures(day)
        return cls(scaler, spatial, mlp, context_scaler, daily, fill, counts / exposure, daily_mean)

    def spatial_weights(self, profiles, cells, method="poisson") -> np.ndarray:
        x = self.scaler.transform(matrix(profiles, cells))
        if method == "uniform":
            weights = np.ones(len(cells))
        elif method == "neural" and self.neural is not None:
            weights = np.maximum(np.expm1(np.clip(self.neural.predict(x), 0, 10)), 1e-6)
        else:
            weights = np.exp(np.clip(self.spatial.intercept_ + x @ self.spatial.coef_, -15, 15))
        return weights / weights.sum()

    def daily_volume(self, day, weather, fleet) -> float:
        row = context(day, weather, fleet)
        row = np.where(np.isnan(row), self.context_fill, row)
        x = self.context_scaler.transform(row[None, :])
        return float(self.daily.predict(x)[0] * self.daily_mean)

    def quarter_weights(self, day) -> np.ndarray:
        rates = self.quarter_rates[int(day.weekday() >= 5)] * quarter_exposures(day)
        return rates / rates.sum()


@dataclass
class DestinationModel:
    scaler: StandardScaler
    weights: np.ndarray
    gravity: bool = False

    @staticmethod
    def inputs(profiles, cells, scaler, gravity):
        radial = np.log1p(pair_distances(cells))[:, :, None]
        if gravity:
            return radial
        dest = scaler.transform(matrix(profiles, cells))
        return np.concatenate((radial, np.broadcast_to(dest, (len(cells), *dest.shape))), axis=2)

    @classmethod
    def fit(cls, trips, profiles, cells, *, gravity=False):
        scaler = StandardScaler().fit(matrix(profiles, cells))
        index = {cell: i for i, cell in enumerate(cells)}
        counts = np.zeros((len(cells), len(cells)))
        for row in trips:
            a, b = index.get(row["origin_h3"]), index.get(row["destination_h3"])
            if a is not None and b is not None:
                counts[a, b] += 1
        if not counts.sum():
            raise ValueError("Destination training has no trips in its cell universe")
        x = cls.inputs(profiles, cells, scaler, gravity)
        pair_counts = counts / counts.sum()
        origin_weights = pair_counts.sum(axis=1)

        def objective(beta):
            logits = x @ beta
            logp = logits - logsumexp(logits, axis=1, keepdims=True)
            delta = np.exp(logp) * origin_weights[:, None] - pair_counts
            loss = -(pair_counts * logp).sum() + 0.015 * (beta @ beta) / 2
            gradient = np.einsum("ij,ijk->k", delta, x) + 0.015 * beta
            return loss, gradient

        limits = [(None, 0)] + [(None, None)] * (x.shape[-1] - 1)
        result = minimize(objective, np.zeros(x.shape[-1]), jac=True, method="L-BFGS-B", bounds=limits)
        if not result.success:
            raise RuntimeError("Destination optimization did not converge")
        return cls(scaler, result.x, gravity)

    def probabilities(self, profiles, cells) -> np.ndarray:
        logits = self.inputs(profiles, cells, self.scaler, self.gravity) @ self.weights
        return np.exp(logits - logsumexp(logits, axis=1, keepdims=True))


@dataclass
class TripModel:
    coefficients: Ridge
    residual_std: np.ndarray
    global_median: np.ndarray

    @classmethod
    def fit(cls, trips, cells):
        index = {cell: i for i, cell in enumerate(cells)}
        direct = pair_distances(cells)
        pairs = [(index[row["origin_h3"]], index[row["destination_h3"]], row)
                 for row in trips if row["origin_h3"] in index and row["destination_h3"] in index]
        x = np.array([[np.log1p(direct[a, b])] for a, b, _ in pairs])
        y = np.array([[row["distance_m"], row["duration_s"]] for _, _, row in pairs], dtype=float)
        valid = np.isfinite(y).all(axis=1) & (y > 0).all(axis=1)
        if valid.sum() < 2:
            raise ValueError("Trip training requires positive distance and duration")
        log_y = np.log(y[valid])
        coefficients = Ridge(alpha=2.0).fit(x[valid], log_y)
        residual_std = np.minimum((log_y - coefficients.predict(x[valid])).std(axis=0), 0.65)
        return cls(coefficients, residual_std, np.median(y[valid], axis=0))

    def parameters(self, direct_km):
        x = np.log1p(np.asarray(direct_km, dtype=float).reshape(-1, 1))
        return self.coefficients.predict(x)

    def sample_trip(self, direct_km, rng):
        median = self.parameters([direct_km])[0]
        distance_m, duration_s = np.exp(rng.normal(median, self.residual_std))
        distance_m = max(distance_m, direct_km * 1000, 1)
        duration_s = max(duration_s, distance_m / (45_000 / 3600), 1)
        return distance_m, duration_s


@dataclass(frozen=True)
class EnergyModel:
    wh_per_km: float

    def consumption_wh(self, distance_m: float) -> float:
        return distance_m * self.wh_per_km / 1000
