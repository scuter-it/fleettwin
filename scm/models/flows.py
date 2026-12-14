"""Transfer origin and destination probabilities across urban layouts."""

from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime, time, timedelta

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from scm.models.baseline import CIVIL_TZ, matrix
from scm.profiler.osm import FEATURES, FUNCTIONS

STEP_SECONDS = 300
SLOTS = 86400 // STEP_SECONDS
BAND_START_HOURS = (0, 6, 11, 16)
BAND_LABELS = ("00–06", "06–11", "11–16", "16–24")
BANDS_PER_DAY = len(BAND_LABELS)
BANDS = 2 * BANDS_PER_DAY
N_FUNCTIONS = len(FUNCTIONS)


def slot_index(instant):
    local = instant.astimezone(CIVIL_TZ)
    return (local.hour * 60 + local.minute) // 5


def band_index(instant):
    local = instant.astimezone(CIVIL_TZ)
    return BANDS_PER_DAY * int(local.weekday() >= 5) + int(
        np.searchsorted(BAND_START_HOURS, local.hour, side="right") - 1
    )


def slot_starts(day):
    start = int(datetime.combine(day, time.min, CIVIL_TZ).timestamp())
    stop = int(datetime.combine(day + timedelta(days=1), time.min, CIVIL_TZ).timestamp())
    return [datetime.fromtimestamp(second, UTC) for second in range(start, stop, STEP_SECONDS)]


def train_slot_weights(trips, days):
    counts = np.zeros((2, SLOTS))
    exposure = np.zeros_like(counts)
    for row in trips:
        day = row["service_date"]
        counts[int(day.weekday() >= 5), slot_index(row["started_at_utc"])] += 1
    for day in days:
        counts_for_day = Counter(map(slot_index, slot_starts(day)))
        for slot, repeats in counts_for_day.items():
            exposure[int(day.weekday() >= 5), slot] += repeats
    # Borrow strength across adjacent slots and use a weak all-day prior.
    rates = (counts + 0.1) / (exposure + 1)
    rates = sum(weight * np.roll(rates, offset, axis=1)
                for offset, weight in zip(range(-2, 3), (1, 2, 3, 2, 1)))
    return rates / rates.sum(axis=1, keepdims=True)


def probabilities(logits):
    return np.exp(logits - logsumexp(logits, axis=-1, keepdims=True))


def _minimize(objective, size, bounds=None):
    result = minimize(objective, np.zeros(size), jac=True, bounds=bounds, method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(f"Urban flow optimization failed: {result.message}")
    return result.x


def _origin_adjustment(count, features, baseline):
    def objective(beta):
        logits = baseline + features @ beta
        logp = logits - logsumexp(logits)
        residual = np.exp(logp) * count.sum() - count
        return -count @ logp + 20 * (beta @ beta), features.T @ residual + 40 * beta

    return _minimize(objective, features.shape[1])


def _destination_effect(beta, radial, feature):
    urban = feature[:, :N_FUNCTIONS]
    offset = 1 + feature.shape[1]
    interaction = beta[offset:].reshape(N_FUNCTIONS, N_FUNCTIONS)
    return beta[0] * radial + (feature @ beta[1:offset])[None, :] + urban @ interaction @ urban.T


def _destination_adjustment(count, radial, feature, baseline, penalty, max_distance_adjustment):
    urban = feature[:, :N_FUNCTIONS]
    size = 1 + feature.shape[1] + N_FUNCTIONS**2
    row_counts = count.sum(axis=1, keepdims=True)

    def objective(beta):
        logits = baseline + _destination_effect(beta, radial, feature)
        logp = logits - logsumexp(logits, axis=1, keepdims=True)
        residual = np.exp(logp) * row_counts - count
        gradient = np.concatenate((
            [(residual * radial).sum()],
            residual.sum(axis=0) @ feature,
            (urban.T @ residual @ urban).ravel(),
        ))
        return -(count * logp).sum() + penalty / 2 * (beta @ beta), gradient + penalty * beta

    return _minimize(objective, size, [(None, max_distance_adjustment)] + [(None, None)] * (size - 1))


@dataclass
class TemporalFlowModel:
    demand: object
    destination: object
    origins: np.ndarray
    pooled_destination: np.ndarray
    destinations: np.ndarray
    slot_weights: np.ndarray

    @classmethod
    def fit(cls, trips, profiles, cells, days, demand, destination):
        index = {cell: i for i, cell in enumerate(cells)}
        count = np.zeros((BANDS, len(cells), len(cells)))
        for row in trips:
            band = band_index(row["started_at_utc"])
            count[band, index[row["origin_h3"]], index[row["destination_h3"]]] += 1
        spatial = np.clip(demand.scaler.transform(matrix(profiles, cells)), -3, 3)
        origin_base = np.log(demand.spatial_weights(profiles, cells))
        origins = np.array([_origin_adjustment(c.sum(axis=1), spatial, origin_base) for c in count])
        dest = np.clip(destination.scaler.transform(matrix(profiles, cells)), -3, 3)
        inputs = destination.inputs(profiles, cells, destination.scaler, False)
        radial, base_od = inputs[:, :, 0], inputs @ destination.weights
        pooled = _destination_adjustment(count.sum(axis=0), radial, dest, base_od,
                                        100, -destination.weights[0])
        pooled_od = base_od + _destination_effect(pooled, radial, dest)
        distance_limit = max(0, -destination.weights[0] - pooled[0])
        by_band = np.array([_destination_adjustment(c, radial, dest, pooled_od, 160,
                                                     distance_limit) for c in count])
        return cls(demand, destination, origins, pooled, by_band, train_slot_weights(trips, days))

    def origin_weights(self, profiles, cells):
        features = np.clip(self.demand.scaler.transform(matrix(profiles, cells)), -3, 3)
        baseline = np.log(self.demand.spatial_weights(profiles, cells))
        return probabilities(baseline[None, :] + self.origins @ features.T)

    def destination_weights(self, profiles, cells):
        model = self.destination
        features = np.clip(model.scaler.transform(matrix(profiles, cells)), -3, 3)
        inputs = model.inputs(profiles, cells, model.scaler, False)
        radial, baseline = inputs[:, :, 0], inputs @ model.weights
        pooled = baseline + _destination_effect(self.pooled_destination, radial, features)
        by_band = [probabilities(pooled + _destination_effect(beta, radial, features))
                   for beta in self.destinations]
        return probabilities(pooled), np.array(by_band)

    def explain_origins(self):
        """Band coefficients relative to the pooled origin model per standardized feature."""
        return [dict(zip(FEATURES, weights)) for weights in self.origins]

    def canonical_week(self, profiles, cells, daily_intents):
        starts = np.arange(SLOTS) * 5 / 60
        bands = np.searchsorted(BAND_START_HOURS, starts, side="right") - 1
        by_day = np.array([bands, bands + BANDS_PER_DAY])
        lam = self.slot_weights[:, :, None] * self.origin_weights(profiles, cells)[by_day]
        return lam * daily_intents, by_day
