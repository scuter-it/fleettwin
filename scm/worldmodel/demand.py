"""Demand layer of the world model: fitted on Scuter rides, or a documented prior.

Both paths return the timed tables of World schema 2/3: 5-minute origin rates
for weekday and weekend, a bank of 8 origin-destination matrices (4 bands x
day type), representative trip distances and 9 equiprobable duration quantiles.
"""

from __future__ import annotations

import numpy as np
from scipy.special import ndtri

from scm.models.flows import BAND_START_HOURS, BANDS_PER_DAY, SLOTS, probabilities
from scm.profiler.osm import FUNCTIONS

QUANTILES = 9

# Hourly shares of daily rentals, hours 0..23. ASSUMED: weekday copies FleetTwin's
# synthetic profile; weekend is flatter with a later peak.
WEEKDAY_HOURLY = np.array([0.2, 0.1, 0.1, 0.1, 0.1, 0.3, 0.8, 1.6, 2.0, 1.4, 1.0, 1.1,
                           1.4, 1.3, 1.0, 1.0, 1.3, 1.8, 2.0, 1.6, 1.2, 1.0, 0.8, 0.5])
WEEKEND_HOURLY = np.array([0.6, 0.5, 0.4, 0.2, 0.1, 0.1, 0.2, 0.4, 0.7, 1.0, 1.3, 1.4,
                           1.5, 1.4, 1.3, 1.3, 1.4, 1.5, 1.6, 1.5, 1.3, 1.1, 0.9, 0.8])

# ASSUMED coefficients on standardized log densities, by band (00-06, 06-11, 11-16, 16-24).
ORIGIN_PRIOR = (
    {"leisure": 0.8, "residential": 0.3, "transit": 0.3},
    {"residential": 0.8, "transit": 0.6, "offices": 0.2},
    {"retail": 0.6, "offices": 0.5, "university": 0.4, "transit": 0.4},
    {"offices": 0.7, "retail": 0.5, "leisure": 0.5, "transit": 0.4, "university": 0.3},
)
DESTINATION_PRIOR = (
    {"residential": 0.8},
    {"offices": 0.8, "university": 0.5, "transit": 0.4},
    {"retail": 0.5, "offices": 0.4, "residential": 0.3},
    {"residential": 0.7, "leisure": 0.5, "retail": 0.3},
)


def _weekend(coefficients):
    out = dict(coefficients)
    for name in ("offices", "university"):
        if name in out:
            out[name] *= 0.3
    for name in ("leisure", "retail"):
        out[name] = out.get(name, 0.0) + 0.3
    return out


def slot_bands():
    hours = np.arange(SLOTS) * 5 / 60
    band = np.searchsorted(BAND_START_HOURS, hours, side="right") - 1
    return np.array([band, band + BANDS_PER_DAY])


def duration_quantiles(distance_m, median_speed_kmh, overhead_s, sigma):
    z = ndtri((np.arange(QUANTILES) + 0.5) / QUANTILES)
    median = distance_m / (median_speed_kmh / 3.6) + overhead_s
    return np.maximum(median[None] * np.exp(z[:, None, None] * sigma), 60.0)


def prior_tables(profiles, cells, road_m, cfg):
    """Rule-based demand on Urban DNA. Every number here is ASSUMED, not fitted."""
    z = np.log1p(np.array([[profiles[c][f] for f in FUNCTIONS] for c in cells]))
    z = (z - z.mean(axis=0)) / np.maximum(z.std(axis=0), 1e-9)
    z = np.clip(z, -3, 3)
    position = {f: i for i, f in enumerate(FUNCTIONS)}
    service = np.log(np.maximum([profiles[c]["inside_boundary_share"] for c in cells], 1e-3))

    def score(coefficients):
        return sum(w * z[:, position[f]] for f, w in coefficients.items()) + service

    origin = np.array([probabilities(score(c if d == 0 else _weekend(c)))
                       for d in range(2) for c in ORIGIN_PRIOR])
    km = road_m / 1000.0
    intra = cfg["trips"]["intra_cell_km"]
    np.fill_diagonal(km, intra)
    scale = cfg["demand"]["od_distance_scale_km"]
    od = np.array([probabilities(score(c if d == 0 else _weekend(c))[None, :] - km / scale)
                   for d in range(2) for c in DESTINATION_PRIOR])

    bands = slot_bands()
    daily = cfg["demand"]["daily_intents"] * np.array([1.0, cfg["demand"]["weekend_factor"]])
    lam = np.empty((2, SLOTS, len(cells)))
    for d, hourly in enumerate((WEEKDAY_HOURLY, WEEKEND_HOURLY)):
        per_slot = np.repeat(hourly / hourly.sum(), SLOTS // 24) / (SLOTS // 24)
        lam[d] = daily[d] * per_slot[:, None] * origin[bands[d]]

    distance = km * 1000.0
    trips = cfg["trips"]
    duration = duration_quantiles(distance, trips["customer_speed_kmh"], trips["overhead_s"],
                                  trips["duration_sigma"])
    return {"lam_base": lam, "od_band_by_slot": bands, "od": od,
            "trip_distance_m": distance, "trip_duration_s": duration}


def fitted_tables(trips, profiles, cells, days, weather, fleet, daily_intents=None):
    """Fit the SCM temporal flow and trip models on rides inside `cells`."""
    from scm.models.baseline import TripModel
    from scm.temporal import fit, world_tables

    inside = set(cells)
    used = [r for r in trips if r["origin_h3"] in inside and r["destination_h3"] in inside]
    if not used:
        raise ValueError("No rides fall inside the world-model cells")
    model = fit(used, profiles, cells, days, weather, fleet)
    trip = TripModel.fit(used, cells)
    volume = model.demand.daily_mean if daily_intents is None else daily_intents
    tables = world_tables({c: profiles[c] for c in cells}, model, trip, volume)
    report = {"rides_used": len(used), "rides_outside_cells": len(trips) - len(used),
              "daily_intents": float(volume)}
    return {k: tables[k] for k in ("lam_base", "od_band_by_slot", "od", "trip_distance_m",
                                   "trip_duration_s")}, report
