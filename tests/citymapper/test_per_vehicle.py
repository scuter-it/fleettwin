"""Demand per vehicle and the ride balance per time band (Dec 2026): scm.behavior.per_vehicle."""

from pathlib import Path

import numpy as np
import pytest

from scm.behavior.demand import DemandFormula
from scm.behavior.destinations import Trips
from scm.behavior.per_vehicle import (corrected, empirical_bayes_k, fit_theta, level_factors, log_loss,
                                      shrunk_factor, vehicle_exposure, zone_flows, zone_of)
from scm.behavior.scenario import day_frame, hourly_demand
from tests.citymapper.test_behavior import _fitted, synthetic_tables

MILAN = Path(__file__).resolve().parents[2] / "private" / "behavior-milan-v0.5"


def test_theta_is_recovered_with_cell_hour_and_day_effects():
    """Starts ~ a[cell, hour, day type] * b[day, hour] * n**0.7: the regression gives theta back."""
    t, rng = synthetic_tables(days=120, seed=2)
    D, C = len(t.dates), len(t.cells)
    n0 = rng.integers(0, 7, (D, 24, C))
    a = rng.gamma(2.0, 0.05, (C,))[None, None, :] * (1 + np.sin(np.arange(24) / 4))[None, :, None]
    b = rng.uniform(0.5, 1.5, (D, 1, 1))                      # rainy and sunny days: common shocks
    t.starts = rng.poisson(a * b * np.power(n0, 0.7)).astype(np.float32)
    est = fit_theta(t, n0, np.ones(C, bool))
    assert abs(est["theta"] - 0.7) < 3 * est["se"] + 0.02


def test_exposure_is_the_hour_mean_of_n_to_the_theta():
    counts = np.array([[0, 1], [4, 1], [9, 0]])               # three slots, two cells
    day, hour = np.array([0, 0, 0]), np.array([5, 5, 6])
    e = vehicle_exposure(counts, day, hour, 0.5, 1)
    assert np.allclose(e[0, 5], [(0 + 2) / 2, (1 + 1) / 2]) and np.allclose(e[0, 6], [3, 0])


def test_shrunk_factor_moves_from_the_formula_to_the_data():
    seen, expected = np.array([0.0, 50.0, 3.0]), np.array([2.0, 25.0, 3.0])
    assert np.allclose(shrunk_factor(seen, expected, np.inf), 1)
    f = shrunk_factor(seen, expected, 1.0)
    assert f[0] < 1 and abs(f[1] - 2) < 0.05 and f[2] == 1


def test_zone_factors_reproduce_seen_flows_and_leave_the_logit_alone_when_flat():
    t, rng = synthetic_tables(days=10, seed=1)
    C = len(t.cells)
    alts = np.arange(C)
    N = 400
    P = rng.dirichlet(np.ones(C), N)
    trips = Trips(o=rng.integers(0, C, N), j=rng.integers(0, C, N), band=rng.integers(0, 8, N), day=np.zeros(N, int))
    zone = zone_of(t.cells, 7)
    G = zone.max() + 1
    assert G > 1
    seen, expected = zone_flows(P, trips, zone, alts, G)
    assert seen.sum() == N and np.isclose(expected.sum(), N)
    assert np.allclose(corrected(P, trips, zone, alts, np.ones((8, G, G))), P)
    Q = corrected(P, trips, zone, alts, shrunk_factor(seen, expected, 0.01))
    assert log_loss(Q, trips) < log_loss(P, trips)                # in sample, the data win
    assert np.allclose(Q.sum(axis=1), 1)
    cells_zone, F, ks = level_factors(P, trips, t.cells, alts, ks=[np.inf, np.inf, np.inf])
    assert np.array_equal(cells_zone, np.arange(C)) and np.allclose(F, 1)
    _, F, _ = level_factors(P, trips, t.cells, alts, levels=(7,), ks=[0.01, np.inf])  # zone level only
    assert np.allclose(corrected(P, trips, cells_zone, alts, F), Q)


def test_empirical_bayes_k_recovers_the_scatter_and_drops_a_level_without_it():
    rng = np.random.default_rng(0)
    e = rng.uniform(1, 40, 4000)
    for k_true in (2.0, 20.0):
        y = rng.poisson(e * rng.gamma(k_true, 1 / k_true, len(e)))
        assert abs(np.log(empirical_bayes_k(y, e) / k_true)) < 0.25
    assert np.isinf(empirical_bayes_k(rng.poisson(e), e))      # only Poisson chance: the formula is enough


def _per_vehicle_fit():
    t, rng = synthetic_tables(days=30, seed=4)
    C = len(t.cells)
    t.starts = rng.poisson(0.2, t.starts.shape).astype(np.float32)
    fit = _fitted(t)
    fit.demand = DemandFormula(cell_cols=list(range(t.z.shape[1])), alpha_cell=10.0, device="cpu").fit(
        t, rng.uniform(0.5, 3.0, t.starts.shape))
    fit.vehicle_exponent = 0.76
    fit.start_factor = np.ones((8, C))
    fit.start_factor[1, 0] = 3.0                                # band 1 = weekday 6-11
    return t, fit


def test_hourly_demand_per_vehicle_applies_the_band_factor_only_on_its_cells():
    t, fit = _per_vehicle_fit()
    C = len(t.cells)
    service = np.ones(C, bool)
    frame = day_frame([{"date": "2026-04-01"}, {"date": "2026-04-04"}], fit.demand.seasonal_norm)  # Wed, Sat
    plain = np.exp(fit.demand.log_rate(t, frame, z=t.z))
    h = hourly_demand(fit, t, frame, t.z, service, {})
    assert np.allclose(h[0, 6:11, 0], 3 * plain[0, 6:11, 0]) and np.allclose(h[0, :6, 0], plain[0, :6, 0])
    assert np.allclose(h[1, 6:11, 0], plain[1, 6:11, 0])        # Saturday: weekend band, factor 1
    other = t.z + 0.1                                           # another city: features only
    assert np.allclose(hourly_demand(fit, t, frame, other, service, {}),
                       np.exp(fit.demand.log_rate(t, frame, z=other)))
    with pytest.raises(ValueError, match="observed_geography"):
        hourly_demand(fit, t, frame, t.z, service, {"observed_geography": 0.5})


@pytest.mark.skipif(not (MILAN / "formulas.pkl").exists(), reason="the Milan per-vehicle export is private")
def test_milan_scenario_carries_the_exponent_and_data_destinations():
    from scm.behavior.giornate import ModelloCitta
    from scm.behavior.scenario import build_scenario

    m = ModelloCitta.load(MILAN)
    out, summary = build_scenario(m.fit, m.world_path, {"month": 6})
    assert 0.5 < float(out["vehicle_exponent"]) < 1.0
    assert np.allclose(out["od"][:, out["service_area"]].sum(axis=2), 1)
    assert 20 < summary["rides_per_day_at_start"]["weekday"] < 45
