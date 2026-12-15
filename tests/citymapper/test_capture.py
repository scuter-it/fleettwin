"""Users caught by the vehicles of their cell, 1 - (1 - q)**n, and q from the app heatmap (7 Dec 2026)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scm.behavior.capture import (day_shares, fit_capture_q, fit_capture_q_hourly, heatmap_hourly, hour_weights,
                                  interval, profile_q)
from scm.behavior.per_vehicle import capture, capture_exposure
from scm.behavior.scenario import day_frame, hourly_demand
from tests.citymapper.test_behavior import synthetic_tables
from tests.citymapper.test_per_vehicle import _per_vehicle_fit

PER_VEHICLE = Path(__file__).resolve().parents[2] / "private" / "behavior-milan-v0.5"
CAPTURE = Path(__file__).resolve().parents[2] / "private" / "behavior-milan-v0.7"


def test_capture_is_presence_at_q_one_and_linear_for_small_q():
    n = np.arange(6)
    assert np.array_equal(capture(n, 1.0), (n >= 1).astype(float))
    assert np.allclose(capture(n, 1e-4) / 1e-4, n, rtol=1e-3)
    with pytest.raises(ValueError):
        capture(n, 0.0)


def test_capture_exposure_at_q_one_is_the_share_of_the_hour_with_a_vehicle():
    counts = np.array([[0, 1], [4, 1], [9, 0]])               # three slots, two cells
    day, hour = np.array([0, 0, 0]), np.array([5, 5, 6])
    e = capture_exposure(counts, day, hour, 1.0, 1)
    assert np.allclose(e[0, 5], [0.5, 1.0]) and np.allclose(e[0, 6], [1.0, 0.0])
    e = capture_exposure(counts, day, hour, 0.5, 1)
    assert np.allclose(e[0, 5], [(0 + 15 / 16) / 2, 0.5])


def test_users_mode_keeps_the_per_cell_schema_and_the_band_factors():
    """No vehicle_exponent (FleetTwin main and format B read users per cell), the factors still apply."""
    t, fit = _per_vehicle_fit()
    fit.vehicle_exponent = None
    frame = day_frame([{"date": "2026-04-01"}], fit.demand.seasonal_norm)              # a Wednesday
    plain = np.exp(fit.demand.log_rate(t, frame, z=t.z))
    h = hourly_demand(fit, t, frame, t.z, np.ones(len(t.cells), bool), {})
    assert np.allclose(h[0, 6:11, 0], 3 * plain[0, 6:11, 0]) and np.allclose(h[0, :6, 0], plain[0, :6, 0])


@pytest.mark.parametrize("q_true", [0.25, 1.0])
def test_q_is_recovered_from_users_and_rides(q_true):
    """App users A ~ Poisson(lambda), riders ~ Binomial(A, pi * (1 - (1 - q)**n)) with n fixed within the hour
    and cell and day effects in pi: the profile likelihood gives q back."""
    t, rng = synthetic_tables(days=200, seed=3)
    D, C = len(t.dates), len(t.cells)
    n0 = rng.choice([0, 1, 1, 2, 3, 5, 8], (D, 24, C))
    w = hour_weights(t) if t.starts.sum() else np.full((D, 24), 1 / 24)
    users = rng.poisson(rng.gamma(4.0, 2.0, (D, 24, C)) * w[..., None] * 24 / 6)
    pi = np.exp(rng.normal(-0.8, 0.3, C))[None, None, :] * np.exp(rng.normal(0, 0.2, D))[:, None, None]
    rides = rng.binomial(users, np.minimum(pi * capture(n0, q_true), 1))
    A, R = users.sum(axis=1).astype(float), rides.sum(axis=1).astype(float)
    shares = day_shares(n0, w)
    rows = (A > 0) & (shares[..., 1:].sum(-1) > 0)
    qs = np.round(np.r_[np.arange(0.05, 0.3, 0.05), np.arange(0.3, 1.0001, 0.1)], 3)
    est = interval(qs, profile_q(shares, R, np.maximum(A, R), rows, qs))
    assert est["ci95"][0] - 0.06 <= q_true <= est["ci95"][1] + 0.06
    assert abs(est["q"] - q_true) < 0.16


def test_fit_capture_q_reports_the_checks():
    t, rng = synthetic_tables(days=40, seed=6)
    D, C = len(t.dates), len(t.cells)
    n0 = rng.choice([0, 1, 2, 4], (D, 24, C))
    t.starts = rng.binomial(2, 0.3 * capture(n0, 0.5)).astype(np.float32)
    A = t.starts.sum(axis=1) + rng.poisson(6.0, (D, C))
    rep = fit_capture_q(t, n0, A.astype(float), np.ones(C, bool), last_day="2099-01-01")
    assert 0 < rep["q"] <= 1 and rep["ci95"][0] <= rep["q"] <= rep["ci95"][1]
    assert {"even days", "odd days", "cells farther out"} <= set(rep["checks"])
    assert set(rep["elasticities_with_cell_and_day_effects"]) == {"app_loads", "rides"}


@pytest.mark.skipif(not (PER_VEHICLE / "formulas.pkl").exists(), reason="the Milan per-vehicle export is private")
def test_format_b_refuses_demand_per_vehicle():
    from scm.behavior.giornate import giornata

    with pytest.raises(ValueError, match="format B v1 carries users per cell"):
        giornata(PER_VEHICLE, None, "2026-06-10")


def test_hourly_heatmap_goes_to_its_last_hour_and_flags_merged_hours(tmp_path):
    import h3

    t, _ = synthetic_tables(days=5, seed=1)
    c0, c3 = t.cells[0], t.cells[3]
    d1, d2 = str(t.dates[1])[:10], str(t.dates[2])[:10]
    rome = h3.latlng_to_cell(41.9, 12.5, 8)
    rows = [(d1, 0, 2, c0, 2, 1), (d1, 7, 7, c0, 1, 0), (d1, 7, 7, c3, 3, 2), (d1, 9, 10, c3, 1, 0),
            (d2, 8, 8, c3, 4, 0), ("2099-01-01", 8, 8, c0, 5, 0), (d2, 8, 8, rome, 6, 0)]
    pd.DataFrame(rows, columns=["date", "hour_from", "hour_to", "h3", "app_load", "unmet"]).assign(
        subaccount_id=0).to_csv(tmp_path / "h.csv", index=False)
    A, alone = heatmap_hourly(tmp_path / "h.csv", t)
    assert A.shape == (5, 24, len(t.cells)) and A.sum() == 2 + 1 + 3 + 1 + 4
    assert A[1, 2, 0] == 2 and A[1, 7, 0] == 1 and A[1, 7, 3] == 3 and A[1, 10, 3] == 1 and A[2, 8, 3] == 4
    assert not alone[[0, 3, 4]].any()
    assert alone[2].all() and alone[1].sum() == 24 - 3 - 2 and not alone[1, [0, 1, 2, 9, 10]].any()
    unmet, _ = heatmap_hourly(tmp_path / "h.csv", t, "unmet")
    assert unmet.sum() == 3 and unmet[1, 7, 3] == 2


@pytest.mark.parametrize("q_true", [0.3, 1.0])
def test_hourly_q_is_recovered_with_rows_chosen_on_app_loads(q_true):
    """Users A ~ Poisson per cell-hour, riders ~ Binomial(A, pi * (1 - (1 - q)**n)) with cell and day x hour
    effects in pi: fit_capture_q_hourly gives q back, and app loads drawn without the vehicles show no
    elasticity to them."""
    t, rng = synthetic_tables(days=30, seed=5)
    D, C = len(t.dates), len(t.cells)
    n0 = rng.choice([0, 1, 1, 2, 3, 4, 5, 7], (D, 24, C))
    users = rng.poisson(rng.gamma(2.0, 0.5, (D, 24, C)))
    pi = np.exp(rng.normal(-0.9, 0.3, C))[None, None, :] * np.exp(rng.normal(0, 0.2, (D, 24)))[:, :, None]
    t.starts = rng.binomial(users, np.minimum(pi * capture(n0, q_true), 1)).astype(np.float32)
    alone = np.ones((D, 24), bool)
    alone[:, :3] = False
    qs = np.round(np.r_[np.arange(0.1, 0.3, 0.05), np.arange(0.3, 1.0001, 0.1)], 3)
    rep = fit_capture_q_hourly(t, n0, users.astype(float), alone, np.ones(C, bool), qs=qs)
    assert rep["ci95"][0] - 0.06 <= q_true <= rep["ci95"][1] + 0.06
    assert abs(rep["q"] - q_true) < 0.16
    assert rep["cell_hours"] == int(((users >= 1) & (n0 >= 1) & (n0 <= 5))[:, 6:].sum())
    assert {"from the second month", "exactly one app load", "every vehicle count (6+ too)"} <= set(rep["checks"])
    assert rep["checks"]["from the second month"]["q"] is None             # 2-31 March: one month only
    assert "6+" in rep["checks"]["every vehicle count (6+ too)"]["conversion_vs_1_vehicle"]
    el = rep["app_loads_vs_vehicles"]["elasticity_to_n_when_present"]
    assert abs(el[0]) < 3 * el[1] + 0.02


def test_export_carries_capture_q_only_for_users_per_cell():
    from scm.behavior.scenario import export_formulas
    from tests.citymapper.test_behavior import _fitted

    t, rng = synthetic_tables(days=20, seed=2)
    C = len(t.cells)
    pv = {"demand": None, "vehicle_exponent": None, "capture_q": 0.45, "start_factor": np.ones((8, C)),
          "dest_zone": np.zeros(C, np.int64), "dest_factor": np.ones((8, 1)), "report": {}}
    assert export_formulas(_fitted(t), per_vehicle=pv).capture_q == 0.45
    assert export_formulas(_fitted(t), per_vehicle=pv | {"vehicle_exponent": 0.76}).capture_q is None
    assert export_formulas(_fitted(t), per_vehicle=pv | {"capture_q": None}).capture_q is None


@pytest.mark.skipif(not (CAPTURE / "formulas.pkl").exists(), reason="the Milan capture export is private")
def test_milan_capture_files_are_schema_4_and_format_b_serves_them():
    import json

    from scm.behavior.giornate import ModelloCitta, citta, giornata
    from scm.behavior.scenario import build_scenario

    q = json.loads((CAPTURE / "capture_q.json").read_text())["q"]
    if not (CAPTURE / "world_model.npz").exists():
        # The behaviour folder carries a copy of the world model it was fitted on; without it nothing here
        # can be rebuilt. It is private data, not in the repo, so this is a skip and not a failure.
        pytest.skip(f"{CAPTURE}/world_model.npz is missing: copy it from the worldmodel folder")
    m = ModelloCitta.load(CAPTURE)
    assert m.fit.capture_q == q < 1 and m.fit.vehicle_exponent is None
    out, summary = build_scenario(m.fit, m.world_path, {"month": 6})
    assert int(out["schema_version"]) == 4 and float(out["capture_q"]) == q and summary["capture_q"] == round(q, 3)
    assert "vehicle_exponent" not in out
    days = CAPTURE / "days" / "anno_base.npz"
    if days.exists():
        z = np.load(days)
        assert int(z["schema_version"]) == 4 and float(z["capture_q"]) == q and z["lam_days"].shape[0] == 365
    # Format B version 2: the generator writes the day instead of refusing it, and says how many of the
    # users it counts turn into a rental when one vehicle is in front of them.
    c = citta(CAPTURE)
    assert int(c["formato_b"]) == 2 and float(c["cattura_utenti"]) == q
    g = giornata(CAPTURE, None, "2026-06-10")
    assert int(g["formato_b"]) == 2 and g["data"] == "2026-06-10"
    assert g["lam"].shape == (288, len(c["cells"])) and float(g["lam"].sum()) > 0
