"""Format B day generator, observed geography weight, closed hexagons, day factor (Dec 2026)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scm.behavior.demand import DemandFormula
from scm.behavior.scenario import closed_cells, day_factor, day_frame, hourly_demand
from tests.citymapper.test_behavior import _fitted, synthetic_tables

MILAN = Path(__file__).resolve().parents[2] / "private" / "behavior-milan-v0.4"


def _two_formulas():
    """A latent formula and an observed one that disagree on where demand is."""
    t, rng = synthetic_tables(days=60, seed=5)
    C = len(t.cells)
    rate = np.exp(0.6 * t.z[:, 0] - 2.0)
    t.starts = rng.poisson(np.broadcast_to(rate, t.starts.shape)).astype(np.float32)
    present = rng.uniform(0.05, 1.0, (60, 24, C))
    present[:, :, : C // 3] *= 0.1                       # a third of the cells is rarely served
    fit = _fitted(t)
    fit.demand = DemandFormula(cell_cols=list(range(t.z.shape[1])), alpha_cell=10.0, device="cpu").fit(t, present)
    fit.demand_observed = DemandFormula(cell_cols=list(range(t.z.shape[1])), alpha_cell=10.0,
                                        device="cpu").fit(t, present, use_exposure=False)
    return t, fit


def test_observed_geography_moves_demand_but_keeps_each_hour_total():
    t, fit = _two_formulas()
    C = len(t.cells)
    service = np.ones(C, bool)
    service[-2:] = False
    frame = day_frame([{"date": "2026-04-01"}, {"date": "2026-04-04", "rain": True}], fit.demand.seasonal_norm)
    plain = np.exp(fit.demand.log_rate(t, frame, z=t.z))
    plain[:, :, ~service] = 0
    w0 = hourly_demand(fit, t, frame, t.z, service, {})
    assert np.array_equal(w0, plain)                                         # weight 0: the latent formula
    for w in (0.4, 1.0):
        hw = hourly_demand(fit, t, frame, t.z, service, {"observed_geography": w})
        assert np.allclose(hw.sum(axis=2), plain.sum(axis=2))               # same requests per hour
        assert (hw[:, :, ~service] == 0).all()
        assert not np.allclose(hw, plain)
    obs = np.exp(fit.demand_observed.log_rate(t, frame, z=t.z))[:, :, service]
    h1 = hourly_demand(fit, t, frame, t.z, service, {"observed_geography": 1.0})[:, :, service]
    assert np.allclose(h1 / h1.sum(axis=2, keepdims=True), obs / obs.sum(axis=2, keepdims=True))
    fit.observed_geography = 1.0                                             # the model's default weight
    assert np.allclose(hourly_demand(fit, t, frame, t.z, service, {})[:, :, service], h1)
    assert np.array_equal(hourly_demand(fit, t, frame, t.z, service, {"observed_geography": 0}), plain)


def test_observed_geography_needs_the_observed_formula():
    t, fit = _two_formulas()
    fit.demand_observed = None
    frame = day_frame([{"date": "2026-04-01"}], fit.demand.seasonal_norm)
    with pytest.raises(ValueError, match="observed-geography"):
        hourly_demand(fit, t, frame, t.z, np.ones(len(t.cells), bool), {"observed_geography": 0.5})


def test_closed_cells_take_h3_indices_or_positions():
    cells = ["a", "b", "c", "d"]
    assert closed_cells({}, cells).tolist() == [False] * 4
    assert closed_cells({"esagoni_chiusi": ["c", 0]}, cells).tolist() == [True, False, True, False]
    with pytest.raises(ValueError, match="not a cell"):
        closed_cells({"esagoni_chiusi": ["x"]}, cells)


def test_closed_cells_leave_the_centre_and_the_event_venues():
    from scm.behavior.scenario import close_world_cells

    world = {"in_centre": np.array([True, True, False, False, False]), "event_cells": np.array([1, 3, 1, 4]),
             "depot": np.array(2), "workshop": np.array(2)}
    shut = np.array([False, True, False, False, False])
    assert close_world_cells(world, np.zeros(5, bool)) == {}
    out = close_world_cells(world, shut)
    assert out["in_centre"].tolist() == [True, False, False, False, False]
    assert out["event_cells"].tolist() == [3, 4]
    with pytest.raises(ValueError, match="depot"):
        close_world_cells(world, np.array([False, False, True, False, False]))
    with pytest.raises(ValueError, match="every centre cell"):
        close_world_cells(world, np.array([True, True, False, False, False]))
    with pytest.raises(ValueError, match="every event venue"):
        close_world_cells(world, np.array([False, True, False, True, True]))


def test_day_factor_has_mean_one_and_is_fixed_by_seed_and_date():
    dates = pd.date_range("2020-01-01", periods=4000).strftime("%Y-%m-%d")
    f = np.array([day_factor(d, 0.26, 3) for d in dates])
    assert abs(f.mean() - 1) < 0.02 and abs(np.log(f).std() - 0.26) < 0.02
    assert day_factor("2026-06-01", 0.26, 3) == day_factor("2026-06-01", 0.26, 3)
    assert day_factor("2026-06-01", 0.26, 3) != day_factor("2026-06-01", 0.26, 4)


def test_holidays_outside_the_observed_calendar():
    from scm.behavior.giornate import is_holiday

    for d in ("2026-12-07", "2026-12-08", "2027-03-29", "2027-06-02"):       # 2027-03-29: Easter Monday
        assert is_holiday(pd.Timestamp(d)), d
    assert not is_holiday(pd.Timestamp("2026-12-09"))


# --------------------------------------------------------------- on the Milan model (private, skipped in CI)
needs_milan = pytest.mark.skipif(not (MILAN / "formulas.pkl").exists(), reason="private Milan model not present")


@needs_milan
def test_milan_city_block_has_exactly_the_format_b_keys():
    import torch

    from scm.behavior.giornate import CITY_OPTIONAL, CITY_REQUIRED, ModelloCitta, citta

    c = citta(ModelloCitta.load(MILAN), {"nome_file": "base_giugno", "month": 6})
    assert set(CITY_REQUIRED) <= set(c) and set(c) <= set(CITY_REQUIRED + CITY_OPTIONAL + ("formato_b",))
    assert isinstance(c["cells"], list) and isinstance(c["source_json"], str)
    C = len(c["cells"])
    assert c["od"].shape[1:] == (C, C) and torch.allclose(c["od"].sum(dim=2), torch.ones(1, dtype=torch.float64))
    assert c["depot"].ndim == 0 and c["van_distance_m"].dtype == torch.int64


@needs_milan
def test_milan_day_equals_build_days_and_closed_hexagons_are_empty():
    from scm.behavior.giornate import ModelloCitta, giornata
    from scm.behavior.scenario import build_days, calendar_days

    m = ModelloCitta.load(MILAN)
    spec = {"month": 6}
    dates = ["2026-06-01", "2026-06-02", "2026-06-06"]
    bd, _ = build_days(m.fit, m.world_path, spec, [calendar_days(m.fit, d, d)[0] for d in dates])
    for i, d in enumerate(dates):
        g = giornata(m, spec, d)
        assert np.array_equal(g["lam"].numpy(), bd["lam_days"][i])
        assert g["lam"].shape == (288, len(m.fit.tables.cells)) and g["data"] == d
    busiest = int(bd["lam_days"][0].sum(axis=0).argmax())
    shut = {"month": 6, "esagoni_chiusi": [busiest]}
    g = giornata(m, shut, "2026-06-01")
    assert float(g["lam"][:, busiest].sum()) == 0.0 and float(g["initial_vehicles"][busiest]) == 0.0
    noisy = giornata(m, spec | {"day_factor_sd": 0.26, "day_factor_seed": 1}, "2026-06-01")
    ratio = float(noisy["lam"].sum() / giornata(m, spec, "2026-06-01")["lam"].sum())
    assert ratio == pytest.approx(day_factor("2026-06-01", 0.26, 1))


@needs_milan
def test_milan_closed_hexagons_are_no_relocation_target():
    from scm.behavior.giornate import ModelloCitta
    from scm.behavior.scenario import build_scenario

    m = ModelloCitta.load(MILAN)
    world = dict(np.load(m.world_path, allow_pickle=False))
    base, _ = build_scenario(m.fit, m.world_path, {"month": 6})
    assert np.array_equal(base["in_centre"], world["in_centre"])           # nothing closed: the world as it was
    assert np.array_equal(base["event_cells"], world["event_cells"])
    centre = [int(c) for c in np.where(base["in_centre"])[0] if c != int(base["centre_cell"])][:2]
    bonus = [int(c) for c in np.where(base["bonus_pct"] > 0)[0]][:2]
    event = [int(c) for c in base["event_cells"] if int(c) != int(base["depot"])][:1]
    shut = sorted(set(centre + bonus + event))
    out, summary = build_scenario(m.fit, m.world_path, {"month": 6, "esagoni_chiusi": shut})
    assert summary["closed_cells"] == len(shut)
    is_shut = np.isin(np.arange(len(base["cells"])), shut)
    assert np.array_equal(out["in_centre"], base["in_centre"] & ~is_shut)
    assert (out["bonus_pct"][shut] == 0).all() and not set(out["event_cells"].tolist()) & set(shut)
    assert (out["lam_base"][:, :, shut] == 0).all() and (out["od"][:, :, shut] == 0).all()
    assert (out["initial_vehicles"][shut] == 0).all() and not out["service_area"][shut].any()
    with pytest.raises(ValueError, match="depot"):
        build_scenario(m.fit, m.world_path, {"month": 6, "esagoni_chiusi": [int(base["depot"])]})


def test_cell_effect_lowers_cells_with_vehicles_but_no_rides_and_stays_out_of_transfers():
    t, rng = synthetic_tables(days=60, seed=8)
    C = len(t.cells)
    rate = np.full(C, 0.2)
    rate[:3] = 0.0                                        # vehicles stand here, nobody rents them
    rate[-2:] = 0.0                                       # never seen: no vehicles, no rides
    t.starts = rng.poisson(np.broadcast_to(rate, t.starts.shape)).astype(np.float32)
    present = np.full((60, 24, C), 0.8)
    present[:, :, -2:] = 0.0                              # never seen
    base = DemandFormula(cell_cols=list(range(t.z.shape[1])), alpha_cell=10.0, device="cpu").fit(t, present)
    cell = DemandFormula(cell_cols=list(range(t.z.shape[1])), alpha_cell=10.0, alpha_u=3.0,
                         device="cpu").fit(t, present)
    assert base.u is None and cell.u.shape == (C,)
    assert (cell.u[:3] < -1).all()                        # pulled down where vehicles stood without rides
    assert np.allclose(cell.u[-2:], 0, atol=1e-6)         # no rows: no effect
    frame = day_frame([{"date": "2026-04-01"}], cell.seasonal_norm)
    with_u = cell.log_rate(t, frame)
    without = cell.log_rate(t, frame, z=t.z.copy() + 1e-9)  # another city's features: no cell effect
    assert np.allclose(with_u - without, cell.u[None, None, :], atol=1e-6)
