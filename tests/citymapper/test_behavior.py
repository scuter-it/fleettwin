"""Behaviour formulas on a synthetic city whose true weights are known."""

import h3
import numpy as np
import pandas as pd
import pytest

from scm.behavior.data import Tables
from scm.behavior.demand import DemandFormula, time_design
from scm.behavior.destinations import DestinationFormula, Trips
from scm.behavior.supply import build_supply
from scm.profiler.osm import FUNCTIONS
from scm.projection.build import CellIndex


def synthetic_tables(days=90, seed=0):
    rng = np.random.default_rng(seed)
    cells = sorted(h3.grid_disk(h3.latlng_to_cell(45.4642, 9.19, 8), 2))
    C = len(cells)
    names = list(FUNCTIONS) + ["stops_metro"]
    raw = rng.gamma(2.0, 2.0, size=(C, len(names)))
    z = (np.log1p(raw) - np.log1p(raw).mean(0)) / np.log1p(raw).std(0)
    dates = pd.date_range("2026-03-02", periods=days)
    daily = pd.DataFrame({"date": dates, "day_type": (dates.day_of_week >= 5).astype(int),
                          "dow": dates.day_of_week, "month": dates.month, "doy": dates.day_of_year,
                          "is_holiday": False, "precip_mm": rng.choice([0.0, 0.0, 0.0, 6.0], days),
                          "temp_max_c": rng.uniform(5, 25, days)})
    latlng = np.array([h3.cell_to_latlng(c) for c in cells])
    dist = np.array([[h3.great_circle_distance(a, b) * 1000 for b in latlng] for a in latlng]) + 300
    t = Tables(cells=cells, index=CellIndex(cells), feature_names=names, features_raw=raw, z=z, z_names=names,
               z_stats=np.stack([np.log1p(raw).mean(0), np.log1p(raw).std(0)]), z_keep=np.ones(len(names), bool),
               dates=dates.values.astype("datetime64[D]"), daily=daily,
               starts=np.zeros((days, 24, C), np.float32), trip_distance_m=dist, latlng=latlng)
    return t, rng


def test_demand_recovers_cell_weights_and_ignores_supply():
    t, rng = synthetic_tables()
    D, C = len(t.dates), len(t.cells)
    true = np.zeros(t.z.shape[1])
    true[t.z_names.index("stops_metro")] = 0.6
    true[t.z_names.index("residential")] = -0.4
    T, _, _, _ = time_design(t.daily)
    hour_shape = np.log(0.2 + np.sin(np.pi * np.arange(24) / 24) ** 2)
    eta = (np.tile(hour_shape, D) - 1.0)[:, None] + (t.z @ true)[None, :]
    present = (rng.random((D * 24, C)) < 0.6) * rng.uniform(0.3, 1.0, (D * 24, C))
    t.starts = rng.poisson(present * np.exp(eta)).reshape(D, 24, C).astype(np.float32)
    present = present.reshape(D, 24, C)
    m = DemandFormula(cell_cols=list(range(t.z.shape[1])), use_interactions=False, alpha_cell=1.0).fit(t, present)
    got = dict(zip(t.z_names, m.beta_c))
    assert got["stops_metro"] == pytest.approx(0.6, abs=0.12)
    assert got["residential"] == pytest.approx(-0.4, abs=0.12)
    # the latent rate does not depend on where vehicles happened to be
    latent = np.exp(m.log_rate(t)).sum(axis=(0, 1))
    np.testing.assert_allclose(latent / latent.sum(), np.exp(t.z @ true) / np.exp(t.z @ true).sum(), atol=0.03)


def test_destinations_recover_distance_and_bonus():
    t, rng = synthetic_tables(days=30, seed=1)
    C = len(t.cells)
    alts = np.arange(C)
    km = np.log1p(t.trip_distance_m / 1000)
    bonus = np.zeros((len(t.dates), C))
    bonus[15:, 3] = 35
    n = 6000
    o, day = rng.integers(0, C, n), rng.integers(0, len(t.dates), n)
    u = -2.0 * km[o] + 0.5 * np.log1p(bonus[day] / 10)
    p = np.exp(u - u.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    j = np.array([rng.choice(C, p=row) for row in p])
    trips = Trips(o=o, j=j, band=np.zeros(n, int), day=day)
    m = DestinationFormula(alts=alts, use_features=False).fit(t, trips, bonus)
    assert m.params["dist"] == pytest.approx(-2.0, abs=0.2)
    assert m.params["kappa"] == pytest.approx(0.5, abs=0.2)
    base, kappa = m.tables(t)
    full = base + kappa * m.bonus_term(bonus[20])[None, None, :]
    probs = np.exp(full - full.max(axis=2, keepdims=True))
    probs /= probs.sum(axis=2, keepdims=True)
    np.testing.assert_allclose(probs.sum(axis=2), 1.0)


def test_supply_places_vehicles_between_rides():
    cells = sorted(h3.grid_disk(h3.latlng_to_cell(45.4642, 9.19, 8), 1))
    idx = CellIndex(cells)
    a, b = cells[0], cells[1]
    rides = pd.DataFrame([
        {"ride_id": 1, "vehicle_id": 7, "start_utc": "2026-03-02T08:00:00+00:00", "end_utc": "2026-03-02T09:00:00+00:00",
         "h3_origin": b, "h3_dest": a, "quality": "ok", "moved_since_prev": False, "moved_by_task_id": None},
        {"ride_id": 2, "vehicle_id": 7, "start_utc": "2026-03-02T11:00:00+00:00", "end_utc": "2026-03-02T11:30:00+00:00",
         "h3_origin": b, "h3_dest": a, "quality": "ok", "moved_since_prev": True, "moved_by_task_id": 99},
    ])
    tasks = pd.DataFrame([{"task_id": 99, "vehicle_id": 7, "type": "relocation_planned",
                           "done_local": "2026-03-02T10:00:00+00:00"}])
    s = build_supply(rides, tasks, idx, len(cells), "2026-03-02", "2026-03-02")
    hours = (s.counts.sum(axis=0) * 300 / 3600).round(2)
    assert hours[0] == pytest.approx(1.0) and hours[1] == pytest.approx(1.0)   # 1 h in A, then 1 h in B
    assert s.report["moved_with_task"] == 1


def test_graph_correction_starts_at_the_formula_and_does_not_hurt_without_signal():
    from scm.behavior.demand import poisson_deviance, rows_of
    from scm.behavior.gnn import GraphCorrection

    t, rng = synthetic_tables(days=40, seed=3)
    D, C = len(t.dates), len(t.cells)
    eta = np.full((D * 24, C), -1.5) + (t.z[:, -1] * 0.5)[None, :]
    present = rng.uniform(0.2, 1.0, (D, 24, C))
    t.starts = rng.poisson(present.reshape(D * 24, C) * np.exp(eta)).reshape(D, 24, C).astype(np.float32)
    base = DemandFormula(cell_cols=list(range(t.z.shape[1])), use_interactions=False, alpha_cell=1.0)
    g = GraphCorrection(base=base, epochs=60).fit(t, present)
    d, h, c, y, e = rows_of(t, present, None)
    dev_base = poisson_deviance(y, e * np.exp(base.log_rate(t)[d, h, c]))
    dev_net = poisson_deviance(y, e * np.exp(g.log_rate(t)[d, h, c]))
    assert dev_net <= dev_base * 1.01


@pytest.mark.skipif(not __import__("torch").cuda.is_available(), reason="no CUDA device")
def test_fits_run_on_cuda_by_default():
    from scm.behavior.gnn import GraphCorrection

    t, rng = synthetic_tables(days=20, seed=5)
    D, C = len(t.dates), len(t.cells)
    present = rng.uniform(0.2, 1.0, (D, 24, C))
    t.starts = rng.poisson(present * 0.2).astype(np.float32)
    base = DemandFormula(cell_cols=list(range(t.z.shape[1])), use_interactions=False)
    g = GraphCorrection(base=base, epochs=5).fit(t, present)
    assert base.info["device"].startswith("cuda") and g.info["device"].startswith("cuda")
    n = 500
    trips = Trips(o=rng.integers(0, C, n), j=rng.integers(0, C, n), band=np.zeros(n, int),
                  day=rng.integers(0, D, n))
    m = DestinationFormula(alts=np.arange(C)).fit(t, trips, np.zeros((D, C)))
    assert m.info["device"].startswith("cuda")


def test_initial_vehicles_use_the_month_at_midnight():
    from scm.behavior.scenario import initial_vehicles

    dates = np.array(["2026-05-31", "2026-06-01", "2026-06-02"], dtype="datetime64[D]")
    vehicles = np.zeros((3, 24, 2), np.float32)
    vehicles[0, 0] = [9, 9]       # May: ignored for a June scenario
    vehicles[1, 0] = [1, 3]
    vehicles[2, 0] = [3, 1]
    vehicles[1:, 5] = 7           # another hour: ignored
    assert initial_vehicles(vehicles, dates, 6).tolist() == [2.0, 2.0]
    assert np.allclose(initial_vehicles(vehicles, dates, 1), 13 / 3)   # no January: all days


def _fitted(t):
    from scm.behavior.scenario import Fitted

    C = len(t.cells)
    return Fitted(demand=None, destinations=None, trips=None, damage=None, not_found=None, energy=None,
                  service=np.ones(C, bool), last_bonus=np.zeros(C), tables=t)


def test_export_drops_the_data_the_formulas_were_fitted_on():
    from scm.behavior.scenario import export_formulas

    t, rng = synthetic_tables(days=40, seed=3)
    t.starts = rng.poisson(0.3, t.starts.shape).astype(np.float32)
    t.daily = t.daily.assign(rides_all=7, revenue_eur=99.0, tasks_relocation_planned=1)
    C = len(t.cells)
    supply = {"vehicles": rng.uniform(0, 3, (len(t.dates), 24, C)), "dates": t.dates}
    out = export_formulas(_fitted(t), supply)
    assert out.tables.starts.size == 0
    assert not {"rides_all", "revenue_eur", "tasks_relocation_planned"} & set(out.tables.daily.columns)
    assert {"date", "day_type", "doy", "precip_mm", "temp_max_c", "is_holiday"} <= set(out.tables.daily.columns)
    assert out.initial_by_month.shape == (12, C)
    march = t.dates.astype("datetime64[M]").astype(int) % 12 + 1 == 3
    assert np.allclose(out.initial_by_month[2], supply["vehicles"][march, 0].mean(axis=0))
    assert t.starts.size > 0 and "revenue_eur" in t.daily      # the input is left untouched


def test_old_fitted_pickles_load_with_the_new_fields_empty(tmp_path):
    import pickle

    from scm.behavior.scenario import Fitted

    t, _ = synthetic_tables(days=5)
    old = _fitted(t)
    for name in ("fine", "removal", "initial_by_month"):
        del old.__dict__[name]
    (tmp_path / "old.pkl").write_bytes(pickle.dumps(old))
    loaded = Fitted.load(tmp_path / "old.pkl")
    assert loaded.fine is None and loaded.removal is None and loaded.initial_by_month is None


def test_day_frame_takes_weekday_season_and_weather_from_the_date():
    from scm.behavior.scenario import day_frame

    norm = np.array([19.5, -9.5, -2.5])
    f = day_frame([{"date": "2026-06-03"}, {"date": "2026-06-06"}, {"date": "2026-06-02", "holiday": True},
                   {"date": "2026-06-04", "rain": True, "temp_max_c": 30.0}], norm)
    assert f.day_type.tolist() == [0, 1, 1, 0]                 # Wednesday, Saturday, holiday, Thursday
    assert f.dow.tolist() == [2, 5, 1, 3] and f.month.tolist() == [6] * 4
    doy = pd.Timestamp("2026-06-03").dayofyear
    w = 2 * np.pi * doy / 365.25
    assert f.doy.iloc[0] == doy
    assert np.isclose(f.temp_max_c.iloc[0], norm[0] + norm[1] * np.cos(w) + norm[2] * np.sin(w))
    assert f.precip_mm.tolist() == [0.0, 0.0, 0.0, 5.0] and f.temp_max_c.iloc[3] == 30.0
