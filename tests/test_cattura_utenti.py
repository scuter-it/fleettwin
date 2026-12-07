"""capture_q: a request finds one of the n available vehicles of its cell with probability 1 - (1 - q)**n
(world model schema 4). Both engines must agree bit for bit, q = 1 must change nothing, a lower q serves less
from the same requests, and the loader must refuse what it cannot read."""

from dataclasses import replace

import pytest
import torch

from fleettwin.config import CityConfig, FleetConfig, OpsConfig
from fleettwin.plans import BASELINE, plan_arrays
from fleettwin.sim_batched import simulate_batched
from fleettwin.sim_reference import KPI_NAMES, simulate_reference
from fleettwin.world import build_world, capture_thresholds
from fleettwin import rng

FLEET = FleetConfig(n_vehicles=40, initial_incidents=1, initial_workshop_faults=2)
OPS = OpsConfig(shifts=((9.0, 4.0),), battery_capacity=6)
SCENARIOS = torch.tensor([0, 1, 2, 5, 11])
CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
MODES_AND_DEVICES = [("early", "cpu"), ("masked", "cpu"),
                     pytest.param("masked", "cuda", marks=CUDA), pytest.param("graph", "cuda", marks=CUDA)]


def _world(q=1.0, walk_rings=1, walk_probability=0.08):
    w = build_world(CityConfig(radius_rings=4, daily_requests=400.0, walk_rings=walk_rings,
                               walk_probability=walk_probability), FLEET, OPS)
    return replace(w, capture_q=q, capture_thr=capture_thresholds(q, FLEET.n_vehicles))


def _reference(world):
    plan = {n: a[0] for n, a in plan_arrays([BASELINE]).items()}
    return [simulate_reference(world, plan, int(m))["kpi"] for m in SCENARIOS]


def test_thresholds():
    assert capture_thresholds(1.0, 10) is None
    thr = capture_thresholds(0.4, 10)
    assert thr[0] == 0 and (thr[1:] > thr[:-1]).all() and thr[-1] <= rng.U32
    assert int(thr[1]) == int(0.4 * rng.U32) and int(thr[2]) == int((1 - 0.6 ** 2) * rng.U32)
    for bad in (0.0, -0.1, 1.5):
        with pytest.raises(ValueError):
            capture_thresholds(bad, 3)


def test_q_one_changes_nothing():
    plain = build_world(CityConfig(radius_rings=4, daily_requests=400.0, walk_rings=1, walk_probability=0.08),
                        FLEET, OPS)
    assert _reference(plain) == _reference(_world(1.0))


@pytest.mark.parametrize("mode,device", MODES_AND_DEVICES)
@pytest.mark.parametrize("walk_rings", [0, 1])
def test_batched_matches_reference_with_capture(mode, device, walk_rings):
    world = _world(0.4, walk_rings=walk_rings)
    ref = _reference(world)
    out = simulate_batched(world, plan_arrays([BASELINE]), SCENARIOS, device=device, mode=mode,
                           track_spatial=True)
    for j, r in enumerate(ref):
        for n in KPI_NAMES:
            assert int(out["kpi"][n][0, j]) == r[n], (n, j)
    assert torch.equal(out["lost_by_hour_cell"].sum(dim=(2, 3))[0], out["kpi"]["lost"][0])


def test_lower_q_serves_less_from_the_same_requests():
    """Same scenarios, same requests per step at the start; fewer found vehicles means more lost requests.
    (Totals can drift apart later, since the fleet moves differently, so compare over many scenarios.)"""
    served = {}
    for q in (1.0, 0.6, 0.3):
        k = _reference(_world(q))
        served[q] = sum(x["served"] for x in k) / sum(x["requests"] for x in k)
    assert served[1.0] > served[0.6] > served[0.3] > 0


def test_loader_reads_schema_4_and_refuses_what_it_cannot(tmp_path):
    from fleettwin.world_model import load_world_model
    from tests.test_world_model import irregular_cells, write_model

    cells = irregular_cells()
    fleet = FleetConfig(n_vehicles=12)

    def load(name, **overrides):
        path = tmp_path / name
        write_model(path, cells, **overrides)
        return load_world_model(path, fleet=fleet)

    q = lambda x: torch.tensor(x, dtype=torch.float64)
    w3 = load("v3.npz")
    assert w3.capture_q == 1.0 and w3.capture_thr is None
    w4 = load("v4.npz", schema_version=4, capture_q=q(0.45))
    assert w4.capture_q == 0.45 and torch.equal(w4.capture_thr, capture_thresholds(0.45, 12))
    assert load("v4one.npz", schema_version=4, capture_q=q(1.0)).capture_thr is None
    plan = {n: a[0] for n, a in plan_arrays([BASELINE]).items()}
    k3, k4 = simulate_reference(w3, plan, 0)["kpi"], simulate_reference(w4, plan, 0)["kpi"]
    assert k4["requests"] == k3["requests"] and k4["served"] <= k3["served"]
    with pytest.raises(ValueError, match="needs capture_q"):
        load("v4none.npz", schema_version=4)
    with pytest.raises(ValueError, match="schema 4"):
        load("v3q.npz", capture_q=q(0.5))
    with pytest.raises(ValueError, match="capture_q must be"):
        load("v4bad.npz", schema_version=4, capture_q=q(1.5))
    with pytest.raises(ValueError, match="expected 3 or 4"):
        load("v5.npz", schema_version=5)
    with pytest.raises(ValueError, match="exclude each other"):
        load("v4theta.npz", schema_version=4, capture_q=q(0.45), vehicle_exponent=q(0.76))
    assert load("v4onetheta.npz", schema_version=4, capture_q=q(1.0),
                vehicle_exponent=q(0.76)).vehicle_exponent == 0.76      # q = 1: plain per-vehicle demand
