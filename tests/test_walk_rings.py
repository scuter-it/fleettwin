"""walk_rings: a request may be served from a neighbouring cell. Both engines must agree bit for bit,
the option must change nothing when it is 0, and it can only serve more, never less."""

import pytest
import torch

from fleettwin.config import CityConfig, FleetConfig, OpsConfig
from fleettwin.plans import BASELINE, plan_arrays
from fleettwin.sim_batched import simulate_batched
from fleettwin.sim_reference import KPI_NAMES, simulate_reference
from fleettwin.world import DIRECTIONS, build_world, neighbour_table

FLEET = FleetConfig(n_vehicles=40, initial_incidents=1, initial_workshop_faults=2)
OPS = OpsConfig(shifts=((9.0, 4.0),), battery_capacity=6)
SCENARIOS = torch.tensor([0, 1, 2, 5, 11])
CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
MODES_AND_DEVICES = [("early", "cpu"), ("masked", "cpu"),
                     pytest.param("masked", "cuda", marks=CUDA), pytest.param("graph", "cuda", marks=CUDA)]


def _world(walk_rings, walk_probability=1.0):
    return build_world(CityConfig(radius_rings=4, daily_requests=400.0, walk_rings=walk_rings,
                                  walk_probability=walk_probability), FLEET, OPS)


def _reference(world):
    plan = {n: a[0] for n, a in plan_arrays([BASELINE]).items()}
    return [simulate_reference(world, plan, int(m))["kpi"] for m in SCENARIOS]


def test_neighbour_table_is_a_translation_per_direction():
    world = _world(0)
    nb = neighbour_table(world.cells)
    C = world.n_cells
    assert nb.shape == (len(DIRECTIONS), C)
    for k in range(len(DIRECTIONS)):
        inside = nb[k][nb[k] < C]
        assert inside.unique().numel() == inside.numel()          # no two cells share a neighbour
    # the centre cell has all six neighbours and they are distinct
    assert (nb[:, 0] < C).all() and nb[:, 0].unique().numel() == 6


def test_walk_rings_zero_changes_nothing():
    kpi_default = _reference(build_world(CityConfig(radius_rings=4, daily_requests=400.0), FLEET, OPS))
    kpi_zero = _reference(_world(0))
    assert kpi_default == kpi_zero


@pytest.mark.parametrize("mode,device", MODES_AND_DEVICES)
def test_batched_matches_reference_with_walk_rings(mode, device):
    world = _world(1)
    ref = _reference(world)
    out = simulate_batched(world, plan_arrays([BASELINE]), SCENARIOS, device=device, mode=mode,
                           track_spatial=True)
    for j, r in enumerate(ref):
        for n in KPI_NAMES:
            assert int(out["kpi"][n][0, j]) == r[n], (n, j)
    lost_map = out["lost_by_hour_cell"].sum(dim=(2, 3))
    assert torch.equal(lost_map[0], out["kpi"]["lost"][0])


def test_walking_serves_more_and_never_more_than_requested():
    k0, k1 = _reference(_world(0)), _reference(_world(1))
    assert all(a["requests"] == b["requests"] for a, b in zip(k0, k1))     # same demand draws
    assert sum(b["served"] for b in k1) > sum(a["served"] for a in k0)
    assert all(b["served"] + b["lost"] == b["requests"] for b in k1)


def test_walk_rings_is_validated():
    with pytest.raises(ValueError, match="walk_rings"):
        _world(2)
    with pytest.raises(ValueError, match="walk_probability"):
        _world(1, 1.5)


def test_walk_probability_zero_and_one_match_the_two_extremes():
    assert _reference(_world(1, 0.0)) == _reference(_world(0))
    assert _reference(_world(1, 1.0)) == _reference(_world(1))


def test_walk_probability_serves_between_the_extremes():
    served = {p: sum(k["served"] for k in _reference(_world(1, p))) for p in (0.0, 0.3, 1.0)}
    assert served[0.0] < served[0.3] < served[1.0]


@pytest.mark.parametrize("mode,device", MODES_AND_DEVICES)
def test_batched_matches_reference_with_walk_probability(mode, device):
    world = _world(1, 0.3)
    ref = _reference(world)
    out = simulate_batched(world, plan_arrays([BASELINE]), SCENARIOS, device=device, mode=mode,
                           track_spatial=True)
    for j, r in enumerate(ref):
        for n in KPI_NAMES:
            assert int(out["kpi"][n][0, j]) == r[n], (n, j)
    assert torch.equal(out["lost_by_hour_cell"].sum(dim=(2, 3))[0], out["kpi"]["lost"][0])
