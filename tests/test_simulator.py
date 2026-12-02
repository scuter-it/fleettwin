import pytest
import torch

from fleettwin.config import CityConfig, FleetConfig, OpsConfig, Policy
from fleettwin.plans import BASELINE, plan_arrays, plan_grid
from fleettwin.sim_reference import KPI_NAMES, simulate_reference
from fleettwin.world import build_world

SMALL_CITY = CityConfig(radius_rings=4, daily_requests=300.0)
SMALL_FLEET = FleetConfig(n_vehicles=60, initial_incidents=2, initial_workshop_faults=3)
TWO_SHIFTS = OpsConfig(shifts=((8.0, 4.0), (17.0, 4.0)), battery_capacity=6)

PLANS = [
    BASELINE,
    Policy(name="opp300_idle24_demand_soft", swap_opportunistic_permille=300,
           relocate_idle_hours=24.0, relocation_target=1, class_penalty_m=2_000),
    Policy(name="opp350_idle36_centre_soft", swap_opportunistic_permille=350,
           relocate_idle_hours=36.0, relocation_target=0, class_penalty_m=1_000),
    Policy(name="opp400_idle24_demand_strict", relocate_idle_hours=24.0, relocation_target=1,
           pair_radius_m=3000),
]


@pytest.fixture(scope="module")
def world():
    return build_world(SMALL_CITY, SMALL_FLEET, TWO_SHIFTS)


def reference_grid(world, plans, scenarios):
    arrays = plan_arrays(plans)
    res = {}
    for k in range(len(plans)):
        plan = {n: a[k] for n, a in arrays.items()}
        for j, m in enumerate(scenarios):
            res[k, j] = simulate_reference(world, plan, int(m))
    return res


CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
MODES_AND_DEVICES = [("early", "cpu"), ("masked", "cpu"),
                     pytest.param("masked", "cuda", marks=CUDA), pytest.param("graph", "cuda", marks=CUDA)]


def test_the_test_world_crosses_shift_changes(world):
    """Two shifts a day: every mode is checked across shift starts and ends."""
    assert int(world.shift_start.sum()) == 2
    changes = (world.shift_on[1:] != world.shift_on[:-1]).sum()
    assert int(changes) == 4


@pytest.mark.parametrize("mode,device", MODES_AND_DEVICES)
def test_batched_matches_reference(world, mode, device):
    from fleettwin.sim_batched import simulate_batched

    scenarios = torch.tensor([0, 1, 2, 3, 17, 42])
    ref = reference_grid(world, PLANS, scenarios)
    out = simulate_batched(world, plan_arrays(PLANS), scenarios, device=device, chunk_scenarios=4,
                           mode=mode)
    for (k, j), r in ref.items():
        for n in KPI_NAMES:
            assert out["kpi"][n][k, j] == r["kpi"][n], (PLANS[k].name, int(scenarios[j]), n)
        for n, v in r["state"].items():
            assert torch.equal(out["state"][n][k, j], v), f"{n} k={k} j={j}"


@CUDA
@pytest.mark.parametrize("mode", ["early", "masked", "graph"])
def test_cpu_and_cuda_match(world, mode):
    from fleettwin.sim_batched import simulate_batched

    arrays, scenarios = plan_arrays(PLANS), torch.arange(8)
    cpu = simulate_batched(world, arrays, scenarios, device="cpu")
    gpu = simulate_batched(world, arrays, scenarios, device="cuda", mode=mode, track_spatial=True)
    for part in ("kpi", "state"):
        for n, v in cpu[part].items():
            assert torch.equal(v, gpu[part][n]), (part, n)


def test_graph_mode_needs_cuda_and_modes_are_checked(world):
    from fleettwin.sim_batched import simulate_batched

    with pytest.raises(ValueError, match="CUDA"):
        simulate_batched(world, plan_arrays(PLANS), [0], device="cpu", mode="graph")
    with pytest.raises(ValueError, match="mode"):
        simulate_batched(world, plan_arrays(PLANS), [0], device="cpu", mode="fast")


def test_every_task_type_is_exercised(world):
    ref = reference_grid(world, PLANS, torch.arange(6))
    total = {n: sum(r["kpi"][n] for r in ref.values()) for n in KPI_NAMES}
    for n in ("swaps", "repairs", "relocated", "recovered", "reloads"):
        assert total[n] > 0, n


def test_invariants_and_determinism(world):
    plan = {n: a[0] for n, a in plan_arrays([BASELINE]).items()}
    a = simulate_reference(world, plan, 5)
    b = simulate_reference(world, plan, 5)
    assert a["kpi"] == b["kpi"]
    k, s = a["kpi"], a["state"]
    assert k["served"] + k["lost"] == k["requests"]
    assert s["soc"].min() >= 0 and s["soc"].max() <= 1000
    assert s["cell"].min() >= 0 and s["cell"].max() < world.n_cells
    assert set(torch.unique(s["fault"]).tolist()) <= {0, 1, 2, 3}


def test_common_random_numbers_across_plans(world):
    """Demand depends only on the scenario, never on the plan."""
    plans = plan_grid()[:5]
    arrays = plan_arrays(plans)
    reqs = []
    for k in range(len(plans)):
        plan = {n: a[k] for n, a in arrays.items()}
        reqs.append(simulate_reference(world, plan, 9)["kpi"]["requests"])
    assert len(set(reqs)) == 1


def test_plan_grid():
    plans = plan_grid()
    assert len(plans) == 36
    assert plans[0].name == "baseline"
    assert len({p.name for p in plans}) == 36
