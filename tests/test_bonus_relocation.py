"""relocation_target 2: relocate an idle vehicle to the emptiest bonus zone.

This is the rule the Milan operators actually follow (a vehicle idle for more than a week
goes to a less crowded bonus zone), which `centre` and `demand` cannot express.
"""

import dataclasses

import pytest
import torch

from fleettwin.config import CityConfig, FleetConfig, OpsConfig, Policy
from fleettwin.plans import plan_arrays
from fleettwin.sim_batched import simulate_batched
from fleettwin.sim_reference import KPI_NAMES, simulate_reference
from fleettwin.world import build_world

CITY = CityConfig(radius_rings=4, daily_requests=300.0)
FLEET = FleetConfig(n_vehicles=60, initial_incidents=2, initial_workshop_faults=3)
OPS = OpsConfig(shifts=((8.0, 4.0), (17.0, 4.0)), battery_capacity=6)

BONUS = Policy(name="bonus", relocate_idle_hours=24.0, relocation_target=2)
CENTRE = Policy(name="centre", relocate_idle_hours=24.0, relocation_target=0)


@pytest.fixture(scope="module")
def plain():
    """A world with no bonus zones at all."""
    return build_world(CITY, FLEET, OPS)


def _with_bonus(world, mask):
    return dataclasses.replace(world, is_bonus=mask)


def _run(world, policies, scenario=3):
    arrays = plan_arrays(policies)
    ref = [simulate_reference(world, {n: a[k] for n, a in arrays.items()}, scenario)
           for k in range(len(policies))]
    bat = simulate_batched(world, arrays, [scenario])
    return ref, bat


def test_config_accepts_two_and_still_rejects_the_rest():
    assert Policy(name="ok", relocation_target=2).relocation_target == 2
    with pytest.raises(ValueError, match="bonus zone"):
        Policy(name="no", relocation_target=3)


def test_without_bonus_zones_the_plan_is_refused_by_both_engines(plain):
    arrays = plan_arrays([BONUS])
    with pytest.raises(ValueError, match="bonus_pct"):
        simulate_reference(plain, {n: a[0] for n, a in arrays.items()}, 3)
    with pytest.raises(ValueError, match="bonus_pct"):
        simulate_batched(plain, arrays, [3])


def test_same_mask_as_the_centre_gives_exactly_the_centre_plan(plain):
    """The two rules are the same rule on different masks: on the centre mask they must coincide."""
    world = _with_bonus(plain, plain.in_centre.clone())
    ref, bat = _run(world, [BONUS, CENTRE])
    assert ref[0]["kpi"] == ref[1]["kpi"]
    for n in KPI_NAMES:
        assert bat["kpi"][n][0, 0] == bat["kpi"][n][1, 0], n


def test_a_different_mask_changes_the_outcome(plain):
    """On a mask that is not the centre the plan must do something else, or the test proves nothing."""
    mask = ~plain.in_centre & (plain.ring == plain.ring.max())
    assert mask.any()
    world = _with_bonus(plain, mask)
    ref, bat = _run(world, [BONUS, CENTRE])
    assert ref[0]["kpi"] != ref[1]["kpi"]
    assert any(bat["kpi"][n][0, 0] != bat["kpi"][n][1, 0] for n in KPI_NAMES)


def test_batched_matches_reference_on_the_bonus_mask(plain):
    mask = ~plain.in_centre & (plain.ring >= plain.ring.max() - 1)
    world = _with_bonus(plain, mask)
    ref, bat = _run(world, [BONUS])
    for n in KPI_NAMES:
        assert bat["kpi"][n][0, 0] == ref[0]["kpi"][n], n
    for n, v in ref[0]["state"].items():
        assert torch.equal(bat["state"][n][0, 0], v), n
