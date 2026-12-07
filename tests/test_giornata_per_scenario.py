"""scenario_days: every scenario is a real day of its own.

Until now the scenarios differed by a +/-30% draw on the whole city plus an evening event in one
cell. With scenario_days the variants are real days taken from the file's day axis, and scenario m
lives day m % scenario_days. The engines already index the demand by variant, so nothing changes
inside them: these tests pin the world that is built, and that the two engines still agree.
"""

import pytest
import torch

from fleettwin.config import CityConfig, FleetConfig, OpsConfig
from fleettwin.plans import BASELINE, plan_arrays, plan_grid
from fleettwin.sim_batched import simulate_batched
from fleettwin.sim_reference import KPI_NAMES, simulate_reference
from fleettwin.world_model import load_world_model

from tests.test_world_model import days_like_weekdays, irregular_cells, write_model

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
SLOTS = 288


def model_with_days(tmp_path, n=5, scale=None, holidays=()):
    """A world model whose day axis holds n days, each with its own demand level.

    holidays are the indices marked as weekend or holiday (day_type 1), as a real calendar has.
    """
    cells = irregular_cells()
    base = write_model(tmp_path / "plain.npz", cells)
    lam_days, day_type = days_like_weekdays(base, start_weekday=0, n=n)
    for d in range(n):
        lam_days[d] = lam_days[d] * (scale[d] if scale else 1.0 + 0.5 * d)
    for d in holidays:
        day_type[d] = 1
    write_model(tmp_path / "days.npz", cells, lam_days=lam_days, day_type=day_type)
    return tmp_path / "days.npz"


def test_one_variant_per_offered_day(tmp_path):
    w = load_world_model(model_with_days(tmp_path, n=4), days=1, use_days=True, scenario_days=4)
    assert w.n_variants == 4 and w.scenario_days == 4
    # Day 0 is the quietest, day 3 the busiest: a lower first threshold means more demand.
    quiet = [float(w.poisson_thr[v][:, :, 0].double().mean()) for v in range(4)]
    assert quiet == sorted(quiet, reverse=True)


def test_scenarios_cycle_through_the_days(tmp_path):
    w = load_world_model(model_with_days(tmp_path, n=3), days=1, use_days=True, scenario_days=3)
    assert w.scenario_variants([0, 1, 2, 3, 4, 7]).tolist() == [0, 1, 2, 0, 1, 1]
    # Every day gets the same number of scenarios when the count is a multiple.
    counts = torch.bincount(w.scenario_variants(range(60)), minlength=3)
    assert counts.tolist() == [20, 20, 20]


def test_a_scenario_is_the_same_day_as_running_that_day_alone(tmp_path):
    path = model_with_days(tmp_path, n=4)
    many = load_world_model(path, days=1, use_days=True, scenario_days=4)
    for d in range(4):
        one = load_world_model(path, days=1, use_days=True, first_day=d)
        assert torch.equal(many.poisson_thr[d], one.poisson_thr[0]), d


def test_a_longer_horizon_starts_each_scenario_on_its_own_day(tmp_path):
    path = model_with_days(tmp_path, n=5)
    many = load_world_model(path, days=2, use_days=True, scenario_days=3)
    assert many.n_variants == 3
    for d in range(3):
        one = load_world_model(path, days=2, use_days=True, first_day=d)
        assert torch.equal(many.poisson_thr[d], one.poisson_thr[0]), d


def test_one_day_offered_is_the_same_day_as_no_scenario_days(tmp_path):
    path = model_with_days(tmp_path, n=3)
    one = load_world_model(path, days=2, use_days=True, scenario_days=1)
    plain = load_world_model(path, days=2, use_days=True)
    assert torch.equal(one.poisson_thr[0], plain.poisson_thr[0])
    for name in ("forecast_milli", "od_band_by_step", "od_flat"):
        assert torch.equal(getattr(one, name), getattr(plain, name)), name
    assert torch.equal(one.init["cell"], plain.init["cell"])
    # Without scenario_days the file's day axis still carries an evening-event variant that no
    # scenario can pick (event_probability is 0); with it the variants are exactly the days.
    assert one.n_variants == 1 and plain.n_variants == 2


def test_the_level_and_event_variants_are_off(tmp_path):
    city = CityConfig(demand_levels=(0.7, 1.0, 1.3), event_probability=1.0, event_extra_requests=500.0)
    w = load_world_model(model_with_days(tmp_path, n=4), city=city, days=1, use_days=True, scenario_days=4)
    assert w.n_variants == 4                     # not 3 levels x 2 events
    assert w.city.demand_levels == (1.0,) and w.city.event_probability == 0.0


def test_the_planner_forecast_is_the_mean_of_the_offered_days(tmp_path):
    path = model_with_days(tmp_path, n=4)
    many = load_world_model(path, days=1, use_days=True, scenario_days=4)
    singles = [load_world_model(path, days=1, use_days=True, first_day=d) for d in range(4)]
    mean = torch.stack([s.forecast_milli.double() for s in singles]).mean(dim=0)
    assert torch.allclose(many.forecast_milli.double(), mean, atol=1.0)
    # The operator plans the same way whichever day it turns out to be: one forecast, not one per day.
    assert many.forecast_milli.shape == singles[0].forecast_milli.shape


def test_the_days_are_picked_by_type_and_the_others_skipped(tmp_path):
    """A calendar alternates the two types, so consecutive days would cap the scenarios at a handful."""
    path = model_with_days(tmp_path, n=5, holidays=(1, 3))        # days 0, 2, 4 are weekdays
    w = load_world_model(path, days=1, use_days=True, scenario_days=3)
    assert w.n_variants == 3
    for v, d in enumerate((0, 2, 4)):
        one = load_world_model(path, days=1, use_days=True, first_day=d)
        assert torch.equal(w.poisson_thr[v], one.poisson_thr[0]), (v, d)
    # Starting on a holiday offers holidays instead.
    holiday = load_world_model(path, days=1, use_days=True, first_day=1, scenario_days=2)
    for v, d in enumerate((1, 3)):
        one = load_world_model(path, days=1, use_days=True, first_day=d)
        assert torch.equal(holiday.poisson_thr[v], one.poisson_thr[0]), (v, d)


def test_a_horizon_that_crosses_the_two_types_is_refused(tmp_path):
    """Picking by type fixes the first day of each scenario; a longer horizon can still cross."""
    path = model_with_days(tmp_path, n=5, holidays=(1,))          # day 0 is followed by a holiday
    with pytest.raises(ValueError, match="same type"):
        load_world_model(path, days=2, use_days=True, scenario_days=2)


def test_scenario_days_is_validated(tmp_path):
    path = model_with_days(tmp_path, n=3)
    with pytest.raises(ValueError, match="use_days"):
        load_world_model(path, days=1, scenario_days=2)
    with pytest.raises(ValueError, match="negative"):
        load_world_model(path, days=1, use_days=True, scenario_days=-1)
    with pytest.raises(ValueError, match="fewer than the 3 asked"):
        load_world_model(path, days=2, use_days=True, scenario_days=3)


@pytest.mark.parametrize("mode,device", [("early", "cpu"), ("masked", "cpu"),
                                         pytest.param("masked", "cuda", marks=CUDA),
                                         pytest.param("graph", "cuda", marks=CUDA)])
def test_batched_matches_reference_with_days_as_scenarios(tmp_path, mode, device):
    world = load_world_model(model_with_days(tmp_path, n=4), FleetConfig(n_vehicles=30, p_fault_incident=0.02),
                             OpsConfig(shifts=((6.0, 14.0),)), days=1, use_days=True, scenario_days=4)
    plans_list = [BASELINE] + plan_grid()[1:3]
    arrays = plan_arrays(plans_list, step_seconds=world.step_seconds)
    scenarios = torch.tensor([0, 1, 2, 3, 5])
    out = simulate_batched(world, arrays, scenarios, device=device, mode=mode)
    for k in range(len(plans_list)):
        plan = {n: a[k] for n, a in arrays.items()}
        for j, m in enumerate(scenarios):
            ref = simulate_reference(world, plan, int(m))["kpi"]
            for n in KPI_NAMES:
                assert int(out["kpi"][n][k, j]) == ref[n], (n, k, j, m)


def test_the_days_really_pull_the_scenarios_apart(tmp_path):
    """The point of the change: the spread between scenarios is the spread between real days."""
    world = load_world_model(model_with_days(tmp_path, n=4, scale=[0.5, 1.0, 1.5, 2.0]),
                             FleetConfig(n_vehicles=30), days=1, use_days=True, scenario_days=4)
    plan = {n: a[0] for n, a in plan_arrays([BASELINE], step_seconds=world.step_seconds).items()}
    requests = [simulate_reference(world, plan, m)["kpi"]["requests"] for m in range(4)]
    assert requests == sorted(requests)                      # quiet day first, busy day last
    assert requests[3] > 2 * requests[0]
    # Scenario 4 lives day 0 again, with its own luck: same demand rates, a fresh Poisson draw.
    again = simulate_reference(world, plan, 4)["kpi"]["requests"]
    assert int(world.scenario_variants([4])[0]) == 0
    assert abs(again - requests[0]) < abs(again - requests[3])
