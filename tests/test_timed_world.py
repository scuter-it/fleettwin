from dataclasses import replace

import numpy as np
import pytest

from fleettwin.config import CityConfig, FleetConfig, OpsConfig
from fleettwin.plans import BASELINE, plan_arrays
from fleettwin.sim_reference import simulate_reference
from fleettwin.world import OD_SCALE, build_world


def test_five_minute_rentals_release_at_arrival_and_follow_departure_band():
    pytest.importorskip("torch")
    from fleettwin.sim_batched import simulate_batched

    world = build_world(
        CityConfig(radius_rings=1, demand_levels=(1.0,), event_probability=0),
        FleetConfig(n_vehicles=1, p_fault_incident=0, p_fault_workshop=0, p_fault_onsite=0),
        OpsConfig(shifts=()), n_steps=4, step_seconds=300,
    )
    count = world.n_cells
    threshold = np.full((2, 4, count, 1), 1 << 32, dtype=np.int64)
    threshold[:, 0, 0] = 0  # first rental
    threshold[:, 1, 1] = 0  # vehicle is still travelling
    threshold[:, 3, 1] = 0  # vehicle has arrived
    destinations = np.array([1, 2])
    table = (np.arange(count)[None, :, None] * OD_SCALE +
             (np.arange(count)[None, None, :] >= destinations[:, None, None]) * OD_SCALE)
    world = replace(
        world, poisson_thr=threshold, od_flat=table.reshape(2, -1).astype(np.int64),
        od_band_by_step=np.array([0, 0, 0, 1]),
        trip_duration_steps=np.full(count**2, 3),
        init={"cell": np.array([0]), "soc": np.array([1000]), "idle": np.array([0]),
              "fault": np.array([0]), "busy": np.array([0])},
    )
    plans = plan_arrays([BASELINE], step_seconds=300)
    reference = simulate_reference(world, {name: array[0] for name, array in plans.items()}, 17)
    assert reference["kpi"]["served"] == 2
    assert reference["kpi"]["lost"] == 1
    assert reference["state"]["cell"].tolist() == [1]
    assert reference["state"]["trip_destination"].tolist() == [2]
    assert reference["state"]["busy"].tolist() == [6]
    batch = simulate_batched(world, plans, [17], track_spatial=True)
    for name, value in reference["state"].items():
        np.testing.assert_array_equal(batch["state"][name][0, 0], value)
    for name, value in reference["kpi"].items():
        assert batch["kpi"][name][0, 0] == value
    assert batch["lost_by_hour_cell"][0, 0, 0, 1] == 1
    assert batch["lost_by_hour_cell"].sum() == 1
