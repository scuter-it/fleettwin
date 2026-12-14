from datetime import date
import json

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("sklearn")

import h3

from scm.generator.events import FleetScenario, generate
from scm.mapper.city import CityLayout, pair_distances
from scm.mobility import quarter_starts
from scm.models.baseline import DemandModel, DestinationModel, EnergyModel, TripModel, quarter_exposures
from scm.profiler.osm import FEATURES, OpenStreetMapProfiler


def test_profiler_deduplicates_osm_objects_and_counts_neighbors(tmp_path):
    anchor = h3.latlng_to_cell(45.46, 9.19, 8)
    neighbor = sorted(set(h3.grid_disk(anchor, 1)) - {anchor})[0]
    lat, lon = h3.cell_to_latlng(neighbor)
    obj = {"type": "node", "id": 1, "lat": lat, "lon": lon, "tags": {"railway": "station"}}
    path = tmp_path / "osm.json"
    path.write_text(json.dumps({"elements": [obj, obj]}), encoding="utf-8")
    row = OpenStreetMapProfiler(path).profile([anchor])[anchor]
    assert set(row) == set(FEATURES)
    assert row["transit"] == 0
    assert row["accessibility"] == pytest.approx(1 / (6 * h3.cell_area(neighbor, unit="km^2")))


def test_dst_slot_count():
    spring, autumn = date(2026, 3, 29), date(2026, 10, 25)
    for day, count in ((spring, 92), (autumn, 100)):
        assert len(quarter_starts(day)) == quarter_exposures(day).sum() == count


def test_transfer_models_and_seeded_fleet_events():
    day = date(2026, 10, 12)
    source = CityLayout((45.46, 9.19), rings=1, centers=2).build_city(5)
    target = CityLayout((43.60, 3.88), rings=1, centers=2).build_city(5)
    assert set(source).isdisjoint(target)
    cells = list(source)
    starts = quarter_starts(day)
    trips = [
        {
            "service_date": day, "started_at_utc": starts[32 + i % 6],
            "origin_h3": cell, "destination_h3": cells[(j + 1) % len(cells)],
            "distance_m": 1800 + j * 100, "duration_s": 400 + j * 40,
        }
        for j, cell in enumerate(cells) for i in range(4 + j)
    ]
    demand = DemandModel.fit(trips, source, cells, [day], {}, {})
    destination = DestinationModel.fit(trips, source, cells)
    trip = TripModel.fit(trips, cells)
    target_cells = list(target)
    probability = destination.probabilities(target, target_cells)
    np.testing.assert_allclose(probability.sum(axis=1), 1)
    np.testing.assert_allclose(demand.spatial_weights(target, target_cells).sum(), 1)
    assert np.allclose(pair_distances(target_cells).diagonal(), 0)

    rates = np.outer(demand.quarter_weights(day), demand.spatial_weights(target, target_cells)) * 40
    scenario = FleetScenario(35, 850, 0.9, 0.12, 3600, 2700, 0.2, 0.2)
    kwargs = starts, rates, target_cells, probability, trip, EnergyModel(45), scenario, 8
    events = generate(*kwargs)
    assert events == generate(*kwargs)
    assert any(event["event_type"] == "rental_start" for event in events)
    assert all(event["origin_h3"] in target for event in events)
    busy = {}
    for event in events:
        if event["event_type"] == "rental_start":
            vehicle = event["vehicle_id"]
            assert event["energy_origin"] == "assumed" and 0 <= event["soc_wh"] <= scenario.battery_wh
            assert vehicle not in busy
            busy[vehicle] = event["destination_h3"]
        if event["event_type"] == "rental_end":
            assert event["origin_h3"] == busy.pop(event["vehicle_id"])
    assert not busy


def test_real_world_adapter_preserves_cpu_parity(tmp_path):
    pytest.importorskip("fleettwin")
    torch = pytest.importorskip("torch")
    from fleettwin.config import CityConfig, FleetConfig, OpsConfig
    from fleettwin.plans import BASELINE, plan_arrays
    from fleettwin.sim_batched import simulate_batched
    from fleettwin.sim_reference import simulate_reference
    from fleettwin.world import build_world as upstream

    from scm.adapters.world import build_world

    city = CityConfig(centre_lat=43.60, centre_lng=3.88, radius_rings=1)
    fleet, ops = FleetConfig(n_vehicles=20), OpsConfig()
    expected = upstream(city, fleet, ops, n_steps=96, scenario_seed=5)
    control = build_world(city, fleet, ops, 96, 5)
    assert np.array_equal(control.poisson_thr, expected.poisson_thr)
    assert np.array_equal(control.od_flat, expected.od_flat)
    cells = sorted(expected.cells)
    n = len(cells)
    tables = tmp_path / "learned.npz"
    np.savez(tables, schema_version=1, cells=np.array(cells),
             lam_base=np.full((96, n), 0.1), od=np.full((n, n), 1 / n),
             trip_distance_m=np.full((n, n), 1450))
    learned = build_world(city, fleet, ops, 96, 5, learned_path=tables)
    assert not np.array_equal(learned.poisson_thr, expected.poisson_thr)
    arrays = plan_arrays([BASELINE])
    scenarios = np.array([5, 17])
    torch.set_num_threads(1)
    outcomes = simulate_batched(learned, arrays, scenarios, device="cpu", chunk_scenarios=1)
    for i, seed in enumerate(scenarios):
        reference = simulate_reference(learned, {name: values[0] for name, values in arrays.items()}, int(seed))
        for name, value in reference["kpi"].items():
            assert outcomes["kpi"][name][0, i] == value
        for name, value in reference["state"].items():
            np.testing.assert_array_equal(outcomes["state"][name][0, i], value)


def test_timed_world_uses_the_band_of_departure_and_the_next_day_type(tmp_path):
    pytest.importorskip("fleettwin")
    from fleettwin.config import CityConfig, FleetConfig, OpsConfig
    from fleettwin.world import build_world as upstream
    from scm.adapters.world import build_world
    from scm.models.flows import slot_starts

    assert len(slot_starts(date(2026, 3, 29))) == 276
    assert len(slot_starts(date(2026, 10, 25))) == 300
    city = CityConfig(radius_rings=1, demand_levels=(1.0,))
    fleet, ops = FleetConfig(n_vehicles=5), OpsConfig(shifts=((9, 4),))
    cells = upstream(city, fleet, ops).cells
    count = len(cells)
    lam = np.full((2, 288, count), 0.02)
    lam[1] *= 2
    bands = np.zeros((2, 288), dtype=int)
    bands[0, 72:] = 1
    bands[1] = 2
    path = tmp_path / "timed.npz"
    np.savez_compressed(path, schema_version=2, step_seconds=300, cells=cells, lam_base=lam,
                        od_band_by_slot=bands, od=np.full((3, count, count), 1 / count),
                        trip_distance_m=np.full((count, count), 1000),
                        trip_duration_s=np.full((5, count, count), 720))
    fine = build_world(city, fleet, ops, 576, 1, learned_path=path, start_weekday=4)
    coarse = build_world(city, fleet, ops, 192, 1, learned_path=path, start_weekday=4,
                         step_seconds=900)
    assert fine.step_seconds == 300
    assert np.flatnonzero(fine.shift_start).tolist() == [108, 396]
    assert fine.od_band_by_step[[71, 72, 287, 288]].tolist() == [0, 1, 1, 2]
    np.testing.assert_array_equal(coarse.od_band_by_step, fine.od_band_by_step[::3])
    np.testing.assert_array_equal(coarse.poisson_thr, fine.poisson_thr)
    assert bool((fine.trip_duration_steps == 3).all())
    assert bool((coarse.trip_duration_steps == 1).all())
