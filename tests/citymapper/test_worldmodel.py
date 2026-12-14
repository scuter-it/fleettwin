from datetime import date
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
pytest.importorskip("sklearn")

import h3
import yaml

from scm.worldmodel.build import assemble
from scm.worldmodel.cells import boundary_cells, fine_shares, profile_cells
from scm.worldmodel.demand import fitted_tables, prior_tables
from scm.worldmodel.network import build_graph, cell_matrices
from scm.worldmodel.osm import Area, OsmExtract, Road, cover_classes, ring_area_centroid, transit_kind

CONFIG = yaml.safe_load(open(Path(__file__).resolve().parents[2] / "configs" / "milan_world.yaml"))
ANCHOR = h3.latlng_to_cell(45.4642, 9.19, 8)


def square(lat, lng, half):
    return [(lat - half, lng - half), (lat - half, lng + half), (lat + half, lng + half), (lat + half, lng - half)]


def fake_extract():
    """A 2.4 km square 'city' with a road grid, a park, buildings, stops and a stadium."""
    lat0, lng0 = h3.cell_to_latlng(ANCHOR)
    ex = OsmExtract(source="fake")
    ex.boundary = [(square(lat0, lng0, 0.011), [])]
    step = 0.002
    ref = 0
    for i in range(-6, 7):  # grid of two-way streets every ~200 m
        for horizontal in (True, False):
            coords = [(lat0 + i * step, lng0 + j * step) if horizontal else (lat0 + j * step, lng0 + i * step)
                      for j in range(-6, 7)]
            refs = []
            for lat, lng in coords:
                refs.append(hash((round(lat, 6), round(lng, 6))))
            ex.roads.append(Road("residential", 0, refs, coords))
            ref += 1
    ex.roads.append(Road("cycleway", 0, [1, 2], [(lat0, lng0), (lat0 + 0.003, lng0)]))
    park = square(lat0 + 0.006, lng0 + 0.006, 0.003)
    area, (clat, clng) = ring_area_centroid(park, lat0)
    ex.areas.append(Area(clat, clng, area, frozenset({"green"}), frozenset({"green"}), None, [(park, [])], "Parco"))
    for k in range(30):
        ex.areas.append(Area(lat0 - 0.004 + k * 1e-4, lng0 - 0.004, 400.0, frozenset({"residential"}),
                             frozenset({"building", "residential_building"}), None, None))
    ex.areas.append(Area(lat0 - 0.008, lng0 + 0.008, 30_000.0, frozenset(), frozenset(), None, None,
                         "Stadio", venue=True))
    ex.points += [(lat0 + 0.001, lng0 + 0.001, frozenset({"transit"}), "metro", None),
                  (lat0 + 0.001, lng0 - 0.002, frozenset({"retail"}), None, None),
                  (lat0 - 0.003, lng0 + 0.002, frozenset({"offices"}), None, None)]
    return ex


def test_tag_classifiers():
    assert transit_kind({"railway": "station", "station": "subway"}) == "metro"
    assert transit_kind({"railway": "station"}) == "rail"
    assert transit_kind({"railway": "tram_stop"}) == "tram"
    assert transit_kind({"highway": "bus_stop"}) == "bus"
    assert cover_classes({"building": "apartments"}) == {"building", "residential_building"}
    assert cover_classes({"leisure": "park"}) == {"green"}
    assert cover_classes({"building": "no"}) == set()


def test_ring_area_of_a_square_kilometre():
    lat, lng = 45.46, 9.19
    half_lat = 500 / 110_574.0
    half_lng = 500 / (111_320.0 * np.cos(np.radians(lat)))
    ring = [(lat - half_lat, lng - half_lng), (lat - half_lat, lng + half_lng),
            (lat + half_lat, lng + half_lng), (lat + half_lat, lng - half_lng)]
    area, (clat, clng) = ring_area_centroid(ring, lat)
    assert area == pytest.approx(1e6, rel=1e-6)
    assert (clat, clng) == pytest.approx((lat, lng))


def test_boundary_cells_and_shares():
    ex = fake_extract()
    cells = boundary_cells(ex.boundary, 8)
    assert ANCHOR in cells and len(cells) >= 7
    shares = fine_shares(ex.boundary, 8)
    assert shares[ANCHOR] == pytest.approx(1.0, abs=0.02)
    assert all(0 < shares.get(c, 0) <= 1.0 + 1e-9 or c not in shares for c in cells)
    assert len(boundary_cells(ex.boundary, 8, buffer_rings=1)) > len(cells)


def test_profiles_keep_the_urban_dna_schema_and_add_surfaces():
    from scm.profiler.osm import FEATURES

    ex = fake_extract()
    cells = boundary_cells(ex.boundary, 8)
    names, matrix, profiles = profile_cells(ex, cells, (45.4642, 9.19), 8)
    assert names[:len(FEATURES)] == list(FEATURES) or set(FEATURES) <= set(names)
    assert matrix.shape == (len(cells), len(names))
    total_green = sum(p["cover_green"] * h3.cell_area(c, unit="m^2") for c, p in profiles.items())
    assert total_green == pytest.approx(ex.areas[0].area_m2, rel=0.1)  # park spread over cells
    assert sum(p["stops_metro"] for p in profiles.values()) == 1
    assert max(p["road_km_per_km2"] for p in profiles.values()) > 5
    assert all(0 <= p["inside_boundary_share"] <= 1 for p in profiles.values())


def test_network_distances_follow_roads():
    ex = fake_extract()
    cells = boundary_cells(ex.boundary, 8)
    coords, dist, time = build_graph(ex.roads)
    metres, seconds, report = cell_matrices(coords, dist, time, cells)
    straight = np.array([[h3.great_circle_distance(h3.cell_to_latlng(a), h3.cell_to_latlng(b), unit="m")
                          for b in cells] for a in cells])
    off = ~np.eye(len(cells), dtype=bool)
    assert (np.diag(metres) == 0).all() and np.isfinite(metres).all()
    # Manhattan grid: road distance between snapped nodes is within a factor of the straight line.
    ratio = metres[off] / straight[off]
    assert 0.6 < np.median(ratio) < 1.6
    assert report["van_speed_kmh_median"] == pytest.approx(18, rel=0.01)


def test_oneway_streets_are_directed():
    a, b = (45.46, 9.19), (45.46, 9.20)
    coords, dist, _ = build_graph([Road("residential", 1, [1, 2], [a, b])])
    assert dist[0, 1] > 0 and dist[1, 0] == 0


def test_prior_tables_are_valid_probabilities():
    ex = fake_extract()
    cells = boundary_cells(ex.boundary, 8)
    _, _, profiles = profile_cells(ex, cells, (45.4642, 9.19), 8)
    coords, dist, time = build_graph(ex.roads)
    metres, _, _ = cell_matrices(coords, dist, time, cells)
    t = prior_tables(profiles, cells, metres, CONFIG)
    assert t["lam_base"].shape == (2, 288, len(cells))
    assert t["lam_base"][0].sum() == pytest.approx(CONFIG["demand"]["daily_intents"])
    np.testing.assert_allclose(t["od"].sum(axis=2), 1)
    assert t["od"].shape == (8, len(cells), len(cells))
    assert (t["trip_duration_s"] > 0).all() and (np.diff(t["trip_duration_s"], axis=0) >= 0).all()


def test_fitted_tables_use_scuter_rides():
    from scm.mobility import quarter_starts

    ex = fake_extract()
    cells = boundary_cells(ex.boundary, 8)
    _, _, profiles = profile_cells(ex, cells, (45.4642, 9.19), 8)
    day = date(2026, 10, 12)
    starts = quarter_starts(day)
    trips = [{"service_date": day, "started_at_utc": starts[30 + i % 40], "origin_h3": cells[j],
              "destination_h3": cells[(j + 2) % len(cells)], "distance_m": 1500 + 50 * j, "duration_s": 500 + 20 * i}
             for j in range(len(cells)) for i in range(3 + j)]
    trips.append({**trips[0], "origin_h3": "882a100d2bfffff"})  # outside the world model
    tables, report = fitted_tables(trips, profiles, cells, [day], {}, {}, daily_intents=40)
    assert report["rides_outside_cells"] == 1
    assert tables["lam_base"][0].sum() == pytest.approx(40)
    np.testing.assert_allclose(tables["od"].sum(axis=2), 1)


def test_world_model_runs_in_fleettwin(tmp_path):
    pytest.importorskip("torch")
    fleettwin = pytest.importorskip("fleettwin.world_model")
    from fleettwin.config import FleetConfig, OpsConfig
    from fleettwin.plans import BASELINE, plan_arrays
    from fleettwin.sim_batched import simulate_batched
    from fleettwin.sim_reference import simulate_reference

    cfg = {**CONFIG, "depot": {"lat": 45.455, "lng": 9.18}}
    tables, report = assemble(fake_extract(), cfg, log=lambda _: None)
    assert report["layers"]["demand"] == "assumed" and report["layers"]["depot"] == "assumed"
    assert report["event_venues"][0]["name"] == "Stadio"
    path = tmp_path / "world_model.npz"
    np.savez_compressed(path, **tables, source_json=np.array("{}"))
    world = fleettwin.load_world_model(path, FleetConfig(n_vehicles=25), OpsConfig(shifts=((7.0, 12.0),)))
    assert world.cells == tables["cells"].tolist()
    assert world.event_cell == tables["event_cells"][0]
    arrays = plan_arrays([BASELINE], step_seconds=world.step_seconds)
    out = simulate_batched(world, arrays, [1, 2], device="cpu")
    for j, m in enumerate((1, 2)):
        ref = simulate_reference(world, {n: a[0] for n, a in arrays.items()}, m)
        for name, value in ref["kpi"].items():
            assert out["kpi"][name][0, j] == value
    assert out["kpi"]["requests"].sum() > 0
