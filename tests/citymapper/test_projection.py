"""Projection of clean ScuterData tables onto a tiny 7-cell world model."""

import json

import h3
import numpy as np
import pandas as pd
import pytest

from scm.models.flows import SLOTS
from scm.projection.build import K_SPACE, CellIndex, project


@pytest.fixture()
def tiny(tmp_path):
    centre = h3.latlng_to_cell(45.4642, 9.19, 8)
    cells = sorted(h3.grid_disk(centre, 1))
    C = len(cells)
    lam = np.full((2, SLOTS, C), 1.0 / (SLOTS * C))
    bands = np.array([np.repeat([0, 1, 2, 3], [72, 60, 60, 96]), np.repeat([4, 5, 6, 7], [72, 60, 60, 96])])
    od = np.full((8, C, C), 1.0 / C)
    np.savez(tmp_path / "world.npz", cells=np.array(cells), lam_base=lam, od_band_by_slot=bands, od=od,
             trip_distance_m=np.full((C, C), 1500.0))
    clean = tmp_path / "clean"
    clean.mkdir()
    days = pd.date_range("2026-03-02", "2026-03-15")   # 10 weekdays, 4 weekend days
    a, b = cells[0], cells[1]
    rides = []
    for k, d in enumerate(days):
        start = pd.Timestamp(d.date()).tz_localize("Europe/Rome") + pd.Timedelta(hours=8)
        rides.append({"ride_id": k + 1, "vehicle_id": 1, "start_utc": start.tz_convert("UTC").isoformat(),
                      "date_local": str(d.date()), "is_clean": True, "h3_origin": a, "h3_dest": b,
                      "distance_km": 2.0, "duration_min": 10.0, "prev_ride_id": k if k else None,
                      "moved_since_prev": k == 3, "moved_by_task_id": None, "volt_drop": 0.6,
                      "telemetry_points": 20, "end_bonus_zone_id": None})
    pd.DataFrame(rides).to_csv(clean / "rides.csv", index=False)
    pd.DataFrame({"date": [str(d.date()) for d in days], "holiday": "", "rides_clean": 1,
                  "precip_mm": [2.0 if i % 3 == 0 else 0.0 for i in range(len(days))],
                  "available_vehicles": 100}).to_csv(clean / "daily.csv", index=False)
    pd.DataFrame([{"task_id": 1, "type": "battery_swap", "created_local": "2026-03-03T18:00:00+01:00",
                   "done_in_batch": False}]).to_csv(clean / "tasks.csv", index=False)
    pd.DataFrame([{"swap_id": 1, "start_utc": "2026-03-03T18:00:00+00:00", "minutes": 2.0,
                   "batteries_inserted": 2, "h3_last_ride": b}]).to_csv(clean / "battery_swaps.csv", index=False)
    pd.DataFrame([{"report_id": 1, "kind": "damage", "duplicate_of": None, "h3_last_ride": b,
                   "days_to_repair_task": 3.0, "component": "mirrors"}]).to_csv(clean / "damage.csv", index=False)
    ring = h3.cell_to_boundary(a)
    wkt = "POLYGON ((" + ", ".join(f"{lng} {lat}" for lat, lng in ring + (ring[0],)) + "))"
    lat, lng = h3.cell_to_latlng(a)
    pd.DataFrame([{"zone_id": 9, "zone_name": "Test", "bonus_pct": 20, "first_seen_utc": "2026-03-01",
                   "last_seen_utc": "2026-03-31", "centroid_lat": lat, "centroid_lon": lng,
                   "geometry_wkt": wkt}]).to_csv(clean / "bonus_zones.csv", index=False)
    return tmp_path / "world.npz", clean, cells


def test_shapes_and_normalisation(tiny):
    world, clean, cells = tiny
    layers, report = project(world, clean)
    C = len(cells)
    assert layers["lam_obs"].shape == (2, SLOTS, C)
    assert layers["od_obs"].shape == (8, C, C)
    np.testing.assert_allclose(layers["od_obs"].sum(axis=2), 1.0)
    # the daily volume is kept: one ride per weekday, one per weekend day
    np.testing.assert_allclose(layers["lam_obs"].sum(axis=(1, 2)), [1.0, 1.0])
    assert report["demand"]["rides_inside_map"] == 14
    assert layers["day_dates"].shape == (14,)


def test_shrinkage_towards_prior(tiny):
    world, clean, cells = tiny
    layers, _ = project(world, clean)
    a = 0
    # 10 weekday rides start in cell a in the morning band (band 1); prior share is 1/7 each
    share_a = layers["lam_obs"][0, 8 * 12, a] / layers["lam_obs"][0, 8 * 12].sum()
    expected = (10 + K_SPACE / len(cells)) / (10 + K_SPACE)
    assert share_a == pytest.approx(expected, rel=1e-6)


def test_operations_damage_zones(tiny):
    world, clean, cells = tiny
    layers, report = project(world, clean)
    assert layers["relocation_od"].sum() == 1
    assert layers["swap_cell_share"].sum() == pytest.approx(1.0)
    rate = layers["damage_rate"]
    city = 1 / 14                         # one report over 14 ride ends, all in cell 1
    assert rate[1] == pytest.approx(city) and rate[2] == pytest.approx(city)   # no ends: city rate
    assert 9 in report["zones"]["zone_cells"] and 0 in report["zones"]["zone_cells"][9]
    assert report["energy"]["volt_drop_per_km_median"] == pytest.approx(0.3)


def test_cell_index_maps_finer_cells_to_parents(tiny):
    _, _, cells = tiny
    idx = CellIndex(cells)
    child = h3.cell_to_children(cells[2], 10)[0]
    rome = h3.latlng_to_cell(41.9, 12.5, 8)
    assert idx([child, "", rome]).tolist() == [2, -1, -1]


def test_observed_world_replaces_only_the_demand_layers(tiny):
    import json as _json

    from scm.projection.build import observed_world

    world, clean, cells = tiny
    data = dict(np.load(world))
    data["source_json"] = np.array(_json.dumps({"layers": {"demand": "assumed"}}))
    np.savez(world, **data)
    layers, _ = project(world, clean)
    out = observed_world(world, layers)
    np.testing.assert_array_equal(out["lam_base"], layers["lam_obs"])
    np.testing.assert_array_equal(out["od"], layers["od_obs"])
    np.testing.assert_array_equal(out["cells"], data["cells"])
    assert _json.loads(str(out["source_json"]))["layers"]["demand"].startswith("observed")
