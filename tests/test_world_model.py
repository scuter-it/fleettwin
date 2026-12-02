import h3
import pytest
import torch

from fleettwin.config import CityConfig, FleetConfig, OpsConfig
from fleettwin.plans import BASELINE, plan_arrays, plan_grid
from fleettwin.sim_reference import simulate_reference
from fleettwin.npz import read_npz, write_npz
from fleettwin.world_model import load_world_model

F64 = torch.float64


def irregular_cells():
    """A disk of radius 2 with three cells removed: not a shape build_world can make."""
    anchor = h3.latlng_to_cell(45.4642, 9.19, 8)
    cells = sorted(h3.grid_disk(anchor, 2))
    for cell in sorted(h3.grid_ring(anchor, 2))[:3]:
        cells.remove(cell)
    cells.remove(anchor)
    return [anchor] + cells  # centre is not the first sorted cell on purpose


def write_model(path, cells, **overrides):
    gen = torch.Generator().manual_seed(3)
    C = len(cells)
    latlng = [h3.cell_to_latlng(c) for c in cells]
    straight = torch.tensor([[h3.great_circle_distance(a, b, unit="m") for b in latlng] for a in latlng],
                            dtype=F64)
    od = torch.rand((8, C, C), generator=gen, dtype=F64) + 0.05
    od /= od.sum(dim=2, keepdim=True)
    bands = torch.stack([torch.arange(4).repeat_interleave(72), torch.arange(4, 8).repeat_interleave(72)])
    tables = dict(
        schema_version=3, step_seconds=300, cells=list(cells), centre_cell=0,
        in_centre=torch.arange(C) < 4, depot=5, workshop=6, event_cells=torch.tensor([7, 2]),
        event_names=["stadium", "fair"], feature_names=["a", "b"],
        features=torch.rand((C, 2), generator=gen, dtype=F64),
        van_distance_m=torch.round(straight * 1.4).long(),
        van_travel_s=torch.round(straight * 1.4 / 6).long(),
        lam_base=torch.rand((2, 288, C), generator=gen, dtype=F64) * 0.02, od_band_by_slot=bands, od=od,
        trip_distance_m=torch.clamp(straight * 1.3, min=800),
        trip_duration_s=torch.full((9, C, C), 600.0, dtype=F64) + torch.arange(9)[:, None, None] * 60,
        source_json='{"layers": {"demand": "assumed"}}',
    )
    tables.update(overrides)
    write_npz(path, **tables)
    return tables


@pytest.fixture
def model_path(tmp_path):
    path = tmp_path / "world_model.npz"
    write_model(path, irregular_cells())
    return path


def test_loader_uses_the_file_geography(model_path):
    cells = irregular_cells()
    tables = read_npz(model_path)
    world = load_world_model(model_path, FleetConfig(n_vehicles=40), event_index=1)
    assert world.cells == cells and world.n_cells == len(cells) == 16
    assert world.depot == 5 and world.workshop == 6 and world.event_cell == 2
    assert torch.equal(world.dist_m, tables["van_distance_m"].reshape(-1))
    assert torch.equal(world.travel_s, tables["van_travel_s"].reshape(-1))
    assert torch.equal(world.in_centre, tables["in_centre"])
    assert world.ring[0] == 0 and world.ring.max() == 2
    assert world.n_steps == 288 and world.step_seconds == 300
    assert world.feature_names == ("a", "b") and world.cell_features.shape == (16, 2)
    assert world.source["layers"]["demand"] == "assumed"
    assert world.init["cell"].max() < 16


def test_horizon_spans_weekday_and_weekend(model_path):
    world = load_world_model(model_path, days=2, start_weekday=4, step_seconds=900,
                             ops=OpsConfig(shifts=((9.0, 4.0),)))
    assert world.n_steps == 192
    assert world.shift_start.sum() == 2 and world.shift_hours == 8
    # Friday uses weekday bands 0..3, Saturday the weekend bands 4..7.
    assert set(world.od_band_by_step[:96].tolist()) == {0, 1, 2, 3}
    assert set(world.od_band_by_step[96:].tolist()) == {4, 5, 6, 7}


CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")


@pytest.mark.parametrize("mode,device", [("early", "cpu"), ("masked", "cpu"),
                                         pytest.param("graph", "cuda", marks=CUDA)])
def test_batched_matches_reference_on_a_world_model(model_path, mode, device):
    """Five-minute steps, OD bands that change during the day, timed trips, a shift change."""
    from fleettwin.sim_batched import simulate_batched

    world = load_world_model(
        model_path, FleetConfig(n_vehicles=30, p_fault_incident=0.02, p_fault_onsite=0.05),
        OpsConfig(shifts=((6.0, 14.0),)), CityConfig(event_probability=0.5),
        days=1, step_seconds=300,
    )
    plans_list = [BASELINE] + plan_grid()[1:4]
    arrays = plan_arrays(plans_list, step_seconds=world.step_seconds)
    scenarios = torch.tensor([0, 3, 11])
    assert len(set(world.od_band_by_step.tolist())) > 1 and int(world.shift_start.sum()) == 1
    out = simulate_batched(world, arrays, scenarios, device=device, chunk_scenarios=2, mode=mode)
    for k in range(len(plans_list)):
        plan = {n: a[k] for n, a in arrays.items()}
        for j, m in enumerate(scenarios):
            ref = simulate_reference(world, plan, int(m))
            for name, value in ref["kpi"].items():
                assert out["kpi"][name][k, j] == value, (name, k, m)
            for name, value in ref["state"].items():
                assert torch.equal(out["state"][name][k, j], value), (name, k, m)
    assert out["kpi"]["served"].sum() > 0 and out["kpi"]["jobs"].sum() > 0


@pytest.mark.parametrize("override, message", [
    ({"schema_version": 2}, "schema"),
    ({"depot": 99}, "site"),
    ({"van_distance_m": torch.zeros((3, 3), dtype=torch.int64)}, "van"),
])
def test_invalid_world_models_are_rejected(tmp_path, override, message):
    path = tmp_path / "bad.npz"
    write_model(path, irregular_cells(), **override)
    with pytest.raises(ValueError, match=message):
        load_world_model(path)
