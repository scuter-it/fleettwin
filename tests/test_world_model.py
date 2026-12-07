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


def test_initial_vehicles_place_the_fleet_in_proportion(tmp_path):
    from fleettwin.world import allocate_vehicles

    cells = irregular_cells()
    weights = torch.zeros(len(cells), dtype=F64)
    weights[[2, 5, 9]] = torch.tensor([3.0, 1.0, 0.5], dtype=F64)
    path = tmp_path / "start.npz"
    write_model(path, cells, initial_vehicles=weights)
    a = load_world_model(path, FleetConfig(n_vehicles=9))
    b = load_world_model(path, FleetConfig(n_vehicles=9))
    assert torch.equal(a.init["cell"], b.init["cell"])            # no randomness in placement
    counts = torch.bincount(a.init["cell"], minlength=len(cells))
    assert counts[[2, 5, 9]].tolist() == [6, 2, 1] and counts.sum() == 9
    assert allocate_vehicles(torch.tensor([1.0, 1.0, 1.0]), 4).tolist() == [0, 0, 1, 2]


@pytest.mark.parametrize("bad", [torch.zeros(16, dtype=F64), -torch.ones(16, dtype=F64),
                                 torch.ones(15, dtype=F64)])
def test_invalid_initial_vehicles_are_rejected(tmp_path, bad):
    path = tmp_path / "bad.npz"
    write_model(path, irregular_cells(), initial_vehicles=bad)
    with pytest.raises(ValueError, match="initial_vehicles"):
        load_world_model(path)


def test_cli_sets_shift_batteries_and_battery_use(model_path, capsys):
    from fleettwin.cli import main, parse_shift

    assert parse_shift("17:6") == (17.0, 6.0)
    with pytest.raises(Exception):
        parse_shift("25:2")
    main(["--world-model", str(model_path), "--plans", "baseline", "--scenarios", "2", "--vehicles", "20",
          "--shift", "17:6", "--van-batteries", "25", "--consumption-permille-per-km", "11.7",
          "--min-rentable-permille", "100"])
    assert "baseline" in capsys.readouterr().out
    world = load_world_model(model_path, ops=OpsConfig(shifts=((17.0, 6.0),)))
    assert int(world.shift_start.nonzero()[0]) == 17 * 12 and int(world.shift_on.sum()) == 6 * 12


def days_like_weekdays(tables, start_weekday, n):
    """A day axis that repeats the file's weekday/weekend tables, as the loader does without it."""
    weekend = torch.tensor([(start_weekday + d) % 7 >= 5 for d in range(n)]).long()
    return tables["lam_base"][weekend].clone(), weekend


def test_day_axis_equal_to_typical_days_gives_identical_tables(tmp_path):
    cells = irregular_cells()
    plain = write_model(tmp_path / "plain.npz", cells)
    lam_days, day_type = days_like_weekdays(plain, start_weekday=4, n=4)
    write_model(tmp_path / "days.npz", cells, lam_days=lam_days, day_type=day_type)
    no_variants = CityConfig(demand_levels=(1.0,), event_probability=0.0)
    for step in (300, 900):
        ref = load_world_model(tmp_path / "plain.npz", city=no_variants, days=3, start_weekday=4, step_seconds=step)
        new = load_world_model(tmp_path / "days.npz", days=3, start_weekday=4, step_seconds=step, use_days=True)
        for name in ("poisson_thr", "forecast_milli", "od_band_by_step", "od_flat"):
            assert torch.equal(getattr(ref, name), getattr(new, name)), (name, step)
        assert new.n_variants == ref.n_variants and new.city.event_probability == 0.0


def test_each_day_uses_its_own_demand_and_the_first_day_can_move(tmp_path):
    cells = irregular_cells()
    base = write_model(tmp_path / "plain.npz", cells)
    lam_days, day_type = days_like_weekdays(base, start_weekday=0, n=3)
    lam_days[1] *= 3                                   # Tuesday is a busy day
    write_model(tmp_path / "days.npz", cells, lam_days=lam_days, day_type=day_type)
    w = load_world_model(tmp_path / "days.npz", days=3, use_days=True)
    thr = w.poisson_thr[0]                             # [T, C, K]: lower first threshold = more demand
    day0, day1 = thr[:288, :, 0].double().mean(), thr[288:576, :, 0].double().mean()
    assert day1 < day0
    shifted = load_world_model(tmp_path / "days.npz", days=1, use_days=True, first_day=1)
    assert torch.equal(shifted.poisson_thr[0][:288], w.poisson_thr[0][288:576])
    with pytest.raises(ValueError, match="outside"):
        load_world_model(tmp_path / "days.npz", days=2, use_days=True, first_day=2)
    with pytest.raises(ValueError, match="lam_days"):
        load_world_model(tmp_path / "plain.npz", use_days=True)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=CUDA)])
def test_batched_matches_reference_with_a_day_axis(tmp_path, device):
    from fleettwin.sim_batched import simulate_batched

    cells = irregular_cells()
    base = write_model(tmp_path / "plain.npz", cells)
    lam_days, day_type = days_like_weekdays(base, start_weekday=5, n=2)
    lam_days[0] *= 2.5
    write_model(tmp_path / "days.npz", cells, lam_days=lam_days, day_type=day_type)
    world = load_world_model(tmp_path / "days.npz", FleetConfig(n_vehicles=30, p_fault_incident=0.02),
                             OpsConfig(shifts=((6.0, 14.0),)), days=2, use_days=True)
    plans_list = [BASELINE] + plan_grid()[1:3]
    arrays = plan_arrays(plans_list, step_seconds=world.step_seconds)
    scenarios = torch.tensor([0, 5])
    out = simulate_batched(world, arrays, scenarios, device=device)
    for k in range(len(plans_list)):
        plan = {n: a[k] for n, a in arrays.items()}
        for j, m in enumerate(scenarios):
            ref = simulate_reference(world, plan, int(m))
            for name, value in ref["kpi"].items():
                assert out["kpi"][name][k, j] == value, (name, k, m)
    assert out["kpi"]["served"].sum() > 0


def test_bonus_zones_are_read_when_present_and_optional_otherwise(tmp_path):
    """`bonus_pct` is city-mapper's bonus map; the loader turns it into a mask, and files without it still load."""
    from fleettwin.world_model import load_world_model
    cells = irregular_cells()
    senza = tmp_path / "senza.npz"
    write_model(senza, cells)
    assert load_world_model(senza).is_bonus is None

    pct = torch.zeros(len(cells))
    pct[1] = 10.0
    con = tmp_path / "con.npz"
    write_model(con, cells, bonus_pct=pct)
    mask = load_world_model(con).is_bonus
    assert mask is not None and mask.tolist() == [i == 1 for i in range(len(cells))]

    # tutte a zero: niente zone bonus, come un file che non ne ha
    vuote = tmp_path / "vuote.npz"
    write_model(vuote, cells, bonus_pct=torch.zeros(len(cells)))
    assert load_world_model(vuote).is_bonus is None

    cattive = tmp_path / "cattive.npz"
    write_model(cattive, cells, bonus_pct=torch.full((len(cells),), -1.0))
    with pytest.raises(ValueError, match="bonus_pct"):
        load_world_model(cattive)


@pytest.mark.parametrize("mode,device", [("early", "cpu"), ("masked", "cpu"),
                                         pytest.param("graph", "cuda", marks=CUDA)])
def test_batched_matches_reference_with_demand_per_vehicle(tmp_path, mode, device):
    """`vehicle_exponent` in the file: requests drawn per available vehicle and thinned by the cell's count."""
    from fleettwin.sim_batched import simulate_batched

    cells = irregular_cells()
    base = write_model(tmp_path / "plain.npz", cells)
    write_model(tmp_path / "pv.npz", cells, vehicle_exponent=torch.tensor(0.7, dtype=F64),
                lam_base=base["lam_base"] * 4)
    world = load_world_model(tmp_path / "pv.npz", FleetConfig(n_vehicles=30, p_fault_incident=0.02),
                             OpsConfig(shifts=((6.0, 14.0),)), CityConfig(event_probability=0.5),
                             days=1, step_seconds=300 if mode != "masked" else 900)
    assert world.vehicle_exponent == pytest.approx(0.7) and world.keep_thr.shape == (31,)
    plans_list = [BASELINE] + plan_grid()[1:4]
    arrays = plan_arrays(plans_list, step_seconds=world.step_seconds)
    scenarios = torch.tensor([0, 3, 11])
    out = simulate_batched(world, arrays, scenarios, device=device, chunk_scenarios=2, mode=mode)
    for k in range(len(plans_list)):
        plan = {n: a[k] for n, a in arrays.items()}
        for j, m in enumerate(scenarios):
            ref = simulate_reference(world, plan, int(m))
            for name, value in ref["kpi"].items():
                assert out["kpi"][name][k, j] == value, (name, k, m)
            for name, value in ref["state"].items():
                assert torch.equal(out["state"][name][k, j], value), (name, k, m)
    assert out["kpi"]["served"].sum() > 0


def test_demand_per_vehicle_grows_with_the_vehicles_present(tmp_path):
    """Same rates, same draws: theta = 1 gives every vehicle its own customers, theta -> 0 the old cell demand."""
    cells = irregular_cells()
    base = write_model(tmp_path / "plain.npz", cells)
    served = {}
    for theta in (1.0, 0.2):
        write_model(tmp_path / f"pv{theta}.npz", cells, vehicle_exponent=torch.tensor(theta, dtype=F64),
                    lam_base=base["lam_base"] * 3)
        world = load_world_model(tmp_path / f"pv{theta}.npz", FleetConfig(n_vehicles=60), days=2)
        n = torch.bincount(world.init["cell"], minlength=world.n_cells)
        assert n.max() >= 3                                   # some cells hold several vehicles
        plan = {k: v[0] for k, v in plan_arrays([BASELINE], step_seconds=world.step_seconds).items()}
        served[theta] = sum(simulate_reference(world, plan, m)["kpi"]["requests"] for m in range(4))
    assert served[1.0] > 1.3 * served[0.2]


@pytest.mark.parametrize("theta, walk, message", [(1.5, 0, "vehicle_exponent"), (0.0, 0, "vehicle_exponent"),
                                                  (0.7, 1, "walk_rings")])
def test_invalid_demand_per_vehicle_is_rejected(tmp_path, theta, walk, message):
    write_model(tmp_path / "bad.npz", irregular_cells(), vehicle_exponent=torch.tensor(theta, dtype=F64))
    with pytest.raises(ValueError, match=message):
        load_world_model(tmp_path / "bad.npz", city=CityConfig(walk_rings=walk))
