"""Adapt precomputed city distributions to FleetTwin's shared World."""

from dataclasses import replace

import numpy as np

from fleettwin.world import check_world


def _tensor(array):
    """FleetTwin is PyTorch-only: hand it the same values as CPU tensors."""
    import torch

    return torch.from_numpy(np.ascontiguousarray(array))


def build_world(city, fleet, ops, n_steps, scenario_seed, *, learned_path=None,
                step_seconds=None, start_weekday=0):
    """Load a legacy fixed World or a timed World with per-band directions."""
    if learned_path is not None:
        with np.load(learned_path, allow_pickle=False) as data:
            version = int(data["schema_version"])
            if version == 2:
                return _build_timed_world(data, city, fleet, ops, n_steps, scenario_seed,
                                          300 if step_seconds is None else step_seconds, start_weekday)
            if version != 1:
                raise ValueError("Unsupported learned tables schema")
    if step_seconds not in (None, 900):
        raise ValueError("Legacy World inputs use 15-minute steps")
    return _build_legacy_world(city, fleet, ops, n_steps, scenario_seed, learned_path)


def _build_timed_world(source, city, fleet, ops, n_steps, scenario_seed,
                       step_seconds, start_weekday):
    from fleettwin.world import build_world as upstream_world, initial_fleet
    from fleettwin.world_model import timed_tables, validate_timed

    if step_seconds not in (300, 900):
        raise ValueError("The timed World supports 5- and 15-minute steps")
    if not isinstance(start_weekday, (int, np.integer)) or not 0 <= start_weekday < 7:
        raise ValueError("start_weekday must be an integer from Monday (0) to Sunday (6)")
    world = upstream_world(city, fleet, ops, n_steps=n_steps, scenario_seed=scenario_seed,
                           step_seconds=step_seconds, repeat_shifts=True)
    cells = source["cells"].tolist()
    count = len(world.cells)
    if len(cells) != count or set(cells) != set(world.cells):
        raise ValueError("Learned cells do not match the configured FleetTwin city")
    if int(source["step_seconds"]) != 300:
        raise ValueError("Timed World inputs must contain 5-minute demand slots")

    lam = source["lam_base"]
    bands = source["od_band_by_slot"]
    od = source["od"]
    distance = source["trip_distance_m"]
    duration = source["trip_duration_s"]
    validate_timed(*map(_tensor, (lam, bands, od, distance, duration)), count)

    indices = {cell: i for i, cell in enumerate(cells)}
    order = [indices[cell] for cell in world.cells]
    tables = timed_tables(
        _tensor(lam[:, :, order]), _tensor(bands), _tensor(od[:, order][:, :, order]),
        _tensor(distance[np.ix_(order, order)]), _tensor(duration[:, order][:, :, order]),
        city=city, fleet=fleet, n_steps=world.n_steps,
        step_seconds=step_seconds, start_weekday=start_weekday, event_cell=int(world.event_cell),
    )
    attract = tables.pop("attract")
    adapted = replace(world, **tables)
    adapted.init = initial_fleet(adapted, attract)
    check_world(adapted)
    return adapted


def _build_legacy_world(city, fleet, ops, n_steps, scenario_seed, learned_path):
    from fleettwin.world import OD_SCALE, _poisson_thresholds, build_world as upstream_world, initial_fleet

    world = upstream_world(city, fleet, ops, n_steps=n_steps, scenario_seed=scenario_seed)
    if learned_path is None:
        return world

    with np.load(learned_path, allow_pickle=False) as data:
        cells = list(data["cells"])
        lam = data["lam_base"]
        od = data["od"]
        distance_m = data["trip_distance_m"]
    count = len(cells)
    if len(set(cells)) != count or set(world.cells) != set(cells):
        raise ValueError("Learned cells do not match the configured FleetTwin city")
    index = {cell: i for i, cell in enumerate(cells)}
    order = [index[cell] for cell in world.cells]
    if lam.shape != (96, count) or od.shape != (count, count) or distance_m.shape != (count, count):
        raise ValueError("Invalid learned table dimensions")
    if any(not np.isfinite(table).all() or (table < 0).any() for table in (lam, od, distance_m)):
        raise ValueError("Learned tables require finite nonnegative values")
    if not np.allclose(od.sum(axis=1), 1, atol=1e-9, rtol=0) or not lam.sum() > 0:
        raise ValueError("OD rows must sum to one, and demand must have positive total mass")
    if world.step_seconds != 900 or n_steps < 1:
        raise ValueError("Learned tables require 15-minute steps and a positive horizon")

    lam_base = lam[np.arange(n_steps) % 96][:, order]
    probability = od[np.ix_(order, order)]
    trip_permille = np.ceil(
        distance_m[np.ix_(order, order)] * fleet.consumption_permille_per_km / 1000
    ).astype(np.int64)

    per_hour = 3600 // world.step_seconds
    first = int(city.event_start_hour * per_hour)
    stop = min(int((city.event_start_hour + city.event_duration_h) * per_hour), n_steps)
    event_steps = np.arange(n_steps)
    active = (first <= event_steps) & (event_steps < stop)
    event = np.zeros_like(lam_base)
    event[active, int(world.event_cell)] = city.event_extra_requests / max(active.sum(), 1)
    levels = np.asarray(city.demand_levels)[:, None, None]
    poisson_thr = _poisson_thresholds(
        _tensor(np.concatenate((levels * lam_base, levels * lam_base + event))), city.poisson_kmax
    )

    lookahead = np.arange(int(city.forecast_lookahead_h * per_hour))
    forecast_idx = (np.arange(n_steps)[:, None] + lookahead[None, :]) % n_steps
    forecast_milli = np.rint(1000 * lam_base[forecast_idx].sum(axis=1)).astype(np.int64)
    cumulative = np.floor(np.minimum(np.cumsum(probability, axis=1), 1) * OD_SCALE).astype(np.int64)
    cumulative[:, -1] = OD_SCALE
    od_flat = (np.arange(count)[:, None] * OD_SCALE + cumulative).reshape(-1)
    adapted = replace(world, poisson_thr=poisson_thr, forecast_milli=_tensor(forecast_milli),
                      od_flat=_tensor(od_flat), trip_permille=_tensor(trip_permille.reshape(-1)))
    attract = lam_base.sum(axis=0)
    if attract.sum() == 0:
        attract = lam[:, order].sum(axis=0)
    adapted.init = initial_fleet(adapted, _tensor(attract / attract.sum()))
    check_world(adapted)
    return adapted
