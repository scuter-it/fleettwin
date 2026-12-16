"""Load a city World model exported by an upstream mapper (schema 3, or 4 with capture_q).

The file fixes the context FleetTwin used to generate on its own: the cell set
(any shape, not only a disk), van road distances and travel times, centre,
depot, workshop, event venues, 5-minute demand for weekday and weekend,
origin-destination bands and trip distances and durations. FleetTwin keeps
generating the scenarios on top of it: demand level and event variants,
Poisson requests, destinations, durations and faults, all with the same
counter-based random numbers, so plans stay comparable.

Optional `vehicle_exponent` (a scalar theta in (0, 1]) switches demand from per cell to per vehicle:
`lam_base` (and `lam_days`) is then the request rate of one available vehicle in the cell, and a cell with
n available vehicles gets Poisson(lam * n**theta) requests (see sim_reference.vehicle_demand). It is how
rides were seen to grow with the vehicles present. Customers who walked to a vehicle are already in these
rates, so walk_rings must be 0. The planner forecast (relocation target 1) is then the expected requests of
one vehicle in the cell. Without the key nothing changes.

Fleet size, battery consumption, fault rates and the operator's shifts still
come from FleetConfig and OpsConfig. OpsConfig.van_speed_kmh is not used: van
travel times come from the road network in the file.

The file is an .npz archive written by NumPy upstream; it is read here with
fleettwin.npz, without NumPy. The integer tables are computed with the same
dtypes and the same order of operations as the NumPy version, so they are
identical to what it produced.
"""

from __future__ import annotations

import json
import operator
from dataclasses import replace

import h3
import torch

from .config import CityConfig, FleetConfig, OpsConfig
from .npz import read_npz_once
from .world import (OD_SCALE, World, check_world, _poisson_thresholds, fault_thresholds, initial_fleet, shift_tables, check_walk_rings,
                    neighbour_table, keep_thresholds, capture_thresholds)

SCHEMA_VERSION = 3
# Schema 4 = schema 3 + `capture_q` (0 < q <= 1): `lam_base` and `lam_days` are users, and a user finds one of
# the n available vehicles of the cell with probability 1 - (1 - q)**n. A reader that only knows schema 3
# refuses these files instead of reading them as users served whenever a vehicle is there.
SCHEMA_VERSIONS = (3, 4)
SLOT_SECONDS = 300
SLOTS_PER_DAY = 86400 // SLOT_SECONDS
REQUIRED = ("cells", "centre_cell", "in_centre", "depot", "workshop", "event_cells",
            "van_distance_m", "van_travel_s", "lam_base", "od_band_by_slot", "od",
            "trip_distance_m", "trip_duration_s")
F64 = torch.float64


def _float(t: torch.Tensor) -> torch.Tensor:
    """Floating tensors keep their dtype; integer ones become float64, as NumPy promotes them."""
    return t if t.is_floating_point() else t.to(F64)


def _cumsum(x: torch.Tensor, dim: int) -> torch.Tensor:
    """Sequential cumulative sum in x's own dtype, like NumPy's cumsum.

    torch.cumsum on the CPU accumulates float32 in float64, so its float32
    results can differ from NumPy's in the last bit; this loop cannot.
    """
    x = x.movedim(dim, 0)
    out = torch.empty_like(x)
    if len(x):
        out[0] = x[0]
        for i in range(1, len(x)):
            out[i] = out[i - 1] + x[i]
    return out.movedim(0, dim)


def _is_int(t: torch.Tensor) -> bool:
    return not t.is_floating_point() and not t.is_complex() and t.dtype != torch.bool


def timed_tables(lam, bands, od, distance, duration, *, city: CityConfig, fleet: FleetConfig,
                 n_steps: int, step_seconds: int, start_weekday: int, event_cell: int,
                 lam_days=None, day_types=None, day_offsets=None) -> dict:
    """Integer World tables from 5-minute weekday/weekend demand tables.

    lam [2, 288, C] expected requests per slot; bands [2, 288] indices into od
    [B, C, C]; distance [C, C] metres; duration [Q, C, C] seconds. Returns the
    World fields plus `attract`, the daily origin weights for the initial fleet.

    With lam_days [D, 288, C] and day_types [D] (0 weekday, 1 weekend/holiday),
    day d of the horizon uses lam_days[d] and the bands of day_types[d] instead
    of the weekday or weekend table chosen by start_weekday. The forecast
    lookahead past the last day uses the last day.

    With day_offsets [NV] as well, one demand variant is built per offset: the
    horizon of variant v starts at day day_offsets[v] of lam_days, so every
    scenario lives a different real day instead of a scaled copy of the same
    one. The demand levels and the evening event are not used. The planner's
    forecast stays single and is built from the mean of the offered days,
    because the operator plans without knowing which day it will turn out to
    be. Every offered day must be of the same type, since the engines take the
    origin-destination band of a step as fixed across scenarios.
    """
    lam, od, distance, duration = _float(lam), _float(od), _float(distance), _float(duration)
    bands = bands.long()
    count = lam.shape[2]
    if step_seconds not in (300, 900):
        raise ValueError("The timed World supports 5- and 15-minute steps")
    try:
        start_weekday = operator.index(start_weekday)
    except TypeError:
        start_weekday = -1
    if not 0 <= start_weekday < 7:
        raise ValueError("start_weekday must be an integer from Monday (0) to Sunday (6)")
    draws_per_step = step_seconds // SLOT_SECONDS
    fine_count = n_steps * draws_per_step
    lookahead = int(city.forecast_lookahead_h * 12)
    elapsed = torch.arange(fine_count + lookahead + 1)
    slots = elapsed % SLOTS_PER_DAY
    rate_by_variant = None
    if lam_days is None:
        days = ((start_weekday + elapsed // SLOTS_PER_DAY) % 7 >= 5).long()
        fine_rate = lam[days, slots]
    elif day_offsets is None:
        day = torch.clamp(elapsed // SLOTS_PER_DAY, max=len(lam_days) - 1)
        days = day_types.long()[day]
        fine_rate = _float(lam_days)[day, slots]
    else:
        offsets = torch.as_tensor(day_offsets, dtype=torch.int64)
        day = torch.clamp(offsets[:, None] + (elapsed // SLOTS_PER_DAY)[None, :], max=len(lam_days) - 1)
        per_variant_type = day_types.long()[day]
        # Only the simulated steps matter: the forecast lookahead reaches into the next day, which may
        # well be of the other type, and it feeds the planner's forecast, not an origin-destination band.
        simulated = per_variant_type[:, :fine_count]
        if (simulated != simulated[:1]).any():
            raise ValueError("Days offered as scenarios must all be of the same type "
                             "(weekday or weekend), because a step's origin-destination band is "
                             "the same for every scenario")
        days = per_variant_type[0]
        rate_by_variant = _float(lam_days)[day, slots[None, :]]        # [NV, n, C]
        fine_rate = rate_by_variant.mean(dim=0)
    band_rows = bands[days[:fine_count], slots[:fine_count]].reshape(n_steps, draws_per_step)
    if (band_rows != band_rows[:, :1]).any():
        raise ValueError("A simulation step crosses an origin-destination band boundary")

    first = int(city.event_start_hour * 12)
    stop = int((city.event_start_hour + city.event_duration_h) * 12)
    fine_steps = torch.arange(fine_count)
    active = (first <= fine_steps) & (fine_steps < stop)
    event = torch.zeros_like(fine_rate[:fine_count])
    event[active, event_cell] = city.event_extra_requests / max(int(active.sum()), 1)
    if rate_by_variant is None:
        levels = torch.tensor(city.demand_levels, dtype=F64)[:, None, None]
        variant_rates = levels * fine_rate[None, :fine_count]
        variant_rates = torch.cat((variant_rates, variant_rates + event))
    else:
        variant_rates = rate_by_variant[:, :fine_count]
    poisson_thr = _poisson_thresholds(variant_rates, city.poisson_kmax)

    prefix = torch.cat((torch.zeros(1, count, dtype=F64), _cumsum(fine_rate, 0)))
    boundaries = torch.arange(n_steps) * draws_per_step
    forecast = torch.round(1000 * (prefix[boundaries + lookahead] - prefix[boundaries])).long()
    cumulative = torch.floor(torch.clamp(_cumsum(od, 2), max=1) * OD_SCALE).long()
    cumulative[:, :, -1] = OD_SCALE
    od_flat = (torch.arange(count)[None, :, None] * OD_SCALE + cumulative).reshape(len(od), -1)
    trip_permille = torch.ceil(distance * fleet.consumption_permille_per_km / 1000).long()
    trip_steps = torch.ceil(duration / step_seconds).long()
    if lam_days is None:
        attract = lam[int(start_weekday >= 5)].sum(dim=0)
    elif day_offsets is None:
        attract = _float(lam_days)[0].sum(dim=0)
    else:
        attract = fine_rate[:SLOTS_PER_DAY].sum(dim=0)   # the mean of the offered first days
    return {
        "poisson_thr": poisson_thr, "forecast_milli": forecast, "od_flat": od_flat,
        "od_band_by_step": band_rows[:, 0].contiguous(), "demand_steps_per_step": draws_per_step,
        "trip_permille": trip_permille.reshape(-1), "trip_duration_steps": trip_steps.reshape(len(duration), -1),
        "attract": attract / attract.sum(),
    }


def validate_timed(lam, bands, od, distance, duration, count):
    if not all(isinstance(t, torch.Tensor) for t in (lam, bands, od, distance, duration)):
        raise ValueError("Invalid timed World table types")
    if (lam.shape != (2, SLOTS_PER_DAY, count) or bands.shape != (2, SLOTS_PER_DAY) or
            od.ndim != 3 or not len(od) or od.shape[1:] != (count, count) or
            distance.shape != (count, count) or duration.ndim != 3 or
            not len(duration) or duration.shape[1:] != (count, count)):
        raise ValueError("Invalid timed World table dimensions")
    if (any(not torch.isfinite(t).all() or (t < 0).any() for t in (lam, od, distance, duration)) or
            (lam.sum(dim=(1, 2)) <= 0).any() or (duration <= 0).any()):
        raise ValueError("Invalid timed World values")
    if (not _is_int(bands) or ((bands < 0) | (bands >= len(od))).any() or
            not ((od.sum(dim=2) - 1).abs() <= 1e-9).all()):
        raise ValueError("Invalid origin-destination bands or probability mass")


def day_tables(src: dict, count: int, days: int, first_day: int):
    """The days first_day .. first_day + days of the file's day axis (plus the next day, if any, for the
    forecast lookahead), checked. With days as scenarios the caller asks for a wider window: one horizon
    per offered day."""
    if "lam_days" not in src or "day_type" not in src:
        raise ValueError("use_days needs lam_days and day_type in the world model")
    lam_days, day_type = src["lam_days"], src["day_type"]
    if (not isinstance(lam_days, torch.Tensor) or lam_days.ndim != 3
            or lam_days.shape[1:] != (SLOTS_PER_DAY, count) or not isinstance(day_type, torch.Tensor)
            or day_type.shape != (len(lam_days),) or not _is_int(day_type)):
        raise ValueError("Invalid lam_days or day_type dimensions")
    if not torch.isfinite(lam_days).all() or (lam_days < 0).any() or ((day_type != 0) & (day_type != 1)).any():
        raise ValueError("Invalid lam_days or day_type values")
    if not 0 <= first_day or first_day + days > len(lam_days):
        raise ValueError(f"Days {first_day}..{first_day + days - 1} are outside the file's {len(lam_days)} days")
    stop = min(first_day + days + 1, len(lam_days))
    return lam_days[first_day:stop], day_type[first_day:stop]


def same_type_offsets(src: dict, first_day: int, count: int, days: int) -> torch.Tensor:
    """Offsets from first_day of the next `count` days of the same type as that day.

    Days offered as scenarios must share a type, and in a calendar the two types alternate:
    June 2026 has at most five weekdays in a row. Taking the days one after another would
    therefore cap the scenarios at five, so they are picked by type instead, skipping the
    days of the other kind. The window must leave room for the whole horizon after each
    offered day.
    """
    if "day_type" not in src:
        raise ValueError("scenario_days needs day_type in the world model")
    day_type = src["day_type"]
    if not isinstance(day_type, torch.Tensor) or day_type.ndim != 1 or not _is_int(day_type):
        raise ValueError("Invalid day_type for scenario_days")
    if not 0 <= first_day < len(day_type):
        raise ValueError(f"Day {first_day} is outside the file's {len(day_type)} days")
    wanted = int(day_type[first_day])
    last_start = len(day_type) - days
    offsets = [d - first_day for d in range(first_day, last_start + 1) if int(day_type[d]) == wanted]
    if len(offsets) < count:
        raise ValueError(f"From day {first_day} the file has {len(offsets)} days of type {wanted} with room "
                         f"for a {days}-day horizon, fewer than the {count} asked as scenarios")
    return torch.tensor(offsets[:count], dtype=torch.int64)


def load_world_model(path, fleet: FleetConfig = FleetConfig(), ops: OpsConfig = OpsConfig(),
                     city: CityConfig = CityConfig(), *, days: int = 1, step_seconds: int = 300,
                     scenario_seed: int = 1, start_weekday: int = 0, event_index: int = 0,
                     repeat_shifts: bool = True, use_days: bool = False, first_day: int = 0,
                     scenario_days: int = 0) -> World:
    """Build a World from a schema-3 or schema-4 world model file.

    Schema 4 adds `capture_q`: each request finds one of the n available vehicles of its cell with
    probability 1 - (1 - q)**n before walking (walk_rings) or being lost. Schema 3 is q = 1.

    `city` only supplies scenario-generation settings (demand levels, event
    probability, size and timing, forecast lookahead, Poisson truncation);
    its geography fields are ignored.

    use_days reads the optional day axis written by city-mapper (`lam_days`
    [D, 288, C], `day_type` [D]): the horizon starts at day `first_day` of the
    file and each day has its own demand. The demand-level and evening-event
    variants are switched off, since the variety comes from the days.

    scenario_days goes one step further: it offers that many real days as the
    scenarios themselves, and scenario m lives day m % scenario_days. Where
    `use_days` alone gives every scenario the same real days, this gives each
    one a different day, so the spread between scenarios is the spread between
    real days instead of a +/-30% draw and an evening event.

    The days offered must all be of the same type, because the engines take a
    step's origin-destination band as fixed across scenarios; mixing the two
    would need both engines changed. They are therefore picked by type from
    `first_day` on, skipping the days of the other kind: asking for twenty
    days from a Monday gives the next twenty weekdays, not four weeks.
    """
    src = read_npz_once(path)   # a month builds one World per day from the same file
    schema = int(src.get("schema_version", -1))
    if schema not in SCHEMA_VERSIONS:
        raise ValueError("Unsupported world model schema; expected 3 or 4")
    capture_q = 1.0
    if schema == 4:
        if "capture_q" not in src:
            raise ValueError("World model schema 4 needs capture_q")
        capture_q = float(src["capture_q"])
        if not 0.0 < capture_q <= 1.0:
            raise ValueError("capture_q must be in (0, 1]")
    elif "capture_q" in src:
        raise ValueError("capture_q needs world model schema 4")
    missing = [k for k in REQUIRED if k not in src]
    if missing:
        raise ValueError(f"World model is missing {missing}")
    if int(src["step_seconds"]) != SLOT_SECONDS:
        raise ValueError("World model demand must use 5-minute slots")
    cells = src["cells"]
    if not isinstance(cells, list) or not all(isinstance(c, str) for c in cells):
        raise ValueError("World model cells must be a list of H3 indices")
    C = len(cells)
    if C < 2 or len(set(cells)) != C:
        raise ValueError("World model needs at least two distinct cells")
    if days < 1:
        raise ValueError("Simulation horizon must be positive")
    validate_timed(src["lam_base"], src["od_band_by_slot"], src["od"], src["trip_distance_m"],
                   src["trip_duration_s"], C)
    van_m, van_s = src["van_distance_m"], src["van_travel_s"]
    if (not isinstance(van_m, torch.Tensor) or not isinstance(van_s, torch.Tensor) or
            van_m.shape != (C, C) or van_s.shape != (C, C) or (van_m < 0).any() or (van_s < 0).any()):
        raise ValueError("Invalid van distance or travel-time matrix")
    in_centre = src["in_centre"].bool()
    bonus_pct = src.get("bonus_pct")
    if bonus_pct is None:
        is_bonus = None
    else:
        if not isinstance(bonus_pct, torch.Tensor) or bonus_pct.shape != (C,) or (bonus_pct < 0).any():
            raise ValueError("Invalid bonus_pct: expected [cells] non-negative percentages")
        is_bonus = bonus_pct > 0
        if not is_bonus.any():
            is_bonus = None
    centre, depot, workshop = int(src["centre_cell"]), int(src["depot"]), int(src["workshop"])
    event_cells = src["event_cells"].long()
    if (in_centre.shape != (C,) or event_cells.ndim != 1 or not len(event_cells)
            or not 0 <= event_index < len(event_cells)
            or any(not 0 <= i < C for i in (centre, depot, workshop, *event_cells.tolist()))):
        raise ValueError("Invalid site indices")
    event_cell = int(event_cells[event_index])

    n_steps = days * 86400 // step_seconds
    if scenario_days < 0:
        raise ValueError("scenario_days cannot be negative")
    if scenario_days and not use_days:
        raise ValueError("scenario_days needs use_days: the days come from the file's day axis")
    lam_days = day_types = day_offsets = None
    if use_days:
        span = days
        if scenario_days:
            day_offsets = same_type_offsets(src, first_day, scenario_days, days)
            span = int(day_offsets[-1]) + days
        lam_days, day_types = day_tables(src, C, span, first_day)
        city = replace(city, demand_levels=(1.0,), event_probability=0.0)
    tables = timed_tables(src["lam_base"], src["od_band_by_slot"], src["od"], src["trip_distance_m"],
                          src["trip_duration_s"], city=city, fleet=fleet, n_steps=n_steps,
                          step_seconds=step_seconds, start_weekday=start_weekday, event_cell=event_cell,
                          lam_days=lam_days, day_types=day_types, day_offsets=day_offsets)
    attract = tables.pop("attract")
    shift_on, shift_start, shift_hours = shift_tables(ops, n_steps, step_seconds, repeat_shifts,
                                                      start_weekday=start_weekday)
    ring = torch.tensor([h3.grid_distance(cells[centre], c) for c in cells], dtype=torch.int64)
    world = World(
        city=city, fleet=fleet, ops=ops, n_steps=n_steps, step_seconds=step_seconds,
        cells=cells, n_cells=C, ring=ring, in_centre=in_centre, is_bonus=is_bonus,
        depot=depot, workshop=workshop, event_cell=event_cell,
        dist_m=van_m.long().reshape(-1), travel_s=van_s.long().reshape(-1),
        fault_thr=fault_thresholds(fleet), shift_on=shift_on, shift_start=shift_start,
        shift_hours=shift_hours, scenario_seed=scenario_seed, scenario_days=scenario_days,
        cell_features=src.get("features"),
        feature_names=tuple(src["feature_names"]) if "feature_names" in src else (),
        event_cells=event_cells,
        source=json.loads(src["source_json"]) if "source_json" in src else None,
        neighbours=neighbour_table(cells),
        capture_q=capture_q, capture_thr=capture_thresholds(capture_q, fleet.n_vehicles),
        **tables,
    )
    check_walk_rings(city)
    if "vehicle_exponent" in src:
        if capture_q < 1.0:
            raise ValueError("capture_q (users per cell) and vehicle_exponent (demand per vehicle) exclude "
                             "each other: give one of them")
        theta = src["vehicle_exponent"]
        if not isinstance(theta, torch.Tensor) or theta.numel() != 1 or not torch.isfinite(theta).all():
            raise ValueError("Invalid vehicle_exponent: expected one number in (0, 1]")
        if city.walk_rings:
            raise ValueError("walk_rings must be 0 with per-vehicle demand (vehicle_exponent): "
                             "the per-vehicle rates already include customers who walked")
        world.vehicle_exponent = float(theta)
        world.keep_thr = keep_thresholds(world.vehicle_exponent, fleet.n_vehicles)
    start = src.get("initial_vehicles")
    if start is not None:
        if (not isinstance(start, torch.Tensor) or start.shape != (C,) or not torch.isfinite(start).all()
                or (start < 0).any() or start.sum() <= 0):
            raise ValueError("Invalid initial_vehicles: expected [cells] non-negative weights")
    world.init = initial_fleet(world, attract, start)
    check_world(world)
    return world
