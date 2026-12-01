"""Load a city World model exported by an upstream mapper (schema 3).

The file fixes the context FleetTwin used to generate on its own: the cell set
(any shape, not only a disk), van road distances and travel times, centre,
depot, workshop, event venues, 5-minute demand for weekday and weekend,
origin-destination bands and trip distances and durations. FleetTwin keeps
generating the scenarios on top of it: demand level and event variants,
Poisson requests, destinations, durations and faults, all with the same
counter-based random numbers, so plans stay comparable.

Fleet size, battery consumption, fault rates and the operator's shifts still
come from FleetConfig and OpsConfig. OpsConfig.van_speed_kmh is not used: van
travel times come from the road network in the file.
"""

from __future__ import annotations

import json

import h3
import numpy as np

from .config import CityConfig, FleetConfig, OpsConfig
from .world import OD_SCALE, World, _poisson_thresholds, fault_thresholds, initial_fleet, shift_tables

SCHEMA_VERSION = 3
SLOT_SECONDS = 300
SLOTS_PER_DAY = 86400 // SLOT_SECONDS
REQUIRED = ("cells", "centre_cell", "in_centre", "depot", "workshop", "event_cells",
            "van_distance_m", "van_travel_s", "lam_base", "od_band_by_slot", "od",
            "trip_distance_m", "trip_duration_s")


def timed_tables(lam, bands, od, distance, duration, *, city: CityConfig, fleet: FleetConfig,
                 n_steps: int, step_seconds: int, start_weekday: int, event_cell: int) -> dict:
    """Integer World tables from 5-minute weekday/weekend demand tables.

    lam [2, 288, C] expected requests per slot; bands [2, 288] indices into od
    [B, C, C]; distance [C, C] metres; duration [Q, C, C] seconds. Returns the
    World fields plus `attract`, the daily origin weights for the initial fleet.
    """
    count = lam.shape[2]
    if step_seconds not in (300, 900):
        raise ValueError("The timed World supports 5- and 15-minute steps")
    if not isinstance(start_weekday, (int, np.integer)) or not 0 <= start_weekday < 7:
        raise ValueError("start_weekday must be an integer from Monday (0) to Sunday (6)")
    draws_per_step = step_seconds // SLOT_SECONDS
    fine_count = n_steps * draws_per_step
    lookahead = int(city.forecast_lookahead_h * 12)
    elapsed = np.arange(fine_count + lookahead + 1)
    days = ((start_weekday + elapsed // SLOTS_PER_DAY) % 7 >= 5).astype(int)
    slots = elapsed % SLOTS_PER_DAY
    fine_rate = lam[days, slots]
    band_rows = bands[days[:fine_count], slots[:fine_count]].reshape(n_steps, draws_per_step)
    if np.any(band_rows != band_rows[:, :1]):
        raise ValueError("A simulation step crosses an origin-destination band boundary")

    first = int(city.event_start_hour * 12)
    stop = int((city.event_start_hour + city.event_duration_h) * 12)
    fine_steps = np.arange(fine_count)
    active = (first <= fine_steps) & (fine_steps < stop)
    event = np.zeros_like(fine_rate[:fine_count])
    event[active, event_cell] = city.event_extra_requests / max(active.sum(), 1)
    levels = np.asarray(city.demand_levels)[:, None, None]
    variant_rates = levels * fine_rate[None, :fine_count]
    poisson_thr = _poisson_thresholds(np.concatenate((variant_rates, variant_rates + event)), city.poisson_kmax)

    prefix = np.vstack((np.zeros(count), np.cumsum(fine_rate, axis=0)))
    boundaries = np.arange(n_steps) * draws_per_step
    forecast = np.rint(1000 * (prefix[boundaries + lookahead] - prefix[boundaries])).astype(np.int64)
    cumulative = np.floor(np.minimum(np.cumsum(od, axis=2), 1) * OD_SCALE).astype(np.int64)
    cumulative[:, :, -1] = OD_SCALE
    od_flat = (np.arange(count)[None, :, None] * OD_SCALE + cumulative).reshape(len(od), -1)
    trip_permille = np.ceil(distance * fleet.consumption_permille_per_km / 1000).astype(np.int64)
    trip_steps = np.ceil(duration / step_seconds).astype(np.int64)
    attract = lam[int(start_weekday >= 5)].sum(axis=0)
    return {
        "poisson_thr": poisson_thr, "forecast_milli": forecast, "od_flat": od_flat,
        "od_band_by_step": band_rows[:, 0], "demand_steps_per_step": draws_per_step,
        "trip_permille": trip_permille.ravel(), "trip_duration_steps": trip_steps.reshape(len(duration), -1),
        "attract": attract / attract.sum(),
    }


def validate_timed(lam, bands, od, distance, duration, count):
    if (lam.shape != (2, SLOTS_PER_DAY, count) or bands.shape != (2, SLOTS_PER_DAY) or
            od.ndim != 3 or not len(od) or od.shape[1:] != (count, count) or
            distance.shape != (count, count) or duration.ndim != 3 or
            not len(duration) or duration.shape[1:] != (count, count)):
        raise ValueError("Invalid timed World table dimensions")
    if (any(not np.isfinite(t).all() or (t < 0).any() for t in (lam, od, distance, duration)) or
            np.any(lam.sum(axis=(1, 2)) <= 0) or np.any(duration <= 0)):
        raise ValueError("Invalid timed World values")
    if (not np.issubdtype(bands.dtype, np.integer) or np.any((bands < 0) | (bands >= len(od))) or
            not np.allclose(od.sum(axis=2), 1, atol=1e-9, rtol=0)):
        raise ValueError("Invalid origin-destination bands or probability mass")


def load_world_model(path, fleet: FleetConfig = FleetConfig(), ops: OpsConfig = OpsConfig(),
                     city: CityConfig = CityConfig(), *, days: int = 1, step_seconds: int = 300,
                     scenario_seed: int = 1, start_weekday: int = 0, event_index: int = 0,
                     repeat_shifts: bool = True) -> World:
    """Build a World from a schema-3 world model file.

    `city` only supplies scenario-generation settings (demand levels, event
    probability, size and timing, forecast lookahead, Poisson truncation);
    its geography fields are ignored.
    """
    with np.load(path, allow_pickle=False) as data:
        src = {k: data[k] for k in data.files}
    if int(src.get("schema_version", -1)) != SCHEMA_VERSION:
        raise ValueError("Unsupported world model schema; expected 3")
    missing = [k for k in REQUIRED if k not in src]
    if missing:
        raise ValueError(f"World model is missing {missing}")
    if int(src["step_seconds"]) != SLOT_SECONDS:
        raise ValueError("World model demand must use 5-minute slots")
    cells = src["cells"].tolist()
    C = len(cells)
    if C < 2 or len(set(cells)) != C:
        raise ValueError("World model needs at least two distinct cells")
    if days < 1:
        raise ValueError("Simulation horizon must be positive")
    validate_timed(src["lam_base"], src["od_band_by_slot"], src["od"], src["trip_distance_m"],
                   src["trip_duration_s"], C)
    van_m, van_s = src["van_distance_m"], src["van_travel_s"]
    if van_m.shape != (C, C) or van_s.shape != (C, C) or (van_m < 0).any() or (van_s < 0).any():
        raise ValueError("Invalid van distance or travel-time matrix")
    in_centre = src["in_centre"].astype(bool)
    centre, depot, workshop = int(src["centre_cell"]), int(src["depot"]), int(src["workshop"])
    event_cells = src["event_cells"].astype(np.int64)
    if (in_centre.shape != (C,) or not len(event_cells) or not 0 <= event_index < len(event_cells)
            or any(not 0 <= i < C for i in (centre, depot, workshop, *event_cells))):
        raise ValueError("Invalid site indices")
    event_cell = int(event_cells[event_index])

    n_steps = days * 86400 // step_seconds
    tables = timed_tables(src["lam_base"], src["od_band_by_slot"], src["od"], src["trip_distance_m"],
                          src["trip_duration_s"], city=city, fleet=fleet, n_steps=n_steps,
                          step_seconds=step_seconds, start_weekday=start_weekday, event_cell=event_cell)
    attract = tables.pop("attract")
    shift_on, shift_start, shift_hours = shift_tables(ops, n_steps, step_seconds, repeat_shifts)
    ring = np.array([h3.grid_distance(cells[centre], c) for c in cells], dtype=np.int64)
    world = World(
        city=city, fleet=fleet, ops=ops, n_steps=n_steps, step_seconds=step_seconds,
        cells=cells, n_cells=C, ring=ring, in_centre=in_centre,
        depot=depot, workshop=workshop, event_cell=event_cell,
        dist_m=van_m.astype(np.int64).reshape(-1), travel_s=van_s.astype(np.int64).reshape(-1),
        fault_thr=fault_thresholds(fleet), shift_on=shift_on, shift_start=shift_start,
        shift_hours=shift_hours, scenario_seed=scenario_seed,
        cell_features=src.get("features"),
        feature_names=tuple(src["feature_names"].tolist()) if "feature_names" in src else (),
        event_cells=event_cells,
        source=json.loads(str(src["source_json"])) if "source_json" in src else None,
        **tables,
    )
    world.init = initial_fleet(world, attract)
    return world
