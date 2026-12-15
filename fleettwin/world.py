"""Synthetic city, precomputed tables and initial fleet state.

Both simulators (reference and batched) consume the same World object,
so any difference in results comes from the simulators themselves and
not from their inputs. The tables are built once, as CPU tensors.

All tables are integers: distances in metres, times in seconds, state of
charge in per mille, probabilities as thresholds on 32-bit uniforms. This
keeps the two implementations bit-identical on CPU and GPU.
"""

from dataclasses import dataclass, field
import math

import h3
import torch

from . import rng
from .config import CityConfig, FleetConfig, OpsConfig, STEP_SECONDS, N_STEPS

F64 = torch.float64

# Hourly share of daily demand (synthetic weekday profile, hours 0..23).
HOURLY_PROFILE = torch.tensor([
    0.2, 0.1, 0.1, 0.1, 0.1, 0.3, 0.8, 1.6, 2.0, 1.4, 1.0, 1.1,
    1.4, 1.3, 1.0, 1.0, 1.3, 1.8, 2.0, 1.6, 1.2, 1.0, 0.8, 0.5,
], dtype=F64)
HOURLY_PROFILE = HOURLY_PROFILE / HOURLY_PROFILE.sum()

OD_SCALE = 1 << 30  # destination uniforms live in [0, 2**30)


@dataclass
class World:
    city: CityConfig
    fleet: FleetConfig
    ops: OpsConfig
    n_steps: int
    step_seconds: int
    cells: list
    n_cells: int
    ring: torch.Tensor            # [C] ring distance from the centre cell
    in_centre: torch.Tensor       # [C] bool
    depot: int                    # depot and workshop cell (PLACEHOLDER: one cell)
    workshop: int
    event_cell: int
    dist_m: torch.Tensor          # [C*C] int64, operator road distance
    travel_s: torch.Tensor        # [C*C] int64, operator travel time
    trip_permille: torch.Tensor   # [C*C] int64, state-of-charge used by one rental
    od_flat: torch.Tensor         # [C*C] int64, offset cumulative OD thresholds
    poisson_thr: torch.Tensor     # [NV, T, C, KMAX] int64 thresholds on 32-bit uniforms
    forecast_milli: torch.Tensor  # [T, C] int64, expected requests over the lookahead x 1000
    fault_thr: tuple              # cumulative thresholds (incident, workshop, onsite)
    shift_on: torch.Tensor        # [T] bool, step starts inside a shift
    shift_start: torch.Tensor     # [T] bool, a shift starts at this step
    shift_hours: float
    init: dict = field(default_factory=dict)  # initial fleet state, int64 tensors [V]
    scenario_seed: int = 1
    od_band_by_step: torch.Tensor | None = None      # [T] int64 indices into a bank of flattened OD tables
    trip_duration_steps: torch.Tensor | None = None  # [C*C] or [Q, C*C] int64, equiprobable duration quantiles
    demand_steps_per_step: int = 1  # number of fine-grained demand draws per simulation step
    cell_features: torch.Tensor | None = None  # [C, F] descriptive cell attributes (not used by the engines)
    feature_names: tuple = ()
    event_cells: torch.Tensor | None = None    # [E] int64 candidate venues; event_cell is the active one
    source: dict | None = None                 # provenance of an externally built World model
    neighbours: torch.Tensor | None = None     # [6, C] int64: the cell one step away in each of the six H3
                                               # directions, or C when it is outside the grid (walk_rings)
    is_bonus: torch.Tensor | None = None       # [C] bool, cells inside a bonus zone (city-mapper `bonus_pct` > 0);
                                               # None when the world model carries no bonus zones
    vehicle_exponent: float | None = None      # per-vehicle demand (world model key `vehicle_exponent`): None = demand
                                               # per cell, the default; theta = a cell with n available vehicles gets
                                               # Poisson(lam * n**theta) requests, lam being the rate for one vehicle
    keep_thr: torch.Tensor | None = None       # [V+1] int64, keep_thr[n] = n**(theta-1) on 32-bit uniforms
    scenario_days: int = 0                     # >0: each demand variant is a real day, and scenario m is
                                               # day m % scenario_days of the window (no level/event variants)

    def check_relocation_targets(self, targets) -> None:
        """A plan may only ask for bonus-zone relocation when the world model carries bonus zones."""
        import torch as _t
        wants = (int(_t.as_tensor(targets).max()) == 2 if _t.as_tensor(targets).numel()
                 else False)
        if wants and self.is_bonus is None:
            raise ValueError("relocation_target 2 (bonus zone) needs a world model with bonus_pct > 0 "
                             "in at least one cell; this one has none")

    # Users caught by the vehicles of their cell (world model schema 4): a request finds one of the n available
    # vehicles with probability 1 - (1 - capture_q)**n. capture_q = 1 (schema 3, the default) is "served when
    # at least one vehicle is there", and then capture_thr is None and the engines skip the draw.
    capture_q: float = 1.0
    capture_thr: torch.Tensor | None = None    # [n_max + 1] int64 thresholds on 32-bit uniforms, by n

    def od_at_step(self, step: int) -> torch.Tensor:
        if self.od_band_by_step is None:
            return self.od_flat
        return self.od_flat[int(self.od_band_by_step[step])]

    @property
    def n_vehicles(self) -> int:
        return self.fleet.n_vehicles

    @property
    def n_variants(self) -> int:
        return self.poisson_thr.shape[0]

    def scenario_variants(self, scenario_ids) -> torch.Tensor:
        """Demand variant of each scenario id.

        Normally the variant is a demand level crossed with the evening event.
        With scenario_days the variants are real days instead, and the
        scenarios cycle through them, so every day gets the same number of
        scenarios however many are run.
        """
        m = torch.as_tensor(scenario_ids, dtype=torch.int64)
        if self.scenario_days:
            return m % self.scenario_days
        q_count = len(self.city.demand_levels)
        q = rng.counter_hash(self.scenario_seed, rng.LEVEL, m) % q_count
        e_thr = int(self.city.event_probability * rng.U32)
        e = (rng.counter_hash(self.scenario_seed, rng.EVENT, m) < e_thr).long()
        return e * q_count + q


def _haversine_km(lat1, lng1, lat2, lng2):
    r = 6371.0088
    p1, p2 = torch.deg2rad(lat1), torch.deg2rad(lat2)
    dphi = p2 - p1
    dlmb = torch.deg2rad(lng2 - lng1)
    a = torch.sin(dphi / 2) ** 2 + torch.cos(p1) * torch.cos(p2) * torch.sin(dlmb / 2) ** 2
    return 2 * r * torch.asin(torch.sqrt(a))


def _poisson_thresholds(lam, kmax):
    """Thresholds thr[..., k] = floor(CDF(k) * 2**32); count = sum_k(u >= thr_k)."""
    pmf = torch.exp(-lam)
    cdf = pmf.clone()
    out = torch.empty(lam.shape + (kmax,), dtype=torch.int64)
    out[..., 0] = torch.floor(cdf * rng.U32)
    for k in range(1, kmax):
        pmf = pmf * lam / k
        cdf = cdf + pmf
        out[..., k] = torch.floor(torch.clamp(cdf, max=1.0) * rng.U32)
    return out


def fault_thresholds(fleet: FleetConfig) -> tuple:
    """Cumulative per-rental fault thresholds on 32-bit uniforms (incident, workshop, onsite)."""
    t3 = int(fleet.p_fault_incident * rng.U32)
    t2 = t3 + int(fleet.p_fault_workshop * rng.U32)
    t1 = t2 + int(fleet.p_fault_onsite * rng.U32)
    return t3, t2, t1


def shift_tables(ops: OpsConfig, n_steps: int, step_seconds: int, repeat_shifts: bool,
                 start_weekday: int = 0):
    """Steps inside a shift, steps where a shift starts, and total shift hours.

    With ops.shift_weekdays the operator only works on those days of the week, counting day 0 of the
    horizon as start_weekday: a day of rest simply has no shift, so nobody swaps or relocates and the
    fleet runs down until the next working day. With None every day has a shift, as before.
    """
    steps_per_hour = 3600 // step_seconds
    shift_on = torch.zeros(n_steps, dtype=torch.bool)
    shift_start = torch.zeros(n_steps, dtype=torch.bool)
    shift_hours = 0.0
    day_offsets = range(0, n_steps, 24 * steps_per_hour) if repeat_shifts else (0,)
    for day_index, day_start in enumerate(day_offsets):
        if ops.shift_weekdays is not None and (start_weekday + day_index) % 7 not in tuple(ops.shift_weekdays):
            continue
        for start_h, dur_h in ops.shifts:
            s0 = day_start + int(start_h * steps_per_hour)
            s1 = day_start + int((start_h + dur_h) * steps_per_hour)
            if s0 < n_steps:
                shift_start[s0] = True
                shift_on[s0:min(s1, n_steps)] = True
                shift_hours += (min(s1, n_steps) - s0) / steps_per_hour
    return shift_on, shift_start, shift_hours


def check_world(w) -> None:
    """Raise ValueError if a World is not internally consistent.

    Four code paths build a World — the synthetic one here, `world_model.load_world_model`
    for schema 3 and 4 files, `scm.adapters.world.build_world` for schema 1 and 2 learned
    tables, and `ftrun.formato_b` for format B. They are not duplicates: they read different
    inputs. What they do share is the object they hand to the two engines, and until now
    nothing stated what that object has to look like. A reader that filled a field with the
    wrong shape would reach the engines unchallenged.

    This does not change a single number. It only refuses a World the engines could not use
    correctly anyway, and says which field is wrong.
    """
    bad = []
    def want(cond, msg):
        if not cond:
            bad.append(msg)

    n, s = w.n_cells, w.n_steps
    want(n == len(w.cells), f"n_cells {n} != len(cells) {len(w.cells)}")
    want(s > 0, f"n_steps must be positive, is {s}")
    want(w.step_seconds > 0, f"step_seconds must be positive, is {w.step_seconds}")

    for name in ("ring", "in_centre"):
        v = getattr(w, name)
        want(tuple(v.shape) == (n,), f"{name} has shape {tuple(v.shape)}, expected ({n},)")

    for name in ("depot", "workshop", "event_cell"):
        v = getattr(w, name)
        want(0 <= v < n, f"{name} is cell {v}, outside 0..{n - 1}")

    for name in ("dist_m", "travel_s", "trip_permille"):
        v = getattr(w, name)
        want(tuple(v.shape) == (n * n,), f"{name} has shape {tuple(v.shape)}, expected ({n * n},)")

    want(w.od_flat.shape[-1] == n * n,
         f"od_flat last axis is {w.od_flat.shape[-1]}, expected {n * n}")
    want(w.poisson_thr.shape[-2] == n,
         f"poisson_thr cell axis is {w.poisson_thr.shape[-2]}, expected {n}")
    want(tuple(w.forecast_milli.shape) == (s, n),
         f"forecast_milli has shape {tuple(w.forecast_milli.shape)}, expected ({s}, {n})")
    for name in ("shift_on", "shift_start"):
        v = getattr(w, name)
        want(tuple(v.shape) == (s,), f"{name} has shape {tuple(v.shape)}, expected ({s},)")
    want(len(w.fault_thr) == 3, f"fault_thr has {len(w.fault_thr)} entries, expected 3")

    # Optional fields: absent is fine, present and wrong is not.
    if w.neighbours is not None:
        want(w.neighbours.shape[-1] == n,
             f"neighbours cell axis is {w.neighbours.shape[-1]}, expected {n}")
    if w.is_bonus is not None:
        want(tuple(w.is_bonus.shape) == (n,),
             f"is_bonus has shape {tuple(w.is_bonus.shape)}, expected ({n},)")
    if w.cell_features is not None:
        want(w.cell_features.shape[0] == n,
             f"cell_features has {w.cell_features.shape[0]} rows, expected {n}")
        if w.feature_names is not None:
            want(len(w.feature_names) == w.cell_features.shape[1],
                 f"{len(w.feature_names)} feature names for "
                 f"{w.cell_features.shape[1]} feature columns")
    if w.od_band_by_step is not None:
        want(tuple(w.od_band_by_step.shape) == (s,),
             f"od_band_by_step has shape {tuple(w.od_band_by_step.shape)}, expected ({s},)")
    if w.trip_duration_steps is not None:
        want(w.trip_duration_steps.shape[-1] == n * n,
             f"trip_duration_steps last axis is {w.trip_duration_steps.shape[-1]}, "
             f"expected {n * n}")
    if w.event_cells is not None and len(w.event_cells):
        want(int(w.event_cells.max()) < n,
             f"event_cells names cell {int(w.event_cells.max())}, outside 0..{n - 1}")

    # Capture: the thresholds exist exactly when a share below 1 is asked for. Getting this
    # pair wrong means serving every user while believing you serve a share of them.
    q = w.capture_q
    if q is not None and q < 1.0:
        want(w.capture_thr is not None,
             f"capture_q is {q} but capture_thr is missing: every user would be served")
    elif w.capture_thr is not None:
        want(False, f"capture_thr is set but capture_q is {q}: thresholds would be ignored")

    if w.init is not None:
        lens = {k: len(v) for k, v in w.init.items()}
        want(len(set(lens.values())) <= 1,
             f"init arrays have different lengths: {lens}")

    if bad:
        raise ValueError("inconsistent World:\n" + "\n".join(f"  - {m}" for m in bad))


def build_world(city: CityConfig = CityConfig(), fleet: FleetConfig = FleetConfig(),
                ops: OpsConfig = OpsConfig(), n_steps: int | None = None,
                scenario_seed: int = 1, *, step_seconds: int = STEP_SECONDS,
                repeat_shifts: bool = False) -> World:
    if step_seconds not in (300, 900):
        raise ValueError("Simulation step must be 300 or 900 seconds")
    step_s = step_seconds
    if n_steps is None:
        n_steps = N_STEPS * STEP_SECONDS // step_s
    if n_steps < 1:
        raise ValueError("Simulation horizon must be positive")
    gen = torch.Generator().manual_seed(city.seed)

    # --- grid ---------------------------------------------------------------
    centre = h3.latlng_to_cell(city.centre_lat, city.centre_lng, city.h3_resolution)
    cells = sorted(h3.grid_disk(centre, city.radius_rings),
                   key=lambda c: (h3.grid_distance(centre, c), c))
    C = len(cells)
    index = {c: i for i, c in enumerate(cells)}
    ring = torch.tensor([h3.grid_distance(centre, c) for c in cells], dtype=torch.int64)
    in_centre = ring <= city.centre_rings
    latlng = torch.tensor([h3.cell_to_latlng(c) for c in cells], dtype=F64)

    straight_km = _haversine_km(latlng[:, None, 0], latlng[:, None, 1],
                                latlng[None, :, 0], latlng[None, :, 1])
    road_km = straight_km * city.detour_factor
    dist_m = torch.round(road_km * 1000).long()
    speed_ms = ops.van_speed_kmh / 3.6
    travel_s = torch.round(dist_m.double() / speed_ms).long()

    trip_km = road_km.clone()
    trip_km.fill_diagonal_(city.intra_cell_trip_km)
    trip_permille = torch.ceil(trip_km * fleet.consumption_permille_per_km).long()

    # --- special cells ------------------------------------------------------
    depot = int(torch.where(ring == min(city.depot_ring, city.radius_rings))[0][0])
    workshop = depot
    event_candidates = torch.where(ring == min(city.event_ring, city.radius_rings))[0]
    event_cell = int(event_candidates[torch.randint(len(event_candidates), (1,), generator=gen)])

    # --- demand attractiveness ----------------------------------------------
    attract = torch.exp(-ring.double() / city.demand_decay_rings)
    hot_pool = torch.where((ring >= 2) & (ring <= city.radius_rings - 1))[0]
    hotspots = hot_pool[torch.randperm(len(hot_pool), generator=gen)[:city.n_hotspots]]
    for hcell in hotspots.tolist():
        attract[hcell] += city.hotspot_weight * attract.max()
        for nb in h3.grid_ring(cells[hcell], 1):
            if nb in index:
                attract[index[nb]] += 0.5 * city.hotspot_weight * attract.max() / 6
    attract = attract / attract.sum()

    steps_per_hour = 3600 // step_s
    hours = (torch.arange(n_steps) // steps_per_hour) % 24
    lam_base = (city.daily_requests * HOURLY_PROFILE[hours] / steps_per_hour)[:, None] * attract[None, :]

    # --- demand variants: level x event ---------------------------------------
    levels = torch.tensor(city.demand_levels, dtype=F64)
    event_steps = torch.zeros(n_steps, dtype=torch.bool)
    e0 = int(city.event_start_hour * steps_per_hour)
    e1 = int((city.event_start_hour + city.event_duration_h) * steps_per_hour)
    event_steps[e0:min(e1, n_steps)] = True
    n_event_steps = max(int(event_steps.sum()), 1)
    event_lam = torch.zeros((n_steps, C), dtype=F64)
    event_lam[event_steps, event_cell] = city.event_extra_requests / n_event_steps
    lam_var = torch.cat([
        levels[:, None, None] * lam_base[None],                   # no event
        levels[:, None, None] * lam_base[None] + event_lam[None],  # event
    ])
    poisson_thr = _poisson_thresholds(lam_var, city.poisson_kmax)

    # Planner forecast: base level, no event knowledge.
    look = int(city.forecast_lookahead_h * steps_per_hour)
    idx = (torch.arange(n_steps)[:, None] + torch.arange(look)[None, :]) % n_steps
    forecast_milli = torch.round(1000 * lam_base[idx].sum(dim=1)).long()

    # --- origin-destination ---------------------------------------------------
    w = attract[None, :] * torch.exp(-trip_km / city.od_distance_scale_km)
    p = w / w.sum(dim=1, keepdim=True)
    cum = torch.floor(torch.cumsum(p, dim=1) * OD_SCALE).long()
    cum[:, -1] = OD_SCALE
    od_flat = (torch.arange(C)[:, None] * OD_SCALE + cum).reshape(-1)

    shift_on, shift_start, shift_hours = shift_tables(ops, n_steps, step_s, repeat_shifts)

    world = World(
        city=city, fleet=fleet, ops=ops, n_steps=n_steps, step_seconds=step_s,
        cells=cells, n_cells=C, ring=ring, in_centre=in_centre,
        depot=depot, workshop=workshop, event_cell=event_cell,
        dist_m=dist_m.reshape(-1), travel_s=travel_s.reshape(-1),
        trip_permille=trip_permille.reshape(-1), od_flat=od_flat,
        poisson_thr=poisson_thr, forecast_milli=forecast_milli,
        fault_thr=fault_thresholds(fleet), shift_on=shift_on, shift_start=shift_start,
        shift_hours=shift_hours, scenario_seed=scenario_seed,
        neighbours=neighbour_table(cells),
    )
    check_walk_rings(city)
    world.init = initial_fleet(world, attract)
    check_world(world)
    return world


# The six H3 directions in local (i, j) coordinates. Each direction is a translation of the grid, so a
# cell has at most one neighbour per direction and is the neighbour of at most one cell: the walk-rings
# matching can treat every direction as an independent, contention-free pass.
DIRECTIONS = ((1, 0), (1, 1), (0, 1), (-1, 0), (-1, -1), (0, -1))


def neighbour_table(cells: list) -> torch.Tensor:
    """[6, C] int64: for each direction and cell, the neighbouring cell's index, or C when none."""
    C = len(cells)
    origin = cells[0]
    ij = {h3.cell_to_local_ij(origin, c): i for i, c in enumerate(cells)}
    table = torch.full((len(DIRECTIONS), C), C, dtype=torch.int64)
    for k, (di, dj) in enumerate(DIRECTIONS):
        for (i, j), idx in ij.items():
            table[k, idx] = ij.get((i + di, j + dj), C)
    return table


WALK_DRAWS = 8   # per cell and step, at most this many unserved requests draw whether to walk
CAPTURE_DRAWS = 8   # per cell and step, at most this many requests draw whether they find a vehicle;
                    # any request beyond them finds one when the cell has a vehicle (as with capture_q = 1)


def capture_thresholds(q: float, n_max: int):
    """Thresholds on 32-bit uniforms for finding one of n = 0..n_max vehicles, 1 - (1 - q)**n, or None for
    q = 1 (no draw needed). Computed once in Python floats, so every device compares the same integers."""
    from . import rng
    q = float(q)
    if not 0.0 < q <= 1.0:
        raise ValueError("capture_q must be in (0, 1]")
    if q == 1.0:
        return None
    return torch.tensor([min(int((1.0 - (1.0 - q) ** n) * rng.U32), rng.U32) for n in range(n_max + 1)],
                        dtype=torch.int64)

KEEP_DRAWS = 4   # per vehicle and step, at most this many per-vehicle requests draw whether they are kept


def keep_thresholds(theta: float, n_vehicles: int) -> torch.Tensor:
    """[V+1] int64 thresholds on 32-bit uniforms: a per-vehicle request is kept with probability n**(theta-1),
    n = available vehicles in its cell (n >= 1; index 0 is never used). Each of the n vehicles draws
    Poisson(lam) requests, and thinning them by n**(theta-1) leaves Poisson(lam * n**theta) for the cell.
    Computed once on the CPU in float64, so both simulators compare against the same integers."""
    if not 0.0 < theta <= 1.0:
        raise ValueError("vehicle_exponent must be in (0, 1]")
    n = torch.arange(n_vehicles + 1, dtype=F64).clamp(min=1)
    return torch.floor(n ** (theta - 1.0) * rng.U32).long()


def check_start_cells(start_cells, n_plans: int, n_vehicles: int, n_cells: int):
    """Validate a per-candidate start layout: [plans, vehicles] of cell indices, one row per candidate.

    None keeps today's behaviour: every candidate starts from the world model's own fleet positions.
    Only the position changes; battery, faults, idle time and trips stay those of the world model, so
    two candidates differ by where their vehicles are and by nothing else.
    """
    if start_cells is None:
        return None
    sc = torch.as_tensor(start_cells, dtype=torch.int64)
    if sc.dim() == 1:
        sc = sc[None, :]
    if sc.shape != (n_plans, n_vehicles):
        raise ValueError(f"start_cells must have shape [{n_plans}, {n_vehicles}] (one start cell per "
                         f"candidate and vehicle), got {list(sc.shape)}")
    if n_vehicles and (int(sc.min()) < 0 or int(sc.max()) >= n_cells):
        raise ValueError(f"start_cells must be cell indices in 0..{n_cells - 1}")
    return sc.contiguous()


def check_walk_rings(city: CityConfig) -> None:
    if city.walk_rings not in (0, 1):
        raise ValueError("walk_rings must be 0 (same cell) or 1 (neighbouring cells)")
    if not 0.0 <= city.walk_probability <= 1.0:
        raise ValueError("walk_probability must be between 0 and 1")


def walk_threshold(city: CityConfig):
    """Uniform-draw threshold for walking, or None when everyone walks (no draw needed)."""
    from . import rng
    if city.walk_probability >= 1.0:
        return None
    return int(round(city.walk_probability * rng.U32))


def allocate_vehicles(weights: torch.Tensor, n: int) -> torch.Tensor:
    """Cells of n vehicles spread in proportion to weights, without randomness.

    Largest-remainder rounding: each cell gets floor(n * share) vehicles, and the vehicles left
    go to the cells with the largest fractional parts (ties to the lower cell index).
    """
    share = weights.double() / weights.double().sum()
    exact = share * n
    count = torch.floor(exact).long()
    left = n - int(count.sum())
    if left:
        order = sorted(range(len(weights)), key=lambda c: (-(float(exact[c]) - int(count[c])), c))
        count[torch.tensor(order[:left])] += 1
    return torch.repeat_interleave(torch.arange(len(weights)), count)


def initial_fleet(world: World, attract: torch.Tensor, cell_weights: torch.Tensor | None = None) -> dict:
    """Known fleet state at planning time (same for every plan and scenario).

    Vehicles are placed in proportion to cell_weights when given (for example the observed mean
    number of rentable vehicles per cell at the start of the horizon), otherwise drawn half from
    the demand attraction and half uniformly over the cells.
    """
    f = world.fleet
    gen = torch.Generator().manual_seed(f.seed)
    V, C = f.n_vehicles, world.n_cells
    if cell_weights is not None:
        cell = allocate_vehicles(cell_weights, V)
    else:
        placement = 0.5 * attract + 0.5 / C
        cell = torch.multinomial(placement, V, replacement=True, generator=gen)
    soc = torch.randint(f.initial_soc_min, f.initial_soc_max + 1, (V,), generator=gen)
    max_idle = int(f.initial_idle_hours_max * 3600 / world.step_seconds)
    idle = torch.randint(0, max_idle + 1, (V,), generator=gen)
    fault = torch.zeros(V, dtype=torch.int64)
    n1, n2, n3 = f.initial_onsite_faults, f.initial_workshop_faults, f.initial_incidents
    chosen = torch.randperm(V, generator=gen)[:n1 + n2 + n3]
    fault[chosen[:n1]] = 1
    fault[chosen[n1:n1 + n2]] = 2
    fault[chosen[n1 + n2:n1 + n2 + n3]] = 3
    busy = torch.zeros(V, dtype=torch.int64)
    return {"cell": cell, "soc": soc, "idle": idle, "fault": fault, "busy": busy}
