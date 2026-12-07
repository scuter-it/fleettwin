"""Batched PyTorch simulator: K plans x M scenarios in one tensor program.

Every state tensor has shape [B, V] with B = K * M (plan-major:
b = k * M + m). The semantics match sim_reference.py exactly; the
equivalence test checks every KPI and the final state.

One simulation step is one call of `step`. Three modes run the same step:

- "early": the v0.1 loop. Inside shifts the operator-jobs loop stops as soon
  as no row has a job left, which needs a host check every iteration.
- "masked": the operator-jobs loop always runs max_jobs_per_step iterations.
  Rows without a job are left unchanged, so results are identical; there is
  no host check, at the cost of some extra work.
- "graph" (CUDA only): the masked step is captured once as a CUDA graph per
  step kind (shift start, shift on, OD band) and replayed for every step.
  The step index lives in a device tensor that advances before each replay,
  so random numbers and time-dependent tables follow the step, and the
  state is updated in place so it carries forward.
"""

from contextlib import contextmanager
from dataclasses import dataclass

import torch

from . import rng
from .sim_reference import KPI_NAMES
from .world import CAPTURE_DRAWS, KEEP_DRAWS, OD_SCALE, WALK_DRAWS, World, check_start_cells, walk_threshold

INF = 1 << 62
MODES = ("early", "masked", "graph")


@contextmanager
def nvtx(name: str, enabled: bool):
    if enabled:
        torch.cuda.nvtx.range_push(name)
    try:
        yield
    finally:
        if enabled:
            torch.cuda.nvtx.range_pop()


class DeviceTables:
    """World tables moved once to the target device."""

    def __init__(self, world: World, device):
        t = lambda a, dt=torch.int64: a.to(device=device, dtype=dt).contiguous()
        self.dist = t(world.dist_m)
        self.trav = t(world.travel_s)
        self.trip = t(world.trip_permille)
        self.od = t(world.od_flat)
        self.trip_steps = None if world.trip_duration_steps is None else t(world.trip_duration_steps)
        self.pthr = t(world.poisson_thr)
        self.fc = t(world.forecast_milli)
        self.in_centre = t(world.in_centre, torch.bool)
        self.is_bonus = None if world.is_bonus is None else t(world.is_bonus, torch.bool)
        self.nb = None if world.neighbours is None else t(world.neighbours)
        self.keep_thr = None if world.keep_thr is None else t(world.keep_thr)
        self.capture_thr = None if world.capture_thr is None else t(world.capture_thr)
        self.init = {k: t(v) for k, v in world.init.items()}


def simulate_batched(world: World, plans: dict, scenario_ids, device="cpu",
                     chunk_scenarios: int | None = None, tables: DeviceTables | None = None,
                     *, track_spatial: bool = False, mode: str = "early", start_cells=None) -> dict:
    """Simulate every plan in `plans` (from plan_arrays) under every scenario id.

    Returns KPI tensors of shape [K, M] (int64, on the CPU). Scenarios can be processed
    in chunks to bound memory; chunks are independent, which is also how the
    work will be split across GPUs. track_spatial also returns lost requests
    by elapsed hour and cell as a [K, M, H, C] int64 tensor. mode is one of
    MODES (see the module docstring); every mode gives identical results.
    """
    world.check_relocation_targets(plans["target"])
    scenario_ids = torch.as_tensor(scenario_ids, dtype=torch.int64)
    device = torch.device(device)
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if mode == "graph" and device.type != "cuda":
        raise ValueError('mode="graph" needs a CUDA device')
    tables = tables or DeviceTables(world, device)
    start_cells = check_start_cells(start_cells, len(plans["mand"]), world.n_vehicles, world.n_cells)
    chunk = chunk_scenarios or len(scenario_ids)
    parts = []
    for i in range(0, len(scenario_ids), chunk):
        parts.append(_simulate_chunk(world, plans, scenario_ids[i:i + chunk], device, tables,
                                     track_spatial, mode, start_cells))
    kpi = {n: torch.cat([p["kpi"][n] for p in parts], dim=1) for n in KPI_NAMES}
    state = {n: torch.cat([p["state"][n] for p in parts], dim=1) for n in parts[0]["state"]}
    output = {"kpi": kpi, "state": state}
    if track_spatial:
        output["lost_by_hour_cell"] = torch.cat([p["lost_by_hour_cell"] for p in parts], dim=1)
    return output


@dataclass(frozen=True)
class StepKind:
    """What changes the code path of a step: shift start, shift on, OD band (-1 = single table)."""
    shift_start: bool
    shift_on: bool
    band: int


def step_kinds(world: World) -> list:
    bands = (world.od_band_by_step.tolist() if world.od_band_by_step is not None
             else [-1] * world.n_steps)
    return [StepKind(bool(world.shift_start[t]), bool(world.shift_on[t]), int(bands[t]))
            for t in range(world.n_steps)]


def _row(table, t):
    """table[t] for a Python int or a 0-d device tensor, without a host sync."""
    return table[t] if isinstance(t, int) else table.index_select(0, t.reshape(1))[0]


def _simulate_chunk(world, plans, scen, device, tb: DeviceTables, track_spatial: bool,
                    mode: str = "early", start_cells=None) -> dict:
    C, V, T, S = world.n_cells, world.n_vehicles, world.n_steps, world.step_seconds
    ops, fl = world.ops, world.fleet
    K, M = len(plans["mand"]), len(scen)
    B = K * M
    i64 = dict(dtype=torch.int64, device=device)
    use_nvtx = device.type == "cuda"
    seed = world.scenario_seed
    t3, t2, t1 = world.fault_thr
    workshop_steps = int(round(ops.workshop_repair_hours * 3600 / S))
    min_rent = fl.min_rentable_permille

    # Per-row plan parameters, [B, 1] for broadcasting over vehicles.
    P = {n: torch.as_tensor(a, **i64).repeat_interleave(M)[:, None] for n, a in plans.items()}
    m_t = torch.as_tensor(scen, **i64)[:, None]                        # [M, 1]
    variant = torch.as_tensor(world.scenario_variants(scen), **i64)   # [M]

    vidx = torch.arange(V, **i64)[None, :]
    cidx = torch.arange(C, **i64)[None, :]

    def rep(x):  # [M, ...] scenario-level tensor -> [B, ...]
        return x.repeat(K, *([1] * (x.dim() - 1)))

    def at(table, a, b):  # table lookup on flattened [C*C]
        return table[a * C + b]

    def pick(x, idx):  # x[b, idx[b]]
        return x.gather(1, idx[:, None]).squeeze(1)

    timed = tb.trip_steps is not None
    draws_per_step = world.demand_steps_per_step
    substeps = torch.arange(draws_per_step, **i64)
    arange_v = torch.arange(V, **i64).repeat(B, 1)
    walk_thr = walk_threshold(world.city)
    walk_draws = torch.arange(WALK_DRAWS, **i64)
    keep_draws = torch.arange(KEEP_DRAWS, **i64)
    variant_b = variant.repeat(K)                                       # [B]
    capture_draws = torch.arange(CAPTURE_DRAWS, **i64)

    # State carried from step to step. step() rebinds the entries of this dict.
    s = {
        # One layout per candidate when start_cells is given: row b = k * M + m, so the K rows of
        # start_cells repeat M times each, exactly like the plan parameters above.
        "cell": (tb.init["cell"][None, :].repeat(B, 1) if start_cells is None
                 else start_cells.to(device).repeat_interleave(M, dim=0)),
        "soc": tb.init["soc"][None, :].repeat(B, 1),
        "idle": tb.init["idle"][None, :].repeat(B, 1),
        "fault": tb.init["fault"][None, :].repeat(B, 1),
        "busy": tb.init["busy"][None, :].repeat(B, 1),
        "op_cell": torch.full((B,), world.depot, **i64),
        "op_free": torch.zeros(B, **i64),
        "batteries": torch.full((B,), ops.battery_capacity, **i64),
        # Vehicles relocated in the shift under way, per row: the cap P["max_rel"] applies to it.
        "rel_done": torch.zeros(B, **i64),
    }
    if timed:
        s["trip_destination"] = torch.full_like(s["cell"], -1)
    # Accumulators, only ever updated in place.
    k = {n: torch.zeros(B, **i64) for n in KPI_NAMES}
    lost_by_hour = (torch.zeros(B, (T * S + 3599) // 3600, C, **i64)
                    if track_spatial else None)

    def step(s, t, kind: StepKind, early_exit: bool, nvtx_on: bool):
        """Advance the state in s by one step. t is a Python int or a 0-d int64 device tensor."""
        cell, soc, idle, fault, busy = s["cell"], s["soc"], s["idle"], s["fault"], s["busy"]
        op_cell, op_free, batteries = s["op_cell"], s["op_free"], s["batteries"]
        rel_done = s["rel_done"]
        trip_destination = s.get("trip_destination")
        step_start, step_end = t * S, (t + 1) * S
        label = t if isinstance(t, int) else "graph"  # never format a device tensor
        if timed:
            arrived = (trip_destination >= 0) & (busy <= t)
            cell = torch.where(arrived, trip_destination, cell)
            trip_destination = torch.where(arrived, -1, trip_destination)
            idle = torch.where(arrived, 0, idle)
        if kind.shift_start:
            op_cell.fill_(world.depot)
            batteries.fill_(ops.battery_capacity)
            rel_done.fill_(0)
            op_free = torch.clamp(op_free, min=step_start)

        # ---------------- field operations ----------------
        if kind.shift_on:
            with nvtx(f"ops_t{label}", nvtx_on):
                fc_t = _row(tb.fc, t)
                for _ in range(ops.max_jobs_per_step):
                    active = op_free < step_end
                    if early_exit and not bool(active.any()):
                        break
                    start = torch.clamp(op_free, min=step_start)
                    free = busy <= t
                    d_op = at(tb.dist, op_cell[:, None], cell)
                    below_mand = soc < P["mand"]
                    c0 = free & (fault == 3)
                    c1 = free & (fault == 0) & below_mand
                    c2 = free & (fault == 1)
                    c3 = (free & (fault == 0) & ~below_mand & (idle >= P["idle"])
                          & ~tb.in_centre[cell] & (rel_done[:, None] < P["max_rel"]))
                    cls = torch.full_like(cell, 4)
                    cls = torch.where(c3, 3, cls)
                    cls = torch.where(c2, 2, cls)
                    cls = torch.where(c1, 1, cls)
                    cls = torch.where(c0, 0, cls)
                    key = torch.where(cls < 4, (cls * P["pen"] + d_op) * V + vidx, INF)
                    best, p = key.min(dim=1)
                    has_job = active & (best < INF)
                    op_free = torch.where(active & ~has_job, step_end, op_free)

                    p_cls = pick(cls, p)
                    p_cell = pick(cell, p)
                    is_inc = has_job & (p_cls == 0)
                    is_rel = has_job & (p_cls == 3)
                    is_reload = has_job & (p_cls == 1) & (batteries == 0)
                    is_swap = has_job & (p_cls == 1) & (batteries > 0)
                    is_rep = has_job & (p_cls == 2)
                    is_pick = is_inc | is_rel
                    d_p = at(tb.dist, p_cell[:, None], cell)
                    is_p = vidx == p[:, None]

                    # Partner for the two-slot van.
                    # Room for two relocated vehicles, not just one: otherwise the van goes alone.
                    room2 = rel_done[:, None] + 2 <= P["max_rel"]
                    elig_q = (torch.where(is_inc[:, None], free & (fault >= 2), c3 & room2) & ~is_p
                              & (d_p <= P["pair_r"]) & is_pick[:, None])
                    key_q = torch.where(elig_q, d_p * V + vidx, INF)
                    best_q, q = key_q.min(dim=1)
                    has_q = is_pick & (best_q < INF)
                    q_cell = pick(cell, q)

                    # Relocation target from current availability.
                    avail = ((fault == 0) | (fault == 2)) & (soc >= min_rent) & free
                    counts = torch.zeros(B, C + 1, **i64).scatter_add_(
                        1, torch.where(avail, cell, C), torch.ones_like(cell))[:, :C]
                    key_c = torch.where(tb.in_centre[None, :], counts * C + cidx, INF)
                    key_d = (10**9 - (fc_t[None, :] - 1000 * counts)) * C + cidx
                    target = torch.where(P["target"][:, 0] == 0, key_c.argmin(1), key_d.argmin(1))
                    if tb.is_bonus is not None:
                        key_b = torch.where(tb.is_bonus[None, :], counts * C + cidx, INF)
                        target = torch.where(P["target"][:, 0] == 2, key_b.argmin(1), target)
                    drop = torch.where(is_inc, world.workshop, target)
                    last = torch.where(has_q, q_cell, p_cell)
                    hq = has_q.long()

                    dur_pick = (at(tb.trav, op_cell, p_cell) + ops.pickup_seconds
                                + hq * (at(tb.trav, p_cell, q_cell) + ops.pickup_seconds)
                                + at(tb.trav, last, drop) + ops.drop_seconds * (1 + hq))
                    m_pick = (at(tb.dist, op_cell, p_cell) + hq * at(tb.dist, p_cell, q_cell)
                              + at(tb.dist, last, drop))

                    # Battery swap with opportunistic neighbours.
                    elig_s = (free & (fault == 0) & (soc < P["opp"]) & (d_p <= P["opp_r"])
                              & is_swap[:, None])
                    key_s = torch.where(elig_s, torch.where(is_p, -1, d_p * V + vidx), INF)
                    order = torch.sort(key_s, dim=1).indices
                    rank = torch.empty_like(order).scatter_(1, order, arange_v)
                    sel = elig_s & (rank < batteries[:, None])
                    n_sel = sel.sum(1)
                    tr_p = at(tb.trav, p_cell[:, None], cell)
                    dur_swap = (at(tb.trav, op_cell, p_cell) + torch.where(sel, tr_p, 0).sum(1)
                                + ops.swap_seconds * n_sel)
                    m_swap = at(tb.dist, op_cell, p_cell) + torch.where(sel, d_p, 0).sum(1)

                    dur_reload = at(tb.trav, op_cell, world.depot) + ops.reload_seconds
                    m_reload = at(tb.dist, op_cell, world.depot)
                    dur_rep = at(tb.trav, op_cell, p_cell) + ops.repair_onsite_seconds
                    m_rep = at(tb.dist, op_cell, p_cell)

                    zero = torch.zeros_like(op_free)
                    dur = torch.where(is_pick, dur_pick, torch.where(is_swap, dur_swap,
                          torch.where(is_reload, dur_reload, torch.where(is_rep, dur_rep, zero))))
                    meters = torch.where(is_pick, m_pick, torch.where(is_swap, m_swap,
                             torch.where(is_reload, m_reload, torch.where(is_rep, m_rep, zero))))
                    end = start + dur
                    end_step = ((end + S - 1) // S)[:, None]

                    # Effects on vehicles.
                    moved = is_pick[:, None] & (is_p | (has_q[:, None] & (vidx == q[:, None])))
                    cell = torch.where(moved, drop[:, None], cell)
                    idle = torch.where(moved, 0, idle)
                    fault = torch.where(moved & is_inc[:, None], 0, fault)
                    busy = torch.where(moved, torch.where(is_inc[:, None],
                                                          end_step + workshop_steps, end_step), busy)
                    soc = torch.where(sel, 1000, soc)
                    busy = torch.where(sel, end_step, busy)
                    rep_v = is_rep[:, None] & is_p
                    fault = torch.where(rep_v, 0, fault)
                    busy = torch.where(rep_v, end_step, busy)

                    # Effects on the operator.
                    batteries = torch.where(is_swap, batteries - n_sel, batteries)
                    batteries = torch.where(is_reload, ops.battery_capacity, batteries)
                    op_cell = torch.where(is_pick, drop, torch.where(is_swap | is_rep, p_cell,
                              torch.where(is_reload, world.depot, op_cell)))
                    op_free = torch.where(has_job, end, op_free)

                    n_moved = 1 + hq
                    k["recovered"] += torch.where(is_inc, n_moved, 0)
                    k["relocated"] += torch.where(is_rel, n_moved, 0)
                    rel_done = rel_done + torch.where(is_rel, n_moved, 0)
                    k["reloads"] += is_reload.long()
                    k["swaps"] += torch.where(is_swap, n_sel, 0)
                    k["repairs"] += is_rep.long()
                    k["jobs"] += has_job.long()
                    k["op_m"] += torch.where(has_job, meters, 0)

        # ---------------- rentals ----------------
        with nvtx(f"rent_t{label}", nvtx_on):
            avail = ((fault == 0) | (fault == 2)) & (soc >= min_rent) & (busy <= t)
            # In service = rentable now or on a ride (the turnover denominator).
            in_service = (avail | (trip_destination >= 0)) if timed else avail
            demand_steps = t * draws_per_step + substeps
            if tb.keep_thr is None:
                u = rng.counter_hash(seed, rng.DEMAND, m_t[:, None], demand_steps[:, None], cidx)
                thr = tb.pthr[variant[:, None], demand_steps]
                demand = rep((u[..., None] >= thr).sum((1, 3)))             # [B, C]
            else:
                # Demand per vehicle (sim_reference.vehicle_demand): each available vehicle draws its cell's
                # Poisson requests, kept with probability n**(theta-1), n = available vehicles in the cell.
                uv = rep(rng.counter_hash(seed, rng.DEMAND_VEHICLE, m_t[:, None], demand_steps[:, None], vidx))
                thr = tb.pthr[variant_b[:, None, None], demand_steps[None, :, None], cell[:, None, :]]  # [B, D, V, K]
                draws = torch.where(avail, (uv[..., None] >= thr).sum((1, 3)), 0)          # [B, V]
                uk = rep(rng.counter_hash(seed, rng.KEEP, m_t[:, None],
                                          (t * KEEP_DRAWS + keep_draws)[:, None], vidx))   # [B, J, V]
                n = torch.zeros(B, C + 1, **i64).scatter_add_(1, torch.where(avail, cell, C),
                                                              torch.ones_like(cell))
                kthr = tb.keep_thr[n.gather(1, cell)]                                       # [B, V]
                kept = ((uk < kthr[:, None, :]) & (keep_draws[None, :, None] < draws[:, None, :])).sum(1)
                demand = torch.zeros(B, C, **i64).scatter_add_(1, cell, kept)
            def match(avail_now, demand_now):
                cellkey = torch.where(avail_now, cell, C)
                key = cellkey * (1001 * V) + (1000 - soc) * V + vidx
                skey, order = torch.sort(key, dim=1)
                scell = skey // (1001 * V)
                is_start = torch.ones_like(scell, dtype=torch.bool)
                is_start[:, 1:] = scell[:, 1:] != scell[:, :-1]
                seg_start = torch.cummax(torch.where(is_start, arange_v, 0), dim=1).values
                rank = torch.empty_like(order).scatter_(1, order, arange_v - seg_start)
                demand_ext = torch.cat([demand_now, torch.zeros(B, 1, **i64)], dim=1)
                return avail_now & (rank < demand_ext.gather(1, cellkey))

            found = demand
            if tb.capture_thr is not None:
                # Each request finds one of the n available vehicles of its cell with probability
                # 1 - (1 - capture_q)**n (see sim_reference); those who find none walk or are lost.
                n_av = torch.zeros_like(demand).scatter_add_(1, cell, avail.long())
                thr_c = tb.capture_thr[torch.clamp(n_av, max=tb.capture_thr.shape[0] - 1)]       # [B, C]
                capture_steps = t * CAPTURE_DRAWS + capture_draws
                uc = rep(rng.counter_hash(seed, rng.CAPTURE, m_t[:, None], capture_steps[:, None], cidx))  # [B, K, C]
                found = demand - ((uc >= thr_c[:, None, :])
                                  & (capture_draws[None, :, None] < demand[:, None, :])).sum(1)
            rented = match(avail, found)
            rest = demand - torch.zeros_like(demand).scatter_add_(1, cell, rented.long())
            if world.city.walk_rings >= 1:
                # Unserved requests try the six neighbouring cells, one direction per pass
                # (a translation of the grid: no two cells compete for the same neighbour).
                walk = rest
                if walk_thr is not None:
                    walk_steps = t * WALK_DRAWS + walk_draws
                    uw = rep(rng.counter_hash(seed, rng.WALK, m_t[:, None], walk_steps[:, None], cidx))  # [B, K, C]
                    walk = ((uw < walk_thr) & (walk_draws[None, :, None] < rest[:, None, :])).sum(1)
                for k_dir in range(tb.nb.shape[0]):
                    nb = tb.nb[k_dir][None, :].expand(B, C)              # [B, C], C = no neighbour
                    shifted = torch.zeros(B, C + 1, **i64).scatter_add_(1, nb, walk)
                    more = match(avail & ~rented, shifted[:, :C])
                    served_nb = torch.zeros(B, C + 1, **i64).scatter_add_(1, cell, more.long())
                    served_here = served_nb.gather(1, nb)
                    walk = walk - served_here
                    rest = rest - served_here
                    rented = rented | more

            if track_spatial:
                if isinstance(t, int):
                    lost_by_hour[:, step_start // 3600] += rest
                else:
                    lost_by_hour.index_add_(1, (step_start // 3600).reshape(1), rest[:, None, :])

            u_dest = rep(rng.counter_hash(seed, rng.DEST, m_t, t * draws_per_step, vidx) >> 2)
            od = tb.od if kind.band < 0 else tb.od[kind.band]
            dest = torch.searchsorted(od, cell * OD_SCALE + u_dest, right=True) - cell * C
            cons = at(tb.trip, cell, dest)
            uf = rep(rng.counter_hash(seed, rng.FAULT, m_t, t * draws_per_step, vidx))
            lvl = torch.where(uf < t3, 3, torch.where(uf < t2, 2, torch.where(uf < t1, 1, 0)))

            soc = torch.where(rented, torch.clamp(soc - cons, min=0), soc)
            fault = torch.where(rented & (lvl > fault), lvl, fault)
            if timed:
                if tb.trip_steps.ndim == 1:
                    duration = at(tb.trip_steps, cell, dest)
                else:
                    draw = rep(rng.counter_hash(seed, rng.DURATION, m_t, t * draws_per_step, vidx))
                    quantile = draw * tb.trip_steps.shape[0] // rng.U32
                    duration = tb.trip_steps[quantile, cell * C + dest]
                busy = torch.where(rented, t + duration, busy)
                trip_destination = torch.where(rented, dest, trip_destination)
                idle = torch.where(trip_destination >= 0, 0, idle + 1)
            else:
                cell = torch.where(rented, dest, cell)
                idle = torch.where(rented, 0, idle + 1)

            req = demand.sum(1)
            served = rented.sum(1)
            k["requests"] += req
            k["served"] += served
            k["lost"] += req - served
            k["low_battery_steps"] += (soc < min_rent).sum(1)
            k["in_service_steps"] += in_service.sum(1)

        s.update(cell=cell, soc=soc, idle=idle, fault=fault, busy=busy,
                 op_cell=op_cell, op_free=op_free, batteries=batteries, rel_done=rel_done)
        if timed:
            s["trip_destination"] = trip_destination

    kinds = step_kinds(world)
    if mode == "graph":
        accumulators = list(k.values()) + ([lost_by_hour] if track_spatial else [])
        _replay_graphs(step, s, accumulators, kinds, device, use_nvtx)
    else:
        for t in range(T):
            step(s, t, kinds[t], early_exit=(mode == "early"), nvtx_on=use_nvtx)

    to_cpu = lambda x: x.reshape(K, M, *x.shape[1:]).cpu()
    state = {n: s[n] for n in ("cell", "soc", "idle", "fault", "busy")}
    if timed:
        state["trip_destination"] = s["trip_destination"]
    output = {"kpi": {n: to_cpu(v) for n, v in k.items()},
              "state": {n: to_cpu(v) for n, v in state.items()}}
    if track_spatial:
        output["lost_by_hour_cell"] = to_cpu(lost_by_hour)
    return output


def _replay_graphs(step, s: dict, accumulators: list, kinds: list, device, use_nvtx: bool):
    """Run every step by replaying one CUDA graph per step kind.

    The tensors in s become static buffers: each captured step writes its new state
    back into them, so the state carries forward from one replay to the next. The
    step index is a 0-d device tensor filled before each replay, so random numbers
    and time-dependent tables advance with it. Capture needs a warm-up run, which
    changes the buffers; they are restored before the first real step.
    """
    t_dev = torch.zeros((), dtype=torch.int64, device=device)
    saved = [v.clone() for v in s.values()] + [a.clone() for a in accumulators]

    def captured_step(kind):
        work = dict(s)
        step(work, t_dev, kind, early_exit=False, nvtx_on=False)
        for n, v in s.items():
            v.copy_(work[n])

    unique = list(dict.fromkeys(kinds))
    side = torch.cuda.Stream(device)
    side.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side):
        for kind in unique:
            captured_step(kind)
    torch.cuda.current_stream(device).wait_stream(side)

    # One memory pool for every graph: they never run concurrently, and each one copies
    # its results into the state buffers (outside the pool) before it ends.
    graphs, pool = {}, torch.cuda.graph_pool_handle()
    for kind in unique:
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=pool):
            captured_step(kind)
        graphs[kind] = g

    for v, init in zip(list(s.values()) + accumulators, saved):
        v.copy_(init)
    for t, kind in enumerate(kinds):
        t_dev.fill_(t)
        with nvtx(f"step_t{t}", use_nvtx):
            graphs[kind].replay()
