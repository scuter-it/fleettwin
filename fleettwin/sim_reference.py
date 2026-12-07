"""Reference simulator: one plan, one scenario, readable control flow.

This is the ground truth. The batched simulator must reproduce its KPIs
and final state exactly for the same (plan, scenario) pair.

Vehicle state (int64, per vehicle):
  cell   H3 cell index
  soc    state of charge, per mille (0..1000)
  idle   steps since the last rental
  fault  0 none, 1 on-site repair, 2 non-urgent workshop, 3 incident
  busy   first step at which the vehicle is free again

Each step: (1) arrivals, (2) field operations if a shift is on, (3) rentals.
"""

import torch

from . import rng
from .world import CAPTURE_DRAWS, KEEP_DRAWS, OD_SCALE, WALK_DRAWS, World, check_start_cells, walk_threshold

INF = 1 << 62
KPI_NAMES = ("requests", "served", "lost", "swaps", "repairs", "relocated", "recovered",
             "reloads", "jobs", "op_m", "low_battery_steps", "in_service_steps")


def _key_unique(values, V, vidx):
    return values * V + vidx


def _match(avail, demand, cell, soc, V, C, vidx):
    """Which available vehicles are rented: per cell, the most-charged first, up to the cell's demand."""
    cellkey = torch.where(avail, cell, C)
    key = cellkey * (1001 * V) + (1000 - soc) * V + vidx
    order = torch.argsort(key, stable=True)
    scell = cellkey[order]
    is_start = torch.ones(V, dtype=torch.bool)
    is_start[1:] = scell[1:] != scell[:-1]
    pos = torch.arange(V)
    seg_start = torch.cummax(torch.where(is_start, pos, 0), dim=0).values
    rank = torch.empty(V, dtype=torch.int64)
    rank[order] = pos - seg_start
    demand_ext = torch.cat([demand, torch.zeros(1, dtype=torch.int64)])
    return avail & (rank < demand_ext[cellkey])


def vehicle_demand(world: World, m: int, t: int, variant: int, avail, cell):
    """Requests per cell [C] when the world model gives demand per vehicle (`vehicle_exponent` theta).

    Each available vehicle draws Poisson(lam[its cell]) requests with the cell's thresholds; each request is
    kept with probability n**(theta-1), n = available vehicles in the cell. The kept requests of a cell are
    Poisson(lam * n**theta): rides grow with the vehicles present, less than in proportion when theta < 1.
    At most KEEP_DRAWS requests per vehicle and step draw (more than that has probability ~0).
    """
    C, V = world.n_cells, len(cell)
    vidx = torch.arange(V)
    steps = t * world.demand_steps_per_step + torch.arange(world.demand_steps_per_step)    # [D]
    u = rng.counter_hash(world.scenario_seed, rng.DEMAND_VEHICLE, m, steps[:, None], vidx)  # [D, V]
    thr = world.poisson_thr[variant, steps][:, cell]                                       # [D, V, K]
    draws = torch.where(avail, (u[..., None] >= thr).sum(dim=(0, 2)), 0)                   # [V]
    j = torch.arange(KEEP_DRAWS)[:, None]
    uk = rng.counter_hash(world.scenario_seed, rng.KEEP, m, t * KEEP_DRAWS + j, vidx)      # [J, V]
    n = torch.bincount(cell[avail], minlength=C)
    kept = ((uk < world.keep_thr[n[cell]]) & (j < draws)).sum(dim=0)                       # [V]
    return torch.zeros(C, dtype=torch.int64).index_add_(0, cell, kept)


def simulate_reference(world: World, plan: dict, m: int, start_cells=None) -> dict:
    """Simulate plan (dict of scalar parameters) under scenario id m.

    start_cells (optional) is this candidate's layout: one start cell per vehicle, [V] or [1, V].
    """
    plan = {n: int(v) for n, v in plan.items()}
    world.check_relocation_targets(torch.tensor([plan["target"]]))
    sc = check_start_cells(start_cells, 1, world.n_vehicles, world.n_cells)
    C, V, T, S = world.n_cells, world.n_vehicles, world.n_steps, world.step_seconds
    ops, fl = world.ops, world.fleet
    dist, trav = world.dist_m, world.travel_s
    in_centre = world.in_centre
    variant = int(world.scenario_variants([m])[0])
    workshop_steps = int(round(ops.workshop_repair_hours * 3600 / S))
    min_rent = fl.min_rentable_permille
    t3, t2, t1 = world.fault_thr

    cell = world.init["cell"].clone() if sc is None else sc[0].clone()
    soc = world.init["soc"].clone()
    idle = world.init["idle"].clone()
    fault = world.init["fault"].clone()
    busy = world.init["busy"].clone()
    timed = world.trip_duration_steps is not None
    trip_destination = torch.full((V,), -1, dtype=torch.int64) if timed else None
    draws_per_step = world.demand_steps_per_step
    substeps = torch.arange(draws_per_step)[:, None]
    vidx = torch.arange(V)
    cidx = torch.arange(C)
    walk_thr = walk_threshold(world.city)
    capture_draws = torch.arange(CAPTURE_DRAWS)[:, None]
    walk_draws = torch.arange(WALK_DRAWS)[:, None]

    op_cell, op_free, batteries = world.depot, 0, ops.battery_capacity
    rel_done = 0                     # vehicles relocated in the shift under way (plan["max_rel"])
    k = dict.fromkeys(KPI_NAMES, 0)

    for t in range(T):
        step_start, step_end = t * S, (t + 1) * S
        if timed:
            arrived = (trip_destination >= 0) & (busy <= t)
            cell[arrived] = trip_destination[arrived]
            trip_destination[arrived] = -1
            idle[arrived] = 0
        if world.shift_start[t]:
            op_cell, batteries = world.depot, ops.battery_capacity
            rel_done = 0
            op_free = max(op_free, step_start)

        # ---------------- field operations ----------------
        if world.shift_on[t]:
            for _ in range(ops.max_jobs_per_step):
                if op_free >= step_end:
                    break
                start = max(op_free, step_start)
                free = busy <= t
                d_op = dist[op_cell * C + cell]
                below_mand = soc < plan["mand"]
                c0 = free & (fault == 3)
                c1 = free & (fault == 0) & below_mand
                c2 = free & (fault == 1)
                c3 = (free & (fault == 0) & ~below_mand & (idle >= plan["idle"])
                      & ~in_centre[cell])
                if rel_done >= plan["max_rel"]:
                    c3 = torch.zeros_like(c3)        # the shift's relocation cap is spent
                cls = torch.full((V,), 4, dtype=torch.int64)
                cls[c3] = 3
                cls[c2] = 2
                cls[c1] = 1
                cls[c0] = 0
                key = torch.where(cls < 4, _key_unique(cls * plan["pen"] + d_op, V, vidx), INF)
                p = int(torch.argmin(key))
                if key[p] >= INF:
                    op_free = step_end  # nothing to do: wait for the next step
                    break
                p_cls, p_cell = int(cls[p]), int(cell[p])
                d_p = dist[p_cell * C + cell]

                if p_cls in (0, 3):
                    # Two-slot van: primary vehicle plus the nearest compatible partner.
                    if p_cls == 0:
                        elig_q = free & (fault >= 2)
                    else:
                        elig_q = c3.clone()
                        if rel_done + 2 > plan["max_rel"]:
                            elig_q = torch.zeros_like(elig_q)   # room for one vehicle, not two
                    elig_q[p] = False
                    elig_q &= d_p <= plan["pair_r"]
                    key_q = torch.where(elig_q, _key_unique(d_p, V, vidx), INF)
                    q = int(torch.argmin(key_q))
                    has_q = bool(key_q[q] < INF)
                    if p_cls == 0:
                        drop = world.workshop
                    else:
                        avail = (((fault == 0) | (fault == 2)) & (soc >= min_rent) & free)
                        counts = torch.bincount(cell[avail], minlength=C)
                        if plan["target"] == 0:
                            key_t = torch.where(in_centre, counts * C + cidx, INF)
                        elif plan["target"] == 2:
                            key_t = torch.where(world.is_bonus, counts * C + cidx, INF)
                        else:
                            deficit = world.forecast_milli[t] - 1000 * counts
                            key_t = (10**9 - deficit) * C + cidx
                        drop = int(torch.argmin(key_t))
                    last = int(cell[q]) if has_q else p_cell
                    dur = trav[op_cell * C + p_cell] + ops.pickup_seconds
                    meters = int(dist[op_cell * C + p_cell])
                    if has_q:
                        dur += trav[p_cell * C + last] + ops.pickup_seconds
                        meters += dist[p_cell * C + last]
                    dur += trav[last * C + drop] + ops.drop_seconds * (2 if has_q else 1)
                    meters += dist[last * C + drop]
                    end = start + int(dur)
                    end_step = -(-end // S)
                    moved = [p, q] if has_q else [p]
                    for v in moved:
                        cell[v] = drop
                        idle[v] = 0
                        if p_cls == 0:
                            fault[v] = 0
                            busy[v] = end_step + workshop_steps
                        else:
                            busy[v] = end_step
                    if p_cls == 0:
                        k["recovered"] += len(moved)
                    else:
                        k["relocated"] += len(moved)
                        rel_done += len(moved)
                    op_cell = drop

                elif p_cls == 1 and batteries == 0:
                    dur = trav[op_cell * C + world.depot] + ops.reload_seconds
                    meters = dist[op_cell * C + world.depot]
                    end = start + int(dur)
                    batteries = ops.battery_capacity
                    op_cell = world.depot
                    k["reloads"] += 1

                elif p_cls == 1:
                    elig_s = free & (fault == 0) & (soc < plan["opp"]) & (d_p <= plan["opp_r"])
                    key_s = torch.where(elig_s, _key_unique(d_p, V, vidx), INF)
                    key_s[p] = -1  # the primary vehicle is always served first
                    order = torch.argsort(key_s, stable=True)
                    rank = torch.empty(V, dtype=torch.int64)
                    rank[order] = torch.arange(V)
                    sel = elig_s & (rank < batteries)
                    n = int(sel.sum())
                    dur = (trav[op_cell * C + p_cell] + trav[p_cell * C + cell[sel]].sum()
                           + ops.swap_seconds * n)
                    meters = dist[op_cell * C + p_cell] + d_p[sel].sum()
                    end = start + int(dur)
                    end_step = -(-end // S)
                    soc[sel] = 1000
                    busy[sel] = end_step
                    batteries -= n
                    op_cell = p_cell
                    k["swaps"] += n

                else:  # p_cls == 2, on-site repair
                    dur = trav[op_cell * C + p_cell] + ops.repair_onsite_seconds
                    meters = dist[op_cell * C + p_cell]
                    end = start + int(dur)
                    end_step = -(-end // S)
                    fault[p] = 0
                    busy[p] = end_step
                    op_cell = p_cell
                    k["repairs"] += 1

                op_free = end
                k["jobs"] += 1
                k["op_m"] += int(meters)

        # ---------------- rentals ----------------
        avail = ((fault == 0) | (fault == 2)) & (soc >= min_rent) & (busy <= t)
        # In service = rentable now or on a ride (the turnover denominator).
        in_service = (avail | (trip_destination >= 0)) if timed else avail
        if world.keep_thr is None:
            demand_steps = t * draws_per_step + substeps
            u = rng.counter_hash(world.scenario_seed, rng.DEMAND, m, demand_steps, cidx)
            thr = world.poisson_thr[variant, demand_steps[:, 0]]
            demand = (u[..., None] >= thr).sum(dim=(0, 2))
        else:
            demand = vehicle_demand(world, m, t, variant, avail, cell)
        found = demand
        if world.capture_thr is not None:
            # Each request finds one of the n available vehicles of its cell with probability
            # 1 - (1 - capture_q)**n, n at the start of the step (at most CAPTURE_DRAWS draws per cell
            # and step; the same draw serves every plan). Those who find none walk or are lost below.
            n_av = torch.bincount(cell[avail], minlength=C)
            thr_c = world.capture_thr[torch.clamp(n_av, max=len(world.capture_thr) - 1)]
            uc = rng.counter_hash(world.scenario_seed, rng.CAPTURE, m, t * CAPTURE_DRAWS + capture_draws, cidx)
            found = demand - ((uc >= thr_c) & (capture_draws < demand)).sum(dim=0)
        rented = _match(avail, found, cell, soc, V, C, vidx)
        if world.city.walk_rings >= 1:
            # Requests left unserved in their own cell try the six neighbouring cells, one
            # direction at a time. Each direction is a translation of the grid, so no two
            # cells compete for the same neighbour within a pass.
            rest = demand - torch.bincount(cell[rented], minlength=C)
            walk = rest
            if walk_thr is not None:
                # Each unserved request (at most WALK_DRAWS per cell and step) draws whether its
                # customer walks; the same draw serves every plan (common random numbers).
                uw = rng.counter_hash(world.scenario_seed, rng.WALK, m, t * WALK_DRAWS + walk_draws, cidx)
                walk = ((uw < walk_thr) & (walk_draws < rest)).sum(dim=0)
            for k_dir in range(world.neighbours.shape[0]):
                nb = world.neighbours[k_dir]                       # [C], C = no neighbour
                shifted = torch.zeros(C + 1, dtype=torch.int64)
                shifted.index_add_(0, nb, walk)                    # walkers of c moved onto nb[c]
                more = _match(avail & ~rented, shifted[:C], cell, soc, V, C, vidx)
                served_nb = torch.bincount(cell[more], minlength=C + 1)
                walk = walk - served_nb[nb]
                rented = rented | more

        u_dest = rng.counter_hash(world.scenario_seed, rng.DEST, m, t * draws_per_step, vidx) >> 2
        dest = torch.searchsorted(world.od_at_step(t), cell * OD_SCALE + u_dest, right=True) - cell * C
        cons = world.trip_permille[cell * C + dest]
        uf = rng.counter_hash(world.scenario_seed, rng.FAULT, m, t * draws_per_step, vidx)
        lvl = torch.where(uf < t3, 3, torch.where(uf < t2, 2, torch.where(uf < t1, 1, 0)))

        soc = torch.where(rented, torch.clamp(soc - cons, min=0), soc)
        fault = torch.where(rented & (lvl > fault), lvl, fault)
        if timed:
            trip_index = cell * C + dest
            if world.trip_duration_steps.ndim == 1:
                duration = world.trip_duration_steps[trip_index]
            else:
                draw = rng.counter_hash(world.scenario_seed, rng.DURATION, m, t * draws_per_step, vidx)
                quantile = draw * world.trip_duration_steps.shape[0] // rng.U32
                duration = world.trip_duration_steps[quantile, trip_index]
            busy[rented] = t + duration[rented]
            trip_destination[rented] = dest[rented]
            idle = torch.where(trip_destination >= 0, 0, idle + 1)
        else:
            cell = torch.where(rented, dest, cell)
            idle = torch.where(rented, 0, idle + 1)

        served = int(rented.sum())
        req = int(demand.sum())
        k["requests"] += req
        k["served"] += served
        k["lost"] += req - served
        k["low_battery_steps"] += int((soc < min_rent).sum())
        k["in_service_steps"] += int(in_service.sum())

    state = {"cell": cell, "soc": soc, "idle": idle, "fault": fault, "busy": busy}
    if timed:
        state["trip_destination"] = trip_destination
    return {"kpi": k, "state": state}
