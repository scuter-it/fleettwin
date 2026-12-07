"""Compare candidate plans on a synthetic city.

    python -m fleettwin.cli --scenarios 128 --backend torch --device cuda
"""

import argparse
import time
from dataclasses import replace

import torch

from .config import CityConfig, FleetConfig, OpsConfig
from .kpi import OBJECTIVES, Economics, format_table, summarise
from .plans import BASELINE, plan_arrays, plan_grid
from .sim_reference import KPI_NAMES, simulate_reference
from .world import build_world


def run_reference(world, plans_list, scenario_ids):
    arrays = plan_arrays(plans_list, step_seconds=world.step_seconds)
    K, M = len(plans_list), len(scenario_ids)
    out = {n: torch.zeros((K, M), dtype=torch.int64) for n in KPI_NAMES}
    for k in range(K):
        plan = {n: a[k] for n, a in arrays.items()}
        for j, m in enumerate(scenario_ids):
            res = simulate_reference(world, plan, int(m))
            for n in KPI_NAMES:
                out[n][k, j] = res["kpi"][n]
    return out


def parse_shift(text: str) -> tuple:
    """"17:6" -> (17.0, 6.0): start hour and duration in hours."""
    start, hours = text.split(":")
    start, hours = float(start), float(hours)
    if not (0 <= start < 24 and 0 < hours <= 24):
        raise argparse.ArgumentTypeError(f"invalid shift {text!r}: expected START:HOURS")
    return start, hours


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plans", choices=["grid", "baseline"], default="grid")
    ap.add_argument("--scenarios", type=int, default=64)
    ap.add_argument("--backend", choices=["reference", "torch"], default="torch")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--vehicles", type=int, default=FleetConfig.n_vehicles)
    ap.add_argument("--rings", type=int, default=CityConfig.radius_rings)
    ap.add_argument("--top", type=int, default=10, help="plans to print, best first by --objective")
    ap.add_argument("--objective", choices=sorted(OBJECTIVES), default="moved",
                    help="rank plans by vehicles moved per shift hour, share of requests served, "
                         "rides per vehicle per day (turnover) or monthly margin")
    ap.add_argument("--revenue-per-ride", type=float, metavar="EUR",
                    help="average ride revenue; turns on the revenue, cost and margin columns")
    ap.add_argument("--cost-per-shift-hour", type=float, default=0.0, metavar="EUR",
                    help="logistics cost per shift hour (operator, mechanic and van together)")
    ap.add_argument("--cost-per-van-km", type=float, default=0.0, metavar="EUR")
    ap.add_argument("--world-model", help="world model file, schema 3 or 4 (e.g. Milan from SCM; schema 4 adds capture_q)")
    ap.add_argument("--days", type=int, default=1, help="horizon in days (world model only)")
    ap.add_argument("--start-weekday", type=int, default=0, help="0 = Monday (world model only)")
    ap.add_argument("--use-days", action="store_true",
                    help="use the file's day axis (lam_days, from city-mapper `days`); no demand variants")
    ap.add_argument("--first-day", type=int, default=0, help="with --use-days: index of the first day")
    ap.add_argument("--scenario-days", type=int, default=0,
                    help="with --use-days: offer this many real days as the scenarios themselves "
                         "(scenario m lives day m %% n), instead of a +/-30%% draw and an evening event")
    ap.add_argument("--step-seconds", type=int, default=300, choices=[300, 900],
                    help="simulation step (world model only)")
    ap.add_argument("--shift", action="append", metavar="START:HOURS",
                    help="operator shift, e.g. 17:6 for 17:00-23:00; repeat for several shifts a day")
    ap.add_argument("--van-batteries", type=int, help="vehicle battery sets per van load")
    ap.add_argument("--consumption-permille-per-km", type=float, help="state of charge used per km")
    ap.add_argument("--min-rentable-permille", type=int, help="below this a vehicle cannot be rented")
    ap.add_argument("--walk-rings", type=int, default=0, choices=[0, 1],
                    help="1 = a request may be served from a neighbouring cell (default 0: same cell only)")
    ap.add_argument("--walk-probability", type=float, default=1.0, metavar="P",
                    help="with --walk-rings 1: share of unserved requests that try a neighbouring cell (default 1)")
    args = ap.parse_args(argv)
    if args.objective == "margin" and args.revenue_per_ride is None:
        ap.error("--objective margin needs --revenue-per-ride (and the logistics costs)")
    econ = None
    if args.revenue_per_ride is not None:
        econ = Economics(args.revenue_per_ride, args.cost_per_shift_hour, args.cost_per_van_km)

    fleet = FleetConfig(n_vehicles=args.vehicles)
    if args.consumption_permille_per_km is not None:
        fleet = replace(fleet, consumption_permille_per_km=args.consumption_permille_per_km)
    if args.min_rentable_permille is not None:
        fleet = replace(fleet, min_rentable_permille=args.min_rentable_permille)
    ops = OpsConfig()
    if args.shift:
        ops = replace(ops, shifts=tuple(parse_shift(s) for s in args.shift))
    if args.van_batteries is not None:
        ops = replace(ops, battery_capacity=args.van_batteries)

    if args.world_model:
        from .world_model import load_world_model
        world = load_world_model(args.world_model, fleet, ops,
                                 CityConfig(walk_rings=args.walk_rings, walk_probability=args.walk_probability),
                                 days=args.days, start_weekday=args.start_weekday, step_seconds=args.step_seconds,
                                 use_days=args.use_days, first_day=args.first_day,
                                 scenario_days=args.scenario_days)
    else:
        world = build_world(CityConfig(radius_rings=args.rings, walk_rings=args.walk_rings,
                                       walk_probability=args.walk_probability), fleet, ops)
    plans_list = plan_grid() if args.plans == "grid" else [BASELINE]
    scen = torch.arange(args.scenarios)

    t0 = time.perf_counter()
    if args.backend == "reference":
        kpi = run_reference(world, plans_list, scen)
    else:
        from .sim_batched import simulate_batched
        kpi = simulate_batched(world, plan_arrays(plans_list, step_seconds=world.step_seconds), scen,
                               device=args.device)["kpi"]
    elapsed = time.perf_counter() - t0

    rows = summarise(kpi, world, [p.name for p in plans_list], econ)
    base, rest = rows[0], rows[1:]
    rest.sort(key=lambda r: -r[OBJECTIVES[args.objective]][0])
    print(f"{world.n_cells} cells, {world.n_vehicles} vehicles, {len(plans_list)} plans x "
          f"{len(scen)} scenarios, {args.backend} on {args.device}: {elapsed:.2f} s")
    where = "World model " + args.world_model if args.world_model else "Synthetic city"
    print(f"Values: mean [p10-p90] over scenarios. {where}: not operational advice.")
    print(f"First row: baseline plan; then the best plans by {args.objective}.\n")
    print(format_table([base] + rest[:args.top]))


if __name__ == "__main__":
    main()
