"""Fit the behaviour formulas and write FleetTwin scenarios.

    python -m scm.behavior fit --world private/worldmodel-milan-v0.1/world_model.npz \\
        --clean ../ScuterData/clean --output private/behavior-milan-v0.1
    python -m scm.behavior scenario --fitted private/behavior-milan-v0.1/fitted.pkl \\
        --world private/worldmodel-milan-v0.1/world_model.npz --spec configs/behavior.yaml \\
        --output private/behavior-milan-v0.1/scenarios
    python -m scm.behavior scenario ... --family 32 --seed 7      # Track A: days from the calendar
    python -m scm.behavior validate --world ... --clean ... --output private/behavior-milan-v0.1
    python -m scm.behavior export --fitted .../fitted.pkl --output .../formulas.pkl   # formulas without the data
    python -m scm.behavior export --fitted .../fitted.pkl --per-vehicle --clean ../ScuterData/clean \
        --output .../formulas.pkl      # demand per vehicle, start and destination factors per time band
    python -m scm.behavior export --fitted .../fitted.pkl --per-vehicle --users --clean ../ScuterData/clean \
        --output .../formulas.pkl      # the same factors on users per cell: per-cell schema, format B, R7
    python -m scm.behavior capture --world ... --clean ../ScuterData/clean --output .../capture_q.json
                                       # q of 1 - (1 - q)**n from the Atom app heatmap, per hour
    python -m scm.behavior export --fitted .../fitted.pkl --per-vehicle --capture-q .../capture_q.json \
        --clean ../ScuterData/clean --output .../formulas.pkl   # users caught with 1 - (1 - q)**n: schema 4
    python -m scm.behavior days --fitted .../formulas.pkl --world ... --dates 2025-11-26:2026-11-25 \\
        [--spec configs/behavior.yaml --base base_giugno] --output .../days.npz     # one file, a day axis
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from scm.behavior import device as dev
from scm.behavior.data import load_tables
from scm.behavior.demand import DemandFormula
from scm.behavior.destinations import DestinationFormula, bonus_by_day, ride_table
from scm.behavior.scenario import Fitted, build_days, build_scenario, calendar_days, export_formulas, family
from scm.behavior.supply import build_supply, daily_check
from scm.behavior.trips import EnergyFormula, IncidentFormula, TripFormula


def fit(args):
    seconds, t0 = {}, time.perf_counter()

    def lap(step):
        nonlocal t0
        seconds[step] = round(time.perf_counter() - t0, 2)
        print(f"[{step}] {seconds[step]} s", flush=True)
        t0 = time.perf_counter()

    t = load_tables(args.world, args.clean)
    rides = pd.read_csv(args.clean / "rides.csv", low_memory=False)
    tasks = pd.read_csv(args.clean / "tasks.csv")
    damage = pd.read_csv(args.clean / "damage.csv")
    zones = pd.read_csv(args.clean / "bonus_zones.csv")
    lap("load")
    supply = build_supply(rides, tasks, t.index, len(t.cells), str(t.dates[0]), str(t.dates[-1]))
    present, vehicles = supply.hourly(t.dates)
    lap("supply")
    service = present.max(axis=(0, 1)) > 0
    alpha = args.alpha
    validation = args.output / "validation_demand.json"
    if alpha is None and validation.exists():
        alpha = float(json.loads(validation.read_text()).get("alpha_cell", 300))
    alpha = 300.0 if alpha is None else alpha

    demand = DemandFormula(cell_cols=list(range(t.z.shape[1])), alpha_cell=alpha, device=args.device).fit(t, present)
    lap("demand")
    bonus = bonus_by_day(t, zones)
    alts = np.where(service)[0]
    dest = DestinationFormula(alts=alts, device=args.device).fit(t, ride_table(t, rides, alts), bonus)
    lap("destinations")
    fitted = Fitted(demand=demand, destinations=dest, trips=TripFormula().fit(t, rides),
                    damage=IncidentFormula().fit(t, rides, damage, "damage"),
                    not_found=IncidentFormula().fit(t, rides, damage, "vehicle_not_found"),
                    energy=EnergyFormula().fit(rides, t), service=service, last_bonus=bonus[-1], tables=t,
                    fine=incident_from(args.clean / "fines.csv", "fine", t, rides),
                    removal=incident_from(args.clean / "removals.csv", "removal", t, rides))
    lap("trips_incidents_energy")
    args.output.mkdir(parents=True, exist_ok=True, mode=0o700)
    fitted.save(args.output / "fitted.pkl")
    np.savez_compressed(args.output / "supply.npz", present=present, vehicles=vehicles,
                        dates=t.dates.astype(str), cells=np.array(t.cells))
    demand.coefficients(t).to_csv(args.output / "demand_coefficients.csv", index=False)
    eta = demand.log_rate(t)
    report = {
        "device": str(dev.resolve(args.device)), "seconds": seconds,
        "supply": supply.report | {"vs_fleetintel": daily_check(supply, t.daily)},
        "service_cells": int(service.sum()), "alpha_cell": alpha,
        "demand": demand.info | {
            "latent_requests_per_day_service_area": round(float(np.exp(eta)[:, :, service].sum(axis=(1, 2)).mean()), 1),
            "fitted_rides_per_day": round(float((present * np.exp(eta)).sum(axis=(1, 2)).mean()), 1),
            "observed_rides_per_day": round(float(t.starts.sum(axis=(1, 2)).mean()), 1)},
        "destinations": dest.info | {"dist": float(dest.params["dist"]), "same_cell": float(dest.params["same"]),
                                     "bonus_kappa": float(dest.params["kappa"]),
                                     "bonus_transform": dest.bonus_transform},
        "trips": fitted.trips.info, "damage": fitted.damage.info, "not_found": fitted.not_found.info,
        "energy": fitted.energy.info,
        "fine": fitted.fine.info if fitted.fine else None, "removal": fitted.removal.info if fitted.removal else None,
    }
    (args.output / "fit_report.json").write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report, indent=2, default=str))


def incident_from(path, kind: str, t, rides):
    """Fines on parked vehicles or police removals per ride end, by the cell where the vehicle was left
    (ScuterData fines.csv / removals.csv, column h3). None when the clean data do not have the table."""
    if not path.exists():
        return None
    ev = pd.read_csv(path)
    if "date_check" in ev:
        ev = ev[ev.date_check.eq("ok")]
    ev = ev[ev.h3.notna()]
    rows = pd.DataFrame({"kind": kind, "duplicate_of": np.nan, "h3_last_ride": ev.h3.to_numpy()})
    return IncidentFormula().fit(t, rides, rows, kind)


def validate(args):
    from scm.behavior.validate import run

    t = load_tables(args.world, args.clean)
    supply = build_supply(pd.read_csv(args.clean / "rides.csv", low_memory=False),
                          pd.read_csv(args.clean / "tasks.csv"), t.index, len(t.cells),
                          str(t.dates[0]), str(t.dates[-1]))
    present, _ = supply.hourly(t.dates)
    args.output.mkdir(parents=True, exist_ok=True, mode=0o700)
    report = run(t, present, args.output / "validation_demand.json", alphas=tuple(args.alphas), device=args.device)
    print(json.dumps({k: report[k] for k in ("device", "service_cells", "alpha_search", "alpha_cell", "summary", "seconds")},
                     indent=2))


def validate_terms(args):
    from scm.behavior.validate import run_terms

    t = load_tables(args.world, args.clean)
    supply = build_supply(pd.read_csv(args.clean / "rides.csv", low_memory=False),
                          pd.read_csv(args.clean / "tasks.csv"), t.index, len(t.cells),
                          str(t.dates[0]), str(t.dates[-1]))
    present, _ = supply.hourly(t.dates)
    args.output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    report = run_terms(t, present, args.output, args.alpha, device=args.device, k=args.blocks)
    print(json.dumps({k: report[k] for k in ("device", "alpha_cell", "hours", "rides_observed", "summary", "seconds")},
                     indent=2))


def scenario(args):
    fitted = Fitted.load(args.fitted)
    if args.family:
        specs = family(fitted, args.family, args.seed)
    else:
        loaded = yaml.safe_load(args.spec.read_text(encoding="utf-8"))
        specs = loaded if isinstance(loaded, list) else loaded.get("scenarios", [loaded])
    args.output.mkdir(parents=True, exist_ok=True, mode=0o700)
    supply_path = args.supply or args.fitted.parent / "supply.npz"
    supply = dict(np.load(supply_path)) if supply_path.exists() else None
    summaries = []
    for spec in specs:
        tables, summary = build_scenario(fitted, args.world, spec, supply)
        np.savez_compressed(args.output / f"{summary['name']}.npz", **tables)
        summaries.append(summary)
    (args.output / "scenarios.json").write_text(json.dumps(summaries, indent=2))
    print(json.dumps(summaries, indent=2))


def export(args):
    fitted = Fitted.load(args.fitted)
    supply_path = args.supply or args.fitted.parent / "supply.npz"
    supply = dict(np.load(supply_path)) if supply_path.exists() else None
    per = None
    if (args.users or args.capture_q) and not args.per_vehicle:
        raise SystemExit("--users and --capture-q go with --per-vehicle (the factors fitted on users per cell)")
    if args.users and args.capture_q:
        raise SystemExit("--users is --capture-q 1: give one of them")
    q = 1.0 if args.users else None
    if args.capture_q:
        p = Path(args.capture_q)
        q = float(json.loads(p.read_text())["q"]) if p.suffix == ".json" else float(args.capture_q)
        if not 0.0 < q <= 1.0:
            raise SystemExit("--capture-q must be in (0, 1]")
    if args.per_vehicle:
        if args.clean is None:
            raise SystemExit("--per-vehicle needs --clean (rides, tasks and bonus zones)")
        from scm.behavior.per_vehicle import fit_per_vehicle
        per = fit_per_vehicle(fitted, pd.read_csv(args.clean / "rides.csv", low_memory=False),
                              pd.read_csv(args.clean / "tasks.csv"), pd.read_csv(args.clean / "bonus_zones.csv"),
                              args.device, capture_q=q)
    out = export_formulas(fitted, supply, args.observed_geography, args.device, args.cell_effect, per)
    args.output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    out.save(args.output)
    summary = {"from": str(args.fitted), "calendar_days": len(out.tables.daily),
               "calendar_columns": list(out.tables.daily.columns), "ride_starts_kept": int(out.tables.starts.size),
               "initial_by_month": out.initial_by_month is not None,
               "observed_geography": out.observed_geography,
               "cell_effect_alpha": out.demand.alpha_u if getattr(out.demand, "alpha_u", None) is not None else None,
               "per_vehicle": out.per_vehicle_report,
               "incidents": [k for k in ("damage", "not_found", "fine", "removal") if getattr(out, k) is not None],
               "bytes": args.output.stat().st_size}
    args.output.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def capture_cmd(args):
    from scm.behavior.capture import fit_capture_q, fit_capture_q_hourly, heatmap_app_loads, heatmap_hourly
    from scm.behavior.per_vehicle import vehicle_counts

    t = load_tables(args.world, args.clean)
    n0, counts, _, _ = vehicle_counts(t, pd.read_csv(args.clean / "rides.csv", low_memory=False),
                                      pd.read_csv(args.clean / "tasks.csv"))
    service = counts.max(axis=0) > 0
    rep = {}
    hourly = args.clean / "heatmap_hourly.csv"
    if hourly.exists():
        A, alone = heatmap_hourly(hourly, t)
        h = fit_capture_q_hourly(t, n0, A, alone, service, args.max_vehicles)
        rep = {"q": h["q"], "ci95": h["ci95"], "from": "hourly app loads (clean/heatmap_hourly.csv)", "hourly": h}
    if not args.hourly_only:
        daily = fit_capture_q(t, n0, heatmap_app_loads(args.clean / "heatmap_daily.csv", t), service, args.last_day)
        if rep:
            rep["daily_biased_reference"] = daily
        else:
            rep = {"q": daily["q"], "ci95": daily["ci95"],
                   "from": "daily app loads only (biased toward 1: see scm.behavior.capture)", "daily": daily}
    if not rep:
        raise SystemExit(f"--hourly-only needs {hourly}")
    args.output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    args.output.write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))


def days(args):
    fitted = Fitted.load(args.fitted)
    if args.spec:
        loaded = yaml.safe_load(args.spec.read_text(encoding="utf-8"))
        specs = loaded if isinstance(loaded, list) else loaded.get("scenarios", [loaded])
        spec = next((s for s in specs if s.get("name") == args.base), None) if args.base else specs[0]
        if spec is None:
            raise SystemExit(f"No scenario named {args.base!r} in {args.spec}")
    else:
        spec = {"name": "days"}
    if args.family:
        day_specs = sorted(family(fitted, args.family, args.seed), key=lambda d: d["date"])
    else:
        start, _, end = args.dates.partition(":")
        day_specs = calendar_days(fitted, start, end or start)
    supply_path = args.supply or args.fitted.parent / "supply.npz"
    supply = dict(np.load(supply_path)) if supply_path.exists() else None
    tables, summary = build_days(fitted, args.world, spec, day_specs, supply)
    args.output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    np.savez_compressed(args.output, **tables)
    summary["bytes"] = args.output.stat().st_size
    print(json.dumps(summary, indent=2))


def giornate_cmd(args):
    """Format B files: citta.npz once, then one giornate/AAAA-MM-GG.npz per date."""
    from scm.behavior.giornate import ModelloCitta, citta, giornata, scrivi
    spec = {}
    if args.spec:
        loaded = yaml.safe_load(args.spec.read_text(encoding="utf-8"))
        specs = loaded if isinstance(loaded, list) else loaded.get("scenarios", [loaded])
        spec = next((s for s in specs if s.get("name") == args.base), None) if args.base else specs[0]
        if spec is None:
            raise SystemExit(f"No scenario named {args.base!r} in {args.spec}")
    modello = ModelloCitta.load(args.modello)
    start, _, end = args.dates.partition(":")
    dates = pd.date_range(start, end or start, freq="D").strftime("%Y-%m-%d")
    scrivi(args.output / "citta.npz", citta(modello, spec))
    per_day = []
    for d in dates:
        g = giornata(modello, spec, d)
        scrivi(args.output / "giornate" / f"{d}.npz", g)
        per_day.append(round(float(g["lam"].sum()), 1))
    summary = {"modello": str(args.modello), "spec": spec, "days": len(dates), "first_day": dates[0],
               "last_day": dates[-1], "latent_requests_per_day": {"min": min(per_day), "max": max(per_day),
                                                                  "mean": round(sum(per_day) / len(per_day), 1)}}
    (args.output / "giornate.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--world", required=True, type=Path)
    f.add_argument("--clean", required=True, type=Path)
    f.add_argument("--output", required=True, type=Path)
    f.add_argument("--alpha", type=float, help="ridge strength on cell features (default: from validation)")
    f.add_argument("--device", default=None, help="cuda or cpu (default: cuda when PyTorch sees a GPU)")
    vt = sub.add_parser("validate-terms", help="what the strike terms of the demand formula add on days never "
                                               "seen in fitting")
    vt.add_argument("--world", required=True, type=Path)
    vt.add_argument("--clean", required=True, type=Path)
    vt.add_argument("--output", required=True, type=Path, help="report .json")
    vt.add_argument("--alpha", type=float, required=True,
                    help="ridge strength on cell features: the one of the fit (alpha_cell in fit_report.json)")
    vt.add_argument("--blocks", type=int, default=6)
    vt.add_argument("--device", default=None, help="cuda or cpu (default: cuda when PyTorch sees a GPU)")
    v = sub.add_parser("validate")
    v.add_argument("--world", required=True, type=Path)
    v.add_argument("--clean", required=True, type=Path)
    v.add_argument("--output", required=True, type=Path)
    v.add_argument("--alphas", type=float, nargs="+", default=[10000, 30000, 100000])
    v.add_argument("--device", default=None, help="cuda or cpu (default: cuda when PyTorch sees a GPU)")
    s = sub.add_parser("scenario")
    s.add_argument("--fitted", required=True, type=Path)
    s.add_argument("--world", required=True, type=Path)
    s.add_argument("--spec", type=Path)
    s.add_argument("--family", type=int, default=0)
    s.add_argument("--supply", type=Path, help="supply.npz from fit, for the fleet's starting cells "
                                              "(default: next to --fitted)")
    s.add_argument("--seed", type=int, default=7)
    s.add_argument("--output", required=True, type=Path)
    e = sub.add_parser("export", help="the fitted formulas without the data they were fitted on")
    e.add_argument("--fitted", required=True, type=Path)
    e.add_argument("--supply", type=Path, help="supply.npz from fit (default: next to --fitted)")
    e.add_argument("--output", required=True, type=Path)
    e.add_argument("--observed-geography", type=float, default=None,
                   help="0..1: also fit the demand formula without the exposure correction and use this weight "
                        "for where demand falls (0 = latent geography, 1 = observed rides)")
    e.add_argument("--cell-effect", type=float, default=None, metavar="ALPHA_U",
                   help="refit the demand formula with a per-cell intercept (ridge ALPHA_U, e.g. 3-10): problem M1")
    e.add_argument("--per-vehicle", action="store_true",
                   help="demand per vehicle (FleetTwin vehicle_exponent) with start and destination factors per "
                        "time band from the rides; replaces --observed-geography and --cell-effect")
    e.add_argument("--users", action="store_true",
                   help="with --per-vehicle: fit the factors on users per cell (exposure: at least one vehicle, "
                        "q = 1 of scm.behavior capture) and keep the per-cell schema: no vehicle_exponent, "
                        "format B as it is, lost users and R7 walking in FleetTwin main")
    e.add_argument("--capture-q", default=None, metavar="Q_OR_JSON",
                   help="with --per-vehicle: users per cell, each finding one of the n vehicles with probability "
                        "1 - (1 - q)**n; a number or the capture_q.json of `capture` (its q). Below 1 the files "
                        "are world model schema 4 (FleetTwin branch proposta/cattura-utenti) and format B refuses "
                        "them")
    e.add_argument("--clean", type=Path, default=None, help="clean ScuterData folder, for --per-vehicle")
    e.add_argument("--device", default=None, help="cuda or cpu, for --observed-geography, --cell-effect, --per-vehicle")
    d = sub.add_parser("days", help="one scenario file with the latent demand of each day (lam_days)")
    d.add_argument("--fitted", required=True, type=Path, help="fitted.pkl or the formulas.pkl export")
    d.add_argument("--world", required=True, type=Path)
    d.add_argument("--dates", default="", help="START:END, observed calendar days (inclusive)")
    d.add_argument("--family", type=int, default=0, help="N days drawn from the observed calendar instead")
    d.add_argument("--seed", type=int, default=7)
    d.add_argument("--spec", type=Path, help="scenario YAML for the non-weather levers (default: base levers)")
    d.add_argument("--base", help="scenario name in --spec (default: the first)")
    d.add_argument("--supply", type=Path)
    d.add_argument("--output", required=True, type=Path)
    g = sub.add_parser("giornate", help="format B files (City + one Day per date) for fleettwin-run")
    g.add_argument("--modello", required=True, type=Path, help="folder with formulas.pkl and world_model.npz")
    g.add_argument("--dates", required=True, help="START:END (inclusive), any dates")
    g.add_argument("--spec", type=Path, help="scenario YAML (the Scheda's mondo.scenario levers)")
    g.add_argument("--base", help="scenario name in --spec (default: the first)")
    g.add_argument("--output", required=True, type=Path)
    c = sub.add_parser("capture", help="q of 1 - (1 - q)**n from the Atom app heatmap (users vs vehicles)")
    c.add_argument("--world", required=True, type=Path)
    c.add_argument("--clean", required=True, type=Path,
                   help="clean ScuterData folder with heatmap_hourly.csv (the estimate) and heatmap_daily.csv")
    c.add_argument("--last-day", default=None, help="daily fit: last day used (default: every day of the clean data)")
    c.add_argument("--max-vehicles", type=int, default=5, help="hourly fit: cell-hours with at most this many vehicles")
    c.add_argument("--hourly-only", action="store_true", help="skip the daily fit (the biased reference)")
    c.add_argument("--output", required=True, type=Path, help="report .json")
    args = ap.parse_args(argv)
    if args.command == "days" and not (args.dates or args.family):
        ap.error("days needs --dates START:END or --family N")
    {"fit": fit, "validate": validate, "validate-terms": validate_terms, "scenario": scenario, "export": export,
     "days": days, "giornate": giornate_cmd, "capture": capture_cmd}[args.command](args)


main()
