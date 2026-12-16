"""Out-of-sample checks: time blocks and space blocks (H3 resolution-6 parents) never seen in fitting.

Rows are cell-hours inside the service area (cells that ever held a rebuilt vehicle). The score is
the Poisson deviance of the held-out rows, also expressed as deviance explained relative to a
time-only model (hour x day type, weekday, season, weather, holiday) fitted on the same training rows.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import h3
import numpy as np
import pandas as pd

from scm.behavior import device as dev
from scm.behavior.data import Tables, strike_values
from scm.behavior.demand import (DEFAULT_TERMS, DemandFormula, base_terms, poisson_deviance, rows_of, split_terms,
                                 urban_dna_columns)

# What `run_terms` compares: the full formula with each of these sets of strike terms. "default" is the set
# every fit uses (DEFAULT_TERMS); the others are there to show what each piece adds and what was left out.
TERM_SETS = {
    "none": (),
    "strike": ("strike",),
    "strike_evening": ("strike", "strike_evening"),
    "strike_evening_metro": ("strike", "strike_evening", "strike:stops_metro"),
    "default": DEFAULT_TERMS,
    "default_rest": (*DEFAULT_TERMS, "strike_rest"),
}


def service_cells(present: np.ndarray) -> np.ndarray:
    return present.max(axis=(0, 1)) > 0


def time_folds(t: Tables, k: int = 6):
    D = len(t.dates)
    edges = np.linspace(0, D, k + 1).astype(int)
    for i in range(k):
        test = np.zeros((D, 24, len(t.cells)), bool)
        test[edges[i]:edges[i + 1]] = True
        yield f"time_{str(t.dates[edges[i]])}", test


def space_folds(t: Tables, service: np.ndarray, min_rides: int = 200):
    parent = np.array([h3.cell_to_parent(c, 6) for c in t.cells])
    rides = t.starts.sum(axis=(0, 1))
    for p in sorted(set(parent[service])):
        cells = (parent == p) & service
        if rides[cells].sum() >= min_rides:
            test = np.zeros((len(t.dates), 24, len(t.cells)), bool)
            test[:, :, cells] = True
            yield f"space_{p}", test


def evaluate(t: Tables, present: np.ndarray, test: np.ndarray, service: np.ndarray, variants: dict):
    area = np.zeros_like(test)
    area[:, :, service] = True
    train, hold = area & ~test, area & test
    d, h, c, y, e = rows_of(t, present, hold)
    out = {"held_out_rides": float(y.sum()), "row_deviance": {}, "cell_total_deviance": {},
           "cell_total_spearman": {}, "daily_total_mae": {}}
    cells = np.unique(c)
    days = np.unique(d)
    obs_cell = np.bincount(c, y, len(t.cells))[cells]
    obs_day = np.bincount(d, y, len(t.dates))[days]
    for name, (model, exposure) in variants.items():
        model.fit(t, present, rows=train, use_exposure=exposure)
        rate = np.exp(model.log_rate(t))[d, h, c]
        mu = rate * e if exposure else rate            # without supply term: same rate at every hour
        out["row_deviance"][name] = poisson_deviance(y, mu)
        pred_cell = np.bincount(c, mu, len(t.cells))[cells]
        out["cell_total_deviance"][name] = poisson_deviance(obs_cell, pred_cell)
        out["cell_total_spearman"][name] = round(float(pd.Series(pred_cell).corr(pd.Series(obs_cell), method="spearman")), 4)
        out["daily_total_mae"][name] = round(float(np.abs(np.bincount(d, mu, len(t.dates))[days] - obs_day).mean()), 3)
    for metric in ("row_deviance", "cell_total_deviance"):
        base = out[metric]["time_only"]
        out[f"{metric}_explained_vs_time_only"] = {k: round(1 - v / base, 4) for k, v in out[metric].items()
                                                   if k != "time_only"}
    return out


def variants_for(t: Tables, alpha: float, with_gnn: bool = True, device: str | None = None) -> dict:
    from scm.behavior.gnn import GraphCorrection

    allc = list(range(t.z.shape[1]))
    extra = {"graph_correction": (GraphCorrection(base=DemandFormula(cell_cols=allc, alpha_cell=alpha, device=device),
                                                  device=device), True)} if with_gnn else {}
    return {**extra,
        "time_only": (DemandFormula(cell_cols=[], use_interactions=False, device=device), True),
        "urban_dna_24": (DemandFormula(cell_cols=urban_dna_columns(t), use_interactions=False, alpha_cell=alpha,
                                       device=device), True),
        "all_features": (DemandFormula(cell_cols=allc, use_interactions=False, alpha_cell=alpha, device=device), True),
        "all_features_x_band": (DemandFormula(cell_cols=allc, alpha_cell=alpha, device=device), True),
        "all_features_no_supply": (DemandFormula(cell_cols=allc, alpha_cell=alpha, device=device), False),
    }


def run(t: Tables, present: np.ndarray, out_path: Path, alphas=(1000, 3000, 10000), device: str | None = None):
    service = service_cells(present)
    report = {"service_cells": int(service.sum()), "device": str(dev.resolve(device)),
              "alpha_search": {}, "alpha_search_seconds": {}, "folds": {}}
    t0 = time.time()
    # 1. pick the ridge strength on space blocks (the transfer question), full model only
    for a in alphas:
        ta, explained = time.time(), []
        for name, test in space_folds(t, service):
            r = evaluate(t, present, test, service,
                         {"time_only": (DemandFormula(cell_cols=[], use_interactions=False, device=device), True),
                          "full": (DemandFormula(cell_cols=list(range(t.z.shape[1])), alpha_cell=a, device=device), True)})
            explained.append(r["cell_total_deviance_explained_vs_time_only"]["full"])
        report["alpha_search"][str(a)] = round(float(np.mean(explained)), 4)
        report["alpha_search_seconds"][str(a)] = round(time.time() - ta, 1)
        out_path.write_text(json.dumps(report, indent=2))
    best = float(max(report["alpha_search"], key=lambda k: report["alpha_search"][k]))
    report["alpha_cell"] = best
    # 2. compare variants on time and space blocks with that strength
    for name, test in [*time_folds(t), *space_folds(t, service)]:
        tf = time.time()
        report["folds"][name] = evaluate(t, present, test, service, variants_for(t, best, device=device))
        report["folds"][name]["seconds"] = round(time.time() - tf, 1)
        out_path.write_text(json.dumps(report, indent=2))
    summary = {}
    for kind in ("time", "space"):
        folds = [v for k, v in report["folds"].items() if k.startswith(kind)]
        summary[kind] = {metric: {m: round(float(np.mean([f[metric][m] for f in folds])), 4) for m in folds[0][metric]}
                         for metric in ("row_deviance_explained_vs_time_only", "cell_total_deviance_explained_vs_time_only",
                                        "cell_total_spearman", "daily_total_mae")}
    report["summary"] = summary
    report["seconds"] = round(time.time() - t0)
    out_path.write_text(json.dumps(report, indent=2))
    return report


def run_terms(t: Tables, present: np.ndarray, out_path: Path, alpha: float, sets: dict | None = None,
              device: str | None = None, k: int = 6) -> dict:
    """What the strike terms add to the full demand formula on days never seen in fitting.

    For each of `k` blocks of consecutive days the formula is fitted on the other blocks and scored on the
    block: Poisson deviance of its cell-hours (lower is better), and observed against predicted rides in the
    strike hours, in the cells with a metro stop and in the others. A set is worth having when its deviance is
    lower than "none" in most blocks, not on average only. The multipliers come from a fit on every day."""
    sets = dict(TERM_SETS if sets is None else sets)
    sets = {"none": (), **{n: tuple(v) for n, v in sets.items() if n != "none"}}
    have = {k_ for k_ in ("strike", "strike_evening", "strike_rest") if "strike_atm_hours" in t.daily.columns}
    have |= {"rail"} if "strike_rail" in t.daily.columns else set()
    skipped = sorted(n for n, v in sets.items() if set(base_terms(v)) - have
                     or {f for _, f in split_terms(v)[1]} - set(t.z_names))
    sets = {n: v for n, v in sets.items() if n not in skipped}
    service = service_cells(present)
    area = np.zeros(t.starts.shape, bool)
    area[:, :, service] = True
    allc = list(range(t.z.shape[1]))
    kinds, metro = {}, None
    if "strike" in have:
        kinds["strike_hours"] = strike_values(t.daily, "strike") > 0
        kinds["strike_evening_hours"] = strike_values(t.daily, "strike_evening") > 0
        if "stops_metro" in t.feature_names:
            metro = t.features_raw[:, list(t.feature_names).index("stops_metro")] > 0
    report = {"alpha_cell": alpha, "device": str(dev.resolve(device)), "blocks": k, "skipped_sets": skipped,
              "hours": {n: int(m.sum()) for n, m in kinds.items()}, "folds": {}}
    t0 = time.time()
    for name, test in time_folds(t, k):
        d, h, c, y, e = rows_of(t, present, area & test)
        where = {n: m[d, h] for n, m in kinds.items()}
        if metro is not None:
            where["strike_hours_metro_cells"] = where["strike_hours"] & metro[c]
            where["strike_hours_other_cells"] = where["strike_hours"] & ~metro[c]
        fold = {"held_out_rides": float(y.sum()), "row_deviance": {}, "daily_total_mae": {},
                "rides": {n: {"observed": float(y[m].sum())} for n, m in where.items()}}
        days = np.unique(d)
        obs_day = np.bincount(d, y, len(t.dates))[days]
        for set_name, terms in sets.items():
            m = DemandFormula(cell_cols=allc, alpha_cell=alpha, device=device, time_terms=terms)
            m.fit(t, present, rows=area & ~test)
            mu = np.exp(m.log_rate(t))[d, h, c] * e
            fold["row_deviance"][set_name] = poisson_deviance(y, mu)
            fold["daily_total_mae"][set_name] = round(float(np.abs(np.bincount(d, mu, len(t.dates))[days] - obs_day).mean()), 3)
            for n, mask in where.items():
                fold["rides"][n][set_name] = round(float(mu[mask].sum()), 1)
        report["folds"][name] = fold
        out_path.write_text(json.dumps(report, indent=2))
    folds = list(report["folds"].values())
    base = np.array([f["row_deviance"]["none"] for f in folds])
    summary = {}
    for set_name, terms in sets.items():
        dv = np.array([f["row_deviance"][set_name] for f in folds])
        full = DemandFormula(cell_cols=allc, alpha_cell=alpha, device=device, time_terms=terms).fit(t, present)
        plain, pairs = split_terms(terms)
        mult = {n: round(float(np.exp(v)), 3) for n, v in zip(full.time_names, full.beta_t) if n in plain}
        mult |= {f"{a}:{b} (per sd of the feature)": round(float(np.exp(v)), 3)
                 for (a, b), v in zip(pairs, full.delta if full.delta is not None else [])}
        summary[set_name] = {
            "terms": list(terms), "held_out_deviance": round(float(dv.sum()), 1),
            "change_pct_vs_none": round(float(100 * (dv.sum() / base.sum() - 1)), 3),
            "blocks_better_than_none": int((dv < base).sum()),
            "change_pct_by_block": [round(float(x), 3) for x in 100 * (dv / base - 1)],
            "daily_total_mae": round(float(np.mean([f["daily_total_mae"][set_name] for f in folds])), 3),
            "multipliers_all_days": mult,
            "rides_predicted": {n: round(sum(f["rides"][n][set_name] for f in folds), 1) for n in folds[0]["rides"]}}
    report["rides_observed"] = {n: sum(f["rides"][n]["observed"] for f in folds) for n in folds[0]["rides"]}
    report["summary"] = summary
    report["seconds"] = round(time.time() - t0)
    out_path.write_text(json.dumps(report, indent=2))
    return report
