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
from scm.behavior.data import Tables
from scm.behavior.demand import DemandFormula, poisson_deviance, rows_of, urban_dna_columns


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
