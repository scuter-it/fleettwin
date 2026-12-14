"""q: the chance that a user in a cell with n vehicles finds one, 1 - (1 - q)**n, from the Atom app heatmap.

Why (7 Dec 2026): demand per vehicle (scm.behavior.per_vehicle) makes requests only where vehicles are, so the
simulation has no lost users and no walking (R7). Users per cell, each caught with 1 - (1 - q)**n, keep both:
q = 1 is the per-cell schema (served when at least one vehicle is there), a small q the per-vehicle one
(rides ~ q * n). q is not chosen: it is measured here on users observed independently of the vehicles.

Hourly fit (fit_capture_q_hourly, the estimate): ScuterData clean/heatmap_hourly.csv, app loads per local hour
from 1 Aug 2026 (the hourly source rows add up from midnight only from then on). Per cell c, day d, hour h:
  A_dhc   app loads in the cell-hour, wherever the vehicles were
  R_dhc   clean ride starts
  n_dhc   vehicles at the start of the hour (supply rebuild)
Model: R_dhc ~ Poisson(A_dhc * exp(a_c + b_dh) * (1 - (1 - q)**n_dhc)) on the cell-hours with A >= 1 and
1 <= n <= MAX_VEHICLES, local hours FIRST_HOUR-23, hours not merged with others in the heatmap rows. Rows are chosen
on app loads, never on rides. a_c absorbs how many app loads become intent in that place, b_dh the hour of
that day (weather, events, Atom's recording rate). q is the maximum of the profile likelihood, with its 95%
interval (likelihood ratio). A weak N(0, 10^2) prior keeps the effects finite where a cell never or always
converts.
Result on Milan (Aug - Nov 2026, cell-hours with 1-5 vehicles): q = 0.45, 95% interval 0.35-0.55; it is the
value declared in the frozen City Model. Read it with its limits: the fleet is small, so the curve is measured
only up to a few vehicles per cell and month by month q moves a lot; app loads also rise with the vehicles
(people open the app when they see one), which biases q. The formula should be revisited with more months and
vehicles.

Daily fit (fit_capture_q, kept as a biased reference): clean/heatmap_daily.csv has no hour, so
R_cd ~ Poisson(N_cd * exp(a_c + b_d) * E_cd(q)) with N_cd = max(A_cd, R_cd) and E_cd the day's capture weighted
by the hours of the rides. On the whole year it gives q = 1, but that is the aggregation: rides empty the cell
later in the day and users without an hour cannot follow who came when, and selecting days on max(A, R) picks
rows by rides. The hourly fit rejects q = 1.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from scm.behavior.data import Tables
from scm.behavior.per_vehicle import capture

K_MAX = 15                     # vehicles in a cell above this count as this (none seen in Milan)
MAX_VEHICLES = 5               # hourly fit: cell-hours with more vehicles are rare outside Milano Centrale
FIRST_HOUR = 6                 # hourly fit: local hours before this are merged in one heatmap row, few rides
BINS = ((2, 2), (3, 3), (4, 5), (6, 10 ** 6))
Q_GRID = np.round(np.r_[np.arange(0.02, 0.3, 0.01), np.arange(0.3, 1.0001, 0.05)], 3)
PRIOR_VAR = 100.0


def heatmap_app_loads(path: Path, t: Tables, column: str = "app_load") -> np.ndarray:
    """[D, C] app loads per day and world cell from clean/heatmap_daily.csv (cells and days outside: dropped)."""
    hm = pd.read_csv(path)
    c = np.asarray(t.index(hm.h3.tolist()))
    di = {str(d): i for i, d in enumerate(t.dates)}
    d = np.array([di.get(str(x), -1) for x in hm.date])
    ok = (c >= 0) & (d >= 0)
    out = np.zeros((len(t.dates), len(t.cells)))
    np.add.at(out, (d[ok], c[ok]), hm[column].to_numpy()[ok])
    return out


def hour_weights(t: Tables) -> np.ndarray:
    """[D, 24] the city's share of clean ride starts by hour, for the day's type; rows sum to 1."""
    dtype = t.daily.day_type.to_numpy().astype(int)
    by_hour = t.starts.sum(axis=2)
    w = np.zeros((dtype.max() + 1, 24))
    for k in range(dtype.max() + 1):
        s = by_hour[dtype == k].sum(axis=0)
        w[k] = s / s.sum() if s.sum() else 1.0 / 24
    return w[dtype]


def day_shares(n0: np.ndarray, w: np.ndarray) -> np.ndarray:
    """[D, C, K_MAX + 1] weight of the day's users that found n = 0..K_MAX vehicles at the start of the hour."""
    n = np.minimum(n0, K_MAX)
    out = np.zeros(n.shape[:1] + n.shape[2:] + (K_MAX + 1,))
    for k in range(K_MAX + 1):
        out[..., k] = np.einsum("dh,dhc->dc", w, (n == k).astype(float))
    return out


def fe_poisson(y, base, cell, day, X=None):
    """y ~ Poisson(base * exp(a_cell + b_day + X @ beta)) by Newton on all parameters, weak prior on the effects.
    The day block of the Hessian is diagonal, so it is eliminated (Schur complement) and only the cells and beta
    are solved densely: the same steps as the full solve, with thousands of day x hour effects.
    Returns (penalised log-likelihood, beta, its standard errors)."""
    _, cell = np.unique(cell, return_inverse=True)
    _, day = np.unique(day, return_inverse=True)
    X = np.zeros((len(y), 0)) if X is None else np.asarray(X, float)
    nc, nd, k = cell.max() + 1, day.max() + 1, X.shape[1]
    m = nc + k
    a = np.zeros(m)                  # cell effects, then beta
    b = np.zeros(nd)                 # day effects
    lb = np.log(base)
    for _ in range(100):
        mu = np.exp(a[cell] + b[day] + X @ a[nc:] + lb)
        r = y - mu
        g1 = np.r_[np.bincount(cell, r, nc), X.T @ r] - a / PRIOR_VAR
        g2 = np.bincount(day, r, nd) - b / PRIOR_VAR
        H = np.zeros((m, m))
        H[np.arange(nc), np.arange(nc)] = np.bincount(cell, mu, nc)
        B = np.zeros((m, nd))
        np.add.at(B, (cell, day), mu)
        if k:
            Xw = X * mu[:, None]
            cx = np.zeros((nc, k))
            dx = np.zeros((nd, k))
            np.add.at(cx, cell, Xw)
            np.add.at(dx, day, Xw)
            H[:nc, nc:], H[nc:, :nc], H[nc:, nc:] = cx, cx.T, X.T @ Xw
            B[nc:] = dx.T
        H[np.diag_indices_from(H)] += 1 / PRIOR_VAR
        dd = np.bincount(day, mu, nd) + 1 / PRIOR_VAR
        S = H - (B / dd) @ B.T
        s1 = np.linalg.solve(S, g1 - B @ (g2 / dd))
        s2 = (g2 - B.T @ s1) / dd
        a += np.clip(s1, -3, 3)
        b += np.clip(s2, -3, 3)
        if max(np.abs(s1).max(initial=0), np.abs(s2).max()) < 1e-9:
            break
    eta = a[cell] + b[day] + X @ a[nc:] + lb
    ll = float((y * eta - np.exp(eta)).sum() - ((a ** 2).sum() + (b ** 2).sum()) / (2 * PRIOR_VAR))
    se = np.sqrt(np.diag(np.linalg.inv(S))[nc:]) if k else np.zeros(0)
    return ll, a[nc:], se


def profile_q(shares: np.ndarray, R: np.ndarray, N: np.ndarray, rows: np.ndarray, qs=Q_GRID) -> np.ndarray:
    """Profile log-likelihood of q on the grid `qs`, over the cell-days of the [D, C] mask `rows`."""
    di, ci = np.nonzero(rows)
    S = shares[di, ci]
    out = []
    for q in qs:
        E = S @ capture(np.arange(K_MAX + 1), float(q))
        out.append(fe_poisson(R[rows], N[rows] * E, ci, di)[0])
    return np.array(out)


def interval(qs, ll, level: float = 1.92) -> dict:
    i = int(np.argmax(ll))
    inside = np.asarray(qs)[ll >= ll[i] - level]
    return {"q": float(qs[i]), "ci95": [float(inside.min()), float(inside.max())]}


def fit_capture_q(t: Tables, n0: np.ndarray, app_loads: np.ndarray, service: np.ndarray,
                  last_day: str | None = None, qs=Q_GRID) -> dict:
    """q with its interval and the checks of the module docstring (periods, even/odd days, centre/outer cells,
    the elasticities of app loads and rides to the vehicles)."""
    D = len(t.dates)
    dates = np.array([str(d) for d in t.dates])
    R = t.starts.sum(axis=1).astype(float)
    N = np.maximum(app_loads, R)
    shares = day_shares(n0, hour_weights(t))
    present = shares[..., 1:].sum(-1)
    days = dates <= last_day if last_day else np.ones(D, bool)
    base = days[:, None] & service[None, :] & (N > 0)
    rows = base & (present > 0)
    rep = {"days": int(days.sum()), "last_day": last_day or str(dates[-1]), "cell_days": int(rows.sum()), "rides": float(R[rows].sum()),
           "rides_without_vehicle_at_any_hour_start": float(R[base & ~(present > 0)].sum()),
           "app_loads": float(app_loads[rows].sum())}
    ll = profile_q(shares, R, N, rows, qs)
    rep.update(interval(qs, ll))
    rep["loglik_below_best"] = {f"{q:g}": round(float(ll.max() - v), 1) for q, v in zip(qs, ll)
                                if q in (0.1, 0.2, 0.3, 0.5, 0.8, 1.0)}

    checks = {}
    month = np.array([d[:7] for d in dates])
    for name, a, b in (("Nov-Jan", "2025-11", "2026-01"), ("Feb-Apr", "2026-02", "2026-04"),
                       ("May-Jul", "2026-05", "2026-07"), ("Aug-Nov", "2026-08", "2026-11")):
        m = rows & ((month >= a) & (month <= b))[:, None]
        if m.any():
            checks[name] = interval(qs, profile_q(shares, R, N, m, qs))
    even = (np.arange(D) % 2 == 0)[:, None]
    checks["even days"] = interval(qs, profile_q(shares, R, N, rows & even, qs))
    checks["odd days"] = interval(qs, profile_q(shares, R, N, rows & ~even, qs))
    centre = np.array([45.4642, 9.19])                       # Duomo
    km = np.hypot((t.latlng[:, 0] - centre[0]) * 111.0, (t.latlng[:, 1] - centre[1]) * 78.0)
    split = float(np.median(km[service]))
    checks[f"cells within {split:.1f} km of the Duomo"] = interval(qs, profile_q(shares, R, N, rows & (km <= split)[None], qs))
    checks["cells farther out"] = interval(qs, profile_q(shares, R, N, rows & (km > split)[None], qs))
    rep["checks"] = checks

    # Do app loads (users) and rides rise with the vehicles? Mean n while present and the present share.
    m = rows & (present > 0.05)
    nbar = (shares * np.arange(K_MAX + 1)).sum(-1) / np.maximum(present, 1e-12)
    X = np.c_[np.log(nbar[m]), np.log(present[m])]
    di, ci = np.nonzero(m)
    el = {}
    for name, y in (("app_loads", app_loads), ("rides", R)):
        _, beta, se = fe_poisson(y[m], np.ones(m.sum()), ci, di, X)
        el[name] = {"mean_vehicles": [round(float(beta[0]), 3), round(float(se[0]), 3)],
                    "present_share": [round(float(beta[1]), 3), round(float(se[1]), 3)]}
    rep["elasticities_with_cell_and_day_effects"] = el
    return rep


def heatmap_hourly(path: Path, t: Tables, column: str = "app_load") -> tuple[np.ndarray, np.ndarray]:
    """([D, 24, C] app loads per local hour and world cell, [D, 24] hours seen on their own) from
    clean/heatmap_hourly.csv. A row spanning several hours (hour_from < hour_to: the first of each day, or one
    after a missing source row) goes to its hour_to and none of its hours count as seen on their own; days not
    in the file are not seen."""
    hm = pd.read_csv(path)
    D, C = len(t.dates), len(t.cells)
    di = {str(d): i for i, d in enumerate(t.dates)}
    d = np.array([di.get(str(x), -1) for x in hm.date])
    c = np.asarray(t.index(hm.h3.tolist()))
    lo, hi = hm.hour_from.to_numpy(), hm.hour_to.to_numpy()
    ok = (d >= 0) & (c >= 0)
    A = np.zeros((D, 24, C))
    np.add.at(A, (d[ok], hi[ok], c[ok]), hm[column].to_numpy()[ok])
    alone = np.zeros((D, 24), bool)
    alone[np.unique(d[d >= 0])] = True
    for k in np.flatnonzero((d >= 0) & (lo < hi)):
        alone[d[k], lo[k]:hi[k] + 1] = False
    return A, alone


def _profile(y, base, cell, eff, n, qs=Q_GRID) -> dict:
    ll = np.array([fe_poisson(y, base * capture(n, float(q)), cell, eff)[0] for q in qs])
    out = interval(qs, ll)
    out["loglik_below_best"] = {f"{q:g}": round(float(ll.max() - v), 1) for q, v in zip(qs, ll)
                                if q in (0.1, 0.2, 0.3, 0.5, 0.8, 1.0)}
    return out


def _curve(y, base, cell, eff, n, bins=BINS) -> dict:
    """Conversion per app load with 2, 3, 4-5 (6+) vehicles relative to 1, free of any q: exp(beta), its se."""
    bins = [b for b in bins if ((n >= b[0]) & (n <= b[1])).any()]
    X = np.stack([((n >= a) & (n <= b)).astype(float) for a, b in bins], axis=1)
    _, beta, se = fe_poisson(y, base, cell, eff, X)
    return {(f"{a}-{b}" if a != b else str(a)) if b < 10 ** 6 else f"{a}+": [round(float(np.exp(x)), 2), round(float(v), 2)]
            for (a, b), x, v in zip(bins, beta, se)}


def fit_capture_q_hourly(t: Tables, n0: np.ndarray, app_loads: np.ndarray, alone: np.ndarray,
                         service: np.ndarray, max_vehicles: int = MAX_VEHICLES, first_hour: int = FIRST_HOUR,
                         qs=Q_GRID) -> dict:
    """q on cell-hours (module docstring) with its interval, the free conversion curve to compare with
    (1 - (1 - q)**n) / q, and the checks: from the second month on, exactly one app load, every vehicle count,
    each month, app loads corrected for their rise with the vehicles."""
    D = len(t.dates)
    R = t.starts.astype(float)
    hours = np.arange(24) >= first_hour
    base = (alone & hours[None, :])[:, :, None] & service[None, None, :]
    with_vehicle = base & (n0 >= 1)
    every = with_vehicle & (app_loads >= 1)
    rows = every & (n0 <= max_vehicles)
    days = np.flatnonzero(alone.any(axis=1))
    dates = np.array([str(d) for d in t.dates])
    rep = {"first_day": str(dates[days[0]]), "last_day": str(dates[days[-1]]), "days": int(len(days)),
           "hours": f"{first_hour}-23 local, seen on their own", "max_vehicles": max_vehicles,
           "rides_in_cell_hours_with_a_vehicle": float(R[with_vehicle].sum()),
           "of_which_without_an_app_load_in_the_cell_hour": float(R[with_vehicle & (app_loads == 0)].sum()),
           "cell_hours": int(rows.sum()), "rides": float(R[rows].sum()), "app_loads": float(app_loads[rows].sum()),
           "cell_hours_by_vehicles": {str(k): int((every & (n0 == k)).sum()) for k in range(1, 6)}
           | {"6+": int((every & (n0 >= 6)).sum())}}

    def fit(mask, with_curve=True, base_scale=None):
        d, h, c = np.nonzero(mask)
        y, a, n = R[mask], app_loads[mask], n0[mask]
        if not y.sum():
            return {"cell_hours": int(mask.sum()), "rides": 0.0, "q": None}
        if base_scale is not None:
            a = a * base_scale(n)
        out = {"cell_hours": int(mask.sum()), "rides": float(y.sum())} | _profile(y, a, c, d * 24 + h, n, qs)
        if with_curve:
            out["conversion_vs_1_vehicle"] = _curve(y, a, c, d * 24 + h, n)
        return out

    main = fit(rows)
    rep.update({k: main[k] for k in ("q", "ci95", "loglik_below_best", "conversion_vs_1_vehicle")})
    rep["curve_of_q_vs_1_vehicle"] = {k: round((1 - (1 - rep["q"]) ** n) / rep["q"], 2)
                                      for k, n in (("2", 2), ("3", 3), ("4-5", 4.5))}

    checks = {}
    month = np.array([d[:7] for d in dates])
    first = month[days[0]]
    checks["from the second month"] = fit(rows & (month > first)[:, None, None], False)
    checks["exactly one app load"] = fit(rows & (app_loads == 1))
    checks["every vehicle count (6+ too)"] = fit(every)
    for m in sorted(set(month[days])):
        checks[f"month {m}"] = fit(rows & (month == m)[:, None, None], False)

    # Do app loads rise with the vehicles? Cell and day x hour effects, all the service cell-hours.
    d, h, c = np.nonzero(base)
    X = np.c_[(n0[base] >= 1).astype(float), np.log(np.maximum(n0[base], 1))]
    _, beta, se = fe_poisson(app_loads[base], np.ones(int(base.sum())), c, d * 24 + h, X)
    el = float(beta[1])
    rep["app_loads_vs_vehicles"] = {"any_vehicle_factor": [round(float(np.exp(beta[0])), 2), round(float(se[0]), 3)],
                                    "elasticity_to_n_when_present": [round(el, 3), round(float(se[1]), 3)]}
    checks[f"app loads / n^{el:.2f} (all of their rise with the vehicles taken as induced)"] = fit(
        rows, base_scale=lambda n: np.power(n, -el))
    rep["checks"] = checks
    return rep
