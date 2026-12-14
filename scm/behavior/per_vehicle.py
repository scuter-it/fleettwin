"""Demand per vehicle and the ride balance per time band, from the clean data.

Why: in the observed data rides in a cell grow with the rentable vehicles in it, well beyond what a per-cell
demand served as min(requests, vehicles) gives at the observed rates (the measured curve is kept with the
private model). With per-cell demand the simulated fleet has no restoring
force: any imbalance of the ride flows piles vehicles up over the days. FleetTwin reads `vehicle_exponent` from
the world model and then draws requests per vehicle (Poisson(lam * n**theta) per cell).

Three things are measured on the rides. The formulas on cell features stay as the fallback where rides are few
(a cell without history, another city, a scenario that changes features):

1. theta: Poisson regression of the starts in a cell-hour on log(n), n = rentable vehicles at the start of the
   hour, with cell x hour x day-type and day x hour effects (weather, season and events cancel out).
2. demand per vehicle: the demand formula refitted with exposure = mean over the hour of n**theta, times a
   factor per time band and cell: the data where there are many rides, the formula where there are few.
3. destinations: the logit times a factor per time band and pair of places, level by level: between zones of
   ~36 km2 (H3 6), then ~5 km2 (H3 7), then cell pairs. The coarse levels carry the tides (the morning flow
   toward work, the evening one back), the cell pairs the recurring trips. The balance of each zone per band
   follows from them.

Users instead of vehicles (7 Dec 2026, `capture_q`): the same factors fitted on users per cell, each caught by
one of the n vehicles in the cell with probability 1 - (1 - q)**n. q = 1 gives exposure = share of the hour with at
least one vehicle, the per-cell schema FleetTwin main and format B read (users who find no vehicle stay lost or
walk, R7); q < 1 would need a FleetTwin engine change. q is measured from the Atom app heatmap
(scm.behavior.capture): at daily resolution it is 1, with biases toward 1 listed there.

Every factor is (rides seen + k) / (rides expected by the level below + k): the posterior mean of a
Gamma-Poisson model where the true factors scatter around 1 with variance 1/k. k is estimated from the data
themselves, by maximum marginal (negative binomial) likelihood: empirical Bayes, deterministic, on all days, a
k per level. A level whose data scatter no more than chance gets k = inf and drops out by itself, so the zone
sizes need no choosing and a city with more rides keeps finer levels. Nothing is tuned on a simulation.
As a check only, the same is redone on the even days and scored on the odd ones (Poisson deviance of the
starts per cell and band, log-loss of each ride's destination), against the formulas alone.
"""

from __future__ import annotations

import time

import h3
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import gammaln, logsumexp

from scm.behavior.data import Tables, band_of_hour
from scm.behavior.demand import DemandFormula
from scm.behavior.destinations import N_BANDS, DestinationFormula, Trips, bonus_by_day, ride_table
from scm.behavior.supply import build_supply

DEST_LEVELS = (6, 7)       # H3 resolutions of the zone levels above the cells (~36 and ~5 km2)
K_MAX = 1e5                # above this the factors do not scatter beyond chance: k = inf (formula only)
LEVEL_NAMES = tuple(f"h3 {r}" for r in DEST_LEVELS) + ("cell",)


# ------------------------------------------------------------------------------------------------ vehicles
def vehicle_counts(t: Tables, rides: pd.DataFrame, tasks: pd.DataFrame):
    """Rentable vehicles per cell: at the start of each hour [D, 24, C] and per 5-minute slot, with the slot's
    day and hour, for the exposure of a given theta."""
    s = build_supply(rides, tasks, t.index, len(t.cells), str(t.dates[0]), str(t.dates[-1]))
    di = {d: i for i, d in enumerate(t.dates)}
    day = np.array([di.get(d, -1) for d in s.slot_date])
    ok = day >= 0
    first = np.r_[True, (s.slot_hour[1:] != s.slot_hour[:-1]) | (s.slot_date[1:] != s.slot_date[:-1])] & ok
    D, C = len(t.dates), len(t.cells)
    n0 = np.zeros((D, 24, C), np.int32)
    n0[day[first], s.slot_hour[first]] = s.counts[first]
    return n0, s.counts[ok], day[ok], s.slot_hour[ok]


def _hour_mean(values: np.ndarray, day, hour, D: int) -> np.ndarray:
    """[D, 24, C] mean over each hour's 5-minute slots of per-slot values [S, C]."""
    out = np.zeros((D, 24, values.shape[1]))
    n = np.zeros((D, 24))
    np.add.at(out, (day, hour), values)
    np.add.at(n, (day, hour), 1)
    return out / np.maximum(n, 1)[..., None]


def vehicle_exposure(counts, day, hour, theta: float, D: int) -> np.ndarray:
    """[D, 24, C] mean over the hour's 5-minute slots of n**theta (0 where no vehicle)."""
    return _hour_mean(np.power(counts.astype(float), theta), day, hour, D)


def capture(n, q: float) -> np.ndarray:
    """Probability that a user in a cell with n vehicles finds one: 1 - (1 - q)**n (0 without vehicles)."""
    if not 0.0 < q <= 1.0:
        raise ValueError("q must be in (0, 1]")
    return 1.0 - np.power(1.0 - q, np.asarray(n, float))


def capture_exposure(counts, day, hour, q: float, D: int) -> np.ndarray:
    """[D, 24, C] mean over the hour's 5-minute slots of 1 - (1 - q)**n. q = 1: share of the hour with at least
    one vehicle (the exposure of the per-cell demand formula)."""
    return _hour_mean(capture(counts, q), day, hour, D)


def fit_theta(t: Tables, n0: np.ndarray, service: np.ndarray, days: np.ndarray | None = None,
              iterations: int = 150) -> dict:
    """theta in starts ~ n**theta, Poisson with cell x hour x day-type and day x hour effects, on the cell-hours
    of the service area with at least one vehicle at the start of the hour (and of `days`, when given)."""
    D, H, C = n0.shape
    mask = (n0 >= 1) & service[None, None, :]
    if days is not None:
        mask &= days[:, None, None]
    y = t.starts[mask].astype(float)
    x = np.log(n0[mask].astype(float))
    dtype = t.daily.day_type.to_numpy()
    s1 = np.broadcast_to(np.arange(C)[None, None, :] * 48 + 24 * dtype[:, None, None]
                         + np.arange(24)[None, :, None], mask.shape)[mask]
    s2 = np.broadcast_to(np.arange(D)[:, None, None] * 24 + np.arange(24)[None, :, None], mask.shape)[mask]
    _, s1 = np.unique(s1, return_inverse=True)
    _, s2 = np.unique(s2, return_inverse=True)
    theta, a2 = 0.5, np.zeros(s2.max() + 1)
    for _ in range(iterations):
        a1 = np.log(np.bincount(s1, y) + 1e-12) - np.log(np.bincount(s1, np.exp(theta * x + a2[s2])))
        a2 = np.log(np.bincount(s2, y) + 1e-12) - np.log(np.bincount(s2, np.exp(theta * x + a1[s1])))
        mu = np.exp(theta * x + a1[s1] + a2[s2])
        theta += float(((y - mu) * x).sum() / (mu * x * x).sum())
    info = float((mu * x * x).sum())
    return {"theta": float(theta), "se": float(1 / np.sqrt(info)), "cell_hours": int(mask.sum()),
            "rides": float(y.sum())}


# ------------------------------------------------------------------------------------------------ starts
def band_grid(t: Tables) -> np.ndarray:
    """[D, 24] time band (0..7) of each day and hour."""
    dtype = t.daily.day_type.to_numpy()
    return band_of_hour(np.arange(24)[None, :], dtype[:, None])


def per_band(values: np.ndarray, bands: np.ndarray, days: np.ndarray) -> np.ndarray:
    """[8, C] sums over the days in `days` of [D, 24, C] values, by time band."""
    out = np.zeros((N_BANDS, values.shape[2]))
    for b in range(N_BANDS):
        out[b] = values[days][bands[days] == b].sum(axis=0)
    return out


def shrunk_factor(observed: np.ndarray, expected: np.ndarray, k: float) -> np.ndarray:
    """(observed + k) / (expected + k): the data where they are many, 1 (the formula) where they are few."""
    if np.isinf(k):
        return np.ones_like(expected)
    return (observed + k) / (expected + k)


def empirical_bayes_k(observed: np.ndarray, expected: np.ndarray) -> float:
    """k of the Gamma(k, k) scatter of the true factors around 1, by maximum marginal likelihood.

    observed ~ Poisson(expected * r), r ~ Gamma(shape k, rate k) => observed ~ negative binomial with mean
    `expected` and variance expected + expected**2 / k. Entries with expected = 0 carry no information.
    Returns inf (the formula alone) when the negative binomial does not beat Poisson chance: likelihood ratio
    below 2.71, the 5% test of a variance at the boundary (half chi-square with one degree of freedom)."""
    y, e = np.asarray(observed, float).ravel(), np.asarray(expected, float).ravel()
    keep = e > 0
    y, e = y[keep], e[keep]
    if not len(y):
        return np.inf

    def nll(log_k):
        k = np.exp(log_k)
        return -float((gammaln(y + k) - gammaln(k) + k * np.log(k / (k + e)) + y * np.log(e / (k + e))).sum())

    res = minimize_scalar(nll, bounds=(np.log(1e-3), np.log(K_MAX)), method="bounded", options={"xatol": 1e-5})
    poisson = -float((y * np.log(e) - e).sum())                 # same terms dropped as in nll
    if 2 * (poisson - res.fun) < 2.71:
        return np.inf
    return float(np.exp(res.x))


def poisson_deviance(y: np.ndarray, mu: np.ndarray) -> float:
    mu = np.maximum(mu, 1e-12)
    return float(2 * (np.where(y > 0, y * np.log(np.maximum(y, 1e-12) / mu), 0.0) - (y - mu)).sum())


def refit_demand(base: DemandFormula, t: Tables, exposure: np.ndarray, rows=None, device=None) -> DemandFormula:
    """The demand formula of `base` (same features and strengths) fitted with exposure n**theta: its rate is
    the requests of one available vehicle, the unit FleetTwin's per-vehicle demand expects."""
    return DemandFormula(cell_cols=list(base.cell_cols), use_interactions=base.use_interactions,
                         alpha_cell=base.alpha_cell, alpha_time=base.alpha_time, alpha_inter=base.alpha_inter,
                         device=device).fit(t, exposure, rows=rows)


# ------------------------------------------------------------------------------------------------ destinations
def zone_of(cells: list[str], res: int) -> np.ndarray:
    parents = [h3.cell_to_parent(c, res) if h3.get_resolution(c) > res else c for c in cells]
    ids = {p: i for i, p in enumerate(sorted(set(parents)))}
    return np.array([ids[p] for p in parents])


def destination_probabilities(form: DestinationFormula, t: Tables, trips: Trips, bonus: np.ndarray) -> np.ndarray:
    """[N, J] each ride's destination probabilities under the logit, with the bonus zones of its day."""
    u = form.utility_base(t, trips.o, trips.band)
    if form.use_bonus:
        u = u + form.params["kappa"] * form.bonus_term(bonus[trips.day][:, form.alts])
    return np.exp(u - logsumexp(u, axis=1, keepdims=True))


def zone_flows(P: np.ndarray, trips: Trips, zone: np.ndarray, alts: np.ndarray, G: int):
    """Rides and logit-expected rides [8, G, G] by band, origin zone and destination zone."""
    zj = zone[alts]
    onehot = np.zeros((len(alts), G))
    onehot[np.arange(len(alts)), zj] = 1.0
    seen = np.zeros((N_BANDS, G, G))
    np.add.at(seen, (trips.band, zone[trips.o], zj[trips.j]), 1.0)
    expected = np.zeros((N_BANDS, G, G))
    np.add.at(expected, (trips.band, zone[trips.o]), P @ onehot)
    return seen, expected


def corrected(P: np.ndarray, trips: Trips, zone: np.ndarray, alts: np.ndarray, factor: np.ndarray) -> np.ndarray:
    Q = P * factor[trips.band[:, None], zone[trips.o][:, None], zone[alts][None, :]]
    return Q / Q.sum(axis=1, keepdims=True)


def level_factors(P: np.ndarray, trips: Trips, cells: list[str], alts: np.ndarray, levels=DEST_LEVELS,
                  ks: list | None = None):
    """Destination factor per band and cell pair [8, C, C], built level by level: zones at each H3 resolution of
    `levels` (coarse first), then the cells themselves. Each level's factor is (seen + k) / (expected + k) with
    `expected` from the logit already corrected by the levels above; k per level from `ks`, or by empirical
    Bayes when None. Returns (zone of each cell = the cell itself, factor, the k of each level)."""
    zones = [zone_of(cells, r) for r in levels] + [np.arange(len(cells))]
    total = np.ones((N_BANDS, len(cells), len(cells)))
    used = []
    Q = P
    for i, zone in enumerate(zones):
        seen, expected = zone_flows(Q, trips, zone, alts, zone.max() + 1)
        k = empirical_bayes_k(seen, expected) if ks is None else ks[i]
        f = shrunk_factor(seen, expected, k)
        Q = corrected(Q, trips, zone, alts, f)
        total = total * f[:, zone[:, None], zone[None, :]]
        used.append(k)
    return np.arange(len(cells)), total, used


def log_loss(P: np.ndarray, trips: Trips) -> float:
    return float(-np.log(np.maximum(P[np.arange(len(trips.o)), trips.j], 1e-300)).mean())


# ------------------------------------------------------------------------------------------------ all together
def fit_per_vehicle(fit, rides: pd.DataFrame, tasks: pd.DataFrame, zones: pd.DataFrame,
                    device: str | None = None, log=print, capture_q: float | None = None) -> dict:
    """theta, the per-vehicle demand formula, the start factors [8, C] and the destination factors [8, G, G]
    with their zone of each cell, plus a report: the empirical Bayes k's and the held-out check.

    With `capture_q` the demand formula and the start factors are of users per cell instead (exposure
    1 - (1 - q)**n), `vehicle_exponent` is None and theta stays in the report for comparison."""
    t0 = time.perf_counter()
    t = fit.tables
    service = fit.service
    D = len(t.dates)
    even = np.arange(D) % 2 == 0
    odd = ~even
    bands = band_grid(t)

    n0, counts, day, hour = vehicle_counts(t, rides, tasks)
    th_even = fit_theta(t, n0, service, even)
    th = fit_theta(t, n0, service)
    log(f"theta {th['theta']:.3f} (se {th['se']:.3f}; even days {th_even['theta']:.3f})")

    y = np.where(service[None, None, :], t.starts, 0).astype(float)

    def starts_expected(theta, rows):
        expo = (vehicle_exposure(counts, day, hour, theta, D) if capture_q is None
                else capture_exposure(counts, day, hour, capture_q, D))
        dem = refit_demand(fit.demand, t, expo, rows, device)
        mu = expo * np.exp(dem.log_rate(t))
        mu[:, :, ~service] = 0
        return dem, mu

    # ---- starts: k by empirical Bayes on all days
    alld = np.ones(D, bool)
    demand, mu = starts_expected(th["theta"], None)
    Y, E = per_band(y, bands, alld), per_band(mu, bands, alld)
    k_start = empirical_bayes_k(Y[:, service], E[:, service])
    start_factor = shrunk_factor(Y, E, k_start)
    log(f"starts: k {k_start:.3g} (empirical Bayes)")

    # check on held-out days: the same, fitted on the even days, scored on the odd ones
    _, mu_e = starts_expected(th_even["theta"], np.broadcast_to(even[:, None, None], t.starts.shape))
    Ye, Ee = per_band(y, bands, even), per_band(mu_e, bands, even)
    Yo, Eo = per_band(y, bands, odd), per_band(mu_e, bands, odd)
    k_even = empirical_bayes_k(Ye[:, service], Ee[:, service])
    starts_check = {}
    for name, k in (("formula only", np.inf), (f"empirical Bayes k {k_even:.3g}", k_even)):
        pred = Eo * shrunk_factor(Ye, Ee, k)
        pred *= Yo.sum() / pred.sum()
        starts_check[name] = round(poisson_deviance(Yo[:, service], pred[:, service]), 1)
    log(f"starts, held-out deviance: {starts_check}")

    # ---- destinations: one k per level by empirical Bayes, on all days
    bonus = bonus_by_day(t, zones)
    alts = fit.destinations.alts
    trips = ride_table(t, rides, alts)
    P = destination_probabilities(fit.destinations, t, trips, bonus)
    zone, dest_factor, dest_ks = level_factors(P, trips, t.cells, alts)
    log("destinations: k per level " + ", ".join(f"{n} {k:.3g}" for n, k in zip(LEVEL_NAMES, dest_ks)))

    def part(m):
        return Trips(o=trips.o[m], j=trips.j[m], band=trips.band[m], day=trips.day[m])

    tr_e, tr_o = part(even[trips.day]), part(odd[trips.day])
    d0 = fit.destinations
    dest_even = DestinationFormula(alts=alts, alpha=d0.alpha, use_bonus=d0.use_bonus, use_features=d0.use_features,
                                   bonus_transform=d0.bonus_transform, device=device).fit(t, tr_e, bonus)
    Pe = destination_probabilities(dest_even, t, tr_e, bonus)
    Po = destination_probabilities(dest_even, t, tr_o, bonus)
    z_e, f_e, ks_e = level_factors(Pe, tr_e, t.cells, alts)
    dest_check = {"logit only": round(log_loss(Po, tr_o), 5),
                  "empirical Bayes, k " + "/".join(f"{k:.3g}" for k in ks_e):
                      round(log_loss(corrected(Po, tr_o, z_e, alts, f_e), tr_o), 5)}
    log(f"destinations, held-out log-loss per ride: {dest_check}")

    report = {"exposure": "n**theta" if capture_q is None else f"users per cell: 1 - (1 - q)**n, q = {capture_q:g}",
              "capture_q": capture_q, "theta": th, "theta_even_days": th_even, "k_start": k_start, "starts_check_deviance": starts_check,
              "dest_levels": list(LEVEL_NAMES), "dest_k": dest_ks, "dest_check_log_loss": dest_check,
              "fitted_rides_per_day": round(float((E * start_factor).sum() / D), 1),
              "observed_rides_per_day": round(float(y.sum() / D), 1),
              "seconds": round(time.perf_counter() - t0, 1)}
    return {"vehicle_exponent": th["theta"] if capture_q is None else None, "capture_q": capture_q,
            "demand": demand, "start_factor": start_factor,
            "dest_zone": zone, "dest_factor": dest_factor, "report": report}
