"""Where rides go: a multinomial logit over the destination cells of the service area.

    U[n, j] = beta_dist * log1p(km[o, j]) + beta_same * [j == o]
              + z[j] . delta                         (what the destination is)
              + zf[j] . Delta[:, band(n)]            (which functions attract in that time band)
              + zf[o]' Gamma zf[j]                   (origin function -> destination function)
              + kappa * log1p(bonus_pct[j, t(n)] / 10)  (bonus-zone lever, saturating in the discount)

The bonus term is kept additive and separate on purpose: FleetTwin (or an RL policy) can change a
bonus during an episode and recombine `base utility + kappa * log1p(pct / 10)` with a softmax in torch,
without reloading tables. The bonus effect is identified from zones being opened, closed and
re-priced over the year (versions of `parking_bonus_areas`).

The fit runs in PyTorch (float64) on the GPU when there is one (`scm.behavior.device`); SciPy's
L-BFGS-B drives the search, as before. `_utility` is the one formula for both NumPy arrays
(tables, log-loss) and torch tensors (fitting).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import h3
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from scipy.special import logsumexp

from scm.behavior import device as dev
from scm.behavior.data import Tables, band_of_hour, function_columns
from scm.projection.build import local_time

N_BANDS = 8


def _utility(km, same, z, zf_all, zf_j, o, band, p):
    """Utility without the bonus term, [N, J]. Works on NumPy arrays and on torch tensors alike."""
    u = p["dist"] * km[o] + p["same"] * same[o]
    if z.shape[1]:
        u = u + (z @ p["delta"])[None, :] + (zf_j @ p["Delta"]).T[band] + (zf_all[o] @ p["Gamma"]) @ zf_j.T
    return u


def bonus_by_day(t: Tables, zones: pd.DataFrame) -> np.ndarray:
    """[D, C] bonus % active in each cell on each date (max over zones; 0 where none)."""
    out = np.zeros((len(t.dates), len(t.cells)))
    first = pd.to_datetime(zones.first_seen_utc, utc=True).dt.tz_convert("Europe/Rome").dt.tz_localize(None)
    last = pd.to_datetime(zones.last_seen_utc, utc=True).dt.tz_convert("Europe/Rome").dt.tz_localize(None)
    dates = pd.to_datetime(t.dates)
    for z, a, b in zip(zones.itertuples(), first, last):
        inner = z.geometry_wkt[z.geometry_wkt.index("((") + 2: z.geometry_wkt.rindex("))")]
        ring = [tuple(map(float, pt.split())) for pt in inner.split(",")]
        cells = {c for c in h3.polygon_to_cells(h3.LatLngPoly([(la, lo) for lo, la in ring]), t.index.res)}
        cells.add(h3.latlng_to_cell(z.centroid_lat, z.centroid_lon, t.index.res))
        idx = [t.index.index[c] for c in cells if c in t.index.index]
        live = (dates >= a.normalize() - pd.Timedelta(days=1)) & (dates <= b.normalize() + pd.Timedelta(days=1))
        if idx and live.any():
            out[np.ix_(np.where(live)[0], idx)] = np.maximum(out[np.ix_(np.where(live)[0], idx)], z.bonus_pct)
    return out


@dataclass
class Trips:
    o: np.ndarray       # origin cell
    j: np.ndarray       # destination position in `alts`
    band: np.ndarray
    day: np.ndarray     # date index


def ride_table(t: Tables, rides: pd.DataFrame, alts: np.ndarray) -> Trips:
    ok = rides[rides.is_clean].copy()
    ok["o"], ok["d"] = t.index(ok.h3_origin.tolist()), t.index(ok.h3_dest.tolist())
    pos = {c: k for k, c in enumerate(alts)}
    ok = ok[(ok.o >= 0) & ok.d.isin(pos)]
    loc = local_time(ok.start_utc)
    day = loc.dt.tz_localize(None).dt.normalize().values.astype("datetime64[D]")
    di = {d: i for i, d in enumerate(t.dates)}
    dayi = np.array([di.get(x, -1) for x in day])
    dtype = t.daily.day_type.to_numpy()[np.maximum(dayi, 0)]
    keep = dayi >= 0
    return Trips(o=ok.o.to_numpy()[keep], j=ok.d.map(pos).to_numpy()[keep],
                 band=band_of_hour(loc.dt.hour.to_numpy(), dtype)[keep], day=dayi[keep])


@dataclass
class DestinationFormula:
    alts: np.ndarray                     # destination cells (service area), world-model indices
    alpha: float = 5.0
    use_bonus: bool = True
    use_features: bool = True
    bonus_transform: str = "log"           # "linear": pct/10; "log": log1p(pct/10), saturating
    params: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)
    device: str | None = None              # "cuda", "cpu" or None/"auto" (CUDA when available)

    def _parts(self, t: Tables):
        km = np.log1p(t.trip_distance_m[:, self.alts] / 1000)       # [C, J]
        same = (np.arange(t.z.shape[0])[:, None] == self.alts[None, :]).astype(float)
        z = t.z[self.alts] if self.use_features else np.zeros((len(self.alts), 0))
        zf_all = t.z[:, function_columns(t)] if self.use_features else np.zeros((t.z.shape[0], 0))
        return km, same, z, zf_all

    def utility_base(self, t: Tables, o: np.ndarray, band: np.ndarray, p: dict | None = None) -> np.ndarray:
        """Utility without the bonus term, [N, J]."""
        p = self.params if p is None else p
        km, same, z, zf_all = self._parts(t)
        return _utility(km, same, z, zf_all, zf_all[self.alts], o, band, p)

    def fit(self, t: Tables, trips: Trips, bonus: np.ndarray):
        t0 = time.perf_counter()
        where = dev.resolve(self.device)
        km, same, z, zf_all = self._parts(t)
        zf_j = zf_all[self.alts]
        nz, nf = z.shape[1], zf_j.shape[1]
        sizes = {"dist": 1, "same": 1, "kappa": 1, "delta": nz, "Delta": nf * N_BANDS, "Gamma": nf * nf}
        keys = list(sizes)
        B_np = self.bonus_term(bonus[trips.day][:, self.alts]) if self.use_bonus else np.zeros((len(trips.o), len(self.alts)))
        km, same, z, zf_all, zf_j, B = (dev.tensor(a, where) for a in (km, same, z, zf_all, zf_j, B_np))
        o, j, band = (torch.as_tensor(a, dtype=torch.long, device=where) for a in (trips.o, trips.j, trips.band))
        N = len(trips.o)
        n = torch.arange(N, device=where)
        Ob = torch.zeros((N_BANDS, N), dtype=dev.DTYPE, device=where)      # [8, N] one-hot band
        Ob[band, n] = 1.0
        km_o, same_o, zf_o = km[o], same[o], zf_all[o]

        def unpack(x):
            out, k = {}, 0
            for key in keys:
                out[key] = x[k:k + sizes[key]]
                k += sizes[key]
            out["dist"], out["same"], out["kappa"] = out["dist"][0], out["same"][0], out["kappa"][0]
            out["Delta"] = out["Delta"].reshape(nf, N_BANDS)
            out["Gamma"] = out["Gamma"].reshape(nf, nf)
            return out

        def objective(x_np):
            p = unpack(dev.tensor(x_np, where))
            u = _utility(km, same, z, zf_all, zf_j, o, band, p) + p["kappa"] * B
            lse = torch.logsumexp(u, dim=1)
            P = torch.exp(u - lse[:, None])
            loss = (lse - u[n, j]).sum()
            R = -P
            R[n, j] += 1                                    # observed minus expected, [N, J]
            g = {"dist": -(R * km_o).sum(), "same": -(R * same_o).sum(), "kappa": -(R * B).sum(),
                 "delta": -(z.T @ R.sum(dim=0)) if nz else torch.zeros_like(p["delta"])}
            if nf:
                g["Delta"] = -(zf_j.T @ (Ob @ R).T)
                g["Gamma"] = -(zf_o.T @ R @ zf_j)
            else:
                g["Delta"], g["Gamma"] = torch.zeros_like(p["Delta"]), torch.zeros_like(p["Gamma"])
            reg = {k: self.alpha for k in ("delta", "Delta", "Gamma")}
            for k, a in reg.items():
                loss = loss + 0.5 * a * (p[k] ** 2).sum()
                g[k] = g[k] + a * p[k]
            return float(loss), torch.cat([g[k].reshape(-1) for k in keys]).cpu().numpy()

        x0 = np.zeros(sum(sizes.values()))
        x0[0] = -1.0
        bounds = [(None, 0)] + [(None, None)] * (len(x0) - 1)       # farther is never more attractive
        if not self.use_bonus:
            bounds[2] = (0, 0)
        res = minimize(objective, x0, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 2000})
        self.params = unpack(res.x)
        self.info = {"converged": bool(res.success), "iterations": int(res.nit), "trips": int(len(trips.o)),
                     "log_loss_per_trip": float(res.fun / len(trips.o)),
                     "device": str(where), "seconds": round(time.perf_counter() - t0, 2)}
        return self

    def bonus_term(self, pct: np.ndarray) -> np.ndarray:
        return np.log1p(pct / 10) if self.bonus_transform == "log" else pct / 10

    def log_loss(self, t: Tables, trips: Trips, bonus: np.ndarray) -> float:
        B = self.bonus_term(bonus[trips.day][:, self.alts]) if self.use_bonus else 0
        u = self.utility_base(t, trips.o, trips.band) + self.params["kappa"] * B
        return float((logsumexp(u, axis=1) - u[np.arange(len(trips.o)), trips.j]).mean())

    def tables(self, t: Tables) -> tuple[np.ndarray, np.ndarray]:
        """Base utility [8, C, J] for every origin and band (bonus excluded) and kappa, for export."""
        C = t.z.shape[0]
        o = np.repeat(np.arange(C), N_BANDS)
        b = np.tile(np.arange(N_BANDS), C)
        u = self.utility_base(t, o, b).reshape(C, N_BANDS, -1).transpose(1, 0, 2)
        return u, self.params["kappa"]
