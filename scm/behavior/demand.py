"""Latent demand per cell and hour, as an interpretable Poisson formula with supply exposure.

    starts[d, h, c] ~ Poisson( present[d, h, c] * exp(eta[d, h, c]) )
    eta = cell features . beta_c  +  time features(d, h) . beta_t  +  sum_f z[c, f] * gamma[f, band(d, h)]

`present` is the share of the hour in which the cell held at least one rentable vehicle
(`scm.behavior.supply`), which is how FleetTwin serves requests (same cell, any free rentable
vehicle). `exp(eta)` is therefore the latent request rate FleetTwin should receive: requests per
hour in the cell, whether or not a vehicle is there.

The design is kept structured (cell part, day-hour part, function x band interactions) so that the
gradient is a handful of grouped sums: no dense row-by-feature matrix is built.

The fit runs in PyTorch (float64) on the GPU when there is one (`scm.behavior.device`). The
loss and gradient are computed on the full day-hour x cell grid, with zero exposure and zero
starts outside the observation rows, so the grouped sums become plain row and column sums and a
small matrix product: no scatter, and the same result on every run. SciPy's L-BFGS-B drives the
search, as before; only the parameter vector (about 150 numbers) moves between CPU and GPU.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from sklearn.preprocessing import SplineTransformer

from scm.behavior import device as dev
from scm.behavior.data import Tables, band_of_hour, function_columns
from scm.profiler.osm import FEATURES

N_BANDS = 8


# Seasonal norm of the daily maximum in Milan (deg C), fitted on the 2025-26 window of the clean data:
# norm(doy) = a0 + a1 cos(2 pi doy / 365.25) + b1 sin(2 pi doy / 365.25). Set by `fit_seasonal_norm`.
SEASONAL_NORM = np.array([19.5, -9.5, -2.5])


def seasonal_norm(doy: np.ndarray) -> np.ndarray:
    w = 2 * np.pi * doy / 365.25
    return SEASONAL_NORM[0] + SEASONAL_NORM[1] * np.cos(w) + SEASONAL_NORM[2] * np.sin(w)


def fit_seasonal_norm(daily: pd.DataFrame) -> np.ndarray:
    ok = daily.temp_max_c.notna()
    w = 2 * np.pi * daily.doy[ok].to_numpy() / 365.25
    X = np.c_[np.ones(ok.sum()), np.cos(w), np.sin(w)]
    coef, *_ = np.linalg.lstsq(X, daily.temp_max_c[ok].to_numpy(), rcond=None)
    SEASONAL_NORM[:] = coef
    return coef


def time_design(daily: pd.DataFrame, spline: SplineTransformer | None = None):
    """Day-hour design [D*24, P]: hour x day-type, weekday, annual Fourier, rain, temperature, holiday."""
    D = len(daily)
    hours = np.tile(np.arange(24), D)
    dtype = np.repeat(daily.day_type.to_numpy(), 24)
    cols, names = [], []
    hd = np.zeros((D * 24, 48))
    hd[np.arange(D * 24), dtype * 24 + hours] = 1
    cols.append(hd)
    names += [f"hour{h:02d}_{'weekend' if t else 'weekday'}" for t in (0, 1) for h in range(24)]
    dow = np.repeat(daily.dow.to_numpy(), 24)
    for k in range(1, 5):                          # Tue..Fri vs Monday; weekends are in the day type
        cols.append(((dow == k) & (dtype == 0)).astype(float)[:, None])
        names.append(f"dow{k}")
    doy = np.repeat(daily.doy.to_numpy(), 24)
    for k in (1, 2):
        cols.append(np.c_[np.sin(2 * np.pi * k * doy / 365.25), np.cos(2 * np.pi * k * doy / 365.25)])
        names += [f"season_sin{k}", f"season_cos{k}"]
    precip = np.repeat(daily.precip_mm.fillna(daily.precip_mm.median()).to_numpy(), 24)
    cols.append(np.c_[(precip >= 1).astype(float), np.log1p(precip)])
    names += ["rain_day", "log_precip_mm"]
    # Temperature as an anomaly from the seasonal norm (the season terms already carry the norm):
    # "warmer than usual for the date" is the weather lever, kept separate from the season.
    temp_day = daily.temp_max_c.fillna(daily.temp_max_c.median()).to_numpy()
    anomaly = (temp_day - seasonal_norm(daily.doy.to_numpy())) / 5.0
    cols.append(np.repeat(anomaly, 24)[:, None])
    names.append("temp_anomaly_per_5C")
    cols.append(np.repeat(daily.is_holiday.to_numpy().astype(float), 24)[:, None])
    names.append("holiday")
    return np.hstack(cols), names, spline, band_of_hour(hours, dtype)


@dataclass
class DemandFormula:
    cell_cols: list[int]
    use_interactions: bool = True
    alpha_cell: float = 10.0
    alpha_time: float = 1.0
    alpha_inter: float = 30.0
    beta_c: np.ndarray = None
    beta_t: np.ndarray = None
    gamma: np.ndarray = None
    time_names: list[str] = field(default_factory=list)
    spline: SplineTransformer = None
    info: dict = field(default_factory=dict)
    device: str | None = None       # "cuda", "cpu" or None/"auto" (CUDA when available)
    alpha_u: float | None = None    # ridge on a per-cell intercept u_c (M1); None = no cell effect
    u: np.ndarray = None            # [C] cell effect; 0 where the cell has no observation rows

    # --------------------------------------------------------------------------- fitting
    def fit(self, t: Tables, present: np.ndarray, rows: np.ndarray | None = None, use_exposure: bool = True):
        t0 = time.perf_counter()
        where = dev.resolve(self.device)
        self.seasonal_norm = fit_seasonal_norm(t.daily).copy()
        T_np, self.time_names, self.spline, band = time_design(t.daily)
        Zc_np = t.z[:, self.cell_cols]
        Zf_np = t.z[:, function_columns(t)] if self.use_interactions else np.zeros((len(t.cells), 0))
        Y_np, E_np = grid_of(t, present, rows, use_exposure)
        nC, nT, nF = Zc_np.shape[1], T_np.shape[1], Zf_np.shape[1]
        nU = len(t.cells) if self.alpha_u is not None else 0

        Zc, T, Zf = (dev.tensor(a, where) for a in (Zc_np, T_np, Zf_np))
        Y, E = dev.tensor(Y_np, where), dev.tensor(E_np, where)
        band_t = torch.as_tensor(band, dtype=torch.long, device=where)
        B = torch.zeros((N_BANDS, len(band)), dtype=dev.DTYPE, device=where)    # [8, DH] one-hot band
        B[band_t, torch.arange(len(band), device=where)] = 1.0
        a_cell, a_time, a_inter = self.alpha_cell, self.alpha_time, self.alpha_inter

        def unpack(x):
            k = nC + nT + nF * N_BANDS
            return x[:nC], x[nC:nC + nT], x[nC + nT:k].reshape(nF, N_BANDS), x[k:k + nU]

        def objective(x_np):
            x = dev.tensor(x_np, where)
            bc, bt, g, u = unpack(x)
            eta = (T @ bt)[:, None] + (Zc @ bc)[None, :]                       # [DH, C]
            if nF:
                eta = eta + (Zf @ g)[:, band_t].T
            if nU:
                eta = eta + u[None, :]
            mu = E * torch.exp(torch.clamp(eta, -30, 20))
            r = mu - Y
            loss = (mu - Y * torch.log(torch.clamp_min(mu, 1e-300))).sum()
            loss = loss + 0.5 * (a_cell * bc @ bc + a_time * bt @ bt + a_inter * (g * g).sum())
            gc = Zc.T @ r.sum(dim=0) + a_cell * bc
            gt = T.T @ r.sum(dim=1) + a_time * bt
            gg = (Zf.T @ (B @ r).T) + a_inter * g if nF else g
            parts = [gc, gt, gg.reshape(-1)]
            if nU:
                loss = loss + 0.5 * self.alpha_u * u @ u
                parts.append(r.sum(dim=0) + self.alpha_u * u)
            grad = torch.cat(parts)
            return float(loss), grad.cpu().numpy()

        x0 = np.zeros(nC + nT + nF * N_BANDS + nU)
        x0[nC:nC + 48] = np.log(max(Y_np.sum(), 1) / max(E_np.sum(), 1e-9))
        res = minimize(objective, x0, jac=True, method="L-BFGS-B", options={"maxiter": 3000})
        self.beta_c, self.beta_t, self.gamma, u = (np.asarray(p) for p in unpack(res.x))
        self.u = u if nU else None
        self.info = {"converged": bool(res.success), "iterations": int(res.nit),
                     "rows": int((E_np > 0).sum()), "rides": float(Y_np.sum()), "loss": float(res.fun),
                     "device": str(where), "seconds": round(time.perf_counter() - t0, 2)}
        return self

    # --------------------------------------------------------------------------- prediction
    def log_rate(self, t: Tables, daily: pd.DataFrame | None = None, z: np.ndarray | None = None) -> np.ndarray:
        """eta [D, 24, C]: log latent requests per hour, for the days in `daily` (default: t.daily)
        and cell features `z` (default: t.z; another city's standardised features for transfer)."""
        daily = t.daily if daily is None else daily
        z = t.z if z is None else z
        SEASONAL_NORM[:] = self.seasonal_norm
        T, _, _, band = time_design(daily, self.spline)
        D = len(daily)
        eta = (T @ self.beta_t)[:, None] + (z[:, self.cell_cols] @ self.beta_c)[None, :]
        if self.use_interactions:
            Zf = z[:, function_columns(t)]
            eta = eta + (Zf @ self.gamma)[:, band].T
        if getattr(self, "u", None) is not None and z.shape == t.z.shape and np.array_equal(z, t.z):
            eta = eta + self.u[None, :]          # the cell effect belongs to these cells: not for transfers
        return eta.reshape(D, 24, z.shape[0])

    def coefficients(self, t: Tables) -> pd.DataFrame:
        rows = [("cell", t.z_names[i], v) for i, v in zip(self.cell_cols, self.beta_c)]
        rows += [("time", n, v) for n, v in zip(self.time_names, self.beta_t)]
        if self.use_interactions:
            fn = [t.z_names[i] for i in function_columns(t)]
            rows += [("function_x_band", f"{fn[i]}@band{bb}", self.gamma[i, bb])
                     for i in range(len(fn)) for bb in range(N_BANDS)]
        out = pd.DataFrame(rows, columns=["block", "term", "coef"])
        out["effect_pct_per_sd"] = 100 * (np.exp(out.coef) - 1)
        return out


def rows_of(t: Tables, present: np.ndarray, rows: np.ndarray | None, use_exposure: bool = True):
    """Observation rows (d, h, c, y, e). With exposure: cell-hours with a vehicle present, plus the
    few cell-hours with a ride but no rebuilt vehicle (exposure floored at one slot, 1/12)."""
    y_all = t.starts
    if use_exposure:
        mask = (present > 0) | (y_all > 0)
    else:
        mask = np.ones_like(y_all, bool)
    if rows is not None:
        mask &= rows
    d, h, c = np.nonzero(mask)
    y = y_all[d, h, c].astype(float)
    e = np.maximum(present[d, h, c], 1 / 12).astype(float) if use_exposure else np.ones(len(y))
    return d, h, c, y, e


def grid_of(t: Tables, present: np.ndarray, rows: np.ndarray | None = None, use_exposure: bool = True):
    """The rows of `rows_of` laid on the full [D*24, C] grid: starts Y and exposure E, both zero
    outside the observation rows, so a sum over the grid equals the sum over those rows."""
    y_all = t.starts
    if use_exposure:
        mask = (present > 0) | (y_all > 0)
        e = np.maximum(present, 1 / 12)
    else:
        mask = np.ones_like(y_all, bool)
        e = np.ones(y_all.shape)
    if rows is not None:
        mask &= rows
    D, H, C = y_all.shape
    Y = np.where(mask, y_all, 0).astype(float).reshape(D * H, C)
    E = np.where(mask, e, 0).astype(float).reshape(D * H, C)
    return Y, E


def urban_dna_columns(t: Tables) -> list[int]:
    return [i for i, n in enumerate(t.z_names) if n in FEATURES]


def poisson_deviance(y: np.ndarray, mu: np.ndarray) -> float:
    mu = np.maximum(mu, 1e-12)
    term = np.where(y > 0, y * np.log(np.maximum(y, 1e-12) / mu), 0.0)
    return float(2 * (term - (y - mu)).sum())
