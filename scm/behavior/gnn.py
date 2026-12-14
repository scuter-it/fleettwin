"""Challenger: a small graph network that corrects the demand formula's log-rate.

    eta_total[d, h, c] = eta_formula[d, h, c] + g( graph_embedding(c), time_embedding(d, h) )

The graph embedding mixes each hexagon's features with its neighbours' (two hand-written graph
convolutions over the H3 adjacency of the map). Training uses the same Poisson loss and the same
supply exposure as the formula, strong weight decay and early stopping on held-out training days.
It runs offline: FleetTwin only ever receives the resulting tables. Training and prediction run on
the GPU when there is one (`scm.behavior.device`).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import h3
import numpy as np
import torch

from scm.behavior import device as dev
from scm.behavior.data import Tables
from scm.behavior.demand import DemandFormula, rows_of, time_design


def adjacency(cells: list[str]) -> torch.Tensor:
    pos = {c: i for i, c in enumerate(cells)}
    A = torch.eye(len(cells))
    for i, c in enumerate(cells):
        for n in h3.grid_ring(c, 1):
            if n in pos:
                A[i, pos[n]] = 1.0
    return A / A.sum(dim=1, keepdim=True)


class _Net(torch.nn.Module):
    def __init__(self, n_feat: int, n_time: int, hidden: int = 16):
        super().__init__()
        self.g1 = torch.nn.Linear(n_feat, hidden)
        self.g2 = torch.nn.Linear(hidden, hidden)
        self.tm = torch.nn.Linear(n_time, 8)
        self.out = torch.nn.Sequential(torch.nn.Linear(hidden + 8, hidden), torch.nn.Tanh(), torch.nn.Linear(hidden, 1))
        torch.nn.init.zeros_(self.out[-1].weight)
        torch.nn.init.zeros_(self.out[-1].bias)       # starts exactly at the formula

    def forward(self, A, Z, T, c, dh):
        h = torch.tanh(A @ self.g1(Z))
        h = torch.tanh(A @ self.g2(h))
        x = torch.cat([h[c], torch.tanh(self.tm(T[dh]))], dim=1)
        return self.out(x).squeeze(1)


@dataclass
class GraphCorrection:
    base: DemandFormula
    epochs: int = 400
    weight_decay: float = 1e-2
    lr: float = 1e-2
    seed: int = 17
    info: dict = field(default_factory=dict)
    device: str | None = None       # "cuda", "cpu" or None/"auto" (CUDA when available); also used by `base`

    def fit(self, t: Tables, present: np.ndarray, rows: np.ndarray | None = None, use_exposure: bool = True):
        where = self._where = dev.resolve(self.device)
        if self.device is not None:
            self.base.device = self.device
        self.base.fit(t, present, rows=rows, use_exposure=use_exposure)
        torch.manual_seed(self.seed)
        T_np, _, _, _ = time_design(t.daily, self.base.spline)
        self._A = adjacency(t.cells).to(where)
        self._Z = torch.tensor(t.z, dtype=torch.float32, device=where)
        self._T = torch.tensor(T_np, dtype=torch.float32, device=where)
        self.net = _Net(t.z.shape[1], T_np.shape[1]).to(where)
        d, h, c, y, e = rows_of(t, present, rows, use_exposure)
        base_eta = self.base.log_rate(t)[d, h, c]
        days = np.unique(d)
        rng = np.random.default_rng(self.seed)
        val_days = set(rng.choice(days, max(1, len(days) // 10), replace=False))
        val = np.array([x in val_days for x in d])
        tt = lambda a, dt=torch.float32: torch.tensor(a, dtype=dt, device=where)
        C_, DH = tt(c, torch.long), tt(d * 24 + h, torch.long)
        Y, logE, B = tt(y), tt(np.log(e)), tt(base_eta)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        best, best_state, stale = np.inf, None, 0
        tr, va = torch.tensor(~val, device=where), torch.tensor(val, device=where)

        def loss_on(mask):
            eta = B[mask] + self.net(self._A, self._Z, self._T, C_[mask], DH[mask])
            return (torch.exp(logE[mask] + eta) - Y[mask] * (logE[mask] + eta)).mean()

        for epoch in range(self.epochs):
            opt.zero_grad()
            loss = loss_on(tr)
            loss.backward()
            opt.step()
            with torch.no_grad():
                v = float(loss_on(va))
            if v < best - 1e-6:
                best, best_state, stale = v, {k: x.clone() for k, x in self.net.state_dict().items()}, 0
            else:
                stale += 1
                if stale > 30:
                    break
        self.net.load_state_dict(best_state)
        self.info = {"epochs": epoch + 1, "val_loss": best, "device": str(where)}
        return self

    def log_rate(self, t: Tables, daily=None, z=None) -> np.ndarray:
        eta = self.base.log_rate(t, daily, z)
        D, _, C = eta.shape
        T_np, _, _, _ = time_design(t.daily if daily is None else daily, self.base.spline)
        where = self._where
        Z = self._Z if z is None else torch.tensor(z, dtype=torch.float32, device=where)
        A = self._A if z is None else adjacency(t.cells).to(where)
        with torch.no_grad():
            cc = torch.arange(C, device=where).repeat(D * 24)
            dh = torch.arange(D * 24, device=where).repeat_interleave(C)
            T = torch.tensor(T_np, dtype=torch.float32, device=where)
            corr = self.net(A, Z, T, cc, dh).cpu().numpy()
        return eta + corr.reshape(D, 24, C)
