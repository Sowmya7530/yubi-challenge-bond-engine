"""Investor demand vs. dealer markup.

Model:  E[Q | m] = exp(a - beta * m)   (semi-elastic / log-linear demand)
where ``m`` is the markup in price points over fair clean price and Q the executed lots.
Estimated by Poisson GLM (log link) via IRLS -- handles zero-volume RFQs, unlike OLS on
log Q -- with quasi-Poisson dispersion scaling for honest standard errors.
The point elasticity of demand w.r.t. price is  eps(p) = -beta * p.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DemandFit:
    a: float
    beta: float
    se_beta: float
    n: int
    dispersion: float
    ok: bool
    reason: str = ""

    def volume(self, m: float) -> float:
        return float(np.exp(self.a - self.beta * m))

    def beta_ci(self, z: float = 1.96):
        return self.beta - z * self.se_beta, self.beta + z * self.se_beta


def fit_demand(m, q, min_obs: int = 10, max_iter: int = 100, tol: float = 1e-10) -> DemandFit:
    m = np.asarray(m, dtype=float)
    q = np.asarray(q, dtype=float)
    bad = lambda why: DemandFit(float("nan"), float("nan"), float("nan"), int(m.size), float("nan"), False, why)
    if m.shape != q.shape or m.ndim != 1:
        raise ValueError("m and q must be 1-D arrays of equal length")
    keep = np.isfinite(m) & np.isfinite(q) & (q >= 0)
    m, q = m[keep], q[keep]
    n = m.size
    if n < min_obs:
        return bad(f"only {n} valid observations (< {min_obs})")
    if np.ptp(m) < 1e-9:
        return bad("no variation in markup")
    if q.sum() == 0:
        return bad("zero total volume")
    X = np.column_stack([np.ones(n), -m])
    theta = np.array([np.log(q.mean()), 0.0])
    try:
        for _ in range(max_iter):
            eta = np.clip(X @ theta, -50, 50)
            mu = np.exp(eta)
            z = eta + (q - mu) / mu
            XtW = X.T * mu
            new = np.linalg.solve(XtW @ X, XtW @ z)
            if np.max(np.abs(new - theta)) < tol:
                theta = new
                break
            theta = new
        mu = np.exp(np.clip(X @ theta, -50, 50))
        cov = np.linalg.inv((X.T * mu) @ X)
    except np.linalg.LinAlgError:
        return bad("singular design matrix")
    pearson = float(np.sum((q - mu) ** 2 / mu) / max(n - 2, 1))
    disp = max(pearson, 1.0)  # quasi-Poisson: only ever widen intervals
    se = float(np.sqrt(cov[1, 1] * disp))
    return DemandFit(float(theta[0]), float(theta[1]), se, n, disp, True)
