"""Simulated data for examples and tests (no real data are shipped with the package).

`simulate_clustered(n_clusters, units_per_cluster)` generates units in spatial clusters with
* a smooth unmeasured spatial confounder u(s) that affects both treatment and outcome,
* three measured covariates, a cluster random effect (within-cluster dependence),
* a treatment effect concentrated in the middle of the outcome distribution and growing
  from west to east, so that quantile and local effects differ from the mean effect.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ._special import expit, ndtri

__all__ = ["simulate_clustered", "true_quantile_effects"]

EXTENT_KM = 300.0


def _confounder(x, y):
    return np.sin(2 * np.pi * x / EXTENT_KM) * np.cos(2 * np.pi * y / EXTENT_KM)


def _effect(u_rank, x):
    """Individual effect: largest for units in the middle of the distribution, larger in the east."""
    return (0.2 + 0.4 * x / EXTENT_KM) * np.exp(-((u_rank - 0.5) / 0.2) ** 2)


def _potential_outcomes(rng, X, x, y, v):
    U = rng.uniform(size=len(x))
    y0 = X.sum(1) + 1.5 * _confounder(x, y) + v + ndtri(U)
    return y0, y0 + _effect(U, x)


def simulate_clustered(n_clusters=400, units_per_cluster=10, seed=0) -> pd.DataFrame:
    """Return a DataFrame with columns y, treatment, x1-x3, x_km, y_km, cluster (plus the
    potential outcomes y0, y1, which are unobservable in practice)."""
    rng = np.random.default_rng(seed)
    cx, cy = rng.uniform(0, EXTENT_KM, n_clusters), rng.uniform(0, EXTENT_KM, n_clusters)
    cl = np.repeat(np.arange(n_clusters), units_per_cluster)
    x, y = cx[cl], cy[cl]
    n = len(cl)
    X = np.column_stack([rng.normal(size=n), rng.normal(size=n), rng.binomial(1, 0.5, n)])
    v = rng.normal(0, 0.3, n_clusters)[cl]
    y0, y1 = _potential_outcomes(rng, X, x, y, v)
    p = expit(0.5 * X[:, 0] + 1.5 * _confounder(x, y))
    T = rng.binomial(1, p)
    return pd.DataFrame(dict(y=np.where(T == 1, y1, y0), treatment=T, x1=X[:, 0], x2=X[:, 1],
                             x3=X[:, 2], x_km=x, y_km=y, cluster=cl, y0=y0, y1=y1))


def true_quantile_effects(taus, n_mc=400_000, seed=1) -> np.ndarray:
    """Global marginal QTE q1(tau) - q0(tau) of the simulation design, by Monte Carlo."""
    rng = np.random.default_rng(seed)
    x, y = rng.uniform(0, EXTENT_KM, n_mc), rng.uniform(0, EXTENT_KM, n_mc)
    X = np.column_stack([rng.normal(size=n_mc), rng.normal(size=n_mc), rng.binomial(1, 0.5, n_mc)])
    v = rng.normal(0, 0.3, n_mc)
    y0, y1 = _potential_outcomes(rng, X, x, y, v)
    taus = np.asarray(taus, float)
    return np.quantile(y1, taus) - np.quantile(y0, taus)
