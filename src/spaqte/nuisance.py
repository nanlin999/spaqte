"""Nuisance models in pure numpy (default "ridge" learner).

* `wendland_basis`  multi-resolution Wendland basis of location (as in DeepKriging; Nychka et al. 2015)
* `Features`        covariate expansion (linear + squares + pairwise products) and spatial basis
* `RidgeLogit`      ridge-penalized logistic regression fitted by Newton / IRLS
* `DistributionRegression`  conditional CDF mu_t(y | x, s) by logistic regressions of
                    1(Y <= c_j) on features at J thresholds (Chernozhukov, Fernandez-Val & Melly 2013)

The estimator code only needs `predict_cdf_at_thresholds` and `predict_proba`, so other
learners (e.g. the deep learners in deep_nuisance.py) can be plugged in.
"""
from __future__ import annotations

import numpy as np

from ._special import expit


# ----------------------------------------------------------------------------
# Spatial basis
# ----------------------------------------------------------------------------
def _wendland(d: np.ndarray) -> np.ndarray:
    """Wendland C4 function (1-d)^6 (35 d^2 + 18 d + 3) / 3 on [0, 1], 0 outside."""
    out = np.zeros_like(d)
    m = d < 1
    dm = d[m]
    out[m] = (1 - dm) ** 6 * (35 * dm ** 2 + 18 * dm + 3) / 3
    return out


def wendland_basis(s: np.ndarray, resolutions=(3, 5, 7), overlap: float = 2.5) -> np.ndarray:
    """Multi-resolution Wendland basis on [0,1]^2: r x r knots per resolution,
    support radius = overlap x knot spacing (Chen et al. 2024; Nychka et al. 2015)."""
    cols = []
    for r in resolutions:
        g = np.linspace(0, 1, r)
        k1, k2 = np.meshgrid(g, g, indexing="xy")
        knots = np.column_stack([k1.ravel(), k2.ravel()])
        delta = overlap / (r - 1)
        d = np.linalg.norm(s[:, None, :] - knots[None, :, :], axis=-1) / delta
        cols.append(_wendland(d))
    return np.hstack(cols)


class Features:
    """Feature map z(x, s) = [x, x^2, x_j x_k (j<k), Wendland basis of s] (standardized)."""

    def __init__(self, use_location: bool = True, interactions: bool = True,
                 resolutions=(3, 5, 7)):
        self.use_location = use_location
        self.interactions = interactions
        self.resolutions = resolutions
        self.mean_ = self.sd_ = None

    def _raw(self, X: np.ndarray, S: np.ndarray) -> np.ndarray:
        parts = [X, X ** 2]
        if self.interactions:
            p = X.shape[1]
            iu = np.triu_indices(p, k=1)
            parts.append(X[:, iu[0]] * X[:, iu[1]])
        if self.use_location:
            parts.append(wendland_basis(S, self.resolutions))
        return np.hstack(parts)

    def fit_transform(self, X, S):
        Z = self._raw(X, S)
        self.mean_ = Z.mean(0)
        self.sd_ = Z.std(0)
        self.sd_[self.sd_ < 1e-12] = 1.0
        return (Z - self.mean_) / self.sd_

    def transform(self, X, S):
        return (self._raw(X, S) - self.mean_) / self.sd_


# ----------------------------------------------------------------------------
# Ridge logistic regression
# ----------------------------------------------------------------------------
class RidgeLogit:
    """min_b  -loglik(b) + (lam/2) ||b_{-0}||^2, fitted by damped Newton (IRLS)."""

    def __init__(self, lam: float = 1.0, max_iter: int = 30, tol: float = 1e-6):
        self.lam, self.max_iter, self.tol = lam, max_iter, tol
        self.coef_ = None

    def fit(self, Z: np.ndarray, y: np.ndarray, warm: np.ndarray | None = None):
        n, p = Z.shape
        A = np.hstack([np.ones((n, 1)), Z])
        b = np.zeros(p + 1) if warm is None else warm.copy()
        if warm is None:
            ybar = np.clip(y.mean(), 1e-4, 1 - 1e-4)
            b[0] = np.log(ybar / (1 - ybar))
        pen = np.full(p + 1, self.lam)
        pen[0] = 0.0

        def objective(beta):
            eta = A @ beta
            # stable  sum log(1 + e^eta) - y * eta
            ll = np.sum(np.logaddexp(0.0, eta) - y * eta)
            return ll + 0.5 * np.sum(pen * beta ** 2)

        obj = objective(b)
        for _ in range(self.max_iter):
            eta = np.clip(A @ b, -35, 35)
            mu = expit(eta)
            w = np.clip(mu * (1 - mu), 1e-6, None)
            grad = A.T @ (y - mu) - pen * b
            H = (A * w[:, None]).T @ A + np.diag(pen)
            step = np.linalg.solve(H, grad)
            # backtracking line search (damped Newton) to guarantee descent
            t = 1.0
            while t > 1e-4:
                new = b + t * step
                new_obj = objective(new)
                if new_obj <= obj + 1e-10:
                    break
                t *= 0.5
            if t <= 1e-4:
                break
            b, obj = new, new_obj
            if np.max(np.abs(t * step)) < self.tol:
                break
        self.coef_ = b
        return self

    def predict_proba(self, Z: np.ndarray) -> np.ndarray:
        return expit(self.coef_[0] + Z @ self.coef_[1:])


# ----------------------------------------------------------------------------
# Distribution regression for the conditional CDF
# ----------------------------------------------------------------------------
class DistributionRegression:
    """mu(y | z) = P(Y <= y | z) by logistic regressions at thresholds c_1 < ... < c_J.

    Predictions are monotonized across thresholds (rearrangement) and anchored at
    (y_min, 0) and (y_max, 1) so the CDF can be interpolated at any y.
    """

    def __init__(self, n_thresholds: int = 25, lam: float = 1.0, tail_levels=(0.005, 0.995)):
        self.J = n_thresholds
        self.lam = lam
        self.tail_levels = tail_levels
        self.thresholds_ = None
        self.models_ = []

    def fit(self, Z: np.ndarray, y: np.ndarray, thresholds: np.ndarray | None = None):
        if thresholds is None:
            lv = np.linspace(self.tail_levels[0], self.tail_levels[1], self.J)
            thresholds = np.quantile(y, lv)
        self.thresholds_ = np.asarray(thresholds)
        self.y_lo_, self.y_hi_ = y.min(), y.max()
        self.models_, warm = [], None
        for c in self.thresholds_:
            m = RidgeLogit(lam=self.lam, max_iter=8).fit(Z, (y <= c).astype(float), warm=warm)
            warm = m.coef_
            self.models_.append(m)
        return self

    def predict_cdf_at_thresholds(self, Z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (knots, cdf) with knots = [y_lo, c_1..c_J, y_hi], cdf of shape (n, J+2)."""
        P = np.column_stack([m.predict_proba(Z) for m in self.models_])
        P = np.sort(P, axis=1)                          # rearrangement across thresholds
        n = Z.shape[0]
        # anchors one threshold-gap beyond the extreme thresholds; using the sample min/max
        # instead lets a single extreme outcome (heavy tails) dominate tail extrapolation
        c = self.thresholds_
        lo = max(self.y_lo_, c[0] - (c[1] - c[0])) - 1e-9
        hi = min(self.y_hi_, c[-1] + (c[-1] - c[-2])) + 1e-9
        knots = np.concatenate([[min(lo, c[0] - 1e-9)], c, [max(hi, c[-1] + 1e-9)]])
        cdf = np.hstack([np.zeros((n, 1)), P, np.ones((n, 1))])
        return knots, cdf


def interp_rows(knots: np.ndarray, vals: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Row-wise linear interpolation of vals (n, K) defined at common knots onto grid."""
    idx = np.clip(np.searchsorted(knots, grid, side="right") - 1, 0, len(knots) - 2)
    w = (grid - knots[idx]) / (knots[idx + 1] - knots[idx])
    w = np.clip(w, 0.0, 1.0)
    return vals[:, idx] * (1 - w) + vals[:, idx + 1] * w


def invert_rows(knots: np.ndarray, cdf: np.ndarray, taus: np.ndarray) -> np.ndarray:
    """Row-wise generalized inverse of a piecewise-linear monotone CDF; returns (n, n_tau)."""
    n, K = cdf.shape
    out = np.empty((n, len(taus)))
    for j, t in enumerate(taus):
        k = np.argmax(cdf >= t, axis=1)              # first knot with cdf >= tau
        k = np.clip(k, 1, K - 1)
        c0, c1 = cdf[np.arange(n), k - 1], cdf[np.arange(n), k]
        w = np.where(c1 > c0, (t - c0) / np.where(c1 > c0, c1 - c0, 1.0), 1.0)
        out[:, j] = knots[k - 1] + np.clip(w, 0, 1) * (knots[k] - knots[k - 1])
    return out
