"""Choosing the spatial bandwidth h for `fit_spatial_qte` (Section 4.3 of the paper).

`choose_bandwidth` evaluates a grid of bandwidths by
  1. leave-one-out cross-validation of the local linear regression of doubly robust
     pseudo-outcomes of the distribution effect D(y; s) at a few outcome quantiles
     (nuisances are cross-fitted once, so this is cheap; the criterion is evaluated at a
     random subset of units when n is large), and
  2. coverage: the share of units within one grid step of a location that passes the
     reliability filters used by `fit_spatial_qte`.
Recommendation: the CV minimizer if it is interior to the grid; otherwise (CV keeps
decreasing as h grows, i.e. the data cannot resolve spatial variation at small scales) the
smallest h whose coverage reaches `min_coverage`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .api import _local_weights, _min_dist, _select_lambda
from .estimators import crossfit, phi_at

__all__ = ["choose_bandwidth"]


def _loo_cv(S, psi, h, eval_idx, min_units=30):
    """Mean squared leave-one-out prediction error of the local linear regression of psi
    on S, evaluated at the units in eval_idx (summed over the columns of psi)."""
    err = np.full(len(eval_idx), np.nan)
    for r, i in enumerate(eval_idx):
        D = S - S[i]
        k = np.clip(1 - (D ** 2).sum(1) / h ** 2, 0, None)
        k[i] = 0.0
        if (k > 0).sum() < min_units:
            continue
        Dm = np.column_stack([np.ones(len(S)), D])
        M = (Dm * k[:, None]).T @ Dm
        if np.linalg.cond(M) > 1e12:
            continue
        coef = np.linalg.solve(M, (Dm * k[:, None]).T @ psi)
        err[r] = np.sum((psi[i] - coef[0]) ** 2)
    return err


def choose_bandwidth(y, treatment, X, coords, *, grid=None,
                     quantiles=(0.1, 0.25, 0.5, 0.75, 0.9), min_coverage=0.85,
                     min_neff=150, max_l1=1.5, n_folds=5, n_thresholds=25,
                     lam_ps=None, lam_out=None, max_eval=2000, seed=0, verbose=True):
    """Evaluate a grid of spatial bandwidths (in coords units). Returns (recommended_h, table)."""
    Y = np.asarray(y, float)
    T = np.asarray(treatment).astype(int)
    X = np.asarray(X, float)
    X = X[:, None] if X.ndim == 1 else X
    C = np.asarray(coords, float)
    n = len(Y)
    lo = C.min(0)
    span = float(max(np.ptp(C[:, 0]), np.ptp(C[:, 1]), 1e-12))
    S = (C - lo) / span
    grid = np.asarray(grid if grid is not None else span * np.array([0.05, 0.075, 0.1, 0.15, 0.2, 0.3]), float)

    if lam_ps is None:
        lam_ps = _select_lambda(T.astype(float), X, S, seed=seed)
    if lam_out is None:
        XT = np.column_stack([X, T])
        lam_out = float(np.exp(np.mean(np.log([_select_lambda((Y <= c).astype(float), XT, S, seed=seed)
                                                for c in np.quantile(Y, [0.25, 0.5, 0.75])]))))
    iqr = np.subtract(*np.quantile(Y, [0.75, 0.25]))
    b = (iqr / 1.349) * n ** (-1 / 3)
    cf = crossfit(Y, T, X, S, use_location=True, K=n_folds, rng=np.random.default_rng(seed + 1000),
                  n_thresholds=n_thresholds, lam_out=lam_out, lam_ps=lam_ps, interactions=False)
    ys = np.quantile(Y, quantiles)
    psi = np.column_stack([phi_at(cf, 1, yv, b) - phi_at(cf, 0, yv, b) for yv in ys])

    rng = np.random.default_rng(seed)
    eval_idx = np.arange(n) if n <= max_eval else rng.choice(n, max_eval, replace=False)
    per, cover = {}, {}
    for hh in grid:
        h = hh / span
        per[hh] = _loo_cv(S, psi, h, eval_idx)
        st = h / 3
        g1 = np.arange(0, S[:, 0].max() + 1e-9, st)
        g2 = np.arange(0, S[:, 1].max() + 1e-9, st)
        cand = np.array([(u, v) for v in g2 for u in g1])
        cand = cand[_min_dist(S[eval_idx], cand) < 1.5 * st]
        keep = []
        for c in cand:
            w = _local_weights(S, c, h)[0]
            keep.append(np.abs(w).sum() <= max_l1 and 1 / np.sum(w ** 2) >= min_neff)
        pts = cand[np.array(keep, bool)] if len(cand) else cand
        cover[hh] = float(np.mean(_min_dist(pts, S[eval_idx]) <= st)) if len(pts) else 0.0
        if verbose:
            print(f"[spaqte] h = {hh:g}: coverage {cover[hh]:.0%}")
    common = np.all(np.isfinite(np.vstack(list(per.values()))), axis=0)
    table = pd.DataFrame([dict(h=hh, cv_loss=float(np.mean(v[common])), coverage=cover[hh])
                          for hh, v in per.items()])
    i_min = int(table.cv_loss.idxmin())
    if 0 < i_min < len(table) - 1:
        rec, reason = float(table.h[i_min]), "interior CV minimum"
    else:
        ok = table[table.coverage >= min_coverage]
        rec = float(ok.h.min()) if len(ok) else float(table.h.max())
        reason = f"smallest h with coverage >= {min_coverage:.0%} (CV not interior)"
    table["recommended"] = table.h == rec
    if verbose:
        print(table.to_string(index=False))
        print(f"[spaqte] recommended bandwidth: {rec:g} ({reason})")
    return rec, table
