"""Choosing the spatial bandwidth h for `fit_spatial_qte`.

`choose_bandwidth` evaluates a grid of bandwidths by
  1. leave-one-cluster-out cross-validation of the local linear regression of doubly robust
     pseudo-outcomes of the distribution effect D(y; s) at a few outcome quantiles
     (nuisances are cross-fitted once, so this is cheap), and
  2. coverage: the share of clusters within one grid step of a location that passes the
     reliability filters used by `fit_spatial_qte`.
Recommendation: the CV minimizer if it is interior to the grid; otherwise (CV keeps
decreasing as h grows, i.e. the data cannot resolve spatial variation at small scales) the
smallest h whose coverage reaches `min_coverage`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .api import _g_eff, _local_weights, _select_lambda
from .estimators import crossfit, phi_at

__all__ = ["choose_bandwidth"]


def _loco_cv(S, sw, g, psi, h, chunk=200, min_units=30):
    G = g.max() + 1
    cs = pd.DataFrame(S).groupby(g).mean().to_numpy()
    a = sw / sw.sum()
    psi_c = np.vstack([np.bincount(g, weights=a * psi[:, k], minlength=G) for k in range(psi.shape[1])]).T
    psi2_c = np.vstack([np.bincount(g, weights=a * psi[:, k] ** 2, minlength=G) for k in range(psi.shape[1])]).T
    a_c = np.bincount(g, weights=a, minlength=G)
    members = [np.where(g == c)[0] for c in range(G)]
    out = np.full(G, np.nan)
    for lo in range(0, G, chunk):
        idx = np.arange(lo, min(G, lo + chunk))
        D = S[None, :, :] - cs[idx, None, :]
        k = np.clip(1 - (D ** 2).sum(-1) / h ** 2, 0, None) * sw[None, :]
        for r, c in enumerate(idx):
            k[r, members[c]] = 0.0
        X1, X2 = D[..., 0], D[..., 1]
        m = [k.sum(1), (k * X1).sum(1), (k * X2).sum(1),
             (k * X1 * X1).sum(1), (k * X1 * X2).sum(1), (k * X2 * X2).sum(1)]
        M = np.stack([np.stack([m[0], m[1], m[2]], -1), np.stack([m[1], m[3], m[4]], -1),
                      np.stack([m[2], m[4], m[5]], -1)], 1)
        ok = (m[0] > 0) & ((k > 0).sum(1) >= min_units)
        if ok.any():
            ok[ok] &= np.linalg.cond(M[ok]) < 1e12
        if not ok.any():
            continue
        V = np.stack([k @ psi, (k * X1) @ psi, (k * X2) @ psi], 1)
        pred = np.linalg.solve(M[ok], V[ok])[:, 0, :]
        c_ids = idx[ok]
        out[c_ids] = (psi2_c[c_ids] - 2 * pred * psi_c[c_ids] + pred ** 2 * a_c[c_ids][:, None]).sum(1)
    return out, a_c


def choose_bandwidth(y, treatment, X, coords, *, groups=None, weights=None, grid=None,
                     quantiles=(0.1, 0.25, 0.5, 0.75, 0.9), min_coverage=0.85,
                     min_neff=150, min_geff=25, max_l1=1.5, n_folds=5, n_thresholds=25,
                     lam_ps=None, lam_out=None, seed=0, verbose=True):
    """Evaluate a grid of spatial bandwidths (in coords units). Returns (recommended_h, table)."""
    Y = np.asarray(y, float)
    T = np.asarray(treatment).astype(int)
    X = np.asarray(X, float)
    X = X[:, None] if X.ndim == 1 else X
    C = np.asarray(coords, float)
    n = len(Y)
    g = np.arange(n) if groups is None else np.unique(np.asarray(groups), return_inverse=True)[1]
    G = int(g.max() + 1)
    sw = np.ones(n) if weights is None else np.asarray(weights, float)
    lo = C.min(0)
    span = float(max(np.ptp(C[:, 0]), np.ptp(C[:, 1]), 1e-12))
    S = (C - lo) / span
    grid = np.asarray(grid if grid is not None else span * np.array([0.05, 0.075, 0.1, 0.15, 0.2, 0.3]), float)

    if lam_ps is None:
        lam_ps = _select_lambda(T.astype(float), X, S, g, seed=seed)
    if lam_out is None:
        XT = np.column_stack([X, T])
        lam_out = float(np.exp(np.mean(np.log([_select_lambda((Y <= c).astype(float), XT, S, g, seed=seed)
                                                for c in np.quantile(Y, [0.25, 0.5, 0.75])]))))
    iqr = np.subtract(*np.quantile(Y, [0.75, 0.25]))
    b = (iqr / 1.349) * n ** (-1 / 3)
    cf = crossfit(Y, T, X, S, use_location=True, K=n_folds, rng=np.random.default_rng(seed + 1000),
                  n_thresholds=n_thresholds, lam_out=lam_out, lam_ps=lam_ps, groups=g, interactions=False)
    ys = np.quantile(Y, quantiles)
    psi = np.column_stack([phi_at(cf, 1, yv, b) - phi_at(cf, 0, yv, b) for yv in ys])

    gc = pd.DataFrame(S).groupby(g).mean().to_numpy()
    per, cover = {}, {}
    for hh in grid:
        h = hh / span
        per[hh], a_c = _loco_cv(S, sw, g, psi, h)
        st = h / 3
        g1 = np.arange(0, S[:, 0].max() + 1e-9, st)
        g2 = np.arange(0, S[:, 1].max() + 1e-9, st)
        cand = np.array([(u, v) for v in g2 for u in g1])
        dmin = np.array([np.min(np.linalg.norm(gc - c, axis=1)) for c in cand])
        cand = cand[dmin < 1.5 * st]
        keep = []
        for c in cand:
            w = _local_weights(S, c, h, sw)[0]
            keep.append(np.abs(w).sum() <= max_l1 and 1 / np.sum(w ** 2) >= min_neff
                        and _g_eff(w, g, G) >= min_geff)
        pts = cand[np.array(keep, bool)] if len(cand) else cand
        cover[hh] = float(np.mean([np.min(np.linalg.norm(pts - c, axis=1)) <= st for c in gc])) if len(pts) else 0.0
        if verbose:
            print(f"[spaqte] h = {hh:g}: coverage {cover[hh]:.0%}")
    common = np.all(np.isfinite(np.vstack(list(per.values()))), axis=0)
    table = pd.DataFrame([dict(h=hh, cv_loss=float(np.sum(v[common]) / a_c[common].sum()),
                               coverage=cover[hh]) for hh, v in per.items()])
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
