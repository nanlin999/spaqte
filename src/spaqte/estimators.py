"""Low-level building blocks: cross-fitted (smoothed) doubly robust estimators of marginal
spatial quantile treatment effects.  Most users should call `spaqte.fit_spatial_qte`.

Every estimator of a counterfactual CDF used here is a *linear* functional of unit-level
pseudo-outcomes,  F_hat_t(y) = sum_i a_i phi_{t,i}(y),  with
    a_i = 1/n                     for the global estimand,
    a_i = w_i(s)                  (local linear weights) for the local estimand at s.
This lets us aggregate per-fold conditional-CDF predictions before interpolation, so no
(n x grid) matrices of pseudo-outcomes are ever stored.

Smoothed pseudo-outcome (convolution with a Gaussian kernel of bandwidth b):
    phi^b_t(O; y) = r_t {Phi((y - Y)/b) - mu^b_t(y | X, S)} + mu^b_t(y | X, S),
    r_t = 1{T = t} / pi_t(X, S),   mu^b_t(y) = E_Z[ mu_t(y - b Z) ],  Z ~ N(0, 1),
computed with Gauss-Hermite quadrature.  Its y-derivative gives the density pseudo-outcome
    r_t {phi_b(y - Y) - d mu^b} + d mu^b,   d mu^b(y) = -(1/b) E_Z[ Z mu_t(y - b Z) ].
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.polynomial.hermite_e import hermegauss

from ._special import norm_cdf, norm_pdf
from .nuisance import DistributionRegression, Features, RidgeLogit, interp_rows, invert_rows, wendland_basis

GH_Z, GH_W = hermegauss(20)
GH_W = GH_W / GH_W.sum()


# ----------------------------------------------------------------------------
# Cross-fitted nuisances
# ----------------------------------------------------------------------------
@dataclass
class FoldPred:
    idx: np.ndarray            # indices of the units in this fold
    pi1: np.ndarray            # cross-fitted P(T=1 | X, S)
    knots: list                # knots[t]: (J+2,) thresholds for arm t
    cdf: list                  # cdf[t]:   (n_fold, J+2) conditional CDF values


@dataclass
class CrossFit:
    folds: list
    n: int
    Y: np.ndarray
    T: np.ndarray
    S: np.ndarray
    pi1: np.ndarray = field(default=None)


def _deep_features(X, S, use_location=True, resolutions=(3, 5, 7)):
    """Build raw feature matrix for deep learners: [X, wendland_basis(S)]."""
    if use_location:
        return np.hstack([X, wendland_basis(S, resolutions)])
    return X.copy()


def crossfit(Y, T, X, S, use_location=True, K=2, rng=None, n_thresholds=25,
             lam_out=1.0, lam_ps=1.0, clip=0.02, learner="ridge",
             groups=None, interactions=True, deep_kw=None) -> CrossFit:
    """groups: optional cluster labels; if given, whole clusters are assigned to folds
    (grouped cross-fitting), so no cluster contributes to both training and evaluation."""
    rng = np.random.default_rng() if rng is None else rng
    deep_kw = {} if deep_kw is None else deep_kw
    n = len(Y)
    if groups is None:
        perm = rng.permutation(n)
        fold_id = np.empty(n, dtype=int)
        fold_id[perm] = np.arange(n) % K
    else:
        ug, inv = np.unique(groups, return_inverse=True)
        gfold = np.empty(len(ug), dtype=int)
        gfold[rng.permutation(len(ug))] = np.arange(len(ug)) % K
        fold_id = gfold[inv]
    folds = []
    pi1_all = np.empty(n)
    for k in range(K):
        te, tr = np.where(fold_id == k)[0], np.where(fold_id != k)[0]
        if learner == "ridge":
            feat = Features(use_location=use_location, interactions=interactions)
            Ztr = feat.fit_transform(X[tr], S[tr])
            Zte = feat.transform(X[te], S[te])
            ps = RidgeLogit(lam=lam_ps).fit(Ztr, T[tr].astype(float))
            pi1 = np.clip(ps.predict_proba(Zte), clip, 1 - clip)
            knots, cdfs = [], []
            for t in (0, 1):
                m = T[tr] == t
                dr = DistributionRegression(n_thresholds=n_thresholds, lam=lam_out).fit(Ztr[m], Y[tr][m])
                kn, cd = dr.predict_cdf_at_thresholds(Zte)
                knots.append(kn)
                cdfs.append(cd)
        elif learner == "deep":
            from .deep_nuisance import DeepPropensity, DeepSPQR
            Ztr = _deep_features(X[tr], S[tr], use_location)
            Zte = _deep_features(X[te], S[te], use_location)
            g_tr = None if groups is None else np.asarray(groups)[tr]
            ps = DeepPropensity(seed=42 + k, **deep_kw).fit(Ztr, T[tr].astype(float), groups=g_tr)
            pi1 = np.clip(ps.predict_proba(Zte), clip, 1 - clip)
            knots, cdfs = [], []
            for t in (0, 1):
                m = T[tr] == t
                dr = DeepSPQR(seed=42 + k + 2 * t, **deep_kw).fit(
                    Ztr[m], Y[tr][m], groups=None if g_tr is None else g_tr[m])
                kn, cd = dr.predict_cdf_at_thresholds(Zte)
                knots.append(kn)
                cdfs.append(cd)
        else:
            raise ValueError(f"unknown learner {learner!r}")
        folds.append(FoldPred(idx=te, pi1=pi1, knots=knots, cdf=cdfs))
        pi1_all[te] = pi1
    return CrossFit(folds=folds, n=n, Y=Y, T=T, S=S, pi1=pi1_all)


# ----------------------------------------------------------------------------
# Linear functionals of pseudo-outcomes
# ----------------------------------------------------------------------------
def _r(cf: CrossFit, t: int, idx: np.ndarray, pi1: np.ndarray) -> np.ndarray:
    pt = pi1 if t == 1 else 1 - pi1
    return (cf.T[idx] == t) / pt


def cdf_curves(cf: CrossFit, a: np.ndarray, t: int, grid: np.ndarray, b: float) -> dict:
    """Weighted pseudo-outcome curves on `grid` for arm t with unit weights a (sum to 1).

    Returns dict with 'dr' (unsmoothed DR CDF), 'drs' (smoothed DR CDF), 'dens' (smoothed DR
    density), 'gcomp' (outcome-model CDF) and 'ipw' (Hajek IPW CDF)."""
    G = len(grid)
    out = {k: np.zeros(G) for k in ("dr", "drs", "dens", "gcomp")}
    ipw_num = np.zeros(G)
    ipw_den = 0.0
    shifted = grid[:, None] - b * GH_Z[None, :]            # (G, M)
    for fp in cf.folds:
        a_f = a[fp.idx]
        if not np.any(a_f):
            continue
        r = _r(cf, t, fp.idx, fp.pi1)
        Yf = cf.Y[fp.idx]
        kn, cd = fp.knots[t], fp.cdf[t]
        # outcome-model parts: sum_i c_i mu_i(.) is the interpolation of sum_i c_i cdf_i
        v_plain = (a_f * (1 - r)) @ cd
        v_g = a_f @ cd
        out["dr"] += interp_rows(kn, v_plain[None, :], grid)[0]
        out["gcomp"] += interp_rows(kn, v_g[None, :], grid)[0]
        musm = interp_rows(kn, v_plain[None, :], shifted.ravel())[0].reshape(G, -1)
        out["drs"] += musm @ GH_W
        out["dens"] += -(musm @ (GH_W * GH_Z)) / b
        # observed-outcome parts
        ar = a_f * r
        nz = ar != 0
        if np.any(nz):
            Ynz, arnz = Yf[nz], ar[nz]
            order = np.argsort(Ynz)
            cum = np.concatenate([[0.0], np.cumsum(arnz[order])])
            out["dr"] += cum[np.searchsorted(Ynz[order], grid, side="right")]
            for lo in range(0, len(Ynz), 4000):
                u = (grid[None, :] - Ynz[lo:lo + 4000, None]) / b
                out["drs"] += arnz[lo:lo + 4000] @ norm_cdf(u)
                out["dens"] += arnz[lo:lo + 4000] @ norm_pdf(u) / b
            ipw_num += cum[np.searchsorted(Ynz[order], grid, side="right")]
            ipw_den += arnz.sum()
    out["ipw"] = ipw_num / ipw_den if ipw_den > 0 else np.full(G, np.nan)
    return out


def phi_at(cf: CrossFit, t: int, q: float, b: float | None) -> np.ndarray:
    """Unit-level pseudo-outcomes phi_{t,i}(q) (smoothed if b is given), all n units."""
    out = np.empty(cf.n)
    for fp in cf.folds:
        r = _r(cf, t, fp.idx, fp.pi1)
        kn, cd = fp.knots[t], fp.cdf[t]
        Yf = cf.Y[fp.idx]
        if b is None:
            mu = interp_rows(kn, cd, np.array([q]))[:, 0]
            ind = (Yf <= q).astype(float)
        else:
            mu = interp_rows(kn, cd, q - b * GH_Z) @ GH_W
            ind = norm_cdf((q - Yf) / b)
        out[fp.idx] = r * (ind - mu) + mu
    return out


def phi_matrix(cf: CrossFit, t: int, mask: np.ndarray, grid: np.ndarray, b: float,
               gh: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Smoothed pseudo-outcomes phi^b_{t,i}(y) on `grid` for the units with mask[i] True.

    Returns (rows, P) with P[j, g] = phi^b_{t, rows[j]}(grid[g]).  Used for the local
    cluster bootstrap, where only units inside the kernel window matter."""
    z, wz = hermegauss(gh)
    wz = wz / wz.sum()
    rows_all, parts = [], []
    shifted = (grid[:, None] - b * z[None, :]).ravel()
    for fp in cf.folds:
        m = mask[fp.idx]
        if not np.any(m):
            continue
        rows = fp.idx[m]
        r = _r(cf, t, rows, fp.pi1[m])
        mub = interp_rows(fp.knots[t], fp.cdf[t][m], shifted).reshape(len(rows), len(grid), gh) @ wz
        ind = norm_cdf((grid[None, :] - cf.Y[rows, None]) / b)
        parts.append(r[:, None] * (ind - mub) + mub)
        rows_all.append(rows)
    return np.concatenate(rows_all), np.vstack(parts)


def invert_curve(grid: np.ndarray, F: np.ndarray, tau: float) -> float:
    Fm = np.clip(np.maximum.accumulate(F), 0, 1)
    k = int(np.argmax(Fm >= tau))
    if Fm[k] < tau:
        return float(grid[-1])
    if k == 0:
        return float(grid[0])
    f0, f1 = Fm[k - 1], Fm[k]
    w = (tau - f0) / (f1 - f0) if f1 > f0 else 1.0
    return float(grid[k - 1] + w * (grid[k] - grid[k - 1]))


def ac_quantiles(cf: CrossFit, taus: np.ndarray) -> list:
    """Cross-fitted conditional quantiles q_t(tau | X_i, S_i) for all units, t = 0, 1."""
    out = [np.empty((cf.n, len(taus))) for _ in (0, 1)]
    for fp in cf.folds:
        for t in (0, 1):
            out[t][fp.idx] = invert_rows(fp.knots[t], fp.cdf[t], taus)
    return out


# ----------------------------------------------------------------------------
# Local linear weights
# ----------------------------------------------------------------------------
def local_linear_weights(S: np.ndarray, s0: np.ndarray, h: float):
    """Equivalent-kernel weights w_i(s0) (sum to 1) and the matrix to extract slopes."""
    U = (S - s0) / h
    k = np.clip(1 - (U ** 2).sum(1), 0, None)              # radial Epanechnikov
    D = np.column_stack([np.ones(len(S)), S - s0])
    M = (D * k[:, None]).T @ D
    Minv = np.linalg.pinv(M)
    W = (Minv @ (D * k[:, None]).T)                         # (3, n): rows give a, beta
    return W[0], W, D


# ----------------------------------------------------------------------------
# Full set of estimates for one data set
# ----------------------------------------------------------------------------
METHODS = ("AC_plugin", "IPW", "gcomp", "DR_noloc", "DR", "DRs")


def estimate_all(Y, T, X, S, taus, eval_points, h, b_scale=1.0, K=2, rng=None,
                 n_grid=400, grid_levels=(0.01, 0.90), n_thresholds=25,
                 learner="ridge") -> list[dict]:
    rng = np.random.default_rng() if rng is None else rng
    n = len(Y)
    q_lo, q_hi = np.quantile(Y, grid_levels)
    grid = np.linspace(q_lo, q_hi, n_grid)
    iqr = np.subtract(*np.quantile(Y, [0.75, 0.25]))
    b = b_scale * (iqr / 1.349) * n ** (-1 / 3)

    cf = crossfit(Y, T, X, S, use_location=True, K=K, rng=rng, n_thresholds=n_thresholds, learner=learner)
    cf0 = crossfit(Y, T, X, S, use_location=False, K=K, rng=rng, n_thresholds=n_thresholds, learner=learner)
    acq = ac_quantiles(cf, taus)
    rows = []

    def summarize(scope, s0, a, W=None, D=None):
        curves = {t: cdf_curves(cf, a, t, grid, b) for t in (0, 1)}
        curves0 = {t: cdf_curves(cf0, a, t, grid, b) for t in (0, 1)}
        for j, tau in enumerate(taus):
            rec = dict(scope=scope, s1=s0[0], s2=s0[1], tau=tau)
            rec["AC_plugin"] = float(a @ (acq[1][:, j] - acq[0][:, j]))
            for name, src, key in (("IPW", curves, "ipw"), ("gcomp", curves, "gcomp"),
                                   ("DR_noloc", curves0, "dr"), ("DR", curves, "dr"),
                                   ("DRs", curves, "drs")):
                q1 = invert_curve(grid, src[1][key], tau)
                q0 = invert_curve(grid, src[0][key], tau)
                rec[name] = q1 - q0
                if name in ("DR_noloc", "DR", "DRs"):
                    use_cf = cf0 if name == "DR_noloc" else cf
                    dsrc = curves0 if name == "DR_noloc" else curves
                    bb = b if name == "DRs" else None
                    f1 = max(np.interp(q1, grid, dsrc[1]["dens"]), 1e-8)
                    f0 = max(np.interp(q0, grid, dsrc[0]["dens"]), 1e-8)
                    p1, p0 = phi_at(use_cf, 1, q1, bb), phi_at(use_cf, 0, q0, bb)
                    if W is None:      # global: center at tau
                        psi = -(p1 - tau) / f1 + (p0 - tau) / f0
                        se = psi.std(ddof=1) / np.sqrt(n)
                    else:              # local: center at the local linear fit
                        e1 = p1 - D @ (W @ p1)
                        e0 = p0 - D @ (W @ p0)
                        psi = -e1 / f1 + e0 / f0
                        se = np.sqrt(np.sum((W[0] * psi) ** 2))
                    rec[name + "_se"] = float(se)
            rows.append(rec)

    summarize("global", (np.nan, np.nan), np.full(n, 1.0 / n))
    for s0 in eval_points:
        w, W, D = local_linear_weights(S, np.asarray(s0), h)
        summarize("local", tuple(s0), w, W, D)
    for r in rows:
        r["b"] = b
        r["h"] = h
    return rows
