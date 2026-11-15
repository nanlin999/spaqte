"""High-level interface: `fit_spatial_qte`.

Estimates marginal (spatial) quantile treatment effects of a binary treatment on a
continuous outcome, adjusting for measured covariates X and for unmeasured confounders
that vary smoothly over space (through location in both nuisance models):

* global QTE        Theta(tau) = q1(tau) - q0(tau), with pointwise CIs and a uniform band
* mean effect       E[Y(1)] - E[Y(0)] (AIPW)
* distribution effects  D(y) = P{Y(1) <= y} - P{Y(0) <= y} at user-chosen thresholds
* local QTE surfaces    theta(tau; s) and local D(y; s) on a grid of locations, with
                        pointwise CIs and uniform bands over (tau, s)

Estimation: cross-fitted, doubly robust, convolution-smoothed pseudo-outcomes; nuisance
models with a multi-resolution spatial basis; cross-fitting and penalty selection hold out
whole clusters (`groups`); survey weights and cluster-robust uncertainty are supported.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .estimators import cdf_curves, crossfit, invert_curve, phi_at, phi_matrix
from .nuisance import Features, RidgeLogit, invert_rows

__all__ = ["fit_spatial_qte", "SpatialQTEResult", "project_lonlat"]


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def project_lonlat(lon, lat):
    """Longitude/latitude (degrees) -> planar km (equirectangular around the centroid).
    Adequate for regions up to a few thousand km; use a proper projection otherwise."""
    lon, lat = np.asarray(lon, float), np.asarray(lat, float)
    lat0 = np.nanmean(lat)
    x = (lon - np.nanmean(lon)) * 111.32 * np.cos(np.deg2rad(lat0))
    y = (lat - lat0) * 110.57
    return np.column_stack([x, y])


def _local_weights(S, s0, h, sw):
    """Local linear equivalent-kernel weights (radial Epanechnikov kernel x weights)."""
    U = (S - s0) / h
    k = np.clip(1 - (U ** 2).sum(1), 0, None) * sw
    D = np.column_stack([np.ones(len(S)), S - s0])
    M = (D * k[:, None]).T @ D
    W = np.linalg.pinv(M) @ (D * k[:, None]).T
    return W[0], W, D, k


def _se(v, g, G):
    cs = np.bincount(g, weights=v, minlength=G)
    return float(np.sqrt(G / max(G - 1, 1) * np.sum(cs ** 2))), cs


def _g_eff(w, g, G):
    return float(1.0 / np.sum(np.bincount(g, weights=w, minlength=G) ** 2))


def _select_lambda(y, X, S, g, grid=(3, 10, 30, 100, 300, 1000, 3000), K=5, seed=0):
    """Ridge penalty by grouped K-fold CV log-loss (whole groups held out)."""
    rng = np.random.default_rng(seed)
    fold = (rng.permutation(g.max() + 1) % K)[g]
    best, best_loss = grid[0], np.inf
    for lam in grid:
        p = np.empty(len(y))
        for k in range(K):
            te, tr = fold == k, fold != k
            f = Features(use_location=True, interactions=False)
            Z = f.fit_transform(X[tr], S[tr])
            p[te] = RidgeLogit(lam=lam).fit(Z, y[tr]).predict_proba(f.transform(X[te], S[te]))
        p = np.clip(p, 1e-4, 1 - 1e-4)
        loss = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
        if loss < best_loss:
            best, best_loss = lam, loss
    return float(best)


def _median_aggregate(rows, keys, est, se):
    """Median over sample splits; se^2 = median(se_r^2 + (est_r - est_med)^2)."""
    allr = pd.concat([pd.DataFrame(r).assign(split=i) for i, r in enumerate(rows)], ignore_index=True)
    med = allr.groupby(keys)[est].median().rename(est + "_med").reset_index()
    out = allr.merge(med, on=keys)
    out["v"] = out[se] ** 2 + (out[est] - out[est + "_med"]) ** 2
    res = out.groupby(keys).agg(**{est: (est, "median"), se: ("v", lambda v: float(np.sqrt(np.median(v))))})
    other = allr.drop(columns=[est, se, "split"]).groupby(keys).median(numeric_only=True)
    return res.join(other).reset_index()


# ----------------------------------------------------------------------------
# result container
# ----------------------------------------------------------------------------
@dataclass
class SpatialQTEResult:
    """Output of `fit_spatial_qte`. All effects are on the outcome scale (treated - control).

    Attributes
    ----------
    global_qte : DataFrame  columns tau, estimate, se, ci_lo, ci_hi, band_lo, band_hi, q0, q1
    mean_effect : DataFrame columns estimate, se, ci_lo, ci_hi
    dist_effect : DataFrame columns threshold, estimate, se, ci_lo, ci_hi, F0, F1
    local_qte : DataFrame or None  columns x, y, tau, estimate, se, ci_lo, ci_hi, band_lo,
                band_hi, n_eff, g_eff   (x, y in the units of `coords`)
    local_dist : DataFrame or None  same for the local distribution effect
    settings : dict  bandwidths, penalties, sample sizes, critical values, timings
    """
    global_qte: pd.DataFrame
    mean_effect: pd.DataFrame
    dist_effect: pd.DataFrame
    local_qte: pd.DataFrame | None
    local_dist: pd.DataFrame | None
    settings: dict = field(default_factory=dict)

    def summary(self) -> str:
        s = self.settings
        L = [f"Spatial QTE fit: n = {s['n']}, groups = {s['n_groups']}, learner = {s['learner']}, "
             f"splits = {s['n_splits']}, folds = {s['n_folds']}",
             f"smoothing b = {s['b']:.4g}; local bandwidth h = {s['bandwidth']:.4g} (coords units); "
             f"penalties: propensity {s['lam_ps']:g}, outcome {s['lam_out']:g}", ""]
        m = self.mean_effect.iloc[0]
        L.append(f"Mean effect: {m.estimate:+.3f} (95% CI {m.ci_lo:+.3f}, {m.ci_hi:+.3f})")
        L.append("Quantile effects (95% CI; uniform band):")
        for _, r in self.global_qte.iterrows():
            L.append(f"  tau = {r.tau:.2f}: {r.estimate:+.3f} ({r.ci_lo:+.3f}, {r.ci_hi:+.3f}); "
                     f"band ({r.band_lo:+.3f}, {r.band_hi:+.3f})")
        if len(self.dist_effect):
            L.append("Distribution effects P{Y(1)<=y} - P{Y(0)<=y}:")
            for _, r in self.dist_effect.iterrows():
                L.append(f"  y = {r.threshold:g}: {r.estimate:+.4f} ({r.ci_lo:+.4f}, {r.ci_hi:+.4f}); "
                         f"F0 = {r.F0:.3f}, F1 = {r.F1:.3f}")
        if self.local_qte is not None:
            z = self.local_qte
            sig = ((z.band_lo > 0) | (z.band_hi < 0)).sum()
            L.append(f"Local surfaces: {z[['x', 'y']].drop_duplicates().shape[0]} locations x "
                     f"{z.tau.nunique()} quantile levels; uniform band excludes 0 at {sig} (tau, s) pairs; "
                     f"median effective clusters {z.g_eff.median():.0f}")
        return "\n".join(L)

    def plot_global(self, ax=None):
        """Quantile effect curve with pointwise CI and uniform band (requires matplotlib)."""
        import matplotlib.pyplot as plt
        ax = ax or plt.subplots(figsize=(6.5, 4))[1]
        g = self.global_qte
        ax.fill_between(g.tau, g.band_lo, g.band_hi, alpha=.15, label="uniform 95% band")
        ax.fill_between(g.tau, g.ci_lo, g.ci_hi, alpha=.3, label="pointwise 95% CI")
        ax.plot(g.tau, g.estimate, "o-", label="estimate")
        ax.axhline(0, color="k", lw=.7)
        ax.set_xlabel(r"quantile level $\tau$")
        ax.set_ylabel("quantile treatment effect")
        ax.legend(frameon=False)
        return ax

    def plot_local(self, tau, ax=None, cmap="RdBu", vmax=None):
        """Map of the local QTE at quantile level `tau` (requires matplotlib)."""
        import matplotlib.pyplot as plt
        if self.local_qte is None:
            raise ValueError("no local surfaces were estimated (local=False)")
        ax = ax or plt.subplots(figsize=(5.5, 5))[1]
        z = self.local_qte[np.isclose(self.local_qte.tau, tau)]
        vmax = vmax or float(np.nanquantile(np.abs(z.estimate), .95))
        step = self.settings["grid_step"]
        sc = ax.scatter(z.x, z.y, c=z.estimate, cmap=cmap, vmin=-vmax, vmax=vmax, marker="s",
                        s=(72 * step / max(np.ptp(z.x), np.ptp(z.y), step)) ** 2 * 30)
        sig = (z.band_lo > 0) | (z.band_hi < 0)
        ax.scatter(z.x[sig], z.y[sig], facecolors="none", edgecolors="k", s=25)
        ax.set_aspect("equal")
        ax.set_title(rf"local QTE, $\tau$ = {tau:g} (circles: uniform band excludes 0)")
        plt.colorbar(sc, ax=ax, shrink=.8)
        return ax


# ----------------------------------------------------------------------------
# main entry point
# ----------------------------------------------------------------------------
def fit_spatial_qte(y, treatment, X, coords, *, groups=None, weights=None,
                    taus=None, dist_thresholds=None,
                    local=True, local_taus=(0.10, 0.25, 0.50, 0.75), local_dist_threshold=None,
                    bandwidth=None, eval_points=None, grid_step=None,
                    min_neff=150, min_geff=25, max_l1=1.5,
                    learner="ridge", n_folds=5, n_splits=5, lam_ps=None, lam_out=None,
                    n_thresholds=25, smoothing_scale=1.0, clip=0.02,
                    local_bootstrap=200, n_multiplier=2000, deep_options=None,
                    seed=0, verbose=True) -> SpatialQTEResult:
    """Estimate marginal spatial quantile treatment effects.

    Parameters
    ----------
    y : (n,) continuous outcome.
    treatment : (n,) binary treatment (0/1).
    X : (n, p) covariates (numeric; encode categories as dummies). Do not include variables
        that may be affected by the treatment.
    coords : (n, 2) planar coordinates of each unit's location (e.g. km; use `project_lonlat`
        for longitude/latitude). Units in the same cluster may share coordinates.
    groups : (n,) optional cluster labels (e.g. survey PSUs, villages). Cross-fitting and
        penalty selection hold out whole groups, and standard errors are cluster-robust.
        Default: every unit is its own group.
    weights : (n,) optional sampling weights (e.g. survey weights).
    taus : quantile levels for the global QTE (default 0.05, 0.10, ..., 0.95).
    dist_thresholds : outcome values y at which to report D(y) = F1(y) - F0(y).
    local : estimate local surfaces theta(tau; s).
    local_taus : quantile levels for the local surfaces.
    local_dist_threshold : threshold for the local distribution effect D(y; s)
        (default: first entry of dist_thresholds, if any).
    bandwidth : local kernel radius in coords units (default: 20% of the larger extent).
    eval_points : (m, 2) locations (coords units) for the local surfaces; default is a regular
        grid with spacing `grid_step` (default bandwidth/3), restricted to reliable points.
    min_neff, min_geff, max_l1 : reliability filters for local points: minimum effective
        sample size 1/sum(w^2), minimum effective number of groups, and maximum sum|w| of the
        local linear weights (guards against extrapolation at edges).
    learner : "ridge" (numpy only) or "deep" (requires torch).
    n_folds, n_splits : cross-fitting folds, and number of random sample splits to aggregate
        (median, with split-variability adjustment).
    lam_ps, lam_out : ridge penalties for the propensity and outcome models (default: grouped CV).
    n_thresholds : thresholds used by the distribution-regression outcome model.
    smoothing_scale : multiplier for the convolution-smoothing bandwidth
        b = smoothing_scale * IQR(y)/1.349 * n^(-1/3).
    clip : propensity scores are truncated to [clip, 1 - clip].
    local_bootstrap : cluster (Bayesian) bootstrap draws for local SEs and uniform bands
        (0 = use influence-function SEs and a Gaussian multiplier band instead).
    n_multiplier : multiplier draws for the global uniform band.
    deep_options : dict passed to the deep learners (e.g. hidden=(64, 32), dropout=0.2,
        weight_decay=1e-3).
    seed : random seed.  verbose : print progress.

    Returns
    -------
    SpatialQTEResult
    """
    t_start = time.time()
    Y = np.asarray(y, float)
    T = np.asarray(treatment).astype(int)
    X = np.asarray(X, float)
    if X.ndim == 1:
        X = X[:, None]
    C = np.asarray(coords, float)
    n = len(Y)
    if not (len(T) == len(X) == len(C) == n):
        raise ValueError("y, treatment, X and coords must have the same number of rows")
    if not set(np.unique(T)) <= {0, 1}:
        raise ValueError("treatment must be binary (0/1)")
    if np.isnan(Y).any() or np.isnan(X).any() or np.isnan(C).any():
        raise ValueError("missing values are not allowed; impute or drop them first")
    g = np.arange(n) if groups is None else np.unique(np.asarray(groups), return_inverse=True)[1]
    G = int(g.max() + 1)
    sw = np.ones(n) if weights is None else np.asarray(weights, float)
    a = sw / sw.sum()
    taus = np.round(np.arange(0.05, 0.951, 0.05), 2) if taus is None else np.asarray(taus, float)
    dist_thresholds = [] if dist_thresholds is None else list(dist_thresholds)
    local_taus = np.asarray(local_taus, float)
    if local_dist_threshold is None and dist_thresholds:
        local_dist_threshold = dist_thresholds[0]

    # rescale coordinates to the unit square (aspect ratio kept); spatial basis lives there
    lo = C.min(0)
    span = float(max(np.ptp(C[:, 0]), np.ptp(C[:, 1]), 1e-12))
    S = (C - lo) / span
    bandwidth = 0.2 * span if bandwidth is None else float(bandwidth)
    h = bandwidth / span
    grid_step = bandwidth / 3 if grid_step is None else float(grid_step)

    iqr = np.subtract(*np.quantile(Y, [0.75, 0.25]))
    b = smoothing_scale * (iqr / 1.349) * n ** (-1 / 3)
    ygrid = np.linspace(np.quantile(Y, 0.001) - 0.5 * iqr, np.quantile(Y, 0.999) + 0.5 * iqr, 500)

    if learner == "ridge":
        if lam_ps is None:
            lam_ps = _select_lambda(T.astype(float), X, S, g, seed=seed)
        if lam_out is None:
            XT = np.column_stack([X, T])
            lams = [_select_lambda((Y <= c).astype(float), XT, S, g, seed=seed)
                    for c in np.quantile(Y, [0.25, 0.5, 0.75])]
            lam_out = float(np.exp(np.mean(np.log(lams))))
    else:
        lam_ps = lam_out = float("nan")
    if verbose:
        print(f"[spaqte] n = {n}, groups = {G}, learner = {learner}, penalties: "
              f"propensity {lam_ps:g}, outcome {lam_out:g}")

    # local evaluation points
    pts = np.zeros((0, 2))
    if local:
        gc = pd.DataFrame(S).groupby(g).mean().to_numpy()
        if eval_points is None:
            st = grid_step / span
            g1 = np.arange(0, S[:, 0].max() + 1e-9, st)
            g2 = np.arange(0, S[:, 1].max() + 1e-9, st)
            cand = np.array([(u, v) for v in g2 for u in g1])
            dmin = np.array([np.min(np.linalg.norm(gc - c, axis=1)) for c in cand])
            cand = cand[dmin < 1.5 * st]
        else:
            cand = (np.asarray(eval_points, float) - lo) / span
        keep = []
        for c in cand:
            w = _local_weights(S, c, h, sw)[0]
            keep.append(np.abs(w).sum() <= max_l1 and 1 / np.sum(w ** 2) >= min_neff
                        and _g_eff(w, g, G) >= min_geff)
        pts = cand[np.array(keep, bool)] if len(cand) else cand
        if verbose:
            print(f"[spaqte] local surfaces: {len(pts)} of {len(cand)} candidate locations pass "
                  f"the reliability filters (bandwidth {bandwidth:g})")

    kw = dict(K=n_folds, n_thresholds=n_thresholds, lam_out=lam_out, lam_ps=lam_ps, learner=learner,
              groups=g, interactions=False, clip=clip, deep_kw=deep_options or {})
    out = {k: [] for k in ("global", "mean", "dist", "local", "localD")}
    crits = []
    for r in range(n_splits):
        rng = np.random.default_rng(seed + 1000 + r)
        cf = crossfit(Y, T, X, S, use_location=True, rng=rng, **kw)
        res = {k: [] for k in out}
        mult = {"global": [], "local": [], "localD": []}

        cur = {t: cdf_curves(cf, a, t, ygrid, b) for t in (0, 1)}
        for tau in taus:
            q = {t: invert_curve(ygrid, cur[t]["drs"], tau) for t in (0, 1)}
            f = {t: max(np.interp(q[t], ygrid, cur[t]["dens"]), 1e-8) for t in (0, 1)}
            p1, p0 = phi_at(cf, 1, q[1], b), phi_at(cf, 0, q[0], b)
            psi = -(p1 - a @ p1) / f[1] + (p0 - a @ p0) / f[0]
            se, cs = _se(a * psi, g, G)
            res["global"].append(dict(tau=tau, estimate=q[1] - q[0], se=se, q0=q[0], q1=q[1]))
            mult["global"].append(cs / se)

        phi = {}
        for t in (0, 1):
            o = np.empty(n)
            for fp in cf.folds:
                kn, cd = fp.knots[t], fp.cdf[t]
                mu = np.diff(cd, axis=1) @ ((kn[1:] + kn[:-1]) / 2)
                pt = fp.pi1 if t == 1 else 1 - fp.pi1
                o[fp.idx] = (T[fp.idx] == t) / pt * (Y[fp.idx] - mu) + mu
            phi[t] = o
        dl = phi[1] - phi[0]
        est = a @ dl
        res["mean"].append(dict(key=0, estimate=est, se=_se(a * (dl - est), g, G)[0]))

        for yv in dist_thresholds:
            p1, p0 = phi_at(cf, 1, yv, b), phi_at(cf, 0, yv, b)
            dl = p1 - p0
            est = a @ dl
            res["dist"].append(dict(threshold=yv, estimate=est, se=_se(a * (dl - est), g, G)[0],
                                    F0=a @ p0, F1=a @ p1))

        if len(pts):
            if local_bootstrap:
                xi = rng.exponential(1.0, size=(local_bootstrap, G))
                ybg = np.linspace(ygrid[0], ygrid[-1], 200)
                maxdev = {"local": np.zeros(local_bootstrap), "localD": np.zeros(local_bootstrap)}
            for pid, s0 in enumerate(pts):
                w, W, Dm, kern = _local_weights(S, s0, h, sw)
                diag = dict(n_eff=float(1 / np.sum(w ** 2)), g_eff=_g_eff(w, g, G))
                curl = {t: cdf_curves(cf, w, t, ygrid, b) for t in (0, 1)}
                recs = []
                for tau in local_taus:
                    q = {t: invert_curve(ygrid, curl[t]["drs"], tau) for t in (0, 1)}
                    f = {t: max(np.interp(q[t], ygrid, curl[t]["dens"]), 1e-8) for t in (0, 1)}
                    p1, p0 = phi_at(cf, 1, q[1], b), phi_at(cf, 0, q[0], b)
                    e1, e0 = p1 - Dm @ (W @ p1), p0 - Dm @ (W @ p0)
                    se, cs = _se(w * (-e1 / f[1] + e0 / f[0]), g, G)
                    recs.append(dict(pid=pid, tau=tau, estimate=q[1] - q[0], se=se, **diag))
                    mult["local"].append(cs / se)
                recD = None
                if local_dist_threshold is not None:
                    p1 = phi_at(cf, 1, local_dist_threshold, b)
                    p0 = phi_at(cf, 0, local_dist_threshold, b)
                    dl = p1 - p0
                    se, cs = _se(w * (dl - Dm @ (W @ dl)), g, G)
                    recD = dict(pid=pid, estimate=w @ dl, se=se, **diag)
                    mult["localD"].append(cs / se)
                if local_bootstrap:
                    mask = kern > 0
                    rows, P1 = phi_matrix(cf, 1, mask, ybg, b)
                    _, P0 = phi_matrix(cf, 0, mask, ybg, b)
                    Dr = Dm[rows]
                    kx = kern[rows][None, :] * xi[:, g[rows]]
                    Mb = np.einsum("bi,ij,ik->bjk", kx, Dr, Dr)
                    wst = (np.linalg.pinv(Mb)[:, 0, :] @ Dr.T) * kx
                    th = []
                    for P in (P1, P0):
                        F = np.clip(np.maximum.accumulate(wst @ P, axis=1), 0, 1)
                        th.append(invert_rows(ybg, F, local_taus))
                    th = th[0] - th[1]
                    seb = np.maximum(th.std(0, ddof=1), 1e-12)
                    maxdev["local"] = np.maximum(maxdev["local"], (np.abs(th - th.mean(0)) / seb).max(1))
                    for rec, s_ in zip(recs, seb):
                        rec["se"] = float(s_)
                    if recD is not None:
                        Db = wst @ dl[rows]
                        recD["se"] = float(max(Db.std(ddof=1), 1e-12))
                        maxdev["localD"] = np.maximum(maxdev["localD"], np.abs(Db - Db.mean()) / recD["se"])
                res["local"] += recs
                if recD is not None:
                    res["localD"].append(recD)

        xi_m = rng.standard_normal((n_multiplier, G))
        crit = {}
        for key, rows_ in mult.items():
            if rows_:
                M = np.vstack(rows_)
                crit[key] = float(np.quantile(np.abs(xi_m @ M.T).max(1), 0.95))
        if len(pts) and local_bootstrap:
            for key in ("local", "localD"):
                crit[key] = float(np.quantile(maxdev[key], 0.95))
        crits.append(crit)
        for k in out:
            out[k].append(res[k])
        if verbose:
            print(f"[spaqte] split {r + 1}/{n_splits} done ({time.time() - t_start:.0f}s)")

    crit = {k: float(np.median([c[k] for c in crits if k in c])) for k in crits[0]}

    def add_ci(df, c=None):
        df["ci_lo"], df["ci_hi"] = df.estimate - 1.96 * df.se, df.estimate + 1.96 * df.se
        if c is not None:
            df["band_lo"], df["band_hi"] = df.estimate - c * df.se, df.estimate + c * df.se
        return df

    glob = add_ci(_median_aggregate(out["global"], ["tau"], "estimate", "se"), crit["global"])
    mean = add_ci(_median_aggregate(out["mean"], ["key"], "estimate", "se").drop(columns="key"))
    dist = (add_ci(_median_aggregate(out["dist"], ["threshold"], "estimate", "se"))
            if dist_thresholds else pd.DataFrame(columns=["threshold", "estimate", "se", "ci_lo", "ci_hi", "F0", "F1"]))
    loc = locD = None
    if len(pts):
        back = pts * span + lo
        loc = add_ci(_median_aggregate(out["local"], ["pid", "tau"], "estimate", "se"), crit["local"])
        loc.insert(0, "y", back[loc.pid, 1])
        loc.insert(0, "x", back[loc.pid, 0])
        if local_dist_threshold is not None:
            locD = add_ci(_median_aggregate(out["localD"], ["pid"], "estimate", "se"), crit["localD"])
            locD.insert(0, "y", back[locD.pid, 1])
            locD.insert(0, "x", back[locD.pid, 0])
            locD["threshold"] = local_dist_threshold

    settings = dict(n=n, n_groups=G, learner=learner, n_splits=n_splits, n_folds=n_folds, b=b,
                    bandwidth=bandwidth, grid_step=grid_step, lam_ps=lam_ps, lam_out=lam_out,
                    critical_values=crit, local_bootstrap=local_bootstrap,
                    n_local_points=len(pts), seconds=round(time.time() - t_start, 1))
    return SpatialQTEResult(glob, mean, dist, loc, locD, settings)
