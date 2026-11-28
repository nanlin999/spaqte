"""Simulation designs D1 and D2 (Section 6 of the paper).

D1  Gong et al. (2025) outcome model, Scenario 3 (hidden outcome predictors H1, H2 and a
    spatial confounder H3(s) = sin(5 pi s1) + cos(2 pi s2)), on their 20 x 20 grid, with
    UNIT-level treatment  T ~ Bern(expit{0.5 (X1 + X6) + 1.5 H3(s)})  so that treatment
    varies within locations (Assumption 1(iii)).  Confounding: observed (X1, X6) and spatial
    (H3, a fixed function of s).  The exponent of the 2 exp{(X3+1/2)^2 (X4-1/2)^2} term is
    capped at D1_CAP = 3: uncapped, Y reaches ~1e12, which makes tail thresholds and any
    average of conditional quantiles numerically meaningless.  Population targets are computed
    with estimands.py for this capped model (cached in simulations/outputs/truth/).

D2  Continuous space, rank-dependent and spatially varying effect:
        S ~ Unif[0,1]^2,  X ~ N(0, I_4),  u(s) = sin(2 pi s1) cos(2 pi s2),
        Y(0) = (X1 + X2 + X3 + X4) + 2 u(S) + Phi^{-1}(U),
        Y(1) = Y(0) + (0.5 + s1) (U - 1/2)^2,
        T ~ Bern(expit{0.5 X1 + 1.5 u(S)}).
    The conditional QTE given (X, S) is (0.5 + s1)(tau - 1/2)^2; the marginal QTE is much
    flatter because covariates dominate the outcome variance.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import gong_dgp as G
from spaqte._special import expit, ndtri

ROOT = Path(__file__).resolve().parents[1]   # the simulations/ folder


# ----------------------------------------------------------------------------
# D1
# ----------------------------------------------------------------------------
_D1_FACTORS = {}
D1_CAP = 3.0


def _d1_factors(Gsz: int):
    if Gsz not in _D1_FACTORS:
        locs = G.grid_locations(Gsz)
        _D1_FACTORS[Gsz] = (locs, {lam: G._se_cholesky(locs, lam) for lam in (0.1, 0.2, 0.5, 0.4)})
    return _D1_FACTORS[Gsz]


def simulate_d1(rng: np.random.Generator, n: int, Gsz: int = 20) -> dict:
    locs, fac = _d1_factors(Gsz)
    L = locs.shape[0]
    m = int(np.ceil(n / L))

    def gp(lam):
        return (fac[lam] @ rng.standard_normal((L, m))).reshape(-1)

    X = np.empty((L * m, 6))
    X[:, 0] = rng.uniform(size=L * m)
    X[:, 1] = rng.standard_normal(L * m)
    X[:, 2] = rng.binomial(1, 0.5, size=L * m)
    X[:, 3], X[:, 4], X[:, 5] = gp(0.1), gp(0.2), gp(0.5)
    H = np.column_stack([rng.standard_normal(L * m), gp(0.4)])
    S = np.repeat(locs, m, axis=0)
    p = expit(0.5 * (X[:, 0] + X[:, 5]) + 1.5 * G.H3(S))
    T = rng.binomial(1, p)
    U = rng.uniform(size=L * m)
    Y0 = G.q_gong(U[:, None], 0, X, H, S, 3, D1_CAP)[:, 0]
    Y1 = G.q_gong(U[:, None], 1, X, H, S, 3, D1_CAP)[:, 0]
    Y = np.where(T == 1, Y1, Y0)
    keep = rng.permutation(L * m)[:n]
    return dict(Y=Y[keep], T=T[keep], X=X[keep], S=S[keep], p=p[keep])


def truth_d1(taus: np.ndarray, eval_points: np.ndarray, path: Path | None = None) -> dict:
    """Population targets for D1 (capped Gong model), computed once and cached (~1 min)."""
    path = path or ROOT / "outputs" / "truth" / "d1_truth_cap3.npz"
    if not path.exists():
        from . import estimands as E
        path.parent.mkdir(parents=True, exist_ok=True)
        print("computing D1 population targets (one time, ~1 minute) ...", flush=True)
        res = E.gong_estimands(E.GongConfig(scenario=3, cap_exp=D1_CAP, seed=31), verbose=False)
        np.savez_compressed(path, **{k: v for k, v in res.items() if isinstance(v, np.ndarray)})
    r = np.load(path)
    jt = [int(np.argmin(np.abs(r["taus"] - t))) for t in taus]
    out = dict(global_marg=r["marg_global"][jt], global_ac=r["gong_avg"][jt])
    loc_idx = [int(np.argmin(np.linalg.norm(r["locs"] - e, axis=1))) for e in eval_points]
    out["local_marg"] = r["marg_local"][np.ix_(loc_idx, jt)]
    out["local_ac"] = r["acqte_obs"][np.ix_(loc_idx, jt)]
    out["eval_points"] = r["locs"][loc_idx]
    return out


def d1_eval_points(Gsz: int = 20) -> np.ndarray:
    g = np.linspace(0, 1, Gsz)
    pts = [g[5], g[9], g[14]]
    return np.array([(a, c) for c in pts for a in pts])


# ----------------------------------------------------------------------------
# D2
# ----------------------------------------------------------------------------
def u_d2(S):
    return np.sin(2 * np.pi * S[:, 0]) * np.cos(2 * np.pi * S[:, 1])


def potential_d2(X, S, U):
    Y0 = X.sum(1) + 2 * u_d2(S) + ndtri(U)
    Y1 = Y0 + (0.5 + S[:, 0]) * (U - 0.5) ** 2
    return Y0, Y1


def simulate_d2(rng: np.random.Generator, n: int) -> dict:
    S = rng.uniform(size=(n, 2))
    X = rng.standard_normal((n, 4))
    U = rng.uniform(size=n)
    Y0, Y1 = potential_d2(X, S, U)
    p = expit(0.5 * X[:, 0] + 1.5 * u_d2(S))
    T = rng.binomial(1, p)
    return dict(Y=np.where(T == 1, Y1, Y0), T=T, X=X, S=S, p=p)


def truth_d2(taus: np.ndarray, eval_points: np.ndarray, n_mc: int = 2_000_000, seed: int = 99) -> dict:
    rng = np.random.default_rng(seed)
    out = {}
    S = rng.uniform(size=(n_mc, 2))
    X = rng.standard_normal((n_mc, 4))
    U = rng.uniform(size=n_mc)
    Y0, Y1 = potential_d2(X, S, U)
    out["global_marg"] = np.quantile(Y1, taus) - np.quantile(Y0, taus)
    out["global_ac"] = (taus - 0.5) ** 2 * 1.0           # E[0.5 + s1] = 1
    lm, la = [], []
    for e in eval_points:
        S = np.tile(e, (n_mc, 1))
        X = rng.standard_normal((n_mc, 4))
        U = rng.uniform(size=n_mc)
        Y0, Y1 = potential_d2(X, S, U)
        lm.append(np.quantile(Y1, taus) - np.quantile(Y0, taus))
        la.append((0.5 + e[0]) * (taus - 0.5) ** 2)
    out["local_marg"] = np.array(lm)
    out["local_ac"] = np.array(la)
    out["eval_points"] = np.asarray(eval_points)
    return out


def d2_eval_points() -> np.ndarray:
    pts = [0.25, 0.5, 0.75]
    return np.array([(a, c) for c in pts for a in pts])
