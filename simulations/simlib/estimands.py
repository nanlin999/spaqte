"""Exact (Monte Carlo) computation of competing spatial QTE estimands.

Notation: potential outcomes Y(t) = q(U | t, C) with latent rank U ~ Unif(0,1) and
C the full set of variables that enter the outcome model.

    nominal(tau, s)     Gong et al.'s stated truth 2 s1 (tau - 1/2)^2.
    acqte_full(tau, s)  E[ Q_tau(Y(1) | C, s) - Q_tau(Y(0) | C, s) | s ],  C = (X, H):
                        averaged conditional QTE given *everything* in the DGP.
    acqte_obs(tau, s)   same, conditioning only on the observed X (and s):
                        the target of Gong et al.'s plug-in when H is unobserved.
    marg_local(tau, s)  Q_tau(Y(1) | s) - Q_tau(Y(0) | s): the local *marginal* QTE.
    marg_global(tau)    Q_tau(Y(1)) - Q_tau(Y(0)) over the whole domain (marginal QTE).
    gong_avg(tau)       Gong et al.'s spatially averaged QTE, mean_s acqte_obs(tau, s).

Conditional quantiles are computed by sorting the outcome over a fine rank grid (or
inner Monte Carlo draws), so they are correct even where the stated q is not monotone.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import gong_dgp as G
from . import toy_dgp as T

DEFAULT_TAUS = np.round(np.arange(0.05, 0.951, 0.05), 2)


def row_quantiles(vals: np.ndarray, taus: np.ndarray) -> np.ndarray:
    """Quantiles of each row of `vals` (m, R) at levels `taus`; returns (m, n_tau)."""
    return np.quantile(vals, taus, axis=1, method="inverted_cdf").T


def rank_grid(n: int) -> np.ndarray:
    return ((np.arange(n) + 0.5) / n)[None, :]


# ----------------------------------------------------------------------------
# Gong et al. design
# ----------------------------------------------------------------------------
@dataclass
class GongConfig:
    scenario: int = 3
    G: int = 20                 # grid is G x G locations
    taus: np.ndarray = field(default_factory=lambda: DEFAULT_TAUS.copy())
    m_cond: int = 400           # units per location for averaged conditional QTEs
    n_rank: int = 2000          # rank-grid size for conditional quantiles given C
    r_inner: int = 2000         # inner draws for conditional quantiles given X only
    n_marg: int = 100000        # draws per location for local marginal quantiles
    n_pool: int = 20000         # of those, draws per location pooled for the global marginal QTE
    seed: int = 20261105
    cap_exp: float | None = None  # optional cap on the heavy-tailed exp term (design D1)


def gong_location_estimands(s: np.ndarray, cfg: GongConfig, rng: np.random.Generator) -> dict:
    taus, sc = cfg.taus, cfg.scenario
    u = rank_grid(cfg.n_rank)

    # (a) averaged conditional QTE given the full C = (X, H)
    X, H = G.draw_covariates(rng, cfg.m_cond)
    Q0 = row_quantiles(G.q_gong(u, 0, X, H, s, sc, cfg.cap_exp), taus)
    Q1 = row_quantiles(G.q_gong(u, 1, X, H, s, sc, cfg.cap_exp), taus)
    cqte_full = Q1 - Q0                                  # (m_cond, n_tau)

    # share of units whose stated quantile function is not monotone in tau
    nonmono = ((G.dq_dtau(u, 0, X, s) < 0).any(axis=1)
               | (G.dq_dtau(u, 1, X, s) < 0).any(axis=1))

    # (b) averaged conditional QTE given observed X only (integrates H1, H2, U)
    if sc == 3:
        Hin = rng.standard_normal((cfg.m_cond, cfg.r_inner, 2))
        Uin = rng.uniform(size=(cfg.m_cond, cfg.r_inner))
        Q0o = row_quantiles(G.q_gong(Uin, 0, X, Hin, s, sc, cfg.cap_exp), taus)
        Q1o = row_quantiles(G.q_gong(Uin, 1, X, Hin, s, sc, cfg.cap_exp), taus)
        cqte_obs = Q1o - Q0o
    else:  # no hidden variables in the outcome model: C = X
        cqte_obs = cqte_full

    # (c) local marginal QTE
    Xm, Hm = G.draw_covariates(rng, cfg.n_marg)
    Um = rng.uniform(size=(cfg.n_marg, 1))
    Y0 = G.q_gong(Um, 0, Xm, Hm, s, sc, cfg.cap_exp)[:, 0]
    Y1 = G.q_gong(Um, 1, Xm, Hm, s, sc, cfg.cap_exp)[:, 0]
    marg = np.quantile(Y1, taus, method="inverted_cdf") - np.quantile(Y0, taus, method="inverted_cdf")

    k = min(cfg.n_pool, cfg.n_marg)
    return dict(acqte_full=cqte_full.mean(0), acqte_obs=cqte_obs.mean(0),
                cqte_obs_sd=cqte_obs.std(0), marg_local=marg,
                nonmonotone_share=nonmono.mean(), Y0=Y0[:k], Y1=Y1[:k])


def gong_estimands(cfg: GongConfig, verbose: bool = True) -> dict:
    """Compute all estimands on the G x G grid for one scenario."""
    locs = G.grid_locations(cfg.G)
    L, nt = locs.shape[0], len(cfg.taus)
    children = np.random.SeedSequence(cfg.seed).spawn(L)
    out = {k: np.empty((L, nt)) for k in ("acqte_full", "acqte_obs", "cqte_obs_sd", "marg_local")}
    nonmono = np.empty(L)
    k = min(cfg.n_pool, cfg.n_marg)
    Y0_all = np.empty((L, k))
    Y1_all = np.empty((L, k))
    for l in range(L):
        r = gong_location_estimands(locs[l], cfg, np.random.default_rng(children[l]))
        for k in out:
            out[k][l] = r[k]
        nonmono[l] = r["nonmonotone_share"]
        Y0_all[l], Y1_all[l] = r["Y0"], r["Y1"]
        if verbose and (l + 1) % max(1, L // 10) == 0:
            print(f"  scenario {cfg.scenario}: {l + 1}/{L} locations done", flush=True)

    taus = cfg.taus
    marg_global = (np.quantile(Y1_all.ravel(), taus, method="inverted_cdf")
                   - np.quantile(Y0_all.ravel(), taus, method="inverted_cdf"))
    nominal = G.nominal_sqte(taus, locs)
    return dict(
        locs=locs, taus=taus, scenario=cfg.scenario,
        nominal=nominal, nonmonotone_share=nonmono, marg_global=marg_global,
        gong_avg=out["acqte_obs"].mean(0),            # Gong et al.'s Delta(tau)
        acqte_full_avg=out["acqte_full"].mean(0),
        nominal_avg=nominal.mean(0),
        marg_local_avg=out["marg_local"].mean(0),
        **out,
    )


# ----------------------------------------------------------------------------
# Toy design: how divergence depends on covariate signal and conditioning set
# ----------------------------------------------------------------------------
@dataclass
class ToyConfig:
    d: int = 4                                   # number of covariates
    signals: tuple = (0.0, 0.5, 1.0, 2.0, 4.0)   # SD of the covariate index b
    hetero: tuple = (0.0, 1.0)                   # heteroskedasticity h
    deltas: tuple = ("quadratic", "linear")      # rank-dependent effect shape
    a: float = 2.0                               # effect scale
    cond_sets: tuple = (0, 1, 2, 4)              # condition on the first k covariates
    taus: np.ndarray = field(default_factory=lambda: DEFAULT_TAUS.copy())
    m_outer: int = 1000
    r_inner: int = 2000
    n_marg: int = 400000
    seed: int = 7


def toy_acqte(cfg: ToyConfig, b: float, h: float, delta: str, k: int,
              rng: np.random.Generator) -> np.ndarray:
    """Averaged conditional QTE given the first k covariates (k = 0: marginal QTE)."""
    taus = cfg.taus
    if k == 0:
        X = rng.standard_normal((cfg.n_marg, cfg.d))
        U = rng.uniform(size=cfg.n_marg)
        Y0, Y1 = T.potential_outcomes(X, U, b, h, cfg.a, delta)
        return (np.quantile(Y1, taus, method="inverted_cdf")
                - np.quantile(Y0, taus, method="inverted_cdf"))
    Xo = rng.standard_normal((cfg.m_outer, k))
    Xi = np.empty((cfg.m_outer, cfg.r_inner, cfg.d))
    Xi[:, :, :k] = Xo[:, None, :]
    Xi[:, :, k:] = rng.standard_normal((cfg.m_outer, cfg.r_inner, cfg.d - k))
    if k == cfg.d:  # nothing left to integrate but the rank: use a deterministic grid
        U = np.broadcast_to(rank_grid(cfg.r_inner), (cfg.m_outer, cfg.r_inner))
    else:
        U = rng.uniform(size=(cfg.m_outer, cfg.r_inner))
    Y0, Y1 = T.potential_outcomes(Xi.reshape(-1, cfg.d), U.reshape(-1), b, h, cfg.a, delta)
    Q0 = row_quantiles(Y0.reshape(cfg.m_outer, cfg.r_inner), taus)
    Q1 = row_quantiles(Y1.reshape(cfg.m_outer, cfg.r_inner), taus)
    return (Q1 - Q0).mean(0)


def toy_sweep(cfg: ToyConfig, verbose: bool = True) -> list[dict]:
    rows = []
    ss = np.random.SeedSequence(cfg.seed)
    combos = [(b, h, dl) for dl in cfg.deltas for h in cfg.hetero for b in cfg.signals]
    seeds = ss.spawn(len(combos) * len(cfg.cond_sets))
    i = 0
    for (b, h, dl) in combos:
        for k in cfg.cond_sets:
            curve = toy_acqte(cfg, b, h, dl, k, np.random.default_rng(seeds[i]))
            i += 1
            rows.append(dict(signal=b, hetero=h, delta=dl, k=k, curve=curve,
                             truth_conditional=cfg.a * T.delta_fn(dl)(cfg.taus)))
        if verbose:
            print(f"  toy: delta={dl}, h={h}, b={b} done", flush=True)
    return rows
