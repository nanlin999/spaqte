"""Data-generating process of Gong, Majumder, Reich & Huser (2025),
"Causal Spatial Quantile Regression", arXiv:2509.02294, Section 3.

The paper specifies the *conditional quantile function*

    q_Y(tau | T, X, H, s) = 3(tau - 1/2)(X1 + 3/5)^3
                          + 5[X2 + 4(X2 - 1/2)^2] exp(-X2^2)
                          + 2 exp[(X3 + 1/2)^2 (X4 - 1/2)^2]
                          + 6(tau - 1)(X5 + 2/5)
                          + 5(X6 + 1/2)^2
                          + [3 H1^2 + 3 H2 + 5 H3(s)]        (Scenario 3 only)
                          + 2 s1 (tau - 1/2)^2 T
                          + q_eps(tau; s),

with eps(s) ~ N(sin(2 pi s1) + cos(3 pi s2), 1), so q_eps(tau; s) = mu(s) + Phi^{-1}(tau).
Outcomes are generated as Y = q_Y(U | T, X, H, s) with a latent rank U ~ Unif(0, 1).

Covariates (per unit k at location s_l):
    X1 ~ Unif(0,1), X2 ~ N(0,1), X3 ~ Bern(0.5)                       (i.i.d.)
    X4, X5, X6 ~ GP(0, exp{-(h/lambda)^2}), lambda = 0.1, 0.2, 0.5    (spatial fields)
    H1 ~ N(0,1) (i.i.d.), H2 ~ GP(lambda = 0.4), H3(s) = sin(5 pi s1) + cos(2 pi s2)

Treatment probabilities:
    Scenario 1: p = 0.5;  Scenario 2: p = expit(X1 + X6);  Scenario 3: p = expit(5 H3(s)).
In the paper all units at a location share one treatment draw ("location-level" treatment).

Important facts used in the estimand computations
-------------------------------
* Each location-specific marginal of a GP field is N(0, 1).  Every estimand in
  `estimands.py` depends only on the per-location distribution of (X, H, U), so
  estimands can be computed with i.i.d. draws per location.  The GP structure is
  needed only when simulating a full observational data set (`simulate_dataset`).
* The stated q_Y is NOT monotone in tau for all units (e.g. when X5 < -0.4 the
  term 6(tau-1)(X5+2/5) decreases in tau).  `dq_dtau` gives the exact derivative so
  the size of this problem can be quantified; estimands are computed by sorting
  over a rank grid, which yields the true conditional quantiles of the generated Y.
"""
from __future__ import annotations

import numpy as np
from spaqte._special import expit, ndtri, norm_pdf

SCENARIOS = (1, 2, 3)


# ----------------------------------------------------------------------------
# Spatial helpers
# ----------------------------------------------------------------------------
def grid_locations(G: int = 20) -> np.ndarray:
    """Regular G x G grid on [0, 1]^2; returns array of shape (G*G, 2)."""
    g = np.linspace(0.0, 1.0, G)
    s1, s2 = np.meshgrid(g, g, indexing="xy")
    return np.column_stack([s1.ravel(), s2.ravel()])


def H3(s: np.ndarray) -> np.ndarray:
    s = np.asarray(s, dtype=float)
    return np.sin(5 * np.pi * s[..., 0]) + np.cos(2 * np.pi * s[..., 1])


def eps_mean(s: np.ndarray) -> np.ndarray:
    s = np.asarray(s, dtype=float)
    return np.sin(2 * np.pi * s[..., 0]) + np.cos(3 * np.pi * s[..., 1])


def nominal_sqte(tau: np.ndarray, s: np.ndarray) -> np.ndarray:
    """The SQTE that Gong et al. report as the truth: 2 s1 (tau - 1/2)^2.

    Returns array of shape (n_locations, n_tau)."""
    s = np.atleast_2d(s)
    tau = np.atleast_1d(tau)
    return 2.0 * s[:, [0]] * (tau[None, :] - 0.5) ** 2


# ----------------------------------------------------------------------------
# Per-location covariate draws (location marginals)
# ----------------------------------------------------------------------------
def draw_covariates(rng: np.random.Generator, m: int) -> tuple[np.ndarray, np.ndarray]:
    """Draw m units' (X1..X6) and (H1, H2) from their per-location marginals."""
    X = np.empty((m, 6))
    X[:, 0] = rng.uniform(size=m)
    X[:, 1] = rng.standard_normal(m)
    X[:, 2] = rng.binomial(1, 0.5, size=m)
    X[:, 3:6] = rng.standard_normal((m, 3))
    H = rng.standard_normal((m, 2))
    return X, H


# ----------------------------------------------------------------------------
# Conditional quantile function and its derivative
# ----------------------------------------------------------------------------
def _unit_inputs(t, X, s):
    """Broadcast treatment and location to per-unit column vectors of shape (m, 1)."""
    m = X.shape[0]
    s = np.asarray(s, dtype=float)
    if s.ndim == 1:
        s = np.broadcast_to(s, (m, 2))
    t = np.broadcast_to(np.asarray(t, dtype=float), (m,))
    return t[:, None], s


def rank_free_part(X: np.ndarray, cap_exp: float | None = None) -> np.ndarray:
    """Rank-free part of q_Y.  cap_exp (optional) caps the exponent of the
    2 exp{(X3+1/2)^2 (X4-1/2)^2} term, which otherwise produces an extremely heavy right tail."""
    x2, x3, x4, x6 = X[:, 1], X[:, 2], X[:, 3], X[:, 5]
    ex = (x3 + 0.5) ** 2 * (x4 - 0.5) ** 2
    if cap_exp is not None:
        ex = np.minimum(ex, cap_exp)
    return (5 * (x2 + 4 * (x2 - 0.5) ** 2) * np.exp(-x2 ** 2)
            + 2 * np.exp(ex)
            + 5 * (x6 + 0.5) ** 2)


def q_gong(u, t, X, H, s, scenario: int, cap_exp: float | None = None) -> np.ndarray:
    """Evaluate q_Y(u | t, X, H, s) for m units.

    u: array broadcastable to (m, R): a rank grid of shape (1, R) or draws of shape (m, R).
    t: 0/1 scalar or (m,) array.   X: (m, 6).
    H: (m, 2) unit-level hidden draws, or (m, R, 2) draws varying with the rank column.
    s: (2,) single location or (m, 2) per-unit locations.
    Returns array of shape (m, R).
    """
    u = np.asarray(u, dtype=float)
    tcol, s = _unit_inputs(t, X, s)
    s1 = s[:, [0]]
    out = (rank_free_part(X, cap_exp)[:, None]
           + (3 * (X[:, 0] + 0.6) ** 3)[:, None] * (u - 0.5)
           + (6 * (X[:, 4] + 0.4))[:, None] * (u - 1.0)
           + 2.0 * s1 * (u - 0.5) ** 2 * tcol
           + eps_mean(s)[:, None]
           + ndtri(u))
    if scenario == 3:
        h3 = 5 * H3(s)[:, None]
        if H.ndim == 3:
            hid = 3 * H[..., 0] ** 2 + 3 * H[..., 1] + h3
        else:
            hid = (3 * H[:, 0] ** 2 + 3 * H[:, 1])[:, None] + h3
        out = out + hid
    return out


def dq_dtau(u, t, X, s) -> np.ndarray:
    """Exact derivative of q_Y in tau (the hidden terms do not depend on tau)."""
    u = np.asarray(u, dtype=float)
    tcol, s = _unit_inputs(t, X, s)
    return ((3 * (X[:, 0] + 0.6) ** 3)[:, None]
            + (6 * (X[:, 4] + 0.4))[:, None]
            + 4.0 * s[:, [0]] * (u - 0.5) * tcol
            + 1.0 / norm_pdf(ndtri(u)))


# ----------------------------------------------------------------------------
# Full observational data set (for diagnostics and later phases)
# ----------------------------------------------------------------------------
def _se_cholesky(locs: np.ndarray, lam: float, jitter: float = 1e-8) -> np.ndarray:
    """Cholesky factor L with L L^T = exp{-(h/lam)^2} + jitter * I.

    Uses np.linalg.cholesky, which is platform-reproducible (unlike eigh,
    whose eigenvector signs are arbitrary).
    """
    d = np.linalg.norm(locs[:, None, :] - locs[None, :, :], axis=-1)
    K = np.exp(-(d / lam) ** 2)
    K[np.diag_indices_from(K)] += jitter
    return np.linalg.cholesky(K)


def simulate_dataset(rng: np.random.Generator, G: int = 20, n_per_loc: int = 50,
                     scenario: int = 1, treatment_level: str = "location") -> dict:
    """Simulate one observational data set following Gong et al. (2025).

    treatment_level = "location": one treatment draw per location (as in the paper);
                      "unit":     independent draws per unit (within-location variation,
                                  the design required by the identification strategy of the paper).
    Returns a dict of numpy arrays, including both potential outcomes (for oracles).
    """
    if scenario not in SCENARIOS:
        raise ValueError("scenario must be 1, 2 or 3")
    locs = grid_locations(G)
    L, n = locs.shape[0], n_per_loc
    factors = {lam: _se_cholesky(locs, lam) for lam in (0.1, 0.2, 0.5, 0.4)}

    def gp_fields(lam):  # n independent fields, returns (L, n)
        return factors[lam] @ rng.standard_normal((L, n))

    X = np.empty((L, n, 6))
    X[..., 0] = rng.uniform(size=(L, n))
    X[..., 1] = rng.standard_normal((L, n))
    X[..., 2] = rng.binomial(1, 0.5, size=(L, n))
    X[..., 3] = gp_fields(0.1)
    X[..., 4] = gp_fields(0.2)
    X[..., 5] = gp_fields(0.5)
    H = np.empty((L, n, 2))
    H[..., 0] = rng.standard_normal((L, n))
    H[..., 1] = gp_fields(0.4)

    s_unit = np.repeat(locs, n, axis=0)
    loc_id = np.repeat(np.arange(L), n)
    Xf, Hf = X.reshape(-1, 6), H.reshape(-1, 2)

    if scenario == 1:
        p_unit = np.full(L * n, 0.5)
    elif scenario == 2:
        p_unit = expit(Xf[:, 0] + Xf[:, 5])
    else:
        p_unit = expit(5 * H3(s_unit))

    if treatment_level == "location":
        p_loc = np.bincount(loc_id, weights=p_unit) / n  # location-level probability
        T_loc = rng.binomial(1, p_loc)
        T = T_loc[loc_id]
        p = p_loc[loc_id]
    elif treatment_level == "unit":
        T = rng.binomial(1, p_unit)
        p = p_unit
    else:
        raise ValueError("treatment_level must be 'location' or 'unit'")

    U = rng.uniform(size=L * n)
    Y0 = q_gong(U[:, None], 0, Xf, Hf, s_unit, scenario)[:, 0]
    Y1 = q_gong(U[:, None], 1, Xf, Hf, s_unit, scenario)[:, 0]
    Y = np.where(T == 1, Y1, Y0)
    return dict(s=s_unit, loc_id=loc_id, X=Xf, H=Hf, H3=H3(s_unit), T=T, p=p,
                U=U, Y0=Y0, Y1=Y1, Y=Y, scenario=scenario, treatment_level=treatment_level)


def treatment_variation_diagnostics(data: dict) -> dict:
    """How much treatment varies within locations (the identification requirement of the paper)."""
    loc, T = data["loc_id"], data["T"]
    L = loc.max() + 1
    n_loc = np.bincount(loc)
    mean_T = np.bincount(loc, weights=T) / n_loc
    both_arms = np.mean((mean_T > 0) & (mean_T < 1))
    within_var = np.mean(mean_T * (1 - mean_T))
    total_var = T.mean() * (1 - T.mean())
    return dict(n_locations=int(L),
                frac_locations_with_both_arms=float(both_arms),
                within_location_share_of_treatment_variance=float(within_var / total_var)
                if total_var > 0 else float("nan"),
                min_p=float(data["p"].min()), max_p=float(data["p"].max()))
