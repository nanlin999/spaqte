"""A transparent toy design isolating *why* averaged conditional and marginal QTEs differ.

    Y(0) = b/sqrt(d) * (X1 + ... + Xd) + (1 + h |X1|) Phi^{-1}(U),
    Y(1) = Y(0) + a * delta(U),         X ~ N(0, I_d),  U ~ Unif(0, 1).

Given all covariates, Y(t) is monotone in U (for a < sqrt(2 pi) when delta is quadratic),
so the conditional QTE is a * delta(tau) for every X; the averaged conditional QTE given
all X equals a * delta(tau).  The marginal QTE ranks units by their *marginal* position,
which mixes covariate signal and the latent rank U.  As the covariate signal b grows, the
marginal ranks become nearly unrelated to U and the marginal QTE flattens toward
a * E[delta(U)] (= a/12 for the quadratic effect).  Conditioning on a subset of the
covariates gives an intermediate estimand, showing dependence on the conditioning set.
"""
from __future__ import annotations

import numpy as np
from spaqte._special import ndtri


def delta_fn(name: str):
    if name == "quadratic":   # Gong et al.'s shape: (tau - 1/2)^2
        return lambda u: (u - 0.5) ** 2
    if name == "linear":      # effect increasing in the rank
        return lambda u: u
    raise ValueError(f"unknown delta: {name}")


def potential_outcomes(X: np.ndarray, U: np.ndarray, b: float, h: float, a: float,
                       delta: str) -> tuple[np.ndarray, np.ndarray]:
    d = X.shape[1]
    Y0 = (b / np.sqrt(d)) * X.sum(axis=1) + (1.0 + h * np.abs(X[:, 0])) * ndtri(U)
    Y1 = Y0 + a * delta_fn(delta)(U)
    return Y0, Y1
