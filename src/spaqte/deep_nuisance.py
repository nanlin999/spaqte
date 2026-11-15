"""Deep nuisance models in PyTorch (optional; install with `pip install spaqte[deep]`).

* `DeepSPQR`        conditional density as a mixture of K M-spline basis functions with
                     mixture weights from an MLP (softmax output).  Inputs are
                     treatment-specific covariates plus the multi-resolution Wendland
                     basis of s.  Follows Xu & Reich (2021) SPQR and
                     DeepKriging (Chen et al. 2024).
* `DeepPropensity`  MLP classifier on the same inputs.

Both expose the same predict interface as their ridge counterparts in nuisance.py
so that estimators.py works unchanged.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .nuisance import wendland_basis

# ---------------------------------------------------------------------------
# Thread control — prevent oversubscription when used with multiprocessing
# ---------------------------------------------------------------------------
torch.set_num_threads(1)

# ---------------------------------------------------------------------------
# Device selection
# ---------------------------------------------------------------------------
_DEVICE_CACHE: torch.device | None = None


def _device() -> torch.device:
    """Return the torch device to use.

    Defaults to CPU.  Set the environment variable SPATIALQTE_DEVICE=mps
    to use the Apple GPU (requires a compatible macOS / PyTorch combination).
    """
    global _DEVICE_CACHE
    if _DEVICE_CACHE is not None:
        return _DEVICE_CACHE
    import os
    req = os.environ.get("SPATIALQTE_DEVICE", "").lower()
    if req == "mps" and torch.backends.mps.is_available():
        _DEVICE_CACHE = torch.device("mps")
    else:
        _DEVICE_CACHE = torch.device("cpu")
    return _DEVICE_CACHE


# ---------------------------------------------------------------------------
# M-spline basis on [0, 1]  (order 3, K basis functions)
# ---------------------------------------------------------------------------
def _build_mspline_grid(K: int, G: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Pre-compute M-spline density and I-spline CDF on a fine grid.

    Returns:
        M_grid: (G+1, K) M-spline values at grid points
        I_grid: (G+1, K) I-spline (cumulative integral) values,
                 normalized so I_k(1) = 1 for all k.
    """
    order = 3
    n_interior = K - order
    breaks = torch.linspace(0.0, 1.0, n_interior + 2, device=device)
    knots = torch.cat([
        torch.zeros(order - 1, device=device),
        breaks,
        torch.ones(order - 1, device=device),
    ])

    grid = torch.linspace(0.0, 1.0, G + 1, device=device)
    N = G + 1

    # order-1 M-splines
    n1 = len(knots) - 1
    B = torch.zeros(N, n1, device=device)
    for i in range(n1):
        dt = knots[i + 1] - knots[i]
        if dt > 0:
            mask = (grid >= knots[i]) & (grid < knots[i + 1])
            B[:, i] = mask.float() / dt
    # boundary fix for grid == 1.0
    B[-1, :] = 0.0
    dt_last = knots[-1] - knots[-(1 + 1)]
    if dt_last > 0:
        B[-1, n1 - 1] = 1.0 / dt_last

    # recurse to desired order
    for k in range(2, order + 1):
        n_new = B.shape[1] - 1
        B_new = torch.zeros(N, n_new, device=device)
        for i in range(n_new):
            dt_left = knots[i + k - 1] - knots[i]
            if dt_left > 0:
                left = (grid - knots[i]) * B[:, i] / dt_left
            else:
                left = torch.zeros(N, device=device)
            dt_right = knots[i + k] - knots[i + 1]
            if dt_right > 0:
                right = (knots[i + k] - grid) * B[:, i + 1] / dt_right
            else:
                right = torch.zeros(N, device=device)
            B_new[:, i] = (k / (k - 1)) * (left + right)
        B = B_new

    M_grid = B  # (G+1, K)

    # I-spline by trapezoidal integration, normalized to [0, 1]
    dt = 1.0 / G
    avg = (M_grid[:-1] + M_grid[1:]) / 2
    I_grid = torch.zeros(G + 1, K, device=device)
    I_grid[1:] = torch.cumsum(avg * dt, dim=0)
    # normalize so I_k(1) = 1
    I_at_1 = I_grid[-1].clamp(min=1e-12)
    I_grid = I_grid / I_at_1.unsqueeze(0)
    # also renormalize M so it stays consistent: M_k_norm = M_k / integral(M_k)
    M_grid = M_grid / I_at_1.unsqueeze(0)

    return M_grid, I_grid


def _interp_grid(grid_vals: torch.Tensor, y: torch.Tensor, G: int) -> torch.Tensor:
    """Interpolate pre-computed grid values at arbitrary y in [0,1].

    grid_vals: (G+1, K), y: (N,) -> returns (N, K).
    """
    dt = 1.0 / G
    idx = torch.clamp((y / dt).long(), 0, G - 1)
    frac = ((y - idx.float() * dt) / dt).clamp(0.0, 1.0)
    return grid_vals[idx] + frac.unsqueeze(-1) * (grid_vals[idx + 1] - grid_vals[idx])


# ---------------------------------------------------------------------------
# MLP building block
# ---------------------------------------------------------------------------
def _make_mlp(d_in: int, d_out: int, hidden: tuple[int, ...] = (128, 64),
              dropout: float = 0.1) -> nn.Sequential:
    layers = []
    prev = d_in
    for h in hidden:
        layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
        prev = h
    layers.append(nn.Linear(prev, d_out))
    return nn.Sequential(*layers)


def _train_val_split(n: int, val_frac: float, seed: int, groups=None):
    """Random train/validation split; if `groups` is given, whole groups (e.g. survey
    clusters) go to validation, so early stopping cannot reward memorising clusters."""
    rng = np.random.RandomState(seed)
    if groups is None:
        perm = rng.permutation(n)
        n_val = max(1, int(n * val_frac))
        return perm[:n_val], perm[n_val:]
    ug = np.unique(groups)
    val_g = rng.choice(ug, size=max(1, int(len(ug) * val_frac)), replace=False)
    is_val = np.isin(groups, val_g)
    return np.where(is_val)[0], np.where(~is_val)[0]


# ---------------------------------------------------------------------------
# DeepSPQR
# ---------------------------------------------------------------------------
class DeepSPQR:
    """Conditional density as a mixture of K M-spline basis functions.

    The outcome Y is rescaled to [0, 1] via a quantile-based affine map
    (q_0.001, q_0.999) that is robust to heavy tails.  An MLP maps features z
    to mixture weights w(z) via softmax.  The conditional density is
        f(y | z) = sum_k  w_k(z) M_k(y_scaled),
    and the conditional CDF is
        F(y | z) = sum_k  w_k(z) I_k(y_scaled),
    where I_k is the I-spline (integral of M_k), normalized so I_k(1) = 1.

    Fitted by negative log-likelihood with early stopping on a held-out split.

    ``predict_cdf_at_thresholds`` evaluates the CDF at J=50 thresholds placed
    at empirical quantiles (levels 0.005..0.995) of the training Y, matching
    the interface of ``DistributionRegression``.
    """

    GRID_RES = 500  # resolution of the pre-computed M/I-spline grids

    def __init__(self, K: int = 15, hidden: tuple[int, ...] = (128, 64),
                 lr: float = 1e-3, epochs: int = 200, batch_size: int = 512,
                 patience: int = 15, val_frac: float = 0.15, dropout: float = 0.1,
                 n_thresholds: int = 50, seed: int = 42, weight_decay: float = 0.0):
        self.weight_decay = weight_decay
        self.K, self.hidden = K, hidden
        self.lr, self.epochs, self.batch_size = lr, epochs, batch_size
        self.patience, self.val_frac, self.dropout = patience, val_frac, dropout
        self.n_thresholds = n_thresholds
        self.seed = seed
        self.net_ = None
        self.y_lo_ = self.y_hi_ = None

    # -- robust quantile-based rescaling to [0, 1] --------------------------
    def _fit_rescale(self, y: np.ndarray):
        """Set affine map using q_0.001 and q_0.999 (robust to heavy tails)."""
        self.y_lo_ = float(np.quantile(y, 0.001))
        self.y_hi_ = float(np.quantile(y, 0.999))
        margin = 0.02 * (self.y_hi_ - self.y_lo_) + 1e-9
        self.y_lo_ -= margin
        self.y_hi_ += margin
        self.y_range_ = self.y_hi_ - self.y_lo_
        # store training thresholds at empirical quantiles for prediction
        levels = np.linspace(0.005, 0.995, self.n_thresholds)
        self.thresholds_ = np.quantile(y, levels)
        self.y_train_lo_ = float(y.min())
        self.y_train_hi_ = float(y.max())

    def _rescale(self, y: np.ndarray) -> np.ndarray:
        return np.clip((y - self.y_lo_) / self.y_range_, 1e-6, 1 - 1e-6)

    def _rescale_t(self, y: torch.Tensor) -> torch.Tensor:
        return torch.clamp((y - self.y_lo_) / self.y_range_, 1e-6, 1 - 1e-6)

    def _unscale(self, u: np.ndarray) -> np.ndarray:
        return u * self.y_range_ + self.y_lo_

    def fit(self, Z_np: np.ndarray, y: np.ndarray, groups=None):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        device = _device()

        self._fit_rescale(y)

        d_in = Z_np.shape[1]
        self.z_mean_ = Z_np.mean(0)
        self.z_sd_ = Z_np.std(0)
        self.z_sd_[self.z_sd_ < 1e-12] = 1.0
        Z_std = (Z_np - self.z_mean_) / self.z_sd_

        y_sc = self._rescale(y)

        # pre-compute spline grids
        M_grid, I_grid = _build_mspline_grid(self.K, self.GRID_RES, device)
        self.I_grid_ = I_grid  # keep for prediction

        # train/val split (grouped if cluster labels are given)
        val_idx, tr_idx = _train_val_split(len(y), self.val_frac, self.seed, groups)

        Z_tr = torch.as_tensor(Z_std[tr_idx], dtype=torch.float32, device=device)
        y_tr = torch.as_tensor(y_sc[tr_idx], dtype=torch.float32, device=device)
        Z_va = torch.as_tensor(Z_std[val_idx], dtype=torch.float32, device=device)
        y_va = torch.as_tensor(y_sc[val_idx], dtype=torch.float32, device=device)

        self.net_ = _make_mlp(d_in, self.K, self.hidden, self.dropout).to(device)
        opt = torch.optim.AdamW(self.net_.parameters(), lr=self.lr, weight_decay=self.weight_decay)

        best_loss, wait, best_state = float("inf"), 0, None
        for epoch in range(self.epochs):
            self.net_.train()
            idx = torch.randperm(len(Z_tr), device=device)
            for start in range(0, len(Z_tr), self.batch_size):
                batch = idx[start:start + self.batch_size]
                logw = torch.log_softmax(self.net_(Z_tr[batch]), dim=-1)  # (B, K)
                M_vals = _interp_grid(M_grid, y_tr[batch], self.GRID_RES)  # (B, K)
                log_density = torch.logsumexp(logw + torch.log(M_vals.clamp(min=1e-30)), dim=-1)
                loss = -log_density.mean()
                opt.zero_grad()
                loss.backward()
                opt.step()

            self.net_.eval()
            with torch.no_grad():
                logw = torch.log_softmax(self.net_(Z_va), dim=-1)
                M_vals = _interp_grid(M_grid, y_va, self.GRID_RES)
                val_loss = -torch.logsumexp(logw + torch.log(M_vals.clamp(min=1e-30)), dim=-1).mean().item()
            if val_loss < best_loss - 1e-5:
                best_loss, wait = val_loss, 0
                best_state = {k: v.cpu().clone() for k, v in self.net_.state_dict().items()}
            else:
                wait += 1
                if wait >= self.patience:
                    break
        if best_state is not None:
            self.net_.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        self.net_.eval()
        self.device_ = device
        return self

    @torch.no_grad()
    def _weights(self, Z_np: np.ndarray) -> torch.Tensor:
        Z_std = (Z_np - self.z_mean_) / self.z_sd_
        Z_t = torch.as_tensor(Z_std, dtype=torch.float32, device=self.device_)
        return torch.softmax(self.net_(Z_t), dim=-1)  # (n, K)

    def predict_cdf_at_thresholds(self, Z_np: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (knots, cdf) matching the DistributionRegression interface.

        knots: (J+2,) array  [y_lo, c_1, ..., c_J, y_hi]
        cdf:   (n, J+2)      with anchors 0 at y_lo and 1 at y_hi.

        Thresholds c_1..c_J are the empirical quantiles (levels 0.005..0.995)
        of the training Y stored during fit().
        """
        w = self._weights(Z_np)  # (n, K)

        # Evaluate I-spline CDF at thresholds (in rescaled [0,1] space)
        sc_thresh = self._rescale(self.thresholds_)
        sc_t = torch.as_tensor(sc_thresh, dtype=torch.float32, device=self.device_)
        I_vals = _interp_grid(self.I_grid_, sc_t, self.GRID_RES)  # (J, K)
        cdf_inner = (w @ I_vals.T)  # (n, J)

        cdf_np = cdf_inner.cpu().numpy()
        cdf_np = np.clip(cdf_np, 0.0, 1.0)

        # anchor at y_lo -> 0 and y_hi -> 1
        gap = self.thresholds_[1] - self.thresholds_[0] if len(self.thresholds_) > 1 else 1.0
        lo = min(self.y_train_lo_, self.thresholds_[0] - gap) - 1e-9
        hi = max(self.y_train_hi_, self.thresholds_[-1] + gap) + 1e-9
        knots = np.concatenate([[lo], self.thresholds_, [hi]])
        n = cdf_np.shape[0]
        cdf = np.hstack([np.zeros((n, 1)), cdf_np, np.ones((n, 1))])
        return knots, cdf


# ---------------------------------------------------------------------------
# DeepPropensity
# ---------------------------------------------------------------------------
class DeepPropensity:
    """MLP binary classifier for the propensity score P(T=1 | X, S)."""

    def __init__(self, hidden: tuple[int, ...] = (128, 64), lr: float = 1e-3,
                 epochs: int = 200, batch_size: int = 512, patience: int = 15,
                 val_frac: float = 0.15, dropout: float = 0.1, seed: int = 42,
                 weight_decay: float = 0.0):
        self.weight_decay = weight_decay
        self.hidden = hidden
        self.lr, self.epochs, self.batch_size = lr, epochs, batch_size
        self.patience, self.val_frac, self.dropout = patience, val_frac, dropout
        self.seed = seed
        self.net_ = None

    def fit(self, Z_np: np.ndarray, y: np.ndarray, groups=None):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        device = _device()

        d_in = Z_np.shape[1]
        self.z_mean_ = Z_np.mean(0)
        self.z_sd_ = Z_np.std(0)
        self.z_sd_[self.z_sd_ < 1e-12] = 1.0
        Z_std = (Z_np - self.z_mean_) / self.z_sd_

        val_idx, tr_idx = _train_val_split(len(y), self.val_frac, self.seed, groups)

        Z_tr = torch.as_tensor(Z_std[tr_idx], dtype=torch.float32, device=device)
        y_tr = torch.as_tensor(y[tr_idx], dtype=torch.float32, device=device)
        Z_va = torch.as_tensor(Z_std[val_idx], dtype=torch.float32, device=device)
        y_va = torch.as_tensor(y[val_idx], dtype=torch.float32, device=device)

        self.net_ = _make_mlp(d_in, 1, self.hidden, self.dropout).to(device)
        opt = torch.optim.AdamW(self.net_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        loss_fn = nn.BCEWithLogitsLoss()

        best_loss, wait, best_state = float("inf"), 0, None
        for epoch in range(self.epochs):
            self.net_.train()
            idx = torch.randperm(len(Z_tr), device=device)
            for start in range(0, len(Z_tr), self.batch_size):
                batch = idx[start:start + self.batch_size]
                loss = loss_fn(self.net_(Z_tr[batch]).squeeze(-1), y_tr[batch])
                opt.zero_grad()
                loss.backward()
                opt.step()

            self.net_.eval()
            with torch.no_grad():
                val_loss = loss_fn(self.net_(Z_va).squeeze(-1), y_va).item()
            if val_loss < best_loss - 1e-5:
                best_loss, wait = val_loss, 0
                best_state = {k: v.cpu().clone() for k, v in self.net_.state_dict().items()}
            else:
                wait += 1
                if wait >= self.patience:
                    break
        if best_state is not None:
            self.net_.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        self.net_.eval()
        self.device_ = device
        return self

    @torch.no_grad()
    def predict_proba(self, Z_np: np.ndarray) -> np.ndarray:
        Z_std = (Z_np - self.z_mean_) / self.z_sd_
        Z_t = torch.as_tensor(Z_std, dtype=torch.float32, device=self.device_)
        return torch.sigmoid(self.net_(Z_t)).squeeze(-1).cpu().numpy()
