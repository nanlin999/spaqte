"""Figures for the population-estimand computations (run_estimands.py)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

STYLE = {
    "nominal_avg": dict(label="Gong et al. stated truth  2 s1 (tau-1/2)^2  (avg over s)", color="black", ls="--"),
    "acqte_full_avg": dict(label="Averaged conditional QTE | (X, H)", color="tab:gray", ls=":"),
    "gong_avg": dict(label="Averaged conditional QTE | X  (Gong et al.'s Delta(tau))", color="tab:orange", ls="-"),
    "marg_local_avg": dict(label="Local marginal QTE  (avg over s)", color="tab:blue", ls="-"),
    "marg_global": dict(label="Global marginal QTE  Q(Y(1)) - Q(Y(0))", color="tab:green", ls="-."),
}


def gong_curves(res: dict, path: str) -> None:
    taus = res["taus"]
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for key, st in STYLE.items():
        ax.plot(taus, res[key], lw=2, **st)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel(r"quantile level $\tau$")
    ax.set_ylabel("treatment effect")
    ax.set_title(f"Gong et al. design, Scenario {res['scenario']}: competing QTE estimands")
    ax.legend(fontsize=7.5, loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _grid(values: np.ndarray, G: int) -> np.ndarray:
    return values.reshape(G, G)  # rows = s2, columns = s1 (see grid_locations)


def gong_maps(res: dict, path: str, tau_values=(0.05, 0.5)) -> None:
    taus = res["taus"]
    G = int(round(np.sqrt(res["locs"].shape[0])))
    cols = [("nominal", "Stated truth 2 s1 (tau-1/2)^2"),
            ("acqte_obs", "Averaged conditional QTE | X"),
            ("marg_local", "Local marginal QTE"),
            ("diff", "Marginal minus averaged conditional")]
    fig, axes = plt.subplots(len(tau_values), 4, figsize=(15, 3.6 * len(tau_values)), squeeze=False)
    for r, tv in enumerate(tau_values):
        j = int(np.argmin(np.abs(taus - tv)))
        mats = {k: res[k][:, j] for k in ("nominal", "acqte_obs", "marg_local")}
        mats["diff"] = mats["marg_local"] - mats["acqte_obs"]
        lo = min(mats[k].min() for k in ("nominal", "acqte_obs", "marg_local"))
        hi = max(mats[k].max() for k in ("nominal", "acqte_obs", "marg_local"))
        for c, (k, title) in enumerate(cols):
            ax = axes[r, c]
            if k == "diff":
                m = np.abs(mats[k]).max()
                im = ax.imshow(_grid(mats[k], G), origin="lower", extent=[0, 1, 0, 1],
                               cmap="RdBu_r", vmin=-m, vmax=m)
            else:
                im = ax.imshow(_grid(mats[k], G), origin="lower", extent=[0, 1, 0, 1],
                               cmap="viridis", vmin=lo, vmax=hi)
            ax.set_title(f"{title}\n(tau = {taus[j]:.2f})", fontsize=9)
            ax.set_xlabel("s1")
            ax.set_ylabel("s2")
            fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle(f"Gong et al. design, Scenario {res['scenario']}", y=1.0)
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def gong_nonmonotone_map(res: dict, path: str) -> None:
    G = int(round(np.sqrt(res["locs"].shape[0])))
    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    im = ax.imshow(_grid(res["nonmonotone_share"], G), origin="lower", extent=[0, 1, 0, 1],
                   cmap="magma", vmin=0)
    ax.set_title("Share of units whose stated q(tau | .)\nis NOT monotone in tau", fontsize=9)
    ax.set_xlabel("s1")
    ax.set_ylabel("s2")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def toy_panels(rows: list[dict], taus: np.ndarray, path: str) -> None:
    signals = sorted({r["signal"] for r in rows})
    designs = sorted({(r["delta"], r["hetero"]) for r in rows})
    ks = sorted({r["k"] for r in rows})
    d = max(ks)
    fig, axes = plt.subplots(len(designs), len(signals), figsize=(3.1 * len(signals), 2.6 * len(designs)),
                             sharex=True, squeeze=False)
    cmap = plt.get_cmap("viridis")
    for i, (dl, h) in enumerate(designs):
        for j, b in enumerate(signals):
            ax = axes[i, j]
            sub = [r for r in rows if r["delta"] == dl and r["hetero"] == h and r["signal"] == b]
            for r in sorted(sub, key=lambda r: r["k"]):
                lab = "marginal (k=0)" if r["k"] == 0 else f"cond. on {r['k']}/{d} covariates"
                ax.plot(taus, r["curve"], color=cmap(r["k"] / max(d, 1) * 0.85), lw=1.8, label=lab)
            ax.plot(taus, sub[0]["truth_conditional"], "k--", lw=1, label="a*delta(tau)")
            ax.set_title(f"{dl}, h={h:g}, signal b={b:g}", fontsize=8.5)
            if j == 0:
                ax.set_ylabel("effect")
            if i == len(designs) - 1:
                ax.set_xlabel(r"$\tau$")
    axes[0, -1].legend(fontsize=6.5, loc="best")
    fig.suptitle("Toy design: averaged conditional QTE depends on the conditioning set; "
                 "the marginal QTE flattens as covariate signal grows", y=1.0, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
