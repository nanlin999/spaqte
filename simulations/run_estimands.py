#!/usr/bin/env python
"""Population estimands: averaged conditional versus marginal spatial QTEs.

Reproduces Figure 1 of the paper (gong_s1_curves.png) and Web Figures for Scenario 3 and
the toy design (gong_s3_curves.png, toy_sweep.png).  All quantities are computed by Monte
Carlo from known data-generating processes; no estimation is involved.

    python simulations/run_estimands.py --quick     # ~1-2 minutes, coarse grid
    python simulations/run_estimands.py             # full run (20 x 20 grid)

Outputs go to simulations/outputs/estimands[_quick]/.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent   # the simulations/ folder
sys.path.insert(0, str(ROOT))

from simlib import estimands as E  # noqa: E402
from simlib import plotting as P   # noqa: E402


# ----------------------------------------------------------------------------
def run_gong(scenarios, quick, seed, outdir: Path) -> dict:
    summaries = {}
    for sc in scenarios:
        cfg = E.GongConfig(scenario=sc, seed=seed + sc)
        if quick:
            cfg = replace(cfg, G=10, m_cond=100, n_rank=500, r_inner=500, n_marg=10000, n_pool=5000)
        t0 = time.time()
        print(f"[gong] scenario {sc}: grid {cfg.G}x{cfg.G}, m_cond={cfg.m_cond}, n_marg={cfg.n_marg}")
        res = E.gong_estimands(cfg)
        print(f"[gong] scenario {sc} finished in {time.time() - t0:.0f}s")

        tag = f"gong_s{sc}"
        np.savez_compressed(outdir / f"{tag}_results.npz",
                            **{k: v for k, v in res.items() if isinstance(v, np.ndarray)})
        curves = pd.DataFrame({"tau": res["taus"],
                               "stated_truth_avg": res["nominal_avg"],
                               "acqte_given_X_H_avg": res["acqte_full_avg"],
                               "gong_Delta_tau_acqte_given_X": res["gong_avg"],
                               "local_marginal_qte_avg": res["marg_local_avg"],
                               "global_marginal_qte": res["marg_global"]})
        curves.to_csv(outdir / f"{tag}_curves.csv", index=False)

        long = []
        for l, (s1, s2) in enumerate(res["locs"]):
            for j, tau in enumerate(res["taus"]):
                long.append((s1, s2, tau, res["nominal"][l, j], res["acqte_full"][l, j],
                             res["acqte_obs"][l, j], res["marg_local"][l, j]))
        pd.DataFrame(long, columns=["s1", "s2", "tau", "stated_truth", "acqte_given_X_H",
                                    "acqte_given_X", "local_marginal_qte"]
                     ).to_csv(outdir / f"{tag}_by_location.csv", index=False)

        P.gong_curves(res, str(outdir / f"{tag}_curves.png"))
        P.gong_maps(res, str(outdir / f"{tag}_maps.png"))
        P.gong_nonmonotone_map(res, str(outdir / f"{tag}_nonmonotone.png"))

        taus = res["taus"]
        j05 = int(np.argmin(np.abs(taus - 0.05)))
        d_loc = res["marg_local"] - res["acqte_obs"]
        summaries[sc] = dict(
            grid=cfg.G,
            nonmonotone_share_mean=float(res["nonmonotone_share"].mean()),
            max_abs_stated_minus_acqte_full=float(np.abs(res["nominal"] - res["acqte_full"]).max()),
            gong_Delta_at_0p05=float(res["gong_avg"][j05]),
            global_marginal_at_0p05=float(res["marg_global"][j05]),
            stated_truth_avg_at_0p05=float(res["nominal_avg"][j05]),
            max_abs_gong_minus_global_marginal=float(np.abs(res["gong_avg"] - res["marg_global"]).max()),
            mean_abs_local_divergence=float(np.abs(d_loc).mean()),
            mean_abs_local_divergence_tau0p05=float(np.abs(d_loc[:, j05]).mean()),
            mean_abs_acqte_given_X_tau0p05=float(np.abs(res["acqte_obs"][:, j05]).mean()),
        )
    return summaries


# ----------------------------------------------------------------------------
def run_toy(quick, seed, outdir: Path) -> dict:
    cfg = E.ToyConfig(seed=seed)
    if quick:
        cfg = replace(cfg, m_outer=200, r_inner=500, n_marg=50000)
    t0 = time.time()
    print(f"[toy] d={cfg.d}, signals={cfg.signals}, m_outer={cfg.m_outer}")
    rows = E.toy_sweep(cfg)
    print(f"[toy] finished in {time.time() - t0:.0f}s")
    recs = []
    for r in rows:
        for j, tau in enumerate(cfg.taus):
            recs.append(dict(delta=r["delta"], hetero=r["hetero"], signal=r["signal"], k=r["k"],
                             tau=tau, effect=r["curve"][j], a_delta_tau=r["truth_conditional"][j]))
    df = pd.DataFrame(recs)
    df.to_csv(outdir / "toy_sweep.csv", index=False)
    P.toy_panels(rows, cfg.taus, str(outdir / "toy_sweep.png"))

    # summary: sup_tau |marginal - conditional-on-all| by signal, for the quadratic design
    summ = []
    for (dl, h, b), g in df.groupby(["delta", "hetero", "signal"]):
        marg = g[g.k == 0].sort_values("tau").effect.to_numpy()
        full = g[g.k == cfg.d].sort_values("tau").effect.to_numpy()
        truth = g[g.k == cfg.d].sort_values("tau").a_delta_tau.to_numpy()
        summ.append(dict(delta=dl, hetero=h, signal=b,
                         sup_abs_marginal_minus_acqte=float(np.abs(marg - full).max()),
                         sup_abs_acqte_minus_truth=float(np.abs(full - truth).max()),
                         range_of_truth=float(truth.max() - truth.min())))
    sdf = pd.DataFrame(summ)
    sdf.to_csv(outdir / "toy_summary.csv", index=False)
    return dict(table=sdf)


def md_table(df: pd.DataFrame, index: bool = True) -> str:
    """Minimal markdown table (avoids an extra dependency)."""
    d = df.reset_index() if index else df
    cols = [str(c) for c in d.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in d.iterrows():
        lines.append("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(lines)


# ----------------------------------------------------------------------------
def write_report(outdir: Path, quick: bool, gong: dict | None, toy: dict | None) -> None:
    L = ["# Population estimands: averaged conditional vs marginal spatial QTEs", ""]
    L.append(f"Run mode: {'QUICK (coarse; for checking the pipeline)' if quick else 'FULL'}.  "
             "All numbers are Monte Carlo approximations of population estimands; no estimation is involved.")
    L.append("")
    if gong:
        L += ["## 1. Gong et al. (2025) design", "",
              "| quantity | " + " | ".join(f"Scenario {s}" for s in gong) + " |",
              "|---|" + "---|" * len(gong)]
        rows = [("share of units with non-monotone stated q(tau|.)", "nonmonotone_share_mean", "{:.1%}"),
                ("max |stated truth - true averaged cond. QTE given (X,H)|", "max_abs_stated_minus_acqte_full", "{:.3f}"),
                ("stated truth, avg over s, tau=0.05", "stated_truth_avg_at_0p05", "{:.3f}"),
                ("Gong Delta(tau) = avg cond. QTE given X, tau=0.05", "gong_Delta_at_0p05", "{:.3f}"),
                ("global marginal QTE, tau=0.05", "global_marginal_at_0p05", "{:.3f}"),
                ("sup_tau |Gong Delta(tau) - global marginal QTE|", "max_abs_gong_minus_global_marginal", "{:.3f}"),
                ("mean_s |local marginal - avg cond. QTE|, tau=0.05", "mean_abs_local_divergence_tau0p05", "{:.3f}"),
                ("mean_s |avg cond. QTE given X|, tau=0.05 (scale)", "mean_abs_acqte_given_X_tau0p05", "{:.3f}")]
        for lab, key, fmt in rows:
            L.append(f"| {lab} | " + " | ".join(fmt.format(gong[s][key]) for s in gong) + " |")
        L += ["", "Caveat: the term 2 exp{(X3+1/2)^2 (X4-1/2)^2} gives Y an extremely heavy right tail, so marginal",
              "QTEs at tau >= 0.9 carry visible Monte Carlo noise (e.g. the dip of the global marginal QTE at",
              "tau = 0.95).  Read the comparison for tau <= 0.85, which includes the lower tail Gong et al. target.",
              "", "Scenario 2 has the same outcome model as Scenario 1 (only the treatment assignment differs),",
              "so its estimands coincide with Scenario 1's.", "",
              "Figures: `gong_s*_curves.png` (estimands vs tau), `gong_s*_maps.png` (maps at tau = 0.05, 0.5),",
              "`gong_s*_nonmonotone.png` (where the stated quantile function crosses).", ""]
    if toy:
        t = toy["table"]
        L += ["## 2. Toy design (why they diverge)", "",
              "sup over tau of |marginal QTE - averaged conditional QTE given all covariates|:", "",
              md_table(t.pivot_table(index=["delta", "hetero"], columns="signal",
                                     values="sup_abs_marginal_minus_acqte")), "",
              "With no covariate signal (b = 0) and no heteroskedasticity the two coincide; the gap grows with",
              "the covariate signal because marginal ranks stop tracking the latent rank U.  The panels in",
              "`toy_sweep.png` also show that the averaged conditional QTE changes with the conditioning set.", ""]
    (outdir / "REPORT.md").write_text("\n".join(L))
    print(f"[report] wrote {outdir / 'REPORT.md'}")


# ----------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=["all", "gong", "toy"], default="all")
    ap.add_argument("--scenarios", type=int, nargs="+", default=[1, 3],
                    help="Gong et al. scenarios (2 has the same estimands as 1)")
    ap.add_argument("--quick", action="store_true", help="coarse settings for a fast check")
    ap.add_argument("--seed", type=int, default=20261105)
    ap.add_argument("--outdir", type=str, default=None)
    a = ap.parse_args(argv)

    outdir = Path(a.outdir) if a.outdir else ROOT / "outputs" / ("estimands_quick" if a.quick else "estimands")
    outdir.mkdir(parents=True, exist_ok=True)
    gong = toy = None
    if a.part in ("all", "gong"):
        gong = run_gong(a.scenarios, a.quick, a.seed, outdir)
        (outdir / "gong_summary.json").write_text(json.dumps(gong, indent=2))
    if a.part in ("all", "toy"):
        toy = run_toy(a.quick, a.seed, outdir)
    write_report(outdir, a.quick, gong, toy)


if __name__ == "__main__":
    main()
