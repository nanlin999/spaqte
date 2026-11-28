#!/usr/bin/env python
"""Simulation study of Section 6 of the paper (Table 1, Figure 2, Web Tables).

Designs D1 (Gong et al. outcome model, unit-level treatment, spatial confounding through
H3(s)) and D2 (continuous space, rank-dependent effect, smooth spatial confounder).
Methods: AC_plugin (averaged-conditional plug-in), IPW (spatial propensity), gcomp
(outcome model), DR_noloc (doubly robust, no location in nuisances), DR (unsmoothed),
DRs (proposed, convolution-smoothed).  Global Theta(tau) and local theta(tau; s) at 9 points.

    python simulations/run_simulation.py --quick                  # ~1 minute check
    python simulations/run_simulation.py                          # ridge learner, full study
    python simulations/run_simulation.py --learner deep           # neural network learner (torch)
    python simulations/run_simulation.py --designs D2 --ns 20000 --reps 200 --workers 4

Results are appended to simulations/outputs/sim_<learner>[_quick]/raw_results.csv (re-running
resumes), then summarized into summary.csv, figures and REPORT.md.  D1 population targets
are computed once (about a minute) and cached in simulations/outputs/truth/.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent   # the simulations/ folder
sys.path.insert(0, str(ROOT))

from simlib import sim_designs as SD  # noqa: E402
from spaqte import estimators as ES  # noqa: E402

TAUS = np.array([0.05, 0.10, 0.25, 0.50, 0.75])
METHODS = list(ES.METHODS)
SE_METHODS = ["DR_noloc", "DR", "DRs"]
DESIGNS = {
    "D1": dict(sim=SD.simulate_d1, eval=SD.d1_eval_points()),
    "D2": dict(sim=SD.simulate_d2, eval=SD.d2_eval_points()),
}


def one_task(args):
    design, n, rep, h, seed, learner = args
    rng = np.random.default_rng([seed, n, rep, 1 if design == "D1" else 2])
    d = DESIGNS[design]["sim"](rng, n)
    rows = ES.estimate_all(d["Y"], d["T"], d["X"], d["S"], TAUS, DESIGNS[design]["eval"],
                           h=h, rng=rng, learner=learner)
    for r in rows:
        r.update(design=design, n=n, rep=rep, learner=learner)
    return rows


def truths(design: str) -> pd.DataFrame:
    ev = DESIGNS[design]["eval"]
    tr = SD.truth_d1(TAUS, ev) if design == "D1" else SD.truth_d2(TAUS, ev)
    rec = []
    for j, t in enumerate(TAUS):
        rec.append(dict(design=design, scope="global", s1=np.nan, s2=np.nan, tau=t,
                        truth_marg=tr["global_marg"][j], truth_ac=tr["global_ac"][j]))
        for k, e in enumerate(ev):
            rec.append(dict(design=design, scope="local", s1=e[0], s2=e[1], tau=t,
                            truth_marg=tr["local_marg"][k, j], truth_ac=tr["local_ac"][k, j]))
    return pd.DataFrame(rec)


def summarize(raw: pd.DataFrame, tru: pd.DataFrame, expected_learner: str = None) -> pd.DataFrame:
    key = ["design", "scope", "s1", "s2", "tau"]
    raw = raw.copy()
    if expected_learner and "learner" in raw.columns:
        bad = raw[raw.learner != expected_learner]
        assert bad.empty, (f"found {len(bad)} rows with learner != {expected_learner!r}: "
                           f"{bad.learner.unique().tolist()}")
    for c in ("s1", "s2"):
        raw[c] = raw[c].round(4)
        tru[c] = tru[c].round(4)
    df = raw.merge(tru, on=key, how="left")
    out = []
    for (des, n, scope, tau), g in df.groupby(["design", "n", "scope", "tau"]):
        for m in METHODS:
            err = g[m] - g["truth_marg"]
            rec = dict(design=des, n=n, scope=scope, tau=tau, method=m, reps=g["rep"].nunique(),
                       bias=err.mean(), abs_bias=err.groupby([g.s1, g.s2], dropna=False).mean().abs().mean(),
                       rmse=np.sqrt((err ** 2).mean()), emp_sd=g.groupby(["s1", "s2"], dropna=False)[m].std().mean(),
                       truth_marg=g["truth_marg"].mean(), truth_ac=g["truth_ac"].mean(), mean_est=g[m].mean())
            if m == "AC_plugin":
                rec["bias_vs_ac_target"] = (g[m] - g["truth_ac"]).mean()
            if m in SE_METHODS:
                se = g[m + "_se"]
                rec["mean_se"] = se.mean()
                rec["coverage95"] = (np.abs(err) <= 1.96 * se).mean()
            out.append(rec)
    return pd.DataFrame(out)


def figures(summ: pd.DataFrame, raw: pd.DataFrame, tru: pd.DataFrame, outdir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = dict(AC_plugin="tab:orange", IPW="tab:purple", gcomp="tab:brown",
                  DR_noloc="tab:gray", DR="tab:cyan", DRs="tab:blue")
    for des in summ.design.unique():
        s = summ[(summ.design == des) & (summ.scope == "global")]
        ns = sorted(s.n.unique())
        fig, axes = plt.subplots(2, len(ns), figsize=(5.2 * len(ns), 7.5), squeeze=False)
        for j, n in enumerate(ns):
            sn = s[s.n == n]
            for m in METHODS:
                sm = sn[sn.method == m].sort_values("tau")
                axes[0, j].plot(sm.tau, sm.mean_est, "o-", color=colors[m], label=m, lw=1.6, ms=3)
                axes[1, j].plot(sm.tau, sm.rmse, "o-", color=colors[m], label=m, lw=1.6, ms=3)
            t = sn[sn.method == "DRs"].sort_values("tau")
            axes[0, j].plot(t.tau, t.truth_marg, "k-", lw=2.5, label="truth: marginal QTE")
            axes[0, j].plot(t.tau, t.truth_ac, "k--", lw=1.5, label="truth: avg. conditional QTE")
            axes[0, j].set_title(f"{des}, n = {n}: mean estimate (global)")
            axes[1, j].set_title(f"{des}, n = {n}: RMSE vs marginal truth")
            axes[1, j].set_yscale("log")
            for a in axes[:, j]:
                a.set_xlabel(r"$\tau$")
        axes[0, 0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(outdir / f"{des}_global.png", dpi=140)
        plt.close(fig)

        # local: estimates vs truth at tau = 0.05 and 0.25 for the largest n
        n = max(ns)
        r = raw[(raw.design == des) & (raw.scope == "local") & (raw.n == n)]
        tr = tru[(tru.design == des) & (tru.scope == "local")]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for a, tau in zip(axes, (0.05, 0.25)):
            rr = r[np.isclose(r.tau, tau)]
            tt = tr[np.isclose(tr.tau, tau)].reset_index(drop=True)
            labels = [f"({x:.2f},{y:.2f})" for x, y in zip(tt.s1, tt.s2)]
            data = [rr[(np.isclose(rr.s1, x)) & (np.isclose(rr.s2, y))]["DRs"].values for x, y in zip(tt.s1, tt.s2)]
            a.boxplot(data, showfliers=False)
            a.plot(range(1, len(tt) + 1), tt.truth_marg, "k*", ms=10, label="marginal truth")
            a.plot(range(1, len(tt) + 1), tt.truth_ac, "rx", ms=8, label="avg. conditional truth")
            a.set_xticks(range(1, len(tt) + 1), labels, rotation=60, fontsize=7)
            a.set_title(f"{des}, n = {n}: local DRs estimates, tau = {tau}")
        axes[0].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(outdir / f"{des}_local.png", dpi=140)
        plt.close(fig)


def report(summ: pd.DataFrame, outdir: Path, quick: bool, learner: str = "ridge"):
    if learner == "deep":
        nuis_desc = ("DeepSPQR (M-spline mixture density, MLP weights) and "
                     "DeepPropensity (MLP classifier) on [X, multi-resolution Wendland basis of s]")
    else:
        nuis_desc = ("ridge-logistic propensity and distribution regression (25 thresholds) "
                     "on [X, X^2, X_j X_k, multi-resolution Wendland basis of s]")
    L = ["# Simulation report", "",
         f"Mode: {'QUICK' if quick else 'FULL'}.  Learner: **{learner}**.  "
         f"Nuisances: {nuis_desc}; 2-fold cross-fitting.  "
         "Errors are measured against the **marginal** QTE.", ""]
    for des in summ.design.unique():
        for scope in ("global", "local"):
            s = summ[(summ.design == des) & (summ.scope == scope)]
            L.append(f"## {des}, {scope} ({'average over 9 locations' if scope == 'local' else 'Theta(tau)'})")
            L.append("")
            for n in sorted(s.n.unique()):
                sn = s[s.n == n]
                L.append(f"**n = {n}** (reps = {int(sn.reps.max())})")
                L.append("")
                L.append("| method | " + " | ".join(f"tau={t:g}: bias / RMSE / cov" for t in TAUS) + " |")
                L.append("|---|" + "---|" * len(TAUS))
                for m in METHODS:
                    cells = []
                    for t in TAUS:
                        r = sn[(sn.method == m) & np.isclose(sn.tau, t)]
                        if r.empty:
                            cells.append("")
                            continue
                        r = r.iloc[0]
                        b = r.bias if scope == "global" else r.abs_bias
                        cov = f"{r.coverage95:.2f}" if "coverage95" in r and pd.notna(r.get("coverage95")) else "-"
                        cells.append(f"{b:+.3f} / {r.rmse:.3f} / {cov}")
                    L.append(f"| {m} | " + " | ".join(cells) + " |")
                L.append("")
            tr = s[s.method == "DRs"].groupby("tau")[["truth_marg", "truth_ac"]].mean()
            L.append("Truths (avg): " + "; ".join(f"tau={t:g}: marginal {a:.3f}, avg-conditional {b:.3f}"
                                                for t, (a, b) in tr.iterrows()))
            L.append("")
    L.append("Local rows report the average over locations of |bias|; coverage = share of 95% intervals "
             "covering the marginal truth (DR-type methods only).")
    (outdir / "REPORT.md").write_text("\n".join(L))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--designs", nargs="+", default=["D1", "D2"])
    ap.add_argument("--ns", type=int, nargs="+", default=[20000, 80000])
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--h", type=float, default=0.2)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--learner", choices=["ridge", "deep"], default="ridge")
    ap.add_argument("--summarize-only", action="store_true")
    ap.add_argument("--max-seconds", type=float, default=None,
                    help="stop launching new work after this many seconds (re-run to resume)")
    a = ap.parse_args(argv)
    if a.quick:
        a.ns, a.reps = [5000], 4
    if a.outdir:
        outdir = Path(a.outdir)
    else:
        outdir = ROOT / "outputs" / (f"sim_{a.learner}" + ("_quick" if a.quick else ""))
    outdir.mkdir(parents=True, exist_ok=True)
    raw_path = outdir / "raw_results.csv"

    done = set()
    if raw_path.exists():
        prev = pd.read_csv(raw_path)
        done = set(zip(prev.design, prev.n, prev.rep))
    tasks = [(d, n, r, a.h, a.seed, a.learner) for d in a.designs for n in a.ns for r in range(a.reps)
             if (d, n, r) not in done]
    if not a.summarize_only and tasks:
        print(f"{len(tasks)} tasks to run with {a.workers} workers -> {raw_path}", flush=True)
        t0, buf, k = time.time(), [], 0
        stopped = False
        with Pool(a.workers) as pool:
            for rows in pool.imap_unordered(one_task, tasks):
                buf.extend(rows)
                k += 1
                over = a.max_seconds is not None and time.time() - t0 > a.max_seconds
                if k % 4 == 0 or k == len(tasks) or over:
                    pd.DataFrame(buf).to_csv(raw_path, mode="a", header=not raw_path.exists(), index=False)
                    buf = []
                    print(f"  {k}/{len(tasks)} done, {time.time() - t0:.0f}s", flush=True)
                if over:
                    pool.terminate()
                    stopped = True
                    break
        if stopped:
            print("time limit reached; re-run the same command to resume")
            return
    raw = pd.read_csv(raw_path)
    raw = raw[raw.design.isin(a.designs)]
    tru = pd.concat([truths(d) for d in raw.design.unique()], ignore_index=True)
    tru.to_csv(outdir / "truths.csv", index=False)
    summ = summarize(raw, tru, expected_learner=a.learner)
    summ.to_csv(outdir / "summary.csv", index=False)
    figures(summ, raw, tru, outdir)
    report(summ, outdir, a.quick, a.learner)
    print(f"wrote {outdir / 'REPORT.md'}")


if __name__ == "__main__":
    main()
