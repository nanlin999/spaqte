# Reproducing the simulation results

This folder reproduces the simulation results of the paper. It uses the estimators in
the `spaqte` package (`spaqte.estimators`) together with the simulation designs and
population estimands in `simlib/`. Install the package first (from the repository root):

```bash
pip install -e ".[plot]"          # add ",deep" for the neural network learner (torch)
```

Outputs are written to `simulations/outputs/` (not tracked by git).

## 1. Population estimands (Figure 1 and Web Figures)

```bash
python simulations/run_estimands.py --quick    # coarse check, about 1-2 minutes
python simulations/run_estimands.py            # full run
```

Computes, by Monte Carlo from the known data-generating processes, the averaged
conditional and marginal spatial QTEs under the design of Gong et al. (2025)
(`gong_s1_curves.png` is Figure 1; `gong_s3_curves.png` is the Scenario 3 Web Figure) and
under the toy design (`toy_sweep.png`). No estimation is involved.

## 2. Simulation study (Section 6: Table 1, Figure 2, Web Tables)

```bash
python simulations/run_simulation.py --quick                # check, about 1 minute
python simulations/run_simulation.py                        # ridge learner (Table 1)
python simulations/run_simulation.py --learner deep         # neural network learner
```

The full study has two designs (D1, D2), two sample sizes (20,000 and 80,000) and 100
replications each. Runs are resumable (re-run the same command), and `--workers` sets the
number of parallel processes. Each run writes `raw_results.csv`, `summary.csv`, the
figures `D1_global.png`, `D2_global.png`, `D1_local.png`, `D2_local.png`, and `REPORT.md`
with bias / RMSE / coverage tables. Figure 2 of the paper is `D2_global.png` from the
neural network run; Table 1 and the Web Tables are taken from `summary.csv`.

On four CPU cores the full study takes about 35 minutes with the ridge learner and
80 minutes with the neural network learner.

## Files

| File | Contents |
|---|---|
| `simlib/sim_designs.py` | Designs D1 and D2 and their population targets |
| `simlib/gong_dgp.py` | Outcome model of Gong et al. (2025), used by D1 and Figure 1 |
| `simlib/estimands.py` | Monte Carlo computation of the competing estimands |
| `simlib/toy_dgp.py`, `simlib/plotting.py` | Toy design and figures for `run_estimands.py` |
| `run_estimands.py` | Population estimands (Figure 1, Web Figures) |
| `run_simulation.py` | Simulation study (Section 6) |
