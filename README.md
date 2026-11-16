# spaqte

**Marginal spatial quantile treatment effects under spatial confounding.**

`spaqte` estimates how a binary treatment shifts the *whole distribution* of a continuous
outcome, not just its mean, and how that shift varies across space. It adjusts for
measured covariates and for unmeasured confounders that vary smoothly over space.

For each quantile level τ it reports the **marginal quantile treatment effect**

  Θ(τ) = q₁(τ) − q₀(τ),

the difference between the τ-th quantiles of the outcome distribution if everyone versus
no one were treated. Locally, θ(τ; s) does the same for the population around location s.
It also reports the mean effect and **distribution effects** D(y) = P{Y(1) ≤ y} − P{Y(0) ≤ y},
e.g. the change in the share of units below a clinical cut-off.

> Quantile effects compare *distributions*. "+0.1 at the median" means the median of the
> outcome distribution moves up by 0.1; it does not say that any particular unit gains 0.1.

## Installation

The repository is private for now. With access:

```bash
pip install "git+https://github.com/nanlin999/spaqte.git"            # numpy + pandas only
pip install "spaqte[plot] @ git+https://github.com/nanlin999/spaqte.git"   # + matplotlib
pip install "spaqte[deep] @ git+https://github.com/nanlin999/spaqte.git"   # + torch (deep learner)
```

For development, from a clone: `pip install -e ".[dev]"`, then `pytest`.

## Quick start

```python
import spaqte

df = spaqte.simulate_clustered(n_clusters=400, units_per_cluster=10)   # example data

res = spaqte.fit_spatial_qte(
    y=df["y"], treatment=df["treatment"],
    X=df[["x1", "x2", "x3"]],              # pre-treatment covariates
    coords=df[["x_km", "y_km"]],           # planar coordinates
    groups=df["cluster"],                  # sampling clusters (optional)
    dist_thresholds=[-2.0],                # cut-offs for distribution effects
    bandwidth=80,                          # local kernel radius, in coords units
)
print(res.summary())
res.global_qte      # tau, estimate, se, ci_lo, ci_hi, band_lo, band_hi
res.local_qte       # x, y, tau, estimate, se, ci, band, n_eff, g_eff
res.plot_global(); res.plot_local(0.5)
```

See `examples/quickstart.py` (simulated data) and `examples/your_own_data.py` (a template
for your own data, including longitude/latitude, clusters and survey weights).

## When is the estimate causal?

1. **No interference.** A unit's outcome depends only on its own treatment.
2. **No unmeasured confounding given covariates and location.** Unmeasured confounders are
   allowed if they are (smooth) functions of location: location enters both nuisance models.
3. **Overlap within locations.** Treatment must vary among units at the same place. Areas
   where everyone, or no one, is treated carry no information and are excluded from local maps.
4. **Covariates are pre-treatment.** Do not adjust for consequences of the treatment.

## How it works

* **Doubly robust, cross-fitted.** A propensity model and a conditional-distribution model,
  both using covariates and a multi-resolution spatial basis of location, are combined in
  the efficient influence function of the counterfactual distribution. The estimate stays
  valid if either model is somewhat off.
* **Convolution smoothing.** The indicator 1(Y ≤ y) is replaced by a smooth kernel CDF.
  This makes inversion to quantiles stable and yields the density needed for standard
  errors from the same equation.
* **Local surfaces.** Pseudo-outcomes are regressed on location by local linear regression
  with a radial kernel of radius `bandwidth`.
* **Clustered and weighted data.** With `groups`, cross-fitting folds and penalty selection
  hold out whole clusters (otherwise flexible models can memorize cluster-level treatment
  shares), and standard errors are cluster-robust. `weights` are used throughout.
* **Uncertainty.** Pointwise 95% intervals and uniform 95% bands, over quantile levels
  (global) and over quantile levels × locations (local). Local bands use a cluster bootstrap
  (`local_bootstrap`). Results are aggregated over several random sample splits.

## Main options

| Argument | Meaning | Default |
|---|---|---|
| `taus` | quantile levels for the global QTE | 0.05, 0.10, …, 0.95 |
| `dist_thresholds` | cut-offs y for D(y) | none |
| `local`, `local_taus` | estimate local surfaces, and at which levels | True; 0.10, 0.25, 0.50, 0.75 |
| `bandwidth` | local kernel radius (coords units) | 20% of the larger extent |
| `eval_points`, `grid_step` | where to evaluate local surfaces | grid, spacing bandwidth/3 |
| `min_neff`, `min_geff`, `max_l1` | reliability filters for local points | 150, 25, 1.5 |
| `learner` | `"ridge"` (numpy) or `"deep"` (torch) | `"ridge"` |
| `n_folds`, `n_splits` | cross-fitting folds; random splits aggregated | 5, 5 |
| `lam_ps`, `lam_out` | ridge penalties | chosen by grouped CV |
| `local_bootstrap` | bootstrap draws for local SEs and bands (0 = influence-function) | 200 |

## Practical guidance

* **Bandwidth.** `spaqte.choose_bandwidth(...)` evaluates a grid of bandwidths by
  leave-one-cluster-out cross-validation of the pseudo-outcome regression and by coverage
  (share of clusters near a reliable local estimate). It recommends the CV minimizer, or,
  when CV keeps decreasing (no detectable spatial variation at small scales), the smallest
  bandwidth covering at least 85% of clusters. Larger bandwidths give smoother maps and keep more locations. Only points
  with at least `min_geff` effective clusters within the bandwidth are reported. Check
  that conclusions hold for two or three bandwidths.
* **Local maps are exploratory** unless the uniform band excludes zero.
* **Sample size.** Global effects need a few thousand units; reliable local surfaces need
  many clusters within each bandwidth.
* **Deep learner.** Use it as a robustness check against the ridge learner when samples
  are large (tens of thousands). Agreement between learners is reassuring.

## Citation

Lin, N. (2026). Doubly robust estimation of marginal spatial quantile treatment effects
under spatial confounding. Manuscript in preparation.

## License

MIT
