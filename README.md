# spaqte

**Marginal spatial quantile treatment effects under spatial confounding.**

`spaqte` estimates how a binary treatment shifts the *whole distribution* of a continuous
outcome, not just its mean, and how that shift varies across space. It adjusts for
measured covariates and for unmeasured confounders that vary smoothly over space.
It implements the method of the accompanying paper, which assumes independent units
(the spatial surfaces are treated as fixed), and contains the code to reproduce the
paper's simulation study (`simulations/`).

For each quantile level τ it reports the **marginal quantile treatment effect**

  Θ(τ) = q₁(τ) − q₀(τ),

the difference between the τ-th quantiles of the outcome distribution if everyone versus
no one were treated. Locally, θ(τ; s) does the same for the population around location s.
It also reports the mean effect and **distribution effects** D(y) = P{Y(1) ≤ y} − P{Y(0) ≤ y},
e.g. the change in the share of units below a clinical cut-off.

> Quantile effects compare *distributions*. "+0.1 at the median" means the median of the
> outcome distribution moves up by 0.1; it does not say that any particular unit gains 0.1.

## Installation

```bash
pip install "git+https://github.com/nanlin999/spaqte.git"            # numpy + pandas only
pip install "spaqte[plot] @ git+https://github.com/nanlin999/spaqte.git"   # + matplotlib
pip install "spaqte[deep] @ git+https://github.com/nanlin999/spaqte.git"   # + torch (deep learner)
```

For development, from a clone: `pip install -e ".[dev]"`, then `pytest`.

## Quick start

```python
import spaqte

df = spaqte.simulate_example(n=4000)       # example data

res = spaqte.fit_spatial_qte(
    y=df["y"], treatment=df["treatment"],
    X=df[["x1", "x2", "x3"]],              # pre-treatment covariates
    coords=df[["x_km", "y_km"]],           # planar coordinates
    dist_thresholds=[-2.0],                # cut-offs for distribution effects
    bandwidth=80,                          # local kernel radius, in coords units
)
print(res.summary())
res.global_qte      # tau, estimate, se, ci_lo, ci_hi, band_lo, band_hi
res.local_qte       # x, y, tau, estimate, se, ci, band, n_eff
res.plot_global(); res.plot_local(0.5)
```

See `examples/quickstart.py` (simulated data) and `examples/your_own_data.py` (a template
for your own data, including longitude/latitude).

## When is the estimate causal?

1. **Independent units, no interference.** Units are independent draws, and a unit's
   outcome depends only on its own treatment.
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
* **Uncertainty.** Influence-function standard errors, pointwise 95% intervals and Gaussian
  multiplier uniform 95% bands, over quantile levels (global) and over quantile levels ×
  locations (local). Results are aggregated over several random sample splits.

## Main options

| Argument | Meaning | Default |
|---|---|---|
| `taus` | quantile levels for the global QTE | 0.05, 0.10, …, 0.95 |
| `dist_thresholds` | cut-offs y for D(y) | none |
| `local`, `local_taus` | estimate local surfaces, and at which levels | True; 0.10, 0.25, 0.50, 0.75 |
| `bandwidth` | local kernel radius (coords units) | 20% of the larger extent |
| `eval_points`, `grid_step` | where to evaluate local surfaces | grid, spacing bandwidth/3 |
| `min_neff`, `max_l1` | reliability filters for local points | 150, 1.5 |
| `learner` | `"ridge"` (numpy) or `"deep"` (torch) | `"ridge"` |
| `n_folds`, `n_splits` | cross-fitting folds; random splits aggregated | 5, 5 |
| `lam_ps`, `lam_out` | ridge penalties | chosen by CV |
| `n_multiplier` | multiplier draws for the uniform bands | 1000 |

## Practical guidance

* **Bandwidth.** `spaqte.choose_bandwidth(...)` evaluates a grid of bandwidths by
  leave-one-out cross-validation of the pseudo-outcome regression and by coverage (share of
  units near a reliable local estimate). It recommends the CV minimizer, or, when CV keeps
  decreasing (no detectable spatial variation at small scales), the smallest bandwidth
  covering at least 85% of units. Larger bandwidths give smoother maps and keep more
  locations. Check that conclusions hold for two or three bandwidths.
* **Local maps are exploratory** unless the uniform band excludes zero.
* **Sample size.** Global effects need a few thousand units; reliable local surfaces need
  many units within each bandwidth.
* **Deep learner.** Use it as a robustness check against the ridge learner when samples
  are large (tens of thousands). Agreement between learners is reassuring.

## Reproducing the simulations

The `simulations/` folder contains the simulation designs and scripts behind Section 6
and Figure 1 of the paper; see `simulations/README.md`.

## Citation

Lin, N. (2026). Doubly robust estimation of marginal spatial quantile treatment effects
under spatial confounding. Manuscript in preparation.

## License

MIT
