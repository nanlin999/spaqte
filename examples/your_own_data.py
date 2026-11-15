"""Template for applying spaqte to your own data.

Replace the file name and column names below.  The template assumes one row per unit
(e.g. a child, a household, a birth) with:

    outcome      continuous outcome (e.g. a z-score, birth weight)
    treated      binary treatment / exposure (0/1)
    lon, lat     location of the unit or of its cluster (degrees), OR planar x, y
    cluster      sampling cluster / village / PSU id (optional but recommended)
    weight       sampling weight (optional)
    covariates   pre-treatment confounders (numeric; dummy-code categories)

Checklist before fitting
------------------------
1. Covariates must not be affected by the treatment (no mediators or consequences).
2. Treatment must vary WITHIN locations / clusters: location is adjusted for, so areas
   where everyone (or no one) is treated carry no information.  See the check below.
3. Handle missing values first (drop, or impute and add missingness indicators).
"""
import numpy as np
import pandas as pd

import spaqte

# ----------------------------------------------------------------- load your data
df = pd.read_csv("my_data.csv")                      # <- your file (never commit data to git)
covariates = ["age", "female", "mother_edu", "wealth_index"]   # <- your pre-treatment covariates
df = df.dropna(subset=["outcome", "treated", "lon", "lat", *covariates])

coords = spaqte.project_lonlat(df["lon"], df["lat"])  # degrees -> km (skip if already planar)

# ----------------------------------------------------------------- overlap check
share = df.groupby("cluster")["treated"].mean()
print(f"clusters with both treated and untreated units: {np.mean((share > 0) & (share < 1)):.0%}")

# ----------------------------------------------------------------- fit
res = spaqte.fit_spatial_qte(
    y=df["outcome"],
    treatment=df["treated"],
    X=df[covariates],
    coords=coords,
    groups=df["cluster"],          # or None
    weights=df["weight"],          # or None
    dist_thresholds=[-2.0],        # outcome cut-offs of interest (e.g. a clinical threshold)
    bandwidth=150,                 # km; larger = smoother local maps, more locations retained
    local_taus=(0.10, 0.25, 0.50, 0.75),
    learner="ridge",               # "deep" requires: pip install spaqte[deep]
    n_splits=5,
)

print(res.summary())
res.global_qte.to_csv("my_global_qte.csv", index=False)
if res.local_qte is not None:
    res.local_qte.to_csv("my_local_qte.csv", index=False)
