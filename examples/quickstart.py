"""Quick start with simulated data (runs in about a minute).

    python examples/quickstart.py

The simulated data have an unmeasured spatial confounder, clustered sampling, and a
treatment effect concentrated in the middle of the outcome distribution.
"""
import numpy as np

import spaqte

df = spaqte.simulate_clustered(n_clusters=400, units_per_cluster=10, seed=0)

# optional: data-driven choice of the spatial bandwidth (km)
h, table = spaqte.choose_bandwidth(df["y"], df["treatment"], df[["x1", "x2", "x3"]],
                                   df[["x_km", "y_km"]], groups=df["cluster"],
                                   grid=[40, 60, 80, 120, 160])

res = spaqte.fit_spatial_qte(
    y=df["y"],
    treatment=df["treatment"],
    X=df[["x1", "x2", "x3"]],
    coords=df[["x_km", "y_km"]],          # planar coordinates (km)
    groups=df["cluster"],                 # clusters: held out together; cluster-robust SEs
    taus=np.round(np.arange(0.05, 0.951, 0.05), 2),
    dist_thresholds=[-2.0],               # report P{Y(1) <= -2} - P{Y(0) <= -2}
    bandwidth=h,                          # local kernel radius, km
    n_splits=3,
)

print(res.summary())

# compare with the known truth of the simulation design (not available with real data)
truth = spaqte.true_quantile_effects(res.global_qte["tau"])
print("\ntau   estimate   truth")
for tau, est, tr in zip(res.global_qte["tau"], res.global_qte["estimate"], truth):
    print(f"{tau:.2f}  {est:+.3f}    {tr:+.3f}")

# tables you can save or plot yourself
res.global_qte.to_csv("global_qte_example.csv", index=False)
if res.local_qte is not None:
    res.local_qte.to_csv("local_qte_example.csv", index=False)

try:
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    res.plot_global(ax=axes[0])
    res.plot_local(0.5, ax=axes[1])
    fig.tight_layout()
    fig.savefig("quickstart_example.png", dpi=150)
    print("saved quickstart_example.png")
except ImportError:
    pass
