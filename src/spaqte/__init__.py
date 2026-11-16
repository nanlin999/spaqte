"""spaqte: marginal spatial quantile treatment effects under spatial confounding.

Main entry point: `fit_spatial_qte`. See the README for a quick start.
"""
from .api import SpatialQTEResult, fit_spatial_qte, project_lonlat
from .bandwidth import choose_bandwidth
from .simulate import simulate_clustered, true_quantile_effects

__version__ = "0.1.0"
__all__ = ["fit_spatial_qte", "choose_bandwidth", "SpatialQTEResult", "project_lonlat",
           "simulate_clustered", "true_quantile_effects"]
