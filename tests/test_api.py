import importlib.util

import numpy as np
import pytest

import spaqte


@pytest.fixture(scope="module")
def data():
    return spaqte.simulate_example(n=2000, seed=3)


@pytest.fixture(scope="module")
def fit(data):
    return spaqte.fit_spatial_qte(
        data.y, data.treatment, data[["x1", "x2", "x3"]], data[["x_km", "y_km"]],
        taus=[0.25, 0.5, 0.75], dist_thresholds=[-2.0],
        bandwidth=90, n_splits=1, n_multiplier=300, verbose=False)


def test_output_structure(fit):
    assert list(fit.global_qte.tau) == [0.25, 0.5, 0.75]
    for col in ["estimate", "se", "ci_lo", "ci_hi", "band_lo", "band_hi"]:
        assert col in fit.global_qte
    assert np.all(fit.global_qte.band_hi >= fit.global_qte.ci_hi)
    assert len(fit.mean_effect) == 1 and len(fit.dist_effect) == 1
    assert fit.local_qte is not None and {"x", "y", "n_eff"} <= set(fit.local_qte.columns)
    assert fit.local_qte.n_eff.min() >= 150
    assert np.all(fit.local_qte.band_hi >= fit.local_qte.ci_hi)
    assert isinstance(fit.summary(), str)


def test_recovers_truth(fit):
    truth = spaqte.true_quantile_effects(fit.global_qte.tau, n_mc=200_000)
    z = (fit.global_qte.estimate - truth) / fit.global_qte.se
    assert np.all(np.abs(z) < 4)


def test_adjustment_matters(data, fit):
    naive = np.median(data.y[data.treatment == 1]) - np.median(data.y[data.treatment == 0])
    est = fit.global_qte.loc[fit.global_qte.tau == 0.5, "estimate"].item()
    assert abs(est) < abs(naive) / 2           # the design is strongly confounded


def test_choose_bandwidth(data):
    h, table = spaqte.choose_bandwidth(data.y, data.treatment, data[["x1", "x2", "x3"]],
                                       data[["x_km", "y_km"]], grid=[60, 90, 150],
                                       max_eval=300, verbose=False)
    assert h in (60, 90, 150) and table.recommended.sum() == 1


def test_input_validation(data):
    with pytest.raises(ValueError):
        spaqte.fit_spatial_qte(data.y, data.treatment + 1, data[["x1"]], data[["x_km", "y_km"]],
                               local=False, n_splits=1, verbose=False)


@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="torch not installed")
def test_deep_learner_runs(data):
    res = spaqte.fit_spatial_qte(
        data.y, data.treatment, data[["x1", "x2", "x3"]], data[["x_km", "y_km"]],
        taus=[0.5], local=False, learner="deep", n_splits=1, verbose=False)
    assert np.isfinite(res.global_qte.estimate).all()
