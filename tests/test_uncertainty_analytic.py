"""Analytical tests for FOSM propagation, seeded MC ensembles, and conformal coverage."""

from __future__ import annotations

import math

import numpy as np
import pytest

from epanet_ident.parameters import ParameterGroup, ParameterKind
from epanet_ident.sensitivity import ScalingMode, compute_jacobian
from epanet_ident.simulator import (
    CallableForwardModel,
    ObservationChannel,
    ObservationKind,
    ObservationSpec,
    SimulationError,
)
from epanet_ident.uncertainty import (
    PriorSpec,
    calibrate_conformal,
    evaluate_coverage,
    propagate_linearized,
    propagate_monte_carlo,
)


def test_fosm_linearized_exact_covariance_and_bands() -> None:
    a_mat = np.array([[2.0, -1.0], [0.5, 3.0], [1.0, 1.0]], dtype=np.float64)
    params = (
        ParameterGroup(name="a", kind=ParameterKind.ROUGHNESS, element_ids=("P1",), nominal=10.0),
        ParameterGroup(name="b", kind=ParameterKind.DEMAND_MULTIPLIER, element_ids=("J1",), nominal=1.0),
    )
    spec = ObservationSpec(
        channels=tuple(
            ObservationChannel(kind=ObservationKind.PRESSURE, element_id=f"J{i}", timestep_s=0, noise_std=0.2)
            for i in range(3)
        )
    )
    model = CallableForwardModel(lambda th: a_mat @ th, params, spec)
    sens = compute_jacobian(model, scaling=ScalingMode.SEMI_RELATIVE)

    cov_theta = np.array([[0.25, 0.05], [0.05, 0.16]], dtype=np.float64)
    expected_cov = a_mat @ cov_theta @ a_mat.T

    res = propagate_linearized(sens, cov_theta, alpha=0.10, include_obs_noise=False)
    np.testing.assert_allclose(res.covariance, expected_cov, rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(res.std, np.sqrt(np.diag(expected_cov)), rtol=1e-6)

    res_noisy = propagate_linearized(sens, cov_theta, alpha=0.10, include_obs_noise=True)
    np.testing.assert_allclose(
        res_noisy.covariance,
        expected_cov + np.diag(np.full(3, 0.04)),
        rtol=1e-6,
        atol=1e-9,
    )
    assert np.all(res_noisy.upper - res_noisy.lower > res.upper - res.lower)


def test_monte_carlo_reproducibility_priors_and_failed_sample_reporting() -> None:
    # Verify exact moment matching for lognormal prior
    rng = np.random.default_rng(123)
    ln_prior = PriorSpec.lognormal("c", mean=100.0, std=10.0)
    draws = ln_prior.sample(rng, 20_000)
    assert float(np.mean(draws)) == pytest.approx(100.0, rel=0.02)
    assert float(np.std(draws)) == pytest.approx(10.0, rel=0.03)
    assert np.all(draws > 0.0)

    # Test honest failure counting in propagate_monte_carlo
    params = (
        ParameterGroup(name="x", kind=ParameterKind.DEMAND_MULTIPLIER, element_ids=("J1",), nominal=1.0),
    )
    spec = ObservationSpec.from_sensors(pressure_nodes=("J1",), timesteps_s=(0,))

    def flaky_fn(th: np.ndarray) -> np.ndarray:
        if th[0] > 1.3:
            raise SimulationError("simulated hydraulic divergence")
        return np.array([50.0 - 5.0 * th[0]], dtype=np.float64)

    model = CallableForwardModel(flaky_fn, params, spec)
    priors = [PriorSpec.uniform("x", low=0.5, high=1.5)]
    e1 = propagate_monte_carlo(model, priors, n_samples=40, seed=99, alpha=0.10)
    e2 = propagate_monte_carlo(model, priors, n_samples=40, seed=99, alpha=0.10)

    assert e1.failed_samples > 0
    assert e1.n_succeeded + e1.failed_samples == 40
    np.testing.assert_allclose(e1.samples, e2.samples, atol=0.0)


def test_split_conformal_finite_sample_coverage_guarantee_under_non_gaussian_noise() -> None:
    """Verify marginal coverage >= 1 - alpha across 200 exchangeable trials with heavy tails."""
    rng = np.random.default_rng(2026)
    alpha = 0.10
    n_cal = 100
    n_test = 100
    n_trials = 200
    coverages: list[float] = []

    for _ in range(n_trials):
        # Heavy-tailed Laplace noise (non-Gaussian) where Gaussian bands miscalibrate
        y_hat_all = rng.uniform(20.0, 50.0, size=n_cal + n_test)
        noise = rng.laplace(loc=0.0, scale=1.5, size=n_cal + n_test)
        y_all = y_hat_all + noise

        cal = calibrate_conformal(y_all[:n_cal], y_hat_all[:n_cal], alpha=alpha)
        lo, hi = cal.predict_interval(y_hat_all[n_cal:])
        cov = evaluate_coverage(y_all[n_cal:], lo, hi, alpha=alpha)
        coverages.append(cov.empirical_coverage)

    mean_cov = float(np.mean(coverages))
    # Finite-sample exact guarantee: E[coverage] >= 1 - alpha (= 0.90)
    assert mean_cov >= 1.0 - alpha - 0.005
    assert mean_cov <= 1.0 - alpha + 0.025


def test_locally_scaled_conformal_sharpness_winkler_and_tiny_calibration_set() -> None:
    rng = np.random.default_rng(77)
    alpha = 0.10
    n_cal = 1500
    n_test = 1500

    # Strongly heteroscedastic hydraulic residual scale across nodes/hours
    scale_all = rng.uniform(0.1, 3.0, size=n_cal + n_test)
    y_hat_all = np.full(n_cal + n_test, 35.0)
    y_all = y_hat_all + rng.normal(0.0, scale_all)

    cal_split = calibrate_conformal(y_all[:n_cal], y_hat_all[:n_cal], alpha=alpha)
    lo_s, hi_s = cal_split.predict_interval(y_hat_all[n_cal:])
    rep_split = evaluate_coverage(y_all[n_cal:], lo_s, hi_s, alpha=alpha)

    cal_local = calibrate_conformal(
        y_all[:n_cal], y_hat_all[:n_cal], alpha=alpha, scale_cal=scale_all[:n_cal]
    )
    lo_l, hi_l = cal_local.predict_interval(y_hat_all[n_cal:], scale=scale_all[n_cal:])
    rep_local = evaluate_coverage(y_all[n_cal:], lo_l, hi_l, alpha=alpha)

    # Locally-scaled conformal achieves calibrated coverage, lower Winkler score, and tighter bands!
    assert 0.87 <= rep_local.empirical_coverage <= 0.93
    assert rep_local.winkler_score < rep_split.winkler_score
    assert rep_local.mean_width < rep_split.mean_width

    # Exact Winkler score & anomaly index check
    rep_exact = evaluate_coverage(
        y_true=[10.0, 15.0, 25.0],
        lower=[9.0, 12.0, 18.0],
        upper=[11.0, 16.0, 20.0],
        alpha=0.10,
    )
    # Point 0: width=2, penalty=0; Point 1: width=4, penalty=0; Point 2: width=2, penalty=(2/0.1)*5=100
    expected_winkler = (2.0 + 4.0 + 102.0) / 3.0
    assert rep_exact.winkler_score == pytest.approx(expected_winkler, rel=1e-12)
    assert rep_exact.anomaly_indices == (2,)
    assert rep_exact.max_normalized_residual == pytest.approx(5.0 / 1.0)

    # Tiny calibration set (n=5, alpha=0.10 -> ceil(6 * 0.9)=6 > 5) must yield +inf quantile
    cal_tiny = calibrate_conformal([1.0, 2.0, 3.0, 4.0, 5.0], [1.0, 2.0, 3.0, 4.0, 5.0], alpha=0.10)
    assert math.isinf(cal_tiny.quantile)
