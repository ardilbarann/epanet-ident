"""Analytical mathematical tests for sensitivity Jacobians, scaling, and bound handling."""

from __future__ import annotations

import numpy as np

from epanet_ident.parameters import ParameterGroup, ParameterKind
from epanet_ident.sensitivity import DifferenceScheme, ScalingMode, compute_jacobian
from epanet_ident.simulator import (
    CallableForwardModel,
    ObservationChannel,
    ObservationKind,
    ObservationSpec,
)


def _nonlinear_model_and_exact_jac() -> tuple[CallableForwardModel, np.ndarray, np.ndarray]:
    params = (
        ParameterGroup(
            name="theta_0",
            kind=ParameterKind.ROUGHNESS,
            element_ids=("P1",),
            nominal=2.0,
            bounds=(0.5, 5.0),
        ),
        ParameterGroup(
            name="theta_1",
            kind=ParameterKind.DEMAND_MULTIPLIER,
            element_ids=("J1",),
            nominal=1.5,
            bounds=(0.2, 4.0),
        ),
        ParameterGroup(
            name="theta_2",
            kind=ParameterKind.EMITTER_COEFF,
            element_ids=("J2",),
            nominal=0.0,
            bounds=(0.0, 1.0),
            scale=0.1,
        ),
    )
    spec = ObservationSpec(
        channels=(
            ObservationChannel(kind=ObservationKind.PRESSURE, element_id="J1", timestep_s=0, noise_std=0.2),
            ObservationChannel(kind=ObservationKind.PRESSURE, element_id="J1", timestep_s=3600, noise_std=0.5),
            ObservationChannel(kind=ObservationKind.FLOW, element_id="P1", timestep_s=0, noise_std=0.1),
            ObservationChannel(kind=ObservationKind.FLOW, element_id="P1", timestep_s=3600, noise_std=0.25),
        )
    )

    def fn(th: np.ndarray) -> np.ndarray:
        x, y, z = th[0], th[1], th[2]
        return np.array(
            [
                x**2 * np.sin(y) + 4.0 * z,
                np.exp(0.5 * x) + 3.0 * y**2 - 2.0 * z**2,
                x * y + 5.0 * np.log1p(z),
                2.0 * x - 0.5 * y + 1.5 * z,
            ],
            dtype=np.float64,
        )

    th0 = np.array([2.0, 1.5, 0.0], dtype=np.float64)
    x, y, z = th0
    exact_raw = np.array(
        [
            [2.0 * x * np.sin(y), x**2 * np.cos(y), 4.0],
            [0.5 * np.exp(0.5 * x), 6.0 * y, -4.0 * z],
            [y, x, 5.0 / (1.0 + z)],
            [2.0, -0.5, 1.5],
        ],
        dtype=np.float64,
    )
    return CallableForwardModel(fn, params, spec, theta0=th0), th0, exact_raw


def test_jacobian_matches_exact_analytic_derivative_and_handles_lower_bound() -> None:
    model, th0, exact_raw = _nonlinear_model_and_exact_jac()

    evaluated_thetas: list[np.ndarray] = []
    orig_eval = model.evaluate

    def spy_eval(theta: np.ndarray) -> np.ndarray:
        evaluated_thetas.append(theta.copy())
        return orig_eval(theta)

    spy_model = CallableForwardModel(spy_eval, model.parameters, model.observation_spec, theta0=th0)
    res = compute_jacobian(
        spy_model,
        scheme=DifferenceScheme.CENTRAL,
        scaling=ScalingMode.SEMI_RELATIVE,
        rel_step=1e-4,
        abs_step=1e-6,
    )

    # Parameter 2 sits at lower bound 0.0 -> must auto-fall back to forward difference
    assert res.effective_schemes == ("central", "central", "forward")
    # Every evaluated parameter vector must respect lower bound theta_2 >= 0.0
    assert all(pt[2] >= 0.0 for pt in evaluated_thetas)
    # 1 baseline + 2 (param 0) + 2 (param 1) + 1 (param 2 forward) = 6
    assert res.n_evaluations == 6

    np.testing.assert_allclose(res.raw_jacobian, exact_raw, rtol=1e-4, atol=1e-4)

    expected_scales = np.array([2.0, 1.5, 0.1], dtype=np.float64)
    np.testing.assert_allclose(res.parameter_scales, expected_scales)
    np.testing.assert_allclose(res.jacobian, exact_raw * expected_scales[None, :], rtol=1e-4, atol=1e-4)

    noise = model.observation_spec.noise_std_vector()
    expected_whitened = (exact_raw * expected_scales[None, :]) / noise[:, None]
    np.testing.assert_allclose(res.whitened_jacobian, expected_whitened, rtol=1e-4, atol=1e-4)

    # Column-normalized Jacobian must have unit Euclidean norm per non-zero column
    col_norms = np.linalg.norm(res.column_normalized_jacobian, axis=0)
    np.testing.assert_allclose(col_norms, np.ones(3), atol=1e-12)


def test_raw_and_relative_scaling_modes_and_parallel_equivalence() -> None:
    model, _, exact_raw = _nonlinear_model_and_exact_jac()

    res_raw = compute_jacobian(model, scaling=ScalingMode.RAW, rel_step=1e-4, abs_step=1e-6)
    np.testing.assert_allclose(res_raw.jacobian, exact_raw, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(res_raw.parameter_scales, np.ones(3))

    res_rel = compute_jacobian(model, scaling=ScalingMode.RELATIVE, rel_step=1e-4, abs_step=1e-6)
    expected_scales = np.array([2.0, 1.5, 0.1])
    y0 = res_rel.nominal_output
    expected_rel = (exact_raw * expected_scales[None, :]) / np.abs(y0)[:, None]
    np.testing.assert_allclose(res_rel.jacobian, expected_rel, rtol=1e-4, atol=1e-4)

    res_seq = compute_jacobian(model, n_workers=1)
    res_par = compute_jacobian(model, n_workers=2, executor="thread")
    np.testing.assert_allclose(res_par.jacobian, res_seq.jacobian, atol=0.0)
    np.testing.assert_allclose(res_par.whitened_jacobian, res_seq.whitened_jacobian, atol=0.0)


def test_upper_bound_fallback_and_sensor_subsetting() -> None:
    params = (
        ParameterGroup(
            name="at_upper",
            kind=ParameterKind.ROUGHNESS,
            element_ids=("P1",),
            nominal=5.0,
            bounds=(1.0, 5.0),
        ),
    )
    spec = ObservationSpec.from_sensors(pressure_nodes=("J1", "J2"), timesteps_s=(0, 3600))
    model = CallableForwardModel(
        lambda th: np.array([th[0] ** 2, 2.0 * th[0], 3.0 * th[0], 4.0 * th[0]]),
        params,
        spec,
    )
    res = compute_jacobian(model, scheme=DifferenceScheme.CENTRAL, scaling=ScalingMode.RAW, rel_step=1e-5)
    assert res.effective_schemes == ("backward",)
    np.testing.assert_allclose(res.raw_jacobian[:, 0], [10.0, 2.0, 3.0, 4.0], rtol=1e-4)

    sub = res.subset_sensors(["pressure:J2"])
    assert sub.n_observations == 2
    np.testing.assert_allclose(sub.raw_jacobian[:, 0], [3.0, 4.0], rtol=1e-4)
    assert res.msqr_ranking()[0][0] == "at_upper"
