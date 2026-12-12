"""Finite-difference hydraulic sensitivity Jacobians with bound-safe perturbations."""

from __future__ import annotations

import math
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from epanet_ident.simulator import ForwardModel, ObservationChannel, ObservationSpec


class ScalingMode(StrEnum):
    """Sensitivity Jacobian scaling convention.

    - ``RAW``: ``J[i, j] = dy_i / dtheta_j`` (observation units per parameter unit)
    - ``SEMI_RELATIVE``: ``J[i, j] = s_j * (dy_i / dtheta_j)`` (observation units
      per fractional parameter change, where ``s_j`` is the positive parameter
      characteristic scale, defaulting to ``|theta_j|``)
    - ``RELATIVE``: ``J[i, j] = (s_j / max(|y_i|, floor)) * (dy_i / dtheta_j)``
      (dimensionless elasticity)
    """

    RAW = "raw"
    SEMI_RELATIVE = "semi_relative"
    RELATIVE = "relative"


class DifferenceScheme(StrEnum):
    """Finite-difference approximation scheme."""

    CENTRAL = "central"
    FORWARD = "forward"


@dataclass(frozen=True)
class SensitivityResult:
    """Computed sensitivity Jacobian and noise-whitened diagnostics matrices.

    Attributes:
        raw_jacobian: Unscaled derivative matrix ``dy / dtheta`` of shape ``(m, p)``.
        jacobian: Scaled Jacobian matrix of shape ``(m, p)`` matching ``scaling``.
        whitened_jacobian: Noise-weighted Jacobian
            ``Sigma_y^(-1/2) * J_raw * diag(parameter_scales)`` of shape ``(m, p)``.
            Strictly dimensionless under ``SEMI_RELATIVE`` / ``RELATIVE`` scaling
            (Brun et al., 2001 Eq. 3), and in inverse parameter units under ``RAW``.
        column_normalized_jacobian: Matrix ``J_hat`` of shape ``(m, p)`` with
            unit-Euclidean-norm columns derived from ``whitened_jacobian`` (zero
            columns remain zero).
        parameter_names: Ordered parameter names of length ``p``.
        parameter_units: Explicit physical unit labels of length ``p``.
        parameter_scales: Positive scaling factors ``s_j`` of shape ``(p,)`` (all
            ones for ``RAW`` scaling).
        observation_spec: Observation specification aligned with matrix rows.
        nominal_theta: Parameter vector ``theta0`` of shape ``(p,)`` where the
            Jacobian was evaluated.
        nominal_output: Forward model output ``f(theta0)`` of shape ``(m,)``.
        scaling: Requested :class:`ScalingMode`.
        scheme: Requested :class:`DifferenceScheme`.
        effective_schemes: Actual per-parameter finite-difference stencil used
            (``"central"``, ``"forward"``, or ``"backward"`` after bound handling).
        step_sizes: Finite-difference step ``h_j`` used per parameter, shape ``(p,)``.
        n_evaluations: Total forward-model evaluations performed.
    """

    raw_jacobian: NDArray[np.float64]
    jacobian: NDArray[np.float64]
    whitened_jacobian: NDArray[np.float64]
    column_normalized_jacobian: NDArray[np.float64]
    parameter_names: tuple[str, ...]
    parameter_units: tuple[str, ...]
    parameter_scales: NDArray[np.float64]
    observation_spec: ObservationSpec
    nominal_theta: NDArray[np.float64]
    nominal_output: NDArray[np.float64]
    scaling: ScalingMode
    scheme: DifferenceScheme
    effective_schemes: tuple[str, ...]
    step_sizes: NDArray[np.float64]
    n_evaluations: int

    @property
    def channels(self) -> tuple[ObservationChannel, ...]:
        """Ordered observation channels matching Jacobian rows."""
        return self.observation_spec.channels

    @property
    def n_observations(self) -> int:
        return int(self.raw_jacobian.shape[0])

    @property
    def n_parameters(self) -> int:
        return int(self.raw_jacobian.shape[1])

    @property
    def msqr_sensitivity(self) -> NDArray[np.float64]:
        """Brun et al. (2001) root-mean-square importance ``delta_msqr`` per parameter."""
        m = self.n_observations
        if m == 0:
            return np.zeros(self.n_parameters, dtype=np.float64)
        return np.sqrt(np.mean(self.whitened_jacobian**2, axis=0))

    def msqr_ranking(self) -> list[tuple[str, float]]:
        """Return ``(parameter_name, delta_msqr)`` sorted descending by importance."""
        scores = self.msqr_sensitivity
        pairs = [
            (name, float(scores[idx]))
            for idx, name in enumerate(self.parameter_names)
        ]
        pairs.sort(key=lambda item: item[1], reverse=True)
        return pairs

    def subset_sensors(self, sensor_ids: Sequence[str]) -> SensitivityResult:
        """Return a new :class:`SensitivityResult` restricted to selected physical sensors."""
        sub_spec, row_indices = self.observation_spec.subset_sensors(sensor_ids)
        idx_arr = np.asarray(row_indices, dtype=np.intp)
        sub_raw = self.raw_jacobian[idx_arr, :].copy()
        sub_jac = self.jacobian[idx_arr, :].copy()
        sub_white = self.whitened_jacobian[idx_arr, :].copy()
        sub_col_norm = _normalize_columns(sub_white)
        return SensitivityResult(
            raw_jacobian=sub_raw,
            jacobian=sub_jac,
            whitened_jacobian=sub_white,
            column_normalized_jacobian=sub_col_norm,
            parameter_names=self.parameter_names,
            parameter_units=self.parameter_units,
            parameter_scales=self.parameter_scales.copy(),
            observation_spec=sub_spec,
            nominal_theta=self.nominal_theta.copy(),
            nominal_output=self.nominal_output[idx_arr].copy(),
            scaling=self.scaling,
            scheme=self.scheme,
            effective_schemes=self.effective_schemes,
            step_sizes=self.step_sizes.copy(),
            n_evaluations=self.n_evaluations,
        )


def _eval_point_worker(
    args: tuple[ForwardModel, NDArray[np.float64]],
) -> NDArray[np.float64]:
    """Top-level picklable worker for ProcessPoolExecutor (safe under macOS spawn)."""
    model, pt = args
    return model.evaluate(pt)


def _normalize_columns(matrix: NDArray[np.float64], zero_tol: float = 1e-15) -> NDArray[np.float64]:
    norms = np.linalg.norm(matrix, axis=0)
    out = np.zeros_like(matrix, dtype=np.float64)
    nonzero = norms > zero_tol
    out[:, nonzero] = matrix[:, nonzero] / norms[None, nonzero]
    return out


def _plan_parameter_stencil(
    theta_val: float,
    base_step: float,
    requested_scheme: DifferenceScheme,
    bound: tuple[float, float] | None,
) -> tuple[str, float]:
    """Choose a bound-safe stencil ('central', 'forward', or 'backward') and step size."""
    if bound is None:
        return (requested_scheme.value, base_step)

    low, high = bound
    if not (math.isfinite(low) and math.isfinite(high)) or low >= high:
        raise ValueError(f"Invalid bounds {bound}: require finite lower < upper.")
    if theta_val < low - 1e-12 or theta_val > high + 1e-12:
        raise ValueError(
            f"Nominal parameter value {theta_val} lies outside bounds ({low}, {high})."
        )

    avail_pos = max(0.0, high - theta_val)
    avail_neg = max(0.0, theta_val - low)

    if requested_scheme == DifferenceScheme.CENTRAL:
        if avail_pos >= base_step and avail_neg >= base_step:
            return ("central", base_step)
        if avail_neg < base_step and avail_pos >= base_step:
            return ("forward", base_step)
        if avail_pos < base_step and avail_neg >= base_step:
            return ("backward", base_step)
        min_side = min(avail_pos, avail_neg)
        if min_side > 0.0:
            return ("central", min_side)
        if avail_pos > 0.0:
            return ("forward", avail_pos)
        if avail_neg > 0.0:
            return ("backward", avail_neg)
        raise ValueError(f"Zero available perturbation room within bounds {bound}.")

    if avail_pos >= base_step:
        return ("forward", base_step)
    if avail_neg >= base_step:
        return ("backward", base_step)
    if avail_pos >= avail_neg and avail_pos > 0.0:
        return ("forward", avail_pos)
    if avail_neg > 0.0:
        return ("backward", avail_neg)
    raise ValueError(f"Zero available perturbation room within bounds {bound}.")


def compute_jacobian(
    model: ForwardModel,
    theta0: Sequence[float] | NDArray[np.float64] | None = None,
    *,
    method: Literal["finite_difference", "analytic"] = "finite_difference",
    scheme: DifferenceScheme | str = DifferenceScheme.CENTRAL,
    scaling: ScalingMode | str = ScalingMode.SEMI_RELATIVE,
    rel_step: float = 1e-3,
    abs_step: float = 1e-12,
    bounds: Sequence[tuple[float, float] | None] | None = None,
    n_workers: int = 1,
    executor: Literal["process", "thread"] = "process",
    output_floor: float = 1e-12,
) -> SensitivityResult:
    """Compute finite-difference sensitivity Jacobian for a forward hydraulic model.

    Automatically falls back to one-sided differences when a parameter sits at
    or near a physical bound (for example, zero emitter leakage with lower bound
    ``0.0``), preserving physical feasibility.

    Args:
        model: Forward model implementing :class:`ForwardModel`.
        theta0: Evaluation point of shape ``(p,)``. Defaults to
            ``model.nominal_theta()``.
        scheme: ``"central"`` (second-order accurate, default) or ``"forward"``.
        scaling: ``"raw"``, ``"semi_relative"`` (default), or ``"relative"``.
        rel_step: Relative perturbation size multiplied by parameter scale.
        abs_step: Minimum absolute perturbation floor (default ``1e-12`` so
            small SI parameters such as Darcy-Weisbach roughness ``~1.5e-6 m``
            and leak emitters are perturbed accurately).
        bounds: Optional per-parameter ``(low, high)`` bounds overriding
            ``ParameterGroup.bounds``.
        n_workers: Number of parallel workers for forward evaluations.
        executor: ``"process"`` (default, safe multi-core EPANET parallelism
            via ``ProcessPoolExecutor``) or ``"thread"`` (serialized per
            process for EPANET, useful for unpicklable analytical callables).
        output_floor: Minimum denominator magnitude for ``RELATIVE`` scaling.

    Returns:
        :class:`SensitivityResult` containing raw, scaled, noise-whitened, and
        column-normalized Jacobians along with evaluation metadata.
    """
    if method == "analytic":
        from epanet_ident.analytic import compute_analytic_jacobian
        from epanet_ident.simulator import EpanetForwardModel

        if not isinstance(model, EpanetForwardModel):
            raise TypeError(
                "method='analytic' requires an EpanetForwardModel instance; "
                f"got {type(model).__name__}."
            )
        theta_arr = None if theta0 is None else np.asarray(theta0, dtype=np.float64)
        return compute_analytic_jacobian(
            model,
            theta0=theta_arr,
            scaling=scaling,
            output_floor=output_floor,
        )
    if method != "finite_difference":
        raise ValueError(
            f"Unsupported method '{method}'; expected 'finite_difference' or 'analytic'."
        )

    scheme_enum = DifferenceScheme(scheme)
    scaling_enum = ScalingMode(scaling)

    if rel_step <= 0.0 or not math.isfinite(rel_step):
        raise ValueError(f"rel_step must be finite and positive, got {rel_step}.")
    if abs_step <= 0.0 or not math.isfinite(abs_step):
        raise ValueError(f"abs_step must be finite and positive, got {abs_step}.")
    if n_workers < 1:
        raise ValueError(f"n_workers must be >= 1, got {n_workers}.")
    if executor not in ("process", "thread"):
        raise ValueError(f"Unsupported executor '{executor}'; expected 'process' or 'thread'.")
    if output_floor <= 0.0 or not math.isfinite(output_floor):
        raise ValueError(f"output_floor must be finite and positive, got {output_floor}.")

    params = model.parameters
    p = len(params)
    theta = (
        model.nominal_theta()
        if theta0 is None
        else np.asarray(theta0, dtype=np.float64).copy()
    )
    if theta.shape != (p,):
        raise ValueError(f"theta0 must have shape ({p},), got {theta.shape}.")
    if not np.all(np.isfinite(theta)):
        raise ValueError(f"theta0 contains non-finite values: {theta}")

    if bounds is not None:
        if len(bounds) != p:
            raise ValueError(f"bounds length {len(bounds)} does not match n_parameters={p}.")
        resolved_bounds = list(bounds)
    else:
        resolved_bounds = [param.bounds for param in params]

    if scaling_enum == ScalingMode.RAW:
        param_scales = np.ones(p, dtype=np.float64)
    else:
        param_scales = np.asarray(
            [param.effective_scale(float(theta[j])) for j, param in enumerate(params)],
            dtype=np.float64,
        )

    effective_schemes: list[str] = []
    step_sizes = np.empty(p, dtype=np.float64)

    eval_points: list[NDArray[np.float64]] = [theta.copy()]
    column_plan: list[tuple[str, float, int | None, int | None]] = []

    for j, param in enumerate(params):
        ref_mag = abs(float(theta[j]))
        if ref_mag == 0.0:
            ref_mag = float(param.scale) if param.scale is not None else 1.0
        base_step = max(rel_step * ref_mag, abs_step)
        eff_stencil, h = _plan_parameter_stencil(
            float(theta[j]),
            base_step,
            scheme_enum,
            resolved_bounds[j],
        )
        effective_schemes.append(eff_stencil)
        step_sizes[j] = h

        if eff_stencil == "central":
            tp = theta.copy()
            tp[j] += h
            idx_p = len(eval_points)
            eval_points.append(tp)

            tm = theta.copy()
            tm[j] -= h
            idx_m = len(eval_points)
            eval_points.append(tm)
            column_plan.append(("central", h, idx_p, idx_m))
        elif eff_stencil == "forward":
            tp = theta.copy()
            tp[j] += h
            idx_p = len(eval_points)
            eval_points.append(tp)
            column_plan.append(("forward", h, idx_p, None))
        else:
            tm = theta.copy()
            tm[j] -= h
            idx_m = len(eval_points)
            eval_points.append(tm)
            column_plan.append(("backward", h, None, idx_m))

    if n_workers == 1:
        outputs = [model.evaluate(pt) for pt in eval_points]
    elif executor == "process":
        work_items = [(model, pt) for pt in eval_points]
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            outputs = list(pool.map(_eval_point_worker, work_items))
    else:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            outputs = list(pool.map(model.evaluate, eval_points))

    y0 = outputs[0]
    m = int(y0.shape[0])
    raw_jac = np.empty((m, p), dtype=np.float64)

    for j, (eff_stencil, h, pos_idx, neg_idx) in enumerate(column_plan):
        if eff_stencil == "central":
            assert pos_idx is not None and neg_idx is not None
            raw_jac[:, j] = (outputs[pos_idx] - outputs[neg_idx]) / (2.0 * h)
        elif eff_stencil == "forward":
            assert pos_idx is not None
            raw_jac[:, j] = (outputs[pos_idx] - y0) / h
        else:
            assert neg_idx is not None
            raw_jac[:, j] = (y0 - outputs[neg_idx]) / h

    scaled_semi = raw_jac * param_scales[None, :]
    if scaling_enum == ScalingMode.RAW:
        jacobian = raw_jac.copy()
    elif scaling_enum == ScalingMode.SEMI_RELATIVE:
        jacobian = scaled_semi.copy()
    else:
        denom = np.maximum(np.abs(y0), output_floor)
        jacobian = scaled_semi / denom[:, None]

    noise_std = model.observation_spec.noise_std_vector()
    whitened = scaled_semi / noise_std[:, None]
    col_norm = _normalize_columns(whitened)

    return SensitivityResult(
        raw_jacobian=raw_jac,
        jacobian=jacobian,
        whitened_jacobian=whitened,
        column_normalized_jacobian=col_norm,
        parameter_names=tuple(param.name for param in params),
        parameter_units=tuple(param.unit for param in params),
        parameter_scales=param_scales,
        observation_spec=model.observation_spec,
        nominal_theta=theta,
        nominal_output=y0.copy(),
        scaling=scaling_enum,
        scheme=scheme_enum,
        effective_schemes=tuple(effective_schemes),
        step_sizes=step_sizes,
        n_evaluations=len(eval_points),
    )
