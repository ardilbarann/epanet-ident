"""Uncertainty propagation, split/locally-scaled conformal calibration, and anomaly detection.

Provides three complementary uncertainty quantification methods for hydraulic models:
1. First-Order Second-Moment (FOSM) linearized propagation via ``J Sigma_theta J^T``
2. Seeded Monte Carlo ensemble propagation through the full nonlinear EPANET 2.2 solver
3. Distribution-free split-conformal and locally-scaled (studentized) conformal
   calibration (Lei et al., 2018) with empirical coverage, Winkler interval score,
   and out-of-band hydraulic anomaly flagging.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, model_validator
from scipy.stats import norm

from epanet_ident.sensitivity import ScalingMode, SensitivityResult
from epanet_ident.simulator import ForwardModel, ObservationChannel, SimulationError


class PriorDistribution(StrEnum):
    """Supported parametric prior distributions for Monte Carlo ensemble sampling."""

    NORMAL = "normal"
    LOGNORMAL = "lognormal"
    UNIFORM = "uniform"


class PriorSpec(BaseModel):
    """Prior distribution specification for a single calibration parameter.

    For ``LOGNORMAL``, ``mean`` and ``std`` specify the positive mean and standard
    deviation of the lognormal variable itself; internal log-space parameters are
    computed via exact moment matching:
    ``sigma_ln^2 = ln(1 + (std / mean)^2)``, ``mu_ln = ln(mean) - 0.5 * sigma_ln^2``.
    """

    model_config = ConfigDict(frozen=True)

    parameter_name: str
    distribution: PriorDistribution
    mean: float | None = None
    std: float | None = None
    low: float | None = None
    high: float | None = None
    bounds: tuple[float, float] | None = None

    @model_validator(mode="after")
    def _validate_spec(self) -> PriorSpec:
        stripped = self.parameter_name.strip()
        if not stripped:
            raise ValueError("PriorSpec.parameter_name must be non-empty.")
        if stripped != self.parameter_name:
            object.__setattr__(self, "parameter_name", stripped)

        if self.bounds is not None:
            b_lo, b_hi = self.bounds
            if not (math.isfinite(b_lo) and math.isfinite(b_hi)) or b_lo >= b_hi:
                raise ValueError(f"PriorSpec.bounds must satisfy low < high, got {self.bounds}.")

        if self.distribution == PriorDistribution.NORMAL:
            if self.mean is None or self.std is None:
                raise ValueError("NORMAL prior requires 'mean' and 'std'.")
            if not math.isfinite(self.mean) or not math.isfinite(self.std) or self.std <= 0.0:
                raise ValueError("NORMAL prior requires finite mean and std > 0.")
        elif self.distribution == PriorDistribution.LOGNORMAL:
            if self.mean is None or self.std is None:
                raise ValueError("LOGNORMAL prior requires positive 'mean' and 'std'.")
            if (
                not math.isfinite(self.mean)
                or self.mean <= 0.0
                or not math.isfinite(self.std)
                or self.std <= 0.0
            ):
                raise ValueError("LOGNORMAL prior requires finite mean > 0 and std > 0.")
            if self.bounds is not None and self.bounds[1] <= 0.0:
                raise ValueError(
                    f"LOGNORMAL prior has strictly positive support and does not overlap "
                    f"bounds {self.bounds}."
                )
        elif self.distribution == PriorDistribution.UNIFORM:
            if self.low is None or self.high is None:
                raise ValueError("UNIFORM prior requires 'low' and 'high'.")
            if not (math.isfinite(self.low) and math.isfinite(self.high)) or self.low >= self.high:
                raise ValueError("UNIFORM prior requires finite low < high.")
            if self.bounds is not None:
                ov_lo = max(self.low, self.bounds[0])
                ov_hi = min(self.high, self.bounds[1])
                if ov_lo >= ov_hi:
                    raise ValueError(
                        f"UNIFORM prior [{self.low}, {self.high}] has empty overlap with "
                        f"bounds {self.bounds}."
                    )
        return self

    @classmethod
    def normal(
        cls,
        parameter_name: str,
        *,
        mean: float,
        std: float,
        bounds: tuple[float, float] | None = None,
    ) -> PriorSpec:
        return cls(
            parameter_name=parameter_name,
            distribution=PriorDistribution.NORMAL,
            mean=mean,
            std=std,
            bounds=bounds,
        )

    @classmethod
    def lognormal(
        cls,
        parameter_name: str,
        *,
        mean: float,
        std: float,
        bounds: tuple[float, float] | None = None,
    ) -> PriorSpec:
        return cls(
            parameter_name=parameter_name,
            distribution=PriorDistribution.LOGNORMAL,
            mean=mean,
            std=std,
            bounds=bounds,
        )

    @classmethod
    def uniform(
        cls,
        parameter_name: str,
        *,
        low: float,
        high: float,
        bounds: tuple[float, float] | None = None,
    ) -> PriorSpec:
        return cls(
            parameter_name=parameter_name,
            distribution=PriorDistribution.UNIFORM,
            low=low,
            high=high,
            bounds=bounds,
        )

    def sample(
        self,
        rng: np.random.Generator,
        size: int,
        *,
        fallback_bounds: tuple[float, float] | None = None,
    ) -> NDArray[np.float64]:
        """Draw ``size`` samples from this prior with optional bounds clipping.

        When both ``self.bounds`` and ``fallback_bounds`` are supplied, draws
        are clipped to their intersection so physical parameter bounds cannot
        be silently bypassed.
        """
        if size < 1:
            raise ValueError(f"size must be >= 1, got {size}.")

        if self.distribution == PriorDistribution.NORMAL:
            assert self.mean is not None and self.std is not None
            draws = rng.normal(loc=self.mean, scale=self.std, size=size)
        elif self.distribution == PriorDistribution.LOGNORMAL:
            assert self.mean is not None and self.std is not None
            sigma_sq = math.log1p((self.std / self.mean) ** 2)
            sigma_ln = math.sqrt(sigma_sq)
            mu_ln = math.log(self.mean) - 0.5 * sigma_sq
            draws = rng.lognormal(mean=mu_ln, sigma=sigma_ln, size=size)
        else:
            assert self.low is not None and self.high is not None
            draws = rng.uniform(low=self.low, high=self.high, size=size)

        eff_bounds: tuple[float, float] | None
        if self.bounds is not None and fallback_bounds is not None:
            inter_lo = max(self.bounds[0], fallback_bounds[0])
            inter_hi = min(self.bounds[1], fallback_bounds[1])
            if inter_lo >= inter_hi:
                raise ValueError(
                    f"Prior '{self.parameter_name}' bounds {self.bounds} have empty "
                    f"intersection with parameter bounds {fallback_bounds}."
                )
            eff_bounds = (inter_lo, inter_hi)
        elif self.bounds is not None:
            eff_bounds = self.bounds
        else:
            eff_bounds = fallback_bounds

        if eff_bounds is not None:
            draws = np.clip(draws, eff_bounds[0], eff_bounds[1])
        return np.asarray(draws, dtype=np.float64)


@dataclass(frozen=True)
class LinearizedUQResult:
    """First-order second-moment (FOSM) linearized uncertainty propagation result."""

    channels: tuple[ObservationChannel, ...]
    mean: NDArray[np.float64]
    std: NDArray[np.float64]
    covariance: NDArray[np.float64]
    lower: NDArray[np.float64]
    upper: NDArray[np.float64]
    alpha: float
    include_obs_noise: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": "linearized_fosm",
            "alpha": self.alpha,
            "target_coverage": 1.0 - self.alpha,
            "include_obs_noise": self.include_obs_noise,
            "n_channels": len(self.channels),
            "mean": [float(x) for x in self.mean],
            "std": [float(x) for x in self.std],
            "lower": [float(x) for x in self.lower],
            "upper": [float(x) for x in self.upper],
        }


@dataclass(frozen=True)
class EnsembleUQResult:
    """Seeded Monte Carlo ensemble uncertainty propagation result."""

    channels: tuple[ObservationChannel, ...]
    parameter_names: tuple[str, ...]
    theta_samples: NDArray[np.float64]
    samples: NDArray[np.float64]
    mean: NDArray[np.float64]
    std: NDArray[np.float64]
    lower: NDArray[np.float64]
    upper: NDArray[np.float64]
    alpha: float
    seed: int
    n_requested: int
    n_succeeded: int
    failed_samples: int
    failure_messages: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": "monte_carlo",
            "alpha": self.alpha,
            "target_coverage": 1.0 - self.alpha,
            "seed": self.seed,
            "n_requested": self.n_requested,
            "n_succeeded": self.n_succeeded,
            "failed_samples": self.failed_samples,
            "n_channels": len(self.channels),
            "mean": [float(x) for x in self.mean],
            "std": [float(x) for x in self.std],
            "lower": [float(x) for x in self.lower],
            "upper": [float(x) for x in self.upper],
        }


def _clean_json_float(value: float, *, json_safe: bool) -> float | str:
    if not json_safe:
        return float(value)
    if math.isinf(value):
        return "Infinity" if value > 0 else "-Infinity"
    if math.isnan(value):
        return "NaN"
    return float(value)


@dataclass(frozen=True)
class ConformalCalibration:
    """Fitted split-conformal or locally-scaled (studentized) conformal calibrator."""

    alpha: float
    target_coverage: float
    method: Literal["split", "locally_scaled"]
    quantile: float
    n_calibration: int
    scale_floor: float
    scores: NDArray[np.float64]

    def predict_interval(
        self,
        y_hat: Sequence[float] | NDArray[np.float64],
        *,
        scale: Sequence[float] | NDArray[np.float64] | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Construct distribution-free ``(1 - alpha)`` prediction bands around ``y_hat``."""
        yhat_arr = np.asarray(y_hat, dtype=np.float64)
        if yhat_arr.ndim != 1:
            raise ValueError(f"y_hat must be 1D, got shape {yhat_arr.shape}.")

        if self.method == "split":
            half_width = np.full_like(yhat_arr, self.quantile, dtype=np.float64)
        else:
            if scale is None:
                raise ValueError(
                    "Locally-scaled conformal calibration requires 'scale' at prediction time."
                )
            scale_arr = np.asarray(scale, dtype=np.float64)
            if scale_arr.shape != yhat_arr.shape:
                raise ValueError(
                    f"scale shape {scale_arr.shape} does not match y_hat shape {yhat_arr.shape}."
                )
            if np.any(scale_arr < 0.0) or not np.all(np.isfinite(scale_arr)):
                raise ValueError("scale must contain finite non-negative numbers.")
            half_width = self.quantile * np.maximum(scale_arr, self.scale_floor)

        lower = yhat_arr - half_width
        upper = yhat_arr + half_width
        return lower, upper

    def to_dict(self, *, json_safe: bool = False) -> dict[str, Any]:
        return {
            "alpha": self.alpha,
            "target_coverage": self.target_coverage,
            "method": self.method,
            "quantile": _clean_json_float(self.quantile, json_safe=json_safe),
            "n_calibration": self.n_calibration,
            "scale_floor": self.scale_floor,
        }


@dataclass(frozen=True)
class CoverageReport:
    """Empirical calibration, sharpness, Winkler score, and out-of-band anomaly metrics."""

    n_points: int
    alpha: float
    target_coverage: float
    empirical_coverage: float
    coverage_gap: float
    mean_width: float
    median_width: float
    winkler_score: float
    anomaly_indices: tuple[int, ...]
    n_anomalies: int
    max_normalized_residual: float

    def to_dict(self, *, json_safe: bool = False) -> dict[str, Any]:
        return {
            "n_points": self.n_points,
            "alpha": self.alpha,
            "target_coverage": self.target_coverage,
            "empirical_coverage": self.empirical_coverage,
            "coverage_gap": self.coverage_gap,
            "mean_width": _clean_json_float(self.mean_width, json_safe=json_safe),
            "median_width": _clean_json_float(self.median_width, json_safe=json_safe),
            "winkler_score": _clean_json_float(self.winkler_score, json_safe=json_safe),
            "anomaly_indices": list(self.anomaly_indices),
            "n_anomalies": self.n_anomalies,
            "max_normalized_residual": _clean_json_float(
                self.max_normalized_residual, json_safe=json_safe
            ),
        }

    def to_markdown(self) -> str:
        from epanet_ident.reports import format_coverage_markdown

        return format_coverage_markdown(self)

    def to_text(self) -> str:
        from epanet_ident.reports import format_coverage_text

        return format_coverage_text(self)


def _validate_alpha(alpha: float) -> None:
    if not math.isfinite(alpha) or not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must satisfy 0 < alpha < 1, got {alpha}.")


def propagate_linearized(
    sensitivity: SensitivityResult,
    param_cov: NDArray[np.float64],
    *,
    alpha: float = 0.10,
    include_obs_noise: bool = False,
    param_cov_scaled: bool = False,
) -> LinearizedUQResult:
    """Propagate parameter covariance via FOSM linearization ``Sigma_y = J Sigma_theta J^T``.

    Args:
        sensitivity: Computed :class:`SensitivityResult`.
        param_cov: Symmetric positive semi-definite parameter covariance matrix
            of shape ``(p, p)`` (in physical parameter units unless
            ``param_cov_scaled=True``).
        alpha: Miscoverage rate for Gaussian ``(1 - alpha)`` intervals (default ``0.10``).
        include_obs_noise: If ``True``, add observation noise variance
            ``diag(noise_std^2)`` to yield predictive rather than purely parametric bands.
        param_cov_scaled: If ``True``, interpret ``param_cov`` in dimensionless
            scaled parameter coordinates ``theta_j / s_j`` (matching ``report.fim``
            for ``SEMI_RELATIVE`` and ``RELATIVE`` sensitivity results). Unsupported
            for ``ScalingMode.RAW`` where ``parameter_scales`` are unscaled ones.

    Returns:
        :class:`LinearizedUQResult` with mean, std, covariance, and Gaussian bands.
    """
    _validate_alpha(alpha)
    p = sensitivity.n_parameters
    cov_arr = np.asarray(param_cov, dtype=np.float64)
    if cov_arr.shape != (p, p):
        raise ValueError(f"param_cov must have shape ({p}, {p}), got {cov_arr.shape}.")
    if not np.all(np.isfinite(cov_arr)):
        raise ValueError("param_cov contains non-finite values.")
    if not np.allclose(cov_arr, cov_arr.T, rtol=1e-6, atol=1e-10):
        raise ValueError("param_cov must be symmetric.")

    cov_sym = 0.5 * (cov_arr + cov_arr.T)
    eigs = np.linalg.eigvalsh(cov_sym)
    max_eig = max(float(np.max(np.abs(eigs))), 1.0)
    if float(np.min(eigs)) < -1e-9 * max_eig:
        raise ValueError(
            f"param_cov must be positive semi-definite (min eigenvalue={float(np.min(eigs)):.3e})."
        )

    if param_cov_scaled:
        if sensitivity.scaling == ScalingMode.RAW:
            raise ValueError(
                "param_cov_scaled=True requires SEMI_RELATIVE or RELATIVE scaling "
                "(RAW scaling has no dimensionless parameter scaling)."
            )
        jac = sensitivity.raw_jacobian * sensitivity.parameter_scales[None, :]
    else:
        jac = sensitivity.raw_jacobian

    out_cov = jac @ cov_sym @ jac.T
    out_cov = 0.5 * (out_cov + out_cov.T)
    if include_obs_noise:
        noise_var = sensitivity.observation_spec.noise_std_vector() ** 2
        out_cov = out_cov + np.diag(noise_var)

    mean = sensitivity.nominal_output.copy()
    std = np.sqrt(np.maximum(np.diag(out_cov), 0.0))
    z_crit = float(norm.ppf(1.0 - alpha / 2.0))
    lower = mean - z_crit * std
    upper = mean + z_crit * std

    return LinearizedUQResult(
        channels=sensitivity.channels,
        mean=mean,
        std=std,
        covariance=out_cov,
        lower=lower,
        upper=upper,
        alpha=alpha,
        include_obs_noise=include_obs_noise,
    )


def _evaluate_sample_safe(
    model: ForwardModel,
    theta: NDArray[np.float64],
) -> tuple[NDArray[np.float64] | None, str | None]:
    try:
        return model.evaluate(theta), None
    except SimulationError as exc:
        return None, str(exc)


def _eval_sample_worker(
    args: tuple[ForwardModel, NDArray[np.float64]],
) -> tuple[NDArray[np.float64] | None, str | None]:
    """Top-level picklable worker for ProcessPoolExecutor (safe under macOS spawn)."""
    model, theta = args
    return _evaluate_sample_safe(model, theta)


def propagate_monte_carlo(
    model: ForwardModel,
    prior_specs: Sequence[PriorSpec],
    *,
    n_samples: int = 50,
    seed: int = 42,
    alpha: float = 0.10,
    n_workers: int = 1,
    executor: Literal["process", "thread"] = "process",
    clip_to_param_bounds: bool = True,
) -> EnsembleUQResult:
    """Propagate parameter prior ensembles through the nonlinear forward model.

    Failed simulations are caught and reported honestly via ``failed_samples``
    rather than silently ignored. Raises :class:`SimulationError` if fewer than
    two samples succeed (since sample standard deviation and interval quantiles
    cannot be estimated from a single realization).
    """
    _validate_alpha(alpha)
    if n_samples < 2:
        raise ValueError(f"n_samples must be >= 2, got {n_samples}.")
    if n_workers < 1:
        raise ValueError(f"n_workers must be >= 1, got {n_workers}.")
    if executor not in ("process", "thread"):
        raise ValueError(f"Unsupported executor '{executor}'; expected 'process' or 'thread'.")

    param_names = tuple(param.name for param in model.parameters)
    spec_map = {spec.parameter_name: spec for spec in prior_specs}
    if len(spec_map) != len(prior_specs):
        raise ValueError("Duplicate parameter_name entries found in prior_specs.")

    missing = [name for name in param_names if name not in spec_map]
    extra = [name for name in spec_map if name not in set(param_names)]
    if missing or extra:
        raise ValueError(
            f"prior_specs must match model parameters exactly. Missing: {missing}; extra: {extra}."
        )

    rng = np.random.default_rng(seed)
    p = len(model.parameters)
    theta_draws = np.empty((n_samples, p), dtype=np.float64)
    for j, param in enumerate(model.parameters):
        fallback = param.bounds if clip_to_param_bounds else None
        theta_draws[:, j] = spec_map[param.name].sample(
            rng, n_samples, fallback_bounds=fallback
        )

    draw_list = [theta_draws[i, :] for i in range(n_samples)]
    if n_workers == 1:
        results = [_evaluate_sample_safe(model, pt) for pt in draw_list]
    elif executor == "process":
        work_items = [(model, pt) for pt in draw_list]
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            results = list(pool.map(_eval_sample_worker, work_items))
    else:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            results = list(pool.map(lambda pt: _evaluate_sample_safe(model, pt), draw_list))

    succeeded_thetas: list[NDArray[np.float64]] = []
    succeeded_outputs: list[NDArray[np.float64]] = []
    failures: list[str] = []

    for theta_i, (out_i, err_i) in zip(draw_list, results, strict=True):
        if out_i is not None:
            succeeded_thetas.append(theta_i)
            succeeded_outputs.append(out_i)
        else:
            failures.append(err_i or "Unknown simulation failure")

    if len(succeeded_outputs) < 2:
        first_err = failures[0] if failures else "insufficient samples"
        raise SimulationError(
            f"Only {len(succeeded_outputs)}/{n_samples} Monte Carlo forward evaluations "
            f"succeeded (need at least 2 to estimate uncertainty). First error: {first_err}"
        )

    theta_ok = np.vstack(succeeded_thetas)
    samples = np.vstack(succeeded_outputs)
    mean = np.mean(samples, axis=0)
    std = np.std(samples, axis=0, ddof=1)
    lower = np.quantile(samples, alpha / 2.0, axis=0)
    upper = np.quantile(samples, 1.0 - alpha / 2.0, axis=0)

    return EnsembleUQResult(
        channels=model.observation_spec.channels,
        parameter_names=param_names,
        theta_samples=theta_ok,
        samples=samples,
        mean=mean,
        std=std,
        lower=lower,
        upper=upper,
        alpha=alpha,
        seed=seed,
        n_requested=n_samples,
        n_succeeded=int(samples.shape[0]),
        failed_samples=len(failures),
        failure_messages=tuple(failures),
    )


def calibrate_conformal(
    y_cal: Sequence[float] | NDArray[np.float64],
    y_hat_cal: Sequence[float] | NDArray[np.float64],
    *,
    alpha: float = 0.10,
    scale_cal: Sequence[float] | NDArray[np.float64] | None = None,
    scale_floor: float = 1e-6,
) -> ConformalCalibration:
    """Fit distribution-free split-conformal or locally-scaled conformal prediction bands.

    Uses the exact finite-sample order statistic at rank
    ``k = ceil((n + 1) * (1 - alpha))`` (Lei et al., 2018), guaranteeing
    marginal coverage ``>= 1 - alpha`` under exchangeability of the calibration
    and test nonconformity scores. When ``k > n`` (calibration set too small for
    ``alpha``), ``quantile`` is set to ``math.inf`` so the finite-sample guarantee
    remains formally valid.

    Note on hydraulic time-series / spatial dependence:
        Observations collected across multiple sensors or consecutive hours of
        the *same* hydraulic realization share common demand/roughness errors.
        The formal finite-sample guarantee applies strictly when calibration and
        test units are exchangeable (for example, independent days or hydraulic
        episodes, using at least ``ceil(1 / alpha) - 1`` independent episodes —
        e.g., ``>= 10`` episodes at ``alpha = 0.10``). Pooling correlated channels
        within a single day yields a practical empirical calibration but has
        smaller effective sample size than the raw channel count.

    Args:
        y_cal: Observed calibration series of length ``n``.
        y_hat_cal: Model point predictions aligned with ``y_cal``.
        alpha: Miscoverage level in ``(0, 1)`` (e.g. ``0.10`` for 90% coverage).
        scale_cal: Optional positive local uncertainty scale (e.g.
            ``sqrt(ensemble_std^2 + noise_std^2)``) yielding adaptive
            locally-scaled bands ``y_hat +/- q * max(scale, scale_floor)``.
        scale_floor: Positive floor preventing division by zero in studentized scores.

    Returns:
        Fitted :class:`ConformalCalibration` object.
    """
    _validate_alpha(alpha)
    if scale_floor <= 0.0 or not math.isfinite(scale_floor):
        raise ValueError(f"scale_floor must be finite and > 0, got {scale_floor}.")

    y_arr = np.asarray(y_cal, dtype=np.float64)
    yhat_arr = np.asarray(y_hat_cal, dtype=np.float64)
    if y_arr.ndim != 1 or yhat_arr.ndim != 1 or y_arr.shape != yhat_arr.shape:
        raise ValueError(
            f"y_cal and y_hat_cal must be 1D arrays of equal length, "
            f"got {y_arr.shape} and {yhat_arr.shape}."
        )
    if y_arr.size == 0:
        raise ValueError("Calibration set must contain at least one observation.")
    if not (np.all(np.isfinite(y_arr)) and np.all(np.isfinite(yhat_arr))):
        raise ValueError("y_cal and y_hat_cal must contain finite numbers.")

    abs_res = np.abs(y_arr - yhat_arr)
    method: Literal["split", "locally_scaled"]
    if scale_cal is None:
        scores = abs_res
        method = "split"
    else:
        scale_arr = np.asarray(scale_cal, dtype=np.float64)
        if scale_arr.shape != y_arr.shape:
            raise ValueError(
                f"scale_cal shape {scale_arr.shape} does not match y_cal shape {y_arr.shape}."
            )
        if np.any(scale_arr < 0.0) or not np.all(np.isfinite(scale_arr)):
            raise ValueError("scale_cal must contain finite non-negative numbers.")
        scores = abs_res / np.maximum(scale_arr, scale_floor)
        method = "locally_scaled"

    n = int(scores.size)
    rank_k = math.ceil(round((n + 1) * (1.0 - alpha), 12))
    if rank_k > n:
        q = math.inf
    else:
        sorted_scores = np.sort(scores)
        q = float(sorted_scores[max(1, rank_k) - 1])

    return ConformalCalibration(
        alpha=alpha,
        target_coverage=1.0 - alpha,
        method=method,
        quantile=q,
        n_calibration=n,
        scale_floor=scale_floor,
        scores=scores,
    )


def evaluate_coverage(
    y_true: Sequence[float] | NDArray[np.float64],
    lower: Sequence[float] | NDArray[np.float64],
    upper: Sequence[float] | NDArray[np.float64],
    *,
    alpha: float = 0.10,
) -> CoverageReport:
    """Evaluate empirical coverage, interval sharpness, Winkler score, and anomalies.

    The Winkler (1972) interval score is computed as:
    ``W_alpha(l, u; y) = (u - l) + (2 / alpha) * max(l - y, 0) + (2 / alpha) * max(y - u, 0)``
    averaged over all points (lower is better).
    """
    _validate_alpha(alpha)
    y_arr = np.asarray(y_true, dtype=np.float64)
    lo_arr = np.asarray(lower, dtype=np.float64)
    hi_arr = np.asarray(upper, dtype=np.float64)

    if y_arr.ndim != 1 or lo_arr.shape != y_arr.shape or hi_arr.shape != y_arr.shape:
        raise ValueError(
            f"y_true, lower, upper must be 1D arrays of matching length, got "
            f"{y_arr.shape}, {lo_arr.shape}, {hi_arr.shape}."
        )
    if y_arr.size == 0:
        raise ValueError("Evaluation arrays must be non-empty.")
    if not np.all(np.isfinite(y_arr)):
        raise ValueError("y_true must contain finite numbers.")
    if np.any(np.isnan(lo_arr)) or np.any(np.isnan(hi_arr)):
        raise ValueError("lower and upper bounds must not contain NaN values.")
    if np.any(lo_arr > hi_arr + 1e-12):
        raise ValueError("lower bound exceeds upper bound for at least one element.")

    covered = (y_arr >= lo_arr) & (y_arr <= hi_arr)
    emp_cov = float(np.mean(covered))
    target_cov = 1.0 - alpha

    widths = hi_arr - lo_arr
    below = np.maximum(lo_arr - y_arr, 0.0)
    above = np.maximum(y_arr - hi_arr, 0.0)
    winkler = widths + (2.0 / alpha) * (below + above)

    anomalies = tuple(int(idx) for idx in np.flatnonzero(~covered))
    exceedance = np.maximum(below, above)
    half_widths = np.maximum(0.5 * widths, 1e-12)
    norm_res = np.where(np.isfinite(half_widths), exceedance / half_widths, 0.0)
    max_norm_res = float(np.max(norm_res)) if norm_res.size > 0 else 0.0

    return CoverageReport(
        n_points=int(y_arr.size),
        alpha=alpha,
        target_coverage=target_cov,
        empirical_coverage=emp_cov,
        coverage_gap=emp_cov - target_cov,
        mean_width=float(np.mean(widths)),
        median_width=float(np.median(widths)),
        winkler_score=float(np.mean(winkler)),
        anomaly_indices=anomalies,
        n_anomalies=len(anomalies),
        max_normalized_residual=max_norm_res,
    )
