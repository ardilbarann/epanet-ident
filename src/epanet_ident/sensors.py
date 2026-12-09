"""Optimal calibration sensor placement via QR/SVD Fisher D/A/E-optimality.

Groups all extended-period timesteps belonging to each physical sensor location
``sensor_id`` (for example, ``pressure:J4`` or ``flow:P1``) into a precomputed
thin-QR upper-triangular factor ``R_s = qr(J_tilde_s, mode="r")`` so greedy
placement runs in pure ``O(p^3)`` linear algebra with zero extra EPANET calls
and without condition-number squaring from forming ``J_tilde^T J_tilde``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import numpy as np
from numpy.typing import NDArray

from epanet_ident.identifiability import (
    IdentifiabilityReport,
    _svd_spectrum_metrics,
    analyze_identifiability,
    collinearity_index,
)
from epanet_ident.sensitivity import SensitivityResult
from epanet_ident.simulator import ObservationKind


class OptimalityCriterion(StrEnum):
    """Experimental design optimality criterion over the Fisher Information Matrix."""

    D_OPTIMAL = "D"
    A_OPTIMAL = "A"
    E_OPTIMAL = "E"


@dataclass(frozen=True)
class SensorInfo:
    """Metadata describing a physical candidate or deployed sensor."""

    sensor_id: str
    kind: ObservationKind
    element_id: str
    cost: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "sensor_id": self.sensor_id,
            "kind": self.kind.value,
            "element_id": self.element_id,
            "cost": self.cost,
        }


@dataclass(frozen=True)
class PlacementStep:
    """One step along the greedy sensor-placement diminishing-returns trajectory."""

    step: int
    n_sensors: int
    added_sensor: SensorInfo | None
    cumulative_cost: float
    objective_value: float
    marginal_gain: float
    condition_number: float
    max_cramer_rao_std: float
    collinearity_all: float

    def to_dict(self, *, json_safe: bool = False) -> dict[str, Any]:
        return {
            "step": self.step,
            "n_sensors": self.n_sensors,
            "added_sensor": None if self.added_sensor is None else self.added_sensor.to_dict(),
            "cumulative_cost": self.cumulative_cost,
            "objective_value": _fmt_float(self.objective_value, json_safe=json_safe),
            "marginal_gain": _fmt_float(self.marginal_gain, json_safe=json_safe),
            "condition_number": _fmt_float(self.condition_number, json_safe=json_safe),
            "max_cramer_rao_std": _fmt_float(self.max_cramer_rao_std, json_safe=json_safe),
            "collinearity_all": _fmt_float(self.collinearity_all, json_safe=json_safe),
        }


@dataclass(frozen=True)
class SensorPlacementResult:
    """Result of greedy optimal calibration sensor placement."""

    criterion: OptimalityCriterion
    existing_sensors: tuple[SensorInfo, ...]
    selected_sensors: tuple[SensorInfo, ...]
    trajectory: tuple[PlacementStep, ...]
    final_identifiability: IdentifiabilityReport | None
    total_cost: float

    def to_dict(self, *, json_safe: bool = False) -> dict[str, Any]:
        return {
            "criterion": self.criterion.value,
            "existing_sensors": [s.to_dict() for s in self.existing_sensors],
            "selected_sensors": [s.to_dict() for s in self.selected_sensors],
            "total_cost": self.total_cost,
            "trajectory": [step.to_dict(json_safe=json_safe) for step in self.trajectory],
            "final_identifiability": (
                None
                if self.final_identifiability is None
                else self.final_identifiability.to_dict(json_safe=json_safe)
            ),
        }

    def to_markdown(self) -> str:
        from epanet_ident.reports import format_sensor_placement_markdown

        return format_sensor_placement_markdown(self)

    def to_text(self) -> str:
        from epanet_ident.reports import format_sensor_placement_text

        return format_sensor_placement_text(self)


def _fmt_float(value: float, *, json_safe: bool) -> float | str:
    if not json_safe:
        return float(value)
    if math.isinf(value):
        return "Infinity" if value > 0 else "-Infinity"
    if math.isnan(value):
        return "NaN"
    return float(value)


def _parse_criterion(criterion: OptimalityCriterion | str) -> OptimalityCriterion:
    if isinstance(criterion, OptimalityCriterion):
        return criterion
    normalized = criterion.strip().upper()
    return OptimalityCriterion(normalized)


def _singular_values_padded(r_mat: NDArray[np.float64], p: int) -> NDArray[np.float64]:
    svals = np.zeros(p, dtype=np.float64)
    if r_mat.shape[0] == 0 or p == 0:
        return svals
    s_raw = np.linalg.svd(r_mat, compute_uv=False)
    svals[: len(s_raw)] = s_raw
    return svals


def _objective_from_svals(
    svals: NDArray[np.float64],
    criterion: OptimalityCriterion,
    ridge: float,
    *,
    rank_rtol: float = 1e-8,
) -> float:
    if svals.size == 0:
        return 0.0
    s_max = float(svals[0])
    # Zero out numerically zero singular values (roundoff from QR/SVD) so
    # rank-deficient matrices never exhibit spurious O(1e-10) eigenvalue noise.
    eps_tol = max(rank_rtol * s_max, 1e-15) if s_max > 0.0 else 1e-15
    if criterion == OptimalityCriterion.E_OPTIMAL:
        s_min = float(svals[-1])
        return 0.0 if s_min <= eps_tol else float(s_min**2)
    eigs = svals**2
    if criterion == OptimalityCriterion.D_OPTIMAL:
        return float(np.sum(np.log(eigs + ridge)))
    return float(-np.sum(1.0 / (eigs + ridge)))


def _objective_value(
    fim: NDArray[np.float64],
    criterion: OptimalityCriterion,
    ridge: float,
) -> float:
    """Evaluate optimality criterion on an explicit Fisher Information Matrix ``F``."""
    eigvals = np.maximum(np.linalg.eigvalsh(fim), 0.0)
    if criterion == OptimalityCriterion.D_OPTIMAL:
        return float(np.sum(np.log(eigvals + ridge)))
    if criterion == OptimalityCriterion.A_OPTIMAL:
        return float(-np.sum(1.0 / (eigvals + ridge)))
    return float(eigvals[0])


def _compress_qr(r_current: NDArray[np.float64], r_add: NDArray[np.float64]) -> NDArray[np.float64]:
    if r_current.shape[0] == 0:
        return r_add.copy()
    stacked = np.vstack([r_current, r_add])
    return np.asarray(np.linalg.qr(stacked, mode="r"), dtype=np.float64)


def _step_diagnostics(
    sensitivity: SensitivityResult,
    active_sensor_ids: Sequence[str],
    *,
    rank_rtol: float = 1e-8,
) -> tuple[float, float, float]:
    """Compute step diagnostics directly from active rows of ``J_tilde`` via SVD."""
    if not active_sensor_ids:
        return math.inf, math.inf, math.inf
    sub_sens = sensitivity.subset_sensors(active_sensor_ids)
    _, _, cond, cr_stds = _svd_spectrum_metrics(
        sub_sens.whitened_jacobian, rank_rtol=rank_rtol
    )
    max_cr = float(np.max(cr_stds)) if cr_stds.size > 0 else math.inf
    gamma_all = collinearity_index(sub_sens)
    return cond, max_cr, gamma_all


def optimize_sensor_placement(
    sensitivity: SensitivityResult,
    *,
    budget: int | float,
    criterion: OptimalityCriterion | str = OptimalityCriterion.D_OPTIMAL,
    existing_sensors: Sequence[str] = (),
    candidate_sensors: Sequence[str] | None = None,
    sensor_costs: Mapping[str, float] | None = None,
    ridge: float = 1e-9,
    gamma_max: float = 15.0,
    rank_rtol: float = 1e-8,
) -> SensorPlacementResult:
    """Greedily select optimal calibration sensor locations for parameter identifiability.

    Precomputes thin-QR factors ``R_s = qr(J_tilde_s, mode="r")`` per physical
    sensor so each sensor contributes all of its extended-period timesteps as an
    indivisible unit while avoiding condition-number squaring in ``J_tilde^T J_tilde``.

    For ``D_OPTIMAL`` (``log det(F + ridge * I)``), the objective is monotone
    submodular, yielding the classical ``(1 - 1/e)`` guarantee under unit costs
    and the Khuller et al. (1999) ``0.5 * (1 - 1/e)`` guarantee under non-uniform
    ``sensor_costs`` (via comparison against the best single affordable sensor).

    Dead / zero-information candidate sensors (zero marginal gain under both
    the primary criterion and D-optimality) are automatically skipped rather than
    consuming budget.

    Args:
        sensitivity: Sensitivity Jacobian covering all candidate (and existing) sensors.
        budget: Maximum number of new sensors (when ``sensor_costs`` is ``None``) or
            maximum total cost of newly placed sensors.
        criterion: ``"D"`` (default), ``"A"``, or ``"E"``.
        existing_sensors: Sensor IDs (e.g. ``"pressure:J2"`` or unambiguous ``"J2"``)
            already deployed in the network.
        candidate_sensors: Optional subset of sensor IDs eligible for new placement.
            Defaults to all sensors in ``sensitivity`` excluding ``existing_sensors``.
        sensor_costs: Optional mapping from sensor ID to positive deployment cost.
            Defaults to unit cost ``1.0`` per sensor.
        ridge: Small positive regularization ``lambda`` added to ``F`` for D- and
            A-optimality stability when ``F`` is initially rank-deficient.
        gamma_max: Collinearity threshold passed to :func:`analyze_identifiability`
            for the final selected sensor set.
        rank_rtol: Relative singular-value threshold for numerical rank and
            E-optimality rank-deficiency detection.

    Returns:
        :class:`SensorPlacementResult` containing ordered selected sensors,
        step-by-step diminishing-returns trajectory, and final identifiability report.
    """
    crit = _parse_criterion(criterion)
    if budget < 0 or not math.isfinite(float(budget)):
        raise ValueError(f"budget must be finite and >= 0, got {budget}.")
    if ridge <= 0.0 or not math.isfinite(ridge):
        raise ValueError(f"ridge must be finite and > 0, got {ridge}.")
    if rank_rtol <= 0.0 or not math.isfinite(rank_rtol):
        raise ValueError(f"rank_rtol must be finite and > 0, got {rank_rtol}.")

    spec = sensitivity.observation_spec
    sensor_meta = spec.sensor_metadata()
    row_map = spec.sensor_row_indices()
    p = sensitivity.n_parameters

    # Precompute thin-QR upper-triangular factors R_s for every physical sensor.
    r_blocks: dict[str, NDArray[np.float64]] = {}
    for sid, rows in row_map.items():
        j_sub = sensitivity.whitened_jacobian[rows, :]
        r_blocks[sid] = np.asarray(np.linalg.qr(j_sub, mode="r"), dtype=np.float64)

    resolved_costs: dict[str, float] = {}
    if sensor_costs is not None:
        for raw_key, cost_val in sensor_costs.items():
            if not math.isfinite(cost_val) or cost_val <= 0.0:
                raise ValueError(
                    f"Sensor cost for '{raw_key}' must be finite and positive, got {cost_val}."
                )
            resolved_costs[spec.resolve_sensor_id(raw_key)] = float(cost_val)

    def _cost_of(sid: str) -> float:
        return resolved_costs.get(sid, 1.0)

    def _info_of(sid: str, *, is_existing: bool = False) -> SensorInfo:
        kind, elem = sensor_meta[sid]
        return SensorInfo(
            sensor_id=sid,
            kind=kind,
            element_id=elem,
            cost=0.0 if is_existing else _cost_of(sid),
        )

    existing_resolved: list[str] = []
    for raw_sid in existing_sensors:
        sid = spec.resolve_sensor_id(raw_sid)
        if sid not in existing_resolved:
            existing_resolved.append(sid)
    existing_set = set(existing_resolved)

    if candidate_sensors is None:
        candidate_pool = [sid for sid in spec.sensor_ids() if sid not in existing_set]
    else:
        candidate_pool = []
        for raw_sid in candidate_sensors:
            sid = spec.resolve_sensor_id(raw_sid)
            if sid not in existing_set and sid not in candidate_pool:
                candidate_pool.append(sid)

    baseline_r = np.zeros((0, p), dtype=np.float64)
    if existing_resolved:
        stacked_existing = np.vstack([r_blocks[sid] for sid in existing_resolved])
        baseline_r = np.asarray(np.linalg.qr(stacked_existing, mode="r"), dtype=np.float64)

    base_svals = _singular_values_padded(baseline_r, p)
    base_obj = _objective_from_svals(base_svals, crit, ridge, rank_rtol=rank_rtol)
    base_d_obj = _objective_from_svals(
        base_svals, OptimalityCriterion.D_OPTIMAL, ridge, rank_rtol=rank_rtol
    )
    cond0, max_cr0, gamma0 = _step_diagnostics(
        sensitivity, existing_resolved, rank_rtol=rank_rtol
    )

    baseline_step = PlacementStep(
        step=0,
        n_sensors=len(existing_resolved),
        added_sensor=None,
        cumulative_cost=0.0,
        objective_value=base_obj,
        marginal_gain=0.0,
        condition_number=cond0,
        max_cramer_rao_std=max_cr0,
        collinearity_all=gamma0,
    )

    current_r = baseline_r.copy()
    current_obj = base_obj
    current_d_obj = base_d_obj
    active_ids = list(existing_resolved)
    trajectory: list[PlacementStep] = [baseline_step]
    selected_infos: list[SensorInfo] = []
    remaining = list(candidate_pool)
    spent = 0.0
    max_budget = float(budget)

    step_idx = 0
    while remaining:
        affordable = [sid for sid in remaining if spent + _cost_of(sid) <= max_budget + 1e-12]
        if not affordable:
            break

        best_sid: str | None = None
        best_score = (-math.inf, -math.inf)
        best_new_obj = current_obj
        best_new_d_obj = current_d_obj

        for sid in affordable:
            cand_stack = (
                r_blocks[sid] if current_r.shape[0] == 0 else np.vstack([current_r, r_blocks[sid]])
            )
            cand_svals = _singular_values_padded(cand_stack, p)
            cand_obj = _objective_from_svals(cand_svals, crit, ridge, rank_rtol=rank_rtol)
            gain = cand_obj - current_obj
            cand_d_obj = (
                cand_obj
                if crit == OptimalityCriterion.D_OPTIMAL
                else _objective_from_svals(
                    cand_svals, OptimalityCriterion.D_OPTIMAL, ridge, rank_rtol=rank_rtol
                )
            )
            d_gain = cand_d_obj - current_d_obj

            # Skip zero-gain / dead sensors rather than wasting budget.
            if gain <= 1e-15 and d_gain <= 1e-12:
                continue

            cost = _cost_of(sid)
            score = (gain / cost, d_gain / cost)
            if score > best_score:
                best_score = score
                best_sid = sid
                best_new_obj = cand_obj
                best_new_d_obj = cand_d_obj

        if best_sid is None:
            break

        step_idx += 1
        info = _info_of(best_sid, is_existing=False)
        selected_infos.append(info)
        remaining.remove(best_sid)
        active_ids.append(best_sid)
        current_r = _compress_qr(current_r, r_blocks[best_sid])
        marginal = best_new_obj - current_obj
        current_obj = best_new_obj
        current_d_obj = best_new_d_obj
        spent += info.cost

        cond, max_cr, gamma_all = _step_diagnostics(
            sensitivity, active_ids, rank_rtol=rank_rtol
        )
        trajectory.append(
            PlacementStep(
                step=step_idx,
                n_sensors=len(active_ids),
                added_sensor=info,
                cumulative_cost=spent,
                objective_value=current_obj,
                marginal_gain=marginal,
                condition_number=cond,
                max_cramer_rao_std=max_cr,
                collinearity_all=gamma_all,
            )
        )

    # Khuller et al. (1999) single-element safeguard for non-uniform costs under D-optimality:
    # guarantees at least 0.5 * (1 - 1/e) of optimal budgeted submodular value.
    if sensor_costs is not None and crit == OptimalityCriterion.D_OPTIMAL and max_budget > 0.0:
        best_single_sid: str | None = None
        best_single_obj = base_obj
        for sid in candidate_pool:
            if _cost_of(sid) > max_budget + 1e-12:
                continue
            cand_stack = (
                r_blocks[sid] if baseline_r.shape[0] == 0 else np.vstack([baseline_r, r_blocks[sid]])
            )
            cand_svals = _singular_values_padded(cand_stack, p)
            cand_obj = _objective_from_svals(cand_svals, crit, ridge, rank_rtol=rank_rtol)
            if cand_obj - base_obj > 1e-15 and cand_obj > best_single_obj:
                best_single_obj = cand_obj
                best_single_sid = sid

        if best_single_sid is not None and best_single_obj > current_obj + 1e-12:
            single_info = _info_of(best_single_sid, is_existing=False)
            active_ids = [*existing_resolved, best_single_sid]
            cond_s, max_cr_s, gamma_s = _step_diagnostics(
                sensitivity, active_ids, rank_rtol=rank_rtol
            )
            selected_infos = [single_info]
            spent = single_info.cost
            trajectory = [
                baseline_step,
                PlacementStep(
                    step=1,
                    n_sensors=len(active_ids),
                    added_sensor=single_info,
                    cumulative_cost=spent,
                    objective_value=best_single_obj,
                    marginal_gain=best_single_obj - base_obj,
                    condition_number=cond_s,
                    max_cramer_rao_std=max_cr_s,
                    collinearity_all=gamma_s,
                ),
            ]

    final_report = (
        analyze_identifiability(
            sensitivity.subset_sensors(active_ids),
            gamma_max=gamma_max,
            rank_rtol=rank_rtol,
        )
        if active_ids
        else None
    )

    return SensorPlacementResult(
        criterion=crit,
        existing_sensors=tuple(_info_of(sid, is_existing=True) for sid in existing_resolved),
        selected_sensors=tuple(selected_infos),
        trajectory=tuple(trajectory),
        final_identifiability=final_report,
        total_cost=spent,
    )
