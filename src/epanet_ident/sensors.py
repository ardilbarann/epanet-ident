"""Optimal calibration sensor placement via Fisher Information D/A/E-optimality.

Groups all extended-period timesteps belonging to each physical sensor location
``sensor_id`` (for example, ``pressure:J4`` or ``flow:P1``) into a precomputed
per-sensor Fisher information block ``F_s = J_tilde_s^T J_tilde_s`` so greedy
placement runs in pure ``O(p^3)`` linear algebra with zero extra EPANET calls.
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
    _cramer_rao_stds,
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


def _objective_value(
    fim: NDArray[np.float64],
    criterion: OptimalityCriterion,
    ridge: float,
) -> float:
    eigvals = np.maximum(np.linalg.eigvalsh(fim), 0.0)
    if criterion == OptimalityCriterion.D_OPTIMAL:
        return float(np.sum(np.log(eigvals + ridge)))
    if criterion == OptimalityCriterion.A_OPTIMAL:
        return float(-np.sum(1.0 / (eigvals + ridge)))
    return float(eigvals[0])


def _fim_condition_number(fim: NDArray[np.float64]) -> float:
    eigvals = np.maximum(np.linalg.eigvalsh(fim), 0.0)
    if eigvals.size == 0:
        return math.inf
    eig_max = float(eigvals[-1])
    eig_min = float(eigvals[0])
    if eig_max <= 1e-30 or eig_min <= 1e-30:
        return math.inf
    return float(math.sqrt(eig_max / eig_min))


def _step_diagnostics(
    sensitivity: SensitivityResult,
    active_sensor_ids: Sequence[str],
    fim: NDArray[np.float64],
) -> tuple[float, float, float]:
    cond = _fim_condition_number(fim)
    cr_stds = _cramer_rao_stds(fim)
    max_cr = float(np.max(cr_stds)) if cr_stds.size > 0 else math.inf
    if not active_sensor_ids:
        gamma_all = math.inf
    else:
        sub_sens = sensitivity.subset_sensors(active_sensor_ids)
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
) -> SensorPlacementResult:
    """Greedily select optimal calibration sensor locations for parameter identifiability.

    Precomputes per-sensor Fisher information blocks ``F_s = J_tilde_s^T J_tilde_s``
    so each physical sensor contributes all of its extended-period timesteps as an
    indivisible unit. For ``D_OPTIMAL`` (``log det(F + ridge * I)``), the objective
    is monotone submodular, giving the classical ``(1 - 1/e)`` greedy approximation
    guarantee for cardinality budgets.

    When ``sensor_costs`` is provided, candidate additions maximize marginal gain
    per unit cost subject to ``total_cost <= budget``.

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

    Returns:
        :class:`SensorPlacementResult` containing ordered selected sensors,
        step-by-step diminishing-returns trajectory, and final identifiability report.
    """
    crit = _parse_criterion(criterion)
    if budget < 0 or not math.isfinite(float(budget)):
        raise ValueError(f"budget must be finite and >= 0, got {budget}.")
    if ridge <= 0.0 or not math.isfinite(ridge):
        raise ValueError(f"ridge must be finite and > 0, got {ridge}.")

    spec = sensitivity.observation_spec
    sensor_meta = spec.sensor_metadata()
    row_map = spec.sensor_row_indices()
    p = sensitivity.n_parameters

    # Precompute symmetric Fisher information blocks F_s = J_tilde_s^T J_tilde_s.
    fim_blocks: dict[str, NDArray[np.float64]] = {}
    for sid, rows in row_map.items():
        j_sub = sensitivity.whitened_jacobian[rows, :]
        block = j_sub.T @ j_sub
        fim_blocks[sid] = np.asarray(0.5 * (block + block.T), dtype=np.float64)

    # Resolve costs mapping (accept canonical sensor_id or unambiguous element_id).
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

    current_fim = np.zeros((p, p), dtype=np.float64)
    for sid in existing_resolved:
        current_fim = current_fim + fim_blocks[sid]

    active_ids = list(existing_resolved)
    current_obj = _objective_value(current_fim, crit, ridge)
    current_d_obj = _objective_value(current_fim, OptimalityCriterion.D_OPTIMAL, ridge)
    cond0, max_cr0, gamma0 = _step_diagnostics(sensitivity, active_ids, current_fim)

    trajectory: list[PlacementStep] = [
        PlacementStep(
            step=0,
            n_sensors=len(active_ids),
            added_sensor=None,
            cumulative_cost=0.0,
            objective_value=current_obj,
            marginal_gain=0.0,
            condition_number=cond0,
            max_cramer_rao_std=max_cr0,
            collinearity_all=gamma0,
        )
    ]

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
            cand_fim = current_fim + fim_blocks[sid]
            cand_obj = _objective_value(cand_fim, crit, ridge)
            gain = cand_obj - current_obj
            cost = _cost_of(sid)

            # For E-optimality while rank < p, lambda_min(F) stays 0 across candidates;
            # break ties smoothly via D-optimality gain per unit cost to build full rank.
            cand_d_obj = (
                cand_obj
                if crit == OptimalityCriterion.D_OPTIMAL
                else _objective_value(cand_fim, OptimalityCriterion.D_OPTIMAL, ridge)
            )
            d_gain = cand_d_obj - current_d_obj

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
        current_fim = current_fim + fim_blocks[best_sid]
        marginal = best_new_obj - current_obj
        current_obj = best_new_obj
        current_d_obj = best_new_d_obj
        spent += info.cost

        cond, max_cr, gamma_all = _step_diagnostics(sensitivity, active_ids, current_fim)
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

    final_report = (
        analyze_identifiability(sensitivity.subset_sensors(active_ids), gamma_max=gamma_max)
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
