"""Typed calibration parameter definitions and WNTR grouping helpers.

All physical quantities follow WNTR / EPANET internal SI units:
- Head and pressure: meters (``m``)
- Volumetric flow and base demand: cubic meters per second (``m^3/s``)
- Pipe diameter and length: meters (``m``)
- Hazen-Williams roughness ``C``: dimensionless (Darcy-Weisbach roughness: ``m``;
  Chezy-Manning ``n``: dimensionless)
- Emitter coefficient: ``m^3/(s * m^n)`` where ``n`` is the emitter exponent (default ``0.5``)
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, field_validator, model_validator


class ParameterKind(StrEnum):
    """Supported EPANET hydraulic calibration parameter families."""

    ROUGHNESS = "roughness"
    DEMAND_MULTIPLIER = "demand_multiplier"
    EMITTER_COEFF = "emitter_coeff"
    VALVE_SETTING = "valve_setting"


DEFAULT_PARAMETER_UNITS: dict[ParameterKind, str] = {
    ParameterKind.ROUGHNESS: (
        "H-W C (dimensionless), D-W roughness (m), or C-M n (dimensionless)"
    ),
    ParameterKind.DEMAND_MULTIPLIER: "dimensionless (baseline demand multiplier)",
    ParameterKind.EMITTER_COEFF: "m^3/(s*m^0.5)",
    ParameterKind.VALVE_SETTING: "m (PRV/PSV/PBV), m^3/s (FCV), or dimensionless (TCV)",
}

VALVE_TYPE_UNITS: dict[str, str] = {
    "PRV": "m",
    "PSV": "m",
    "PBV": "m",
    "FCV": "m^3/s",
    "TCV": "dimensionless (minor loss K)",
}


class ParameterGroup(BaseModel):
    """A single scalar calibration parameter mapped to one or more network elements.

    Grouping elements (for example, pipes sharing a diameter cohort or junctions
    in a metering zone) controls the parameterization dimension ``p`` of the
    inverse problem.

    Attributes:
        name: Unique parameter identifier.
        kind: Hydraulic property modified by this parameter.
        element_ids: Non-empty tuple of EPANET pipe, junction, or valve IDs.
        nominal: Optional nominal parameter value. If omitted,
            :func:`resolve_nominal_value` infers it from the WNTR network model.
        bounds: Optional physical ``(lower, upper)`` bounds enforced during
            finite-difference perturbations and prior sampling.
        scale: Positive characteristic scale used for semi-relative and relative
            sensitivity scaling. When omitted, :meth:`effective_scale` falls
            back to ``abs(nominal)``. Supply an explicit positive ``scale`` for
            zero-nominal parameters such as leak emitters.
        unit: Explicit physical unit label carried through reports.
        description: Human-readable engineering description.
    """

    model_config = ConfigDict(frozen=True)

    name: str
    kind: ParameterKind
    element_ids: tuple[str, ...]
    nominal: float | None = None
    bounds: tuple[float, float] | None = None
    scale: float | None = None
    unit: str = ""
    description: str = ""

    @field_validator("name")
    @classmethod
    def _validate_name(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("ParameterGroup.name must be a non-empty string.")
        return stripped

    @field_validator("element_ids")
    @classmethod
    def _validate_element_ids(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if not value:
            raise ValueError("ParameterGroup.element_ids must contain at least one element ID.")
        cleaned: list[str] = []
        seen: set[str] = set()
        for item in value:
            el = item.strip()
            if not el:
                raise ValueError("ParameterGroup.element_ids cannot contain empty strings.")
            if el in seen:
                raise ValueError(f"Duplicate element ID '{el}' in ParameterGroup.element_ids.")
            seen.add(el)
            cleaned.append(el)
        return tuple(cleaned)

    @field_validator("nominal")
    @classmethod
    def _validate_nominal(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("ParameterGroup.nominal must be finite.")
        return value

    @field_validator("scale")
    @classmethod
    def _validate_scale(cls, value: float | None) -> float | None:
        if value is not None and (not math.isfinite(value) or value <= 0.0):
            raise ValueError("ParameterGroup.scale must be a finite positive number.")
        return value

    @field_validator("bounds")
    @classmethod
    def _validate_bounds(cls, value: tuple[float, float] | None) -> tuple[float, float] | None:
        if value is not None:
            low, high = value
            if not (math.isfinite(low) and math.isfinite(high)):
                raise ValueError("ParameterGroup.bounds must be finite.")
            if low >= high:
                raise ValueError(f"ParameterGroup.bounds must satisfy lower < upper, got {value}.")
        return value

    @model_validator(mode="after")
    def _finalize(self) -> ParameterGroup:
        if self.bounds is not None and self.nominal is not None:
            low, high = self.bounds
            if not (low <= self.nominal <= high):
                raise ValueError(
                    f"Parameter '{self.name}' nominal={self.nominal} lies outside bounds {self.bounds}."
                )
        if not self.unit:
            object.__setattr__(self, "unit", DEFAULT_PARAMETER_UNITS[self.kind])
        return self

    def effective_scale(self, theta_value: float | None = None) -> float:
        """Return positive characteristic scale for semi-relative/relative sensitivity.

        Uses ``self.scale`` if explicitly provided; otherwise uses ``abs(theta_value)``
        (or ``abs(self.nominal)``). Raises ``ValueError`` if neither yields a
        positive finite value.
        """
        if self.scale is not None:
            return float(self.scale)
        ref = self.nominal if theta_value is None else float(theta_value)
        if ref is not None and math.isfinite(ref) and abs(ref) > 0.0:
            return abs(float(ref))
        raise ValueError(
            f"Parameter '{self.name}' has zero or unset nominal value and no explicit positive "
            "'scale'. Provide a positive scale (e.g. scale=1e-4 for emitter coefficients) when "
            "using semi-relative or relative sensitivity scaling."
        )


def roughness_unit_for_model(wn: Any) -> str:
    """Return an explicit unit label matching the WNTR model's headloss formula."""
    headloss = str(wn.options.hydraulic.headloss).upper()
    if headloss == "H-W":
        return "H-W C (dimensionless)"
    if headloss == "D-W":
        return "m (Darcy-Weisbach roughness)"
    if headloss == "C-M":
        return "C-M n (dimensionless)"
    return f"{headloss} roughness"


def valve_unit_for_type(valve_type: str) -> str:
    """Return explicit SI unit label for a supported scalar EPANET valve type."""
    vtype = valve_type.strip().upper()
    if vtype == "GPV":
        raise ValueError(
            "GPV valves are controlled by a headloss curve rather than a scalar setting "
            "and are not supported for ParameterKind.VALVE_SETTING."
        )
    return VALVE_TYPE_UNITS.get(vtype, DEFAULT_PARAMETER_UNITS[ParameterKind.VALVE_SETTING])


def _default_roughness_bounds(wn: Any) -> tuple[float, float]:
    headloss = str(wn.options.hydraulic.headloss).upper()
    if headloss == "H-W":
        return (20.0, 180.0)
    if headloss == "D-W":
        return (1e-7, 0.05)
    return (0.005, 0.05)


def _format_mm_label(diam_mm: float) -> str:
    rounded = round(diam_mm)
    if abs(diam_mm - rounded) < 1e-6:
        return str(int(rounded))
    return f"{diam_mm:.6g}"


def resolve_nominal_value(wn: Any, group: ParameterGroup) -> float:
    """Resolve a parameter group's nominal value without mutating ``wn``."""
    if group.nominal is not None:
        return float(group.nominal)
    if group.kind == ParameterKind.ROUGHNESS:
        values = [float(wn.get_link(pid).roughness) for pid in group.element_ids]
        return float(np.mean(values))
    if group.kind == ParameterKind.DEMAND_MULTIPLIER:
        return 1.0
    if group.kind == ParameterKind.EMITTER_COEFF:
        values = []
        for jid in group.element_ids:
            coeff = wn.get_node(jid).emitter_coefficient
            values.append(0.0 if coeff is None else float(coeff))
        return float(np.mean(values))
    if group.kind == ParameterKind.VALVE_SETTING:
        values = []
        for vid in group.element_ids:
            link = wn.get_link(vid)
            if str(getattr(link, "valve_type", "")).upper() == "GPV":
                raise ValueError(
                    f"Valve '{vid}' is a GPV (headloss-curve valve) and has no scalar setting."
                )
            values.append(float(link.initial_setting))
        return float(np.mean(values))
    raise ValueError(f"Unsupported ParameterKind: {group.kind}")


def resolve_nominal_vector(wn: Any, groups: Sequence[ParameterGroup]) -> NDArray[np.float64]:
    """Return nominal parameter vector ``theta0`` aligned with ``groups``."""
    return np.asarray([resolve_nominal_value(wn, g) for g in groups], dtype=np.float64)


def roughness_groups_by_diameter(
    wn: Any,
    *,
    diameter_bins: Sequence[float] | None = None,
    precision_mm: float = 1.0,
    bounds: tuple[float, float] | None = None,
) -> list[ParameterGroup]:
    """Group all pipes by diameter into roughness calibration parameters.

    Does not mutate ``wn``.

    Args:
        wn: A ``wntr.network.WaterNetworkModel`` instance.
        diameter_bins: Optional sorted bin edges in meters (e.g.
            ``(0.0, 0.175, 0.25, 1.0)``). When omitted, pipes are grouped by
            their diameter rounded to ``precision_mm`` millimeters.
        precision_mm: Rounding resolution in millimeters when ``diameter_bins``
            is ``None``.
        bounds: Optional ``(low, high)`` bounds applied to every roughness group.
            Defaults to sensible physical bounds for the model's headloss formula.

    Returns:
        Deterministic list of :class:`ParameterGroup` sorted by ascending diameter.
    """
    if precision_mm <= 0.0:
        raise ValueError("precision_mm must be positive.")

    unit = roughness_unit_for_model(wn)
    default_bounds = _default_roughness_bounds(wn) if bounds is None else bounds

    if diameter_bins is not None:
        edges = list(diameter_bins)
        if len(edges) < 2 or any(edges[i] >= edges[i + 1] for i in range(len(edges) - 1)):
            raise ValueError("diameter_bins must contain at least 2 strictly increasing edges (m).")
        binned: dict[int, list[str]] = {i: [] for i in range(len(edges) - 1)}
        for pid in sorted(wn.pipe_name_list):
            diam_m = float(wn.get_link(pid).diameter)
            placed = False
            for idx in range(len(edges) - 1):
                is_last = idx == len(edges) - 2
                if (edges[idx] <= diam_m < edges[idx + 1]) or (
                    is_last and edges[idx] <= diam_m <= edges[idx + 1]
                ):
                    binned[idx].append(pid)
                    placed = True
                    break
            if not placed:
                raise ValueError(
                    f"Pipe '{pid}' diameter {diam_m} m lies outside diameter_bins {edges}."
                )
        groups: list[ParameterGroup] = []
        used_names: set[str] = set()
        for idx, pids in binned.items():
            if not pids:
                continue
            low_lbl = _format_mm_label(edges[idx] * 1000.0)
            high_lbl = _format_mm_label(edges[idx + 1] * 1000.0)
            base_name = f"roughness_{low_lbl}_{high_lbl}mm"
            name = base_name if base_name not in used_names else f"{base_name}_bin{idx}"
            used_names.add(name)
            nominal = float(np.mean([float(wn.get_link(pid).roughness) for pid in pids]))
            eff_bounds = _expand_bounds_for_nominal(default_bounds, nominal)
            groups.append(
                ParameterGroup(
                    name=name,
                    kind=ParameterKind.ROUGHNESS,
                    element_ids=tuple(pids),
                    nominal=nominal,
                    bounds=eff_bounds,
                    unit=unit,
                    description=(
                        f"Pipe roughness for {len(pids)} pipe(s) with diameter "
                        f"[{low_lbl}, {high_lbl}] mm."
                    ),
                )
            )
        return groups

    buckets: dict[float, list[str]] = {}
    for pid in sorted(wn.pipe_name_list):
        diam_mm = float(wn.get_link(pid).diameter) * 1000.0
        key = round(diam_mm / precision_mm) * precision_mm
        buckets.setdefault(key, []).append(pid)

    groups = []
    for diam_mm in sorted(buckets):
        pids = buckets[diam_mm]
        label = f"{_format_mm_label(diam_mm)}mm"
        nominal = float(np.mean([float(wn.get_link(pid).roughness) for pid in pids]))
        eff_bounds = _expand_bounds_for_nominal(default_bounds, nominal)
        groups.append(
            ParameterGroup(
                name=f"roughness_{label}",
                kind=ParameterKind.ROUGHNESS,
                element_ids=tuple(pids),
                nominal=nominal,
                bounds=eff_bounds,
                unit=unit,
                description=f"Pipe roughness for {len(pids)} pipe(s) at {label} diameter.",
            )
        )
    return groups


def _expand_bounds_for_nominal(
    bounds: tuple[float, float],
    nominal: float,
) -> tuple[float, float]:
    low, high = bounds
    if nominal < low:
        low = nominal * 0.5 if nominal > 0.0 else nominal - 1.0
    if nominal > high:
        high = nominal * 1.5 if nominal > 0.0 else nominal + 1.0
    return (low, high)


def uniform_demand_group(
    wn: Any,
    *,
    name: str = "demand_global",
    junction_ids: Sequence[str] | None = None,
    bounds: tuple[float, float] = (0.2, 3.0),
    description: str = "Uniform multiplier on baseline junction demands.",
) -> ParameterGroup:
    """Create a single demand-multiplier parameter across active demand junctions.

    Does not mutate ``wn``.
    """
    if junction_ids is None:
        selected = [
            jid
            for jid in sorted(wn.junction_name_list)
            if any(float(ts.base_value) > 0.0 for ts in wn.get_node(jid).demand_timeseries_list)
        ]
        if not selected:
            selected = sorted(wn.junction_name_list)
    else:
        selected = list(junction_ids)
        for jid in selected:
            if jid not in wn.junction_name_list:
                raise ValueError(f"Junction '{jid}' not found in network.")

    if not selected:
        raise ValueError("Network contains no junctions for demand grouping.")

    return ParameterGroup(
        name=name,
        kind=ParameterKind.DEMAND_MULTIPLIER,
        element_ids=tuple(selected),
        nominal=1.0,
        bounds=bounds,
        scale=1.0,
        unit=DEFAULT_PARAMETER_UNITS[ParameterKind.DEMAND_MULTIPLIER],
        description=description,
    )


def demand_groups_by_zones(
    wn: Any,
    zones: Mapping[str, Sequence[str]],
    *,
    bounds: tuple[float, float] = (0.2, 3.0),
) -> list[ParameterGroup]:
    """Create one demand-multiplier parameter per named junction zone.

    Does not mutate ``wn``.
    """
    groups: list[ParameterGroup] = []
    for zone_name, jids in zones.items():
        if not jids:
            raise ValueError(f"Zone '{zone_name}' has no junctions.")
        for jid in jids:
            if jid not in wn.junction_name_list:
                raise ValueError(f"Junction '{jid}' in zone '{zone_name}' not found in network.")
        groups.append(
            ParameterGroup(
                name=zone_name,
                kind=ParameterKind.DEMAND_MULTIPLIER,
                element_ids=tuple(jids),
                nominal=1.0,
                bounds=bounds,
                scale=1.0,
                unit=DEFAULT_PARAMETER_UNITS[ParameterKind.DEMAND_MULTIPLIER],
                description=f"Demand multiplier for zone '{zone_name}' ({len(jids)} junctions).",
            )
        )
    return groups


def per_element_groups(
    wn: Any,
    kind: ParameterKind,
    element_ids: Sequence[str] | None = None,
    *,
    bounds: tuple[float, float] | None = None,
    scale: float | None = None,
) -> list[ParameterGroup]:
    """Create one :class:`ParameterGroup` per individual network element.

    Does not mutate ``wn``. For ``VALVE_SETTING``, GPV valves (headloss-curve
    valves without scalar settings) are automatically excluded when
    ``element_ids`` is ``None`` and rejected with ``ValueError`` if explicitly
    requested.
    """
    if kind == ParameterKind.ROUGHNESS:
        ids = sorted(wn.pipe_name_list) if element_ids is None else list(element_ids)
        unit = roughness_unit_for_model(wn)
        base_bounds = _default_roughness_bounds(wn) if bounds is None else bounds
        groups: list[ParameterGroup] = []
        for pid in ids:
            if pid not in wn.pipe_name_list:
                raise ValueError(f"Pipe '{pid}' not found in network.")
            nom = float(wn.get_link(pid).roughness)
            groups.append(
                ParameterGroup(
                    name=f"roughness_{pid}",
                    kind=kind,
                    element_ids=(pid,),
                    nominal=nom,
                    bounds=_expand_bounds_for_nominal(base_bounds, nom),
                    scale=scale,
                    unit=unit,
                    description=f"Roughness of pipe {pid}.",
                )
            )
        return groups

    if kind == ParameterKind.DEMAND_MULTIPLIER:
        ids = sorted(wn.junction_name_list) if element_ids is None else list(element_ids)
        eff_bounds = (0.2, 3.0) if bounds is None else bounds
        groups = []
        for jid in ids:
            if jid not in wn.junction_name_list:
                raise ValueError(f"Junction '{jid}' not found in network.")
            groups.append(
                ParameterGroup(
                    name=f"demand_{jid}",
                    kind=kind,
                    element_ids=(jid,),
                    nominal=1.0,
                    bounds=eff_bounds,
                    scale=1.0 if scale is None else scale,
                    unit=DEFAULT_PARAMETER_UNITS[kind],
                    description=f"Demand multiplier at junction {jid}.",
                )
            )
        return groups

    if kind == ParameterKind.EMITTER_COEFF:
        ids = sorted(wn.junction_name_list) if element_ids is None else list(element_ids)
        eff_bounds = (0.0, 0.05) if bounds is None else bounds
        exp = float(wn.options.hydraulic.emitter_exponent)
        unit = f"m^3/(s*m^{exp:g})"
        groups = []
        for jid in ids:
            if jid not in wn.junction_name_list:
                raise ValueError(f"Junction '{jid}' not found in network.")
            raw_coeff = wn.get_node(jid).emitter_coefficient
            nom = 0.0 if raw_coeff is None else float(raw_coeff)
            eff_scale = scale if scale is not None else (abs(nom) if nom > 0.0 else 1e-4)
            groups.append(
                ParameterGroup(
                    name=f"emitter_{jid}",
                    kind=kind,
                    element_ids=(jid,),
                    nominal=nom,
                    bounds=_expand_bounds_for_nominal(eff_bounds, nom),
                    scale=eff_scale,
                    unit=unit,
                    description=f"Emitter leakage coefficient at junction {jid}.",
                )
            )
        return groups

    if kind == ParameterKind.VALVE_SETTING:
        if element_ids is None:
            ids = [
                vid
                for vid in sorted(wn.valve_name_list)
                if str(getattr(wn.get_link(vid), "valve_type", "")).upper() != "GPV"
            ]
        else:
            ids = list(element_ids)
        groups = []
        for vid in ids:
            if vid not in wn.valve_name_list:
                raise ValueError(f"Valve '{vid}' not found in network.")
            valve = wn.get_link(vid)
            vtype = str(getattr(valve, "valve_type", "")).upper()
            unit = valve_unit_for_type(vtype)
            nom = float(valve.initial_setting)
            if bounds is not None:
                valve_bounds: tuple[float, float] | None = bounds
            elif vtype in ("FCV", "TCV", "PBV"):
                upper = max(abs(nom) * 5.0, 1.0 if vtype == "FCV" else 100.0)
                valve_bounds = (0.0, upper)
            else:
                valve_bounds = None
            eff_scale = scale if scale is not None else (abs(nom) if abs(nom) > 0.0 else 1.0)
            groups.append(
                ParameterGroup(
                    name=f"valve_{vid}",
                    kind=kind,
                    element_ids=(vid,),
                    nominal=nom,
                    bounds=valve_bounds,
                    scale=eff_scale,
                    unit=unit,
                    description=f"Initial setting of {vtype or 'valve'} {vid}.",
                )
            )
        return groups

    raise ValueError(f"Unsupported ParameterKind: {kind}")
