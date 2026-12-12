"""Forward model abstraction and isolated EPANET 2.2 / WNTR simulator wrapper.

All observation outputs use WNTR internal SI units:
- ``pressure``: meters (``m``)
- ``head``: meters (``m``)
- ``flow``: cubic meters per second (``m^3/s``)
"""

from __future__ import annotations

import copy
import math
import os
import tempfile
import threading
from collections.abc import Callable, Sequence
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from epanet_ident.parameters import (
    ParameterGroup,
    ParameterKind,
    resolve_nominal_vector,
)

# Module-level lock serializing in-process EPANET C-library and working-directory
# transitions. Use ProcessPoolExecutor (the default for n_workers > 1) for true
# multi-core parallelism without native library thread contention.
_EPANET_LOCK = threading.Lock()

_CONVERGENCE_FAILURE_TOKENS: tuple[str, ...] = (
    "unbalanced",
    "not achieved",
    "did not converge",
    "convergence",
    "cannot solve",
)


class SimulationError(RuntimeError):
    """Raised when a hydraulic simulation fails, diverges, or returns non-finite values."""


class ObservationKind(StrEnum):
    """Hydraulic quantities observable by field sensors."""

    PRESSURE = "pressure"
    HEAD = "head"
    FLOW = "flow"


OBSERVATION_UNITS: dict[ObservationKind, str] = {
    ObservationKind.PRESSURE: "m",
    ObservationKind.HEAD: "m",
    ObservationKind.FLOW: "m^3/s",
}


class ObservationChannel(BaseModel):
    """One scalar observation at a specific sensor location and simulation timestep.

    Channels sharing ``sensor_id`` belong to the same physical sensor (e.g. a
    pressure logger at junction ``J4`` reporting every hour of an EPS run).
    """

    model_config = ConfigDict(frozen=True)

    kind: ObservationKind
    element_id: str
    timestep_s: int
    noise_std: float
    unit: str = ""
    sensor_id: str = ""

    @field_validator("element_id")
    @classmethod
    def _validate_element_id(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("ObservationChannel.element_id must be non-empty.")
        return stripped

    @field_validator("timestep_s")
    @classmethod
    def _validate_timestep(cls, value: int) -> int:
        if value < 0:
            raise ValueError(f"ObservationChannel.timestep_s must be >= 0, got {value}.")
        return value

    @field_validator("noise_std")
    @classmethod
    def _validate_noise_std(cls, value: float) -> float:
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"ObservationChannel.noise_std must be finite and > 0, got {value}.")
        return value

    @model_validator(mode="after")
    def _populate_defaults(self) -> ObservationChannel:
        if not self.unit:
            object.__setattr__(self, "unit", OBSERVATION_UNITS[self.kind])
        if not self.sensor_id:
            object.__setattr__(self, "sensor_id", f"{self.kind.value}:{self.element_id}")
        return self


class ObservationSpec(BaseModel):
    """Ordered collection of unique observation channels defining the model output vector ``y``."""

    model_config = ConfigDict(frozen=True)

    channels: tuple[ObservationChannel, ...]

    @field_validator("channels")
    @classmethod
    def _validate_channels(
        cls, value: tuple[ObservationChannel, ...]
    ) -> tuple[ObservationChannel, ...]:
        if not value:
            raise ValueError("ObservationSpec must contain at least one ObservationChannel.")
        seen: set[tuple[ObservationKind, str, int]] = set()
        for ch in value:
            key = (ch.kind, ch.element_id, ch.timestep_s)
            if key in seen:
                raise ValueError(
                    f"Duplicate observation channel ({ch.kind.value}, '{ch.element_id}', "
                    f"timestep_s={ch.timestep_s}) in ObservationSpec."
                )
            seen.add(key)
        return value

    @property
    def n_observations(self) -> int:
        """Total number of scalar observation channels ``m``."""
        return len(self.channels)

    def noise_std_vector(self) -> NDArray[np.float64]:
        """Return observation noise standard deviation vector of shape ``(m,)``."""
        return np.asarray([ch.noise_std for ch in self.channels], dtype=np.float64)

    def sensor_ids(self) -> list[str]:
        """Return unique physical ``sensor_id`` strings in order of first appearance."""
        ordered: list[str] = []
        seen: set[str] = set()
        for ch in self.channels:
            if ch.sensor_id not in seen:
                seen.add(ch.sensor_id)
                ordered.append(ch.sensor_id)
        return ordered

    def sensor_row_indices(self) -> dict[str, list[int]]:
        """Map each physical ``sensor_id`` to its row indices in the output vector."""
        mapping: dict[str, list[int]] = {}
        for idx, ch in enumerate(self.channels):
            mapping.setdefault(ch.sensor_id, []).append(idx)
        return mapping

    def sensor_metadata(self) -> dict[str, tuple[ObservationKind, str]]:
        """Map each ``sensor_id`` to ``(ObservationKind, element_id)``."""
        meta: dict[str, tuple[ObservationKind, str]] = {}
        for ch in self.channels:
            if ch.sensor_id not in meta:
                meta[ch.sensor_id] = (ch.kind, ch.element_id)
        return meta

    def resolve_sensor_id(self, identifier: str) -> str:
        """Resolve a canonical ``sensor_id`` (``pressure:J4``) or unambiguous element ID (``J4``)."""
        valid = self.sensor_ids()
        if identifier in valid:
            return identifier
        matches = [sid for sid, (_, el) in self.sensor_metadata().items() if el == identifier]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise ValueError(
                f"Ambiguous sensor identifier '{identifier}' matches {matches}. "
                "Use canonical 'kind:element_id' format."
            )
        raise ValueError(f"Unknown sensor '{identifier}'. Available sensors: {valid}")

    def subset_sensors(self, sensor_ids: Sequence[str]) -> tuple[ObservationSpec, list[int]]:
        """Return a sub-specification restricted to the given physical sensors and row indices."""
        resolved = [self.resolve_sensor_id(sid) for sid in sensor_ids]
        target = set(resolved)
        row_indices = [idx for idx, ch in enumerate(self.channels) if ch.sensor_id in target]
        if not row_indices:
            raise ValueError("Sensor subset produced zero observation channels.")
        sub_channels = tuple(self.channels[idx] for idx in row_indices)
        return ObservationSpec(channels=sub_channels), row_indices

    @classmethod
    def from_sensors(
        cls,
        *,
        pressure_nodes: Sequence[str] = (),
        head_nodes: Sequence[str] = (),
        flow_links: Sequence[str] = (),
        timesteps_s: Sequence[int] = (0,),
        noise_pressure_m: float = 0.2,
        noise_head_m: float = 0.2,
        noise_flow_m3s: float = 0.001,
    ) -> ObservationSpec:
        """Build an :class:`ObservationSpec` from sensor node/link lists and EPS timesteps."""
        if not timesteps_s:
            raise ValueError("timesteps_s must contain at least one timestep in seconds.")
        channels: list[ObservationChannel] = []
        for nid in pressure_nodes:
            for t_s in timesteps_s:
                channels.append(
                    ObservationChannel(
                        kind=ObservationKind.PRESSURE,
                        element_id=nid,
                        timestep_s=int(t_s),
                        noise_std=noise_pressure_m,
                    )
                )
        for nid in head_nodes:
            for t_s in timesteps_s:
                channels.append(
                    ObservationChannel(
                        kind=ObservationKind.HEAD,
                        element_id=nid,
                        timestep_s=int(t_s),
                        noise_std=noise_head_m,
                    )
                )
        for lid in flow_links:
            for t_s in timesteps_s:
                channels.append(
                    ObservationChannel(
                        kind=ObservationKind.FLOW,
                        element_id=lid,
                        timestep_s=int(t_s),
                        noise_std=noise_flow_m3s,
                    )
                )
        return cls(channels=tuple(channels))


@runtime_checkable
class ForwardModel(Protocol):
    """Protocol implemented by analytical and EPANET hydraulic forward models."""

    @property
    def parameters(self) -> tuple[ParameterGroup, ...]:
        """Ordered calibration parameter groups of length ``p``."""
        ...

    @property
    def observation_spec(self) -> ObservationSpec:
        """Ordered observation channels of length ``m``."""
        ...

    def nominal_theta(self) -> NDArray[np.float64]:
        """Return nominal parameter vector of shape ``(p,)``."""
        ...

    def evaluate(self, theta: NDArray[np.float64]) -> NDArray[np.float64]:
        """Evaluate forward map ``y = f(theta)`` returning shape ``(m,)``."""
        ...


class CallableForwardModel:
    """Lightweight analytical or surrogate forward model implementing :class:`ForwardModel`.

    Useful for unit testing, synthetic inverse-problem studies, and custom
    surrogate models without requiring EPANET execution.
    """

    def __init__(
        self,
        fn: Callable[[NDArray[np.float64]], NDArray[np.float64]],
        parameters: Sequence[ParameterGroup],
        observation_spec: ObservationSpec,
        theta0: Sequence[float] | NDArray[np.float64] | None = None,
    ) -> None:
        if not parameters:
            raise ValueError("parameters must be non-empty.")
        names = [p.name for p in parameters]
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate parameter names detected: {names}")
        self._fn = fn
        self._parameters = tuple(parameters)
        self._observation_spec = observation_spec
        if theta0 is not None:
            nom = np.asarray(theta0, dtype=np.float64)
            if nom.shape != (len(self._parameters),):
                raise ValueError(
                    f"theta0 shape {nom.shape} does not match n_parameters={len(self._parameters)}."
                )
            self._nominal = nom.copy()
        else:
            vals: list[float] = []
            for p in self._parameters:
                if p.nominal is None:
                    raise ValueError(
                        f"Parameter '{p.name}' has no nominal value and theta0 was not provided."
                    )
                vals.append(float(p.nominal))
            self._nominal = np.asarray(vals, dtype=np.float64)

    @property
    def parameters(self) -> tuple[ParameterGroup, ...]:
        return self._parameters

    @property
    def observation_spec(self) -> ObservationSpec:
        return self._observation_spec

    def nominal_theta(self) -> NDArray[np.float64]:
        return self._nominal.copy()

    def evaluate(self, theta: NDArray[np.float64]) -> NDArray[np.float64]:
        arr = np.asarray(theta, dtype=np.float64)
        if arr.shape != (len(self._parameters),):
            raise ValueError(
                f"Expected theta of shape ({len(self._parameters)},), got {arr.shape}."
            )
        if not np.all(np.isfinite(arr)):
            raise SimulationError(f"Non-finite parameter values in theta: {arr}")
        out = np.asarray(self._fn(arr), dtype=np.float64)
        if out.shape != (self._observation_spec.n_observations,):
            raise SimulationError(
                f"Forward model returned shape {out.shape}, expected "
                f"({self._observation_spec.n_observations},)."
            )
        if not np.all(np.isfinite(out)):
            raise SimulationError("Forward model returned non-finite observation values.")
        return out


class EpanetForwardModel:
    """Isolated, picklable EPANET 2.2 forward model backed by WNTR.

    Each call to :meth:`evaluate` deep-copies the baseline
    ``WaterNetworkModel``, switches working directory into a fresh
    :class:`tempfile.TemporaryDirectory` under a process-local lock, and runs
    ``wntr.sim.EpanetSimulator``. This prevents stray ``.inp``, ``.rpt``,
    ``.bin``, or ``enXXXXXX`` scratch files even when the caller's working
    directory is read-only, prevents native C-library thread corruption, and
    never mutates the caller's network object.

    For parallel execution across multiple cores, use
    :class:`concurrent.futures.ProcessPoolExecutor` (the default for
    ``n_workers > 1`` in :func:`~epanet_ident.compute_jacobian` and
    :func:`~epanet_ident.propagate_monte_carlo`).
    """

    def __init__(
        self,
        wn: Any,
        parameters: Sequence[ParameterGroup],
        observation_spec: ObservationSpec,
        *,
        epanet_version: float = 2.2,
        convergence_error: bool = True,
    ) -> None:
        if not parameters:
            raise ValueError("parameters must contain at least one ParameterGroup.")
        names = [p.name for p in parameters]
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate parameter names detected: {names}")

        self._base_wn = copy.deepcopy(wn)
        self._parameters = tuple(parameters)
        self._observation_spec = observation_spec
        self._epanet_version = float(epanet_version)
        self._convergence_error = bool(convergence_error)

        demand_model = str(self._base_wn.options.hydraulic.demand_model).upper()
        if self._epanet_version < 2.2 and demand_model in ("PDD", "PDA"):
            raise ValueError(
                f"EPANET version {self._epanet_version} does not support pressure-driven "
                f"demand ({demand_model}); use epanet_version=2.2."
            )

        self._validate_references()
        self._baseline_demands: dict[str, tuple[float, ...]] = {
            jid: tuple(
                float(ts.base_value) for ts in self._base_wn.get_node(jid).demand_timeseries_list
            )
            for jid in self._base_wn.junction_name_list
        }
        self._nominal = resolve_nominal_vector(self._base_wn, self._parameters)

    @property
    def thread_safe(self) -> bool:
        """Whether the underlying EPANET version supports multi-threaded handles."""
        return self._epanet_version >= 2.2

    def _validate_references(self) -> None:
        pipe_set = set(self._base_wn.pipe_name_list)
        junction_set = set(self._base_wn.junction_name_list)
        valve_set = set(self._base_wn.valve_name_list)
        node_set = set(self._base_wn.node_name_list)
        link_set = set(self._base_wn.link_name_list)

        # Reject overlapping element_ids across same-kind non-DEMAND_MULTIPLIER groups
        # because last-write-wins would silently zero the sensitivity of earlier groups.
        claimed: dict[tuple[ParameterKind, str], str] = {}

        for group in self._parameters:
            for eid in group.element_ids:
                if group.kind == ParameterKind.ROUGHNESS and eid not in pipe_set:
                    raise ValueError(
                        f"Parameter '{group.name}' references unknown pipe '{eid}'."
                    )
                if group.kind == ParameterKind.DEMAND_MULTIPLIER and eid not in junction_set:
                    raise ValueError(
                        f"Parameter '{group.name}' references unknown junction '{eid}'."
                    )
                if group.kind == ParameterKind.EMITTER_COEFF and eid not in junction_set:
                    raise ValueError(
                        f"Parameter '{group.name}' references unknown junction '{eid}'."
                    )
                if group.kind == ParameterKind.VALVE_SETTING:
                    if eid not in valve_set:
                        raise ValueError(
                            f"Parameter '{group.name}' references unknown valve '{eid}'."
                        )
                    vtype = str(getattr(self._base_wn.get_link(eid), "valve_type", "")).upper()
                    if vtype == "GPV":
                        raise ValueError(
                            f"Parameter '{group.name}' references GPV valve '{eid}', which uses "
                            "a headloss curve instead of a scalar setting."
                        )

                if group.kind != ParameterKind.DEMAND_MULTIPLIER:
                    claim_key = (group.kind, eid)
                    if claim_key in claimed:
                        raise ValueError(
                            f"Overlapping {group.kind.value} element '{eid}' shared by "
                            f"parameters '{claimed[claim_key]}' and '{group.name}'."
                        )
                    claimed[claim_key] = group.name

        for ch in self._observation_spec.channels:
            if ch.kind in (ObservationKind.PRESSURE, ObservationKind.HEAD):
                if ch.element_id not in node_set:
                    raise ValueError(
                        f"Observation channel '{ch.sensor_id}' references unknown node '{ch.element_id}'."
                    )
            elif ch.kind == ObservationKind.FLOW and ch.element_id not in link_set:
                raise ValueError(
                    f"Observation channel '{ch.sensor_id}' references unknown link '{ch.element_id}'."
                )

    @property
    def parameters(self) -> tuple[ParameterGroup, ...]:
        return self._parameters

    @property
    def observation_spec(self) -> ObservationSpec:
        return self._observation_spec

    def nominal_theta(self) -> NDArray[np.float64]:
        return self._nominal.copy()

    def _apply_parameters(self, wn_copy: Any, theta: NDArray[np.float64]) -> None:
        # Track multiplicative demand factors from clean baseline so overlapping
        # global + zonal demand multipliers compose multiplicatively without drift.
        demand_factors: dict[str, float] = {}

        for group, raw_val in zip(self._parameters, theta, strict=True):
            val = float(raw_val)
            if group.kind == ParameterKind.ROUGHNESS:
                if val <= 0.0:
                    raise SimulationError(
                        f"Roughness parameter '{group.name}' must be > 0, got {val}."
                    )
                for pid in group.element_ids:
                    wn_copy.get_link(pid).roughness = val
            elif group.kind == ParameterKind.DEMAND_MULTIPLIER:
                if val < 0.0:
                    raise SimulationError(
                        f"Demand multiplier '{group.name}' must be >= 0, got {val}."
                    )
                for jid in group.element_ids:
                    demand_factors[jid] = demand_factors.get(jid, 1.0) * val
            elif group.kind == ParameterKind.EMITTER_COEFF:
                if val < 0.0:
                    raise SimulationError(
                        f"Emitter coefficient '{group.name}' must be >= 0, got {val}."
                    )
                for jid in group.element_ids:
                    wn_copy.get_node(jid).emitter_coefficient = val
            elif group.kind == ParameterKind.VALVE_SETTING:
                for vid in group.element_ids:
                    link = wn_copy.get_link(vid)
                    vtype = str(getattr(link, "valve_type", "")).upper()
                    if vtype in ("FCV", "TCV", "PBV") and val < 0.0:
                        raise SimulationError(
                            f"Valve setting for {vtype} '{vid}' must be >= 0, got {val}."
                        )
                    link.initial_setting = val

        for jid, factor in demand_factors.items():
            node = wn_copy.get_node(jid)
            base_vals = self._baseline_demands[jid]
            for ts, base_v in zip(node.demand_timeseries_list, base_vals, strict=True):
                ts.base_value = base_v * factor

    def _check_convergence_warnings(self, sim: Any, rpt_path: Path) -> None:
        if not self._convergence_error:
            return
        en_data = getattr(sim, "enData", None)
        if en_data is not None:
            if bool(getattr(en_data, "Errflag", False)):
                raise SimulationError(
                    f"EPANET reported a fatal hydraulic error: {getattr(en_data, 'errcodelist', [])}"
                )
            for msg in getattr(en_data, "errcodelist", ()) or ():
                low = str(msg).lower()
                if any(tok in low for tok in _CONVERGENCE_FAILURE_TOKENS):
                    raise SimulationError(f"EPANET hydraulic convergence failure: {msg}")
        if rpt_path.is_file():
            rpt_text = rpt_path.read_text(encoding="utf-8", errors="ignore")
            if "system unbalanced" in rpt_text.lower():
                raise SimulationError(
                    "EPANET report indicates hydraulically unbalanced / non-converged solution."
                )

    def simulate_full(
        self, theta: NDArray[np.float64]
    ) -> tuple[Any, Any, NDArray[np.float64]]:
        """Run EPANET at ``theta`` and return ``(wn_copy, results, observation_vector)``."""
        import wntr

        arr = np.asarray(theta, dtype=np.float64)
        if arr.shape != (len(self._parameters),):
            raise ValueError(
                f"Expected theta of shape ({len(self._parameters)},), got {arr.shape}."
            )
        if not np.all(np.isfinite(arr)):
            raise SimulationError(f"Non-finite parameter values in theta: {arr}")

        wn_copy = copy.deepcopy(self._base_wn)
        self._apply_parameters(wn_copy, arr)

        # Preserve exact SI head units (meters) when emitter_exponent != 0.5 to
        # avoid WNTR's hardcoded sqrt(psi/m) GPM emitter unit conversion bias.
        emitter_exp = float(wn_copy.options.hydraulic.emitter_exponent)
        if not math.isclose(emitter_exp, 0.5, rel_tol=0.0, abs_tol=1e-12):
            wn_copy.options.hydraulic.inpfile_units = "LPS"

        try:
            with tempfile.TemporaryDirectory(prefix="epanet_ident_") as tmpdir:
                prefix = os.path.join(tmpdir, "run")
                rpt_path = Path(prefix + ".rpt")
                with _EPANET_LOCK:
                    prev_cwd = os.getcwd()
                    prev_temp_env = {k: os.environ.get(k) for k in ("TMP", "TEMP", "TMPDIR")}
                    try:
                        os.chdir(tmpdir)
                        # Isolate per-run temp directory on Windows/POSIX so concurrent
                        # ProcessPoolExecutor workers never collide on libepanet2 scratch files.
                        os.environ["TMP"] = tmpdir
                        os.environ["TEMP"] = tmpdir
                        os.environ["TMPDIR"] = tmpdir
                        sim = wntr.sim.EpanetSimulator(wn_copy)
                        results = sim.run_sim(
                            file_prefix=prefix,
                            version=self._epanet_version,
                            convergence_error=self._convergence_error,
                        )
                        self._check_convergence_warnings(sim, rpt_path)
                    finally:
                        os.chdir(prev_cwd)
                        for k, old_v in prev_temp_env.items():
                            if old_v is None:
                                os.environ.pop(k, None)
                            else:
                                os.environ[k] = old_v
        except SimulationError:
            raise
        except Exception as exc:
            raise SimulationError(f"EPANET simulation failed: {exc}") from exc

        pressure_df = results.node["pressure"]
        head_df = results.node["head"]
        flow_df = results.link["flowrate"]

        values = np.empty(self._observation_spec.n_observations, dtype=np.float64)
        for idx, ch in enumerate(self._observation_spec.channels):
            try:
                if ch.kind == ObservationKind.PRESSURE:
                    val = float(pressure_df.loc[ch.timestep_s, ch.element_id])
                elif ch.kind == ObservationKind.HEAD:
                    val = float(head_df.loc[ch.timestep_s, ch.element_id])
                else:
                    val = float(flow_df.loc[ch.timestep_s, ch.element_id])
            except KeyError as exc:
                raise SimulationError(
                    f"Missing EPANET output for channel '{ch.sensor_id}' at timestep "
                    f"{ch.timestep_s} s."
                ) from exc

            if not math.isfinite(val):
                raise SimulationError(
                    f"Non-finite EPANET output ({val}) for channel '{ch.sensor_id}' "
                    f"at timestep {ch.timestep_s} s."
                )
            values[idx] = val

        return wn_copy, results, values

    def evaluate(self, theta: NDArray[np.float64]) -> NDArray[np.float64]:
        """Run EPANET at ``theta`` and return the aligned observation vector."""
        _, _, values = self.simulate_full(theta)
        return values
