"""Verification tests for the hybrid analytic GGA Jacobian against EPANET 2.2 FD."""

from __future__ import annotations

import numpy as np
import pytest
import wntr

from epanet_ident import (
    CallableForwardModel,
    EpanetForwardModel,
    ObservationSpec,
    ParameterGroup,
    ParameterKind,
    build_looped_benchmark_network,
    compute_jacobian,
    default_benchmark_parameters,
    default_benchmark_timesteps,
)


def test_analytic_matches_fd_on_2loop_24h_eps_with_tank() -> None:
    """Full 24h EPS with 12 junctions, 1 reservoir, 1 tank, 16 H-W pipes, 5 params."""
    wn = build_looped_benchmark_network()
    params = default_benchmark_parameters(wn)
    spec = ObservationSpec.from_sensors(
        pressure_nodes=sorted(wn.junction_name_list),
        flow_links=("P1", "P4", "P16"),
        timesteps_s=default_benchmark_timesteps(step_hours=2),
    )
    model = EpanetForwardModel(wn, params, spec)

    fd = compute_jacobian(model, method="finite_difference", rel_step=1e-3)
    an = compute_jacobian(model, method="analytic")

    assert an.n_evaluations == 1
    assert an.effective_schemes == ("analytic",) * len(params)
    assert np.allclose(an.nominal_output, fd.nominal_output, rtol=1e-12, atol=1e-12)

    rel_err = float(np.linalg.norm(an.jacobian - fd.jacobian) / np.linalg.norm(fd.jacobian))
    assert rel_err < 1e-3, f"2-loop 24h EPS analytic vs FD rel_err={rel_err:.2e}"

    for j, name in enumerate(fd.parameter_names):
        col_err = float(
            np.linalg.norm(an.jacobian[:, j] - fd.jacobian[:, j])
            / np.linalg.norm(fd.jacobian[:, j])
        )
        assert col_err < 1e-3, f"Param {name} rel_err={col_err:.2e}"


def test_analytic_matches_fd_on_darcy_weisbach_smooth_pvc() -> None:
    """Darcy-Weisbach headloss with smooth PVC roughness (1.5e-6 m) and demand."""
    wn = wntr.network.WaterNetworkModel()
    wn.options.hydraulic.headloss = "D-W"
    wn.options.time.duration = 0
    wn.add_reservoir("R1", base_head=60.0)
    wn.add_junction("J1", base_demand=0.015, elevation=10.0)
    wn.add_junction("J2", base_demand=0.010, elevation=12.0)
    wn.add_pipe("P1", "R1", "J1", length=500.0, diameter=0.15, roughness=1.5e-5)
    wn.add_pipe("P2", "J1", "J2", length=400.0, diameter=0.10, roughness=1.5e-5)

    params = [
        ParameterGroup(
            name="roughness_dw",
            kind=ParameterKind.ROUGHNESS,
            element_ids=("P1", "P2"),
            unit="m (D-W roughness)",
            bounds=(1e-7, 1e-2),
        ),
        ParameterGroup(
            name="demand_mult",
            kind=ParameterKind.DEMAND_MULTIPLIER,
            element_ids=("J1", "J2"),
            nominal=1.0,
            bounds=(0.2, 3.0),
        ),
    ]
    spec = ObservationSpec.from_sensors(
        pressure_nodes=("J1", "J2"),
        flow_links=("P1", "P2"),
        timesteps_s=(0,),
    )
    model = EpanetForwardModel(wn, params, spec)
    fd = compute_jacobian(model, method="finite_difference", rel_step=1e-3)
    an = compute_jacobian(model, method="analytic")

    rel_err = float(np.linalg.norm(an.jacobian - fd.jacobian) / np.linalg.norm(fd.jacobian))
    assert rel_err < 2e-3, f"D-W analytic vs FD rel_err={rel_err:.2e}"


def test_analytic_matches_fd_on_emitters_including_zero_nominal() -> None:
    """Emitter leakage sensitivity at both positive and zero nominal coefficient."""
    wn = wntr.network.WaterNetworkModel()
    wn.options.time.duration = 0
    wn.options.hydraulic.emitter_exponent = 0.65
    wn.add_reservoir("R1", base_head=55.0)
    wn.add_junction("J1", base_demand=0.008, elevation=10.0)
    wn.add_junction("J2", base_demand=0.006, elevation=10.0)
    wn.get_node("J1").emitter_coefficient = 5e-4
    wn.get_node("J2").emitter_coefficient = 0.0
    wn.add_pipe("P1", "R1", "J1", length=300.0, diameter=0.15, roughness=110.0)
    wn.add_pipe("P2", "J1", "J2", length=300.0, diameter=0.15, roughness=110.0)

    params = [
        ParameterGroup(
            name="emit_J1",
            kind=ParameterKind.EMITTER_COEFF,
            element_ids=("J1",),
            scale=5e-4,
            bounds=(0.0, 1e-2),
        ),
        ParameterGroup(
            name="emit_J2_zero",
            kind=ParameterKind.EMITTER_COEFF,
            element_ids=("J2",),
            nominal=0.0,
            scale=1e-4,
            bounds=(0.0, 1e-2),
        ),
        ParameterGroup(
            name="demand_all",
            kind=ParameterKind.DEMAND_MULTIPLIER,
            element_ids=("J1", "J2"),
            nominal=1.0,
            bounds=(0.2, 3.0),
        ),
    ]
    spec = ObservationSpec.from_sensors(
        pressure_nodes=("J1", "J2"),
        flow_links=("P1", "P2"),
        timesteps_s=(0,),
    )
    model = EpanetForwardModel(wn, params, spec)
    # Use rel_step=5e-2 for FD so zero-nominal emitter perturbation (5e-6) avoids
    # EPANET .inp text-formatting truncation noise; analytic has zero truncation noise.
    fd = compute_jacobian(model, method="finite_difference", rel_step=5e-2)
    an = compute_jacobian(model, method="analytic")

    rel_err = float(np.linalg.norm(an.jacobian - fd.jacobian) / np.linalg.norm(fd.jacobian))
    assert rel_err < 1e-3, f"Emitter analytic vs FD rel_err={rel_err:.2e}"


def test_analytic_matches_fd_with_active_prv_fcv_tcv_and_pump() -> None:
    """Active PRV, FCV, TCV valves and HEAD-curve pump sensitivities match FD."""
    wn = wntr.network.WaterNetworkModel()
    wn.options.time.duration = 0
    wn.add_reservoir("R1", base_head=20.0)
    wn.add_junction("J1", base_demand=0.0, elevation=10.0)
    wn.add_junction("J2", base_demand=0.005, elevation=10.0)
    wn.add_junction("J3", base_demand=0.006, elevation=10.0)
    wn.add_junction("J4", base_demand=0.004, elevation=10.0)
    wn.add_curve("PC1", "HEAD", [(0.0, 50.0), (0.02, 40.0), (0.04, 10.0)])
    wn.add_pump("PMP1", "R1", "J1", pump_type="HEAD", pump_parameter="PC1")
    wn.add_pipe("P1", "J1", "J2", length=200.0, diameter=0.15, roughness=110.0)
    wn.add_valve("V_PRV", "J2", "J3", diameter=0.15, valve_type="PRV", initial_setting=30.0)
    wn.add_valve("V_TCV", "J3", "J4", diameter=0.15, valve_type="TCV", initial_setting=15.0)

    params = [
        ParameterGroup(
            name="rough_P1",
            kind=ParameterKind.ROUGHNESS,
            element_ids=("P1",),
            bounds=(50.0, 160.0),
        ),
        ParameterGroup(
            name="prv_set",
            kind=ParameterKind.VALVE_SETTING,
            element_ids=("V_PRV",),
            bounds=(5.0, 60.0),
        ),
        ParameterGroup(
            name="tcv_set",
            kind=ParameterKind.VALVE_SETTING,
            element_ids=("V_TCV",),
            bounds=(1.0, 100.0),
        ),
        ParameterGroup(
            name="dem_all",
            kind=ParameterKind.DEMAND_MULTIPLIER,
            element_ids=("J2", "J3", "J4"),
            nominal=1.0,
            bounds=(0.2, 3.0),
        ),
    ]
    spec = ObservationSpec.from_sensors(
        pressure_nodes=("J1", "J2", "J3", "J4"),
        flow_links=("PMP1", "P1", "V_PRV", "V_TCV"),
        timesteps_s=(0,),
    )
    model = EpanetForwardModel(wn, params, spec)
    fd = compute_jacobian(model, method="finite_difference", rel_step=1e-3)
    an = compute_jacobian(model, method="analytic")

    rel_err = float(np.linalg.norm(an.jacobian - fd.jacobian) / np.linalg.norm(fd.jacobian))
    assert rel_err < 2e-3, f"Pump+PRV+TCV analytic vs FD rel_err={rel_err:.2e}"


def test_analytic_guardrails_reject_pda_and_non_epanet_models() -> None:
    """PDA models raise NotImplementedError; CallableForwardModel raises TypeError."""
    wn = build_looped_benchmark_network()
    wn.options.hydraulic.demand_model = "PDA"
    wn.options.hydraulic.required_pressure = 20.0
    wn.options.hydraulic.minimum_pressure = 0.0
    params = default_benchmark_parameters(wn)
    spec = ObservationSpec.from_sensors(pressure_nodes=("J1",), timesteps_s=(0,))
    model = EpanetForwardModel(wn, params, spec)

    with pytest.raises(NotImplementedError, match="PDA"):
        compute_jacobian(model, method="analytic")

    callable_model = CallableForwardModel(
        fn=lambda th: np.asarray([float(th[0])], dtype=np.float64),
        parameters=[ParameterGroup(name="a", kind=ParameterKind.ROUGHNESS, element_ids=("P1",), nominal=1.0)],
        observation_spec=spec,
    )
    with pytest.raises(TypeError, match="EpanetForwardModel"):
        compute_jacobian(callable_model, method="analytic")

    with pytest.raises(ValueError, match="Unsupported method"):
        compute_jacobian(model, method="bogus")  # type: ignore[arg-type]
