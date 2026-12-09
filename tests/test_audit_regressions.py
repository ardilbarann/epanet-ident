"""Adversarial numerical, hydraulic, concurrency, and CLI regression tests."""

from __future__ import annotations

import csv
import json
import math
import stat
from pathlib import Path

import numpy as np
import pytest
import wntr

from epanet_ident import (
    EpanetForwardModel,
    ObservationChannel,
    ObservationKind,
    ObservationSpec,
    OptimalityCriterion,
    ParameterGroup,
    ParameterKind,
    PriorSpec,
    ScalingMode,
    SimulationError,
    analyze_identifiability,
    build_confounded_zone_network,
    compute_jacobian,
    evaluate_coverage,
    optimize_sensor_placement,
    per_element_groups,
    propagate_linearized,
    propagate_monte_carlo,
    roughness_groups_by_diameter,
    uniform_demand_group,
    write_benchmark_inp,
)
from epanet_ident.cli import _infer_timesteps, _read_observed_csv, main
from epanet_ident.parameters import _expand_bounds_for_nominal
from epanet_ident.simulator import CallableForwardModel
from epanet_ident.uncertainty import ConformalCalibration


def _build_large_grid_network(rows: int = 10, cols: int = 12) -> wntr.network.WaterNetworkModel:
    """Build a 120-junction, ~218-pipe looped grid network for parallel stress testing."""
    wn = wntr.network.WaterNetworkModel()
    wn.options.time.duration = 4 * 3600
    wn.options.time.hydraulic_timestep = 3600
    wn.options.time.report_timestep = 3600
    wn.options.time.pattern_timestep = 3600
    wn.options.hydraulic.headloss = "H-W"
    wn.add_pattern("pat", [0.8, 1.0, 1.2, 0.9])
    wn.add_reservoir("R1", base_head=95.0, coordinates=(-200.0, 0.0))

    for r in range(rows):
        for c in range(cols):
            jid = f"J_{r}_{c}"
            wn.add_junction(
                jid,
                base_demand=0.0008,
                demand_pattern="pat",
                elevation=20.0 + 0.2 * r,
                coordinates=(c * 150.0, r * 150.0),
            )

    wn.add_pipe("P_FEED", "R1", "J_0_0", length=200.0, diameter=0.45, roughness=120.0)
    pid = 0
    for r in range(rows):
        for c in range(cols):
            u = f"J_{r}_{c}"
            if c + 1 < cols:
                pid += 1
                wn.add_pipe(
                    f"P_{pid}",
                    u,
                    f"J_{r}_{c + 1}",
                    length=150.0,
                    diameter=0.25 if r == 0 else 0.15,
                    roughness=110.0 if r == 0 else 95.0,
                )
            if r + 1 < rows:
                pid += 1
                wn.add_pipe(
                    f"P_{pid}",
                    u,
                    f"J_{r + 1}_{c}",
                    length=150.0,
                    diameter=0.25 if c == 0 else 0.15,
                    roughness=110.0 if c == 0 else 95.0,
                )
    return wn


def test_c0_process_and_thread_parallel_epanet_large_network() -> None:
    """C0: ProcessPoolExecutor (default) & lock-safe ThreadPoolExecutor produce identical results on 120+ nodes."""
    wn = _build_large_grid_network(10, 12)  # 120 junctions, 219 pipes
    params = [*roughness_groups_by_diameter(wn), uniform_demand_group(wn)]
    spec = ObservationSpec.from_sensors(
        pressure_nodes=("J_0_5", "J_5_5", "J_9_11"),
        flow_links=("P_FEED",),
        timesteps_s=(0, 3600, 7200, 10800),
    )
    model = EpanetForwardModel(wn, params, spec)

    sens_seq = compute_jacobian(model, n_workers=1)
    sens_proc = compute_jacobian(model, n_workers=4, executor="process")
    sens_thread = compute_jacobian(model, n_workers=4, executor="thread")

    np.testing.assert_allclose(sens_proc.jacobian, sens_seq.jacobian, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(sens_thread.jacobian, sens_seq.jacobian, rtol=0.0, atol=0.0)

    nominal = model.nominal_theta()
    priors = [
        PriorSpec.lognormal(p.name, mean=float(nom), std=float(nom) * 0.05, bounds=p.bounds)
        for p, nom in zip(params, nominal, strict=True)
    ]
    mc_seq = propagate_monte_carlo(model, priors, n_samples=8, seed=7, n_workers=1)
    mc_proc = propagate_monte_carlo(
        model, priors, n_samples=8, seed=7, n_workers=2, executor="process"
    )
    np.testing.assert_allclose(mc_proc.samples, mc_seq.samples, rtol=0.0, atol=0.0)


def test_c1_a_optimal_rank_deficient_roundoff_and_e_optimal_50_trials_and_khuller() -> None:
    """C1: QR/SVD prevents A_OPTIMAL/E_OPTIMAL roundoff bugs, skips dead sensors, and satisfies Khuller safeguard."""
    # 1. Rank-deficient A_OPTIMAL roundoff trap: ||J_0|| = 1e4 along p0, 0 along p1.
    # Forming J^T J creates O(1e-8) float64 noise in the null eigenvalue, fooling -1/(eig+1e-9).
    params2 = (
        ParameterGroup(name="p0", kind=ParameterKind.DEMAND_MULTIPLIER, element_ids=("J0",), nominal=1.0, scale=1.0),
        ParameterGroup(name="p1", kind=ParameterKind.DEMAND_MULTIPLIER, element_ids=("J1",), nominal=1.0, scale=1.0),
    )
    mat_a = np.array(
        [
            [1e4, 0.0],  # S_base (existing)
            [1e4, 0.0],  # S_dup (redundant copy of p0 - must NOT beat S_orth!)
            [0.0, 1.0],  # S_orth (observes unobserved p1)
            [0.0, 0.0],  # S_dead (zero sensitivity - must NEVER be selected!)
        ],
        dtype=np.float64,
    )
    spec_a = ObservationSpec(
        channels=tuple(
            ObservationChannel(kind=ObservationKind.PRESSURE, element_id=sid, timestep_s=0, noise_std=1.0)
            for sid in ("S_base", "S_dup", "S_orth", "S_dead")
        )
    )
    sens_a = compute_jacobian(
        CallableForwardModel(lambda th: mat_a @ th, params2, spec_a), scaling=ScalingMode.RAW
    )
    res_a = optimize_sensor_placement(
        sens_a,
        budget=1,
        criterion=OptimalityCriterion.A_OPTIMAL,
        existing_sensors=["S_base"],
    )
    assert [s.element_id for s in res_a.selected_sensors] == ["S_orth"]

    # Dead sensor rejection even when budget exceeds useful sensors
    res_dead = optimize_sensor_placement(
        sens_a,
        budget=3,
        criterion=OptimalityCriterion.A_OPTIMAL,
        existing_sensors=["S_base"],
    )
    assert "S_dead" not in {s.element_id for s in res_dead.selected_sensors}

    # 2. 50-trial E_OPTIMAL tie-breaking under random rotations + dead sensors
    rng = np.random.default_rng(2026)
    params3 = tuple(
        ParameterGroup(name=f"p{j}", kind=ParameterKind.DEMAND_MULTIPLIER, element_ids=(f"J{j}",), nominal=1.0, scale=1.0)
        for j in range(3)
    )
    for trial in range(50):
        q_rot, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        rows = np.vstack(
            [
                1e4 * q_rot[0:1, :],  # S0 (existing, rank 1)
                1e4 * q_rot[0:1, :],  # S_dup (redundant)
                np.zeros((1, 3)),     # S_dead (zero information)
                10.0 * q_rot[1:2, :], # S1 (new direction)
                10.0 * q_rot[2:3, :], # S2 (new direction)
            ]
        )
        spec_e = ObservationSpec(
            channels=tuple(
                ObservationChannel(kind=ObservationKind.PRESSURE, element_id=sid, timestep_s=0, noise_std=1.0)
                for sid in ("S0", "S_dup", "S_dead", "S1", "S2")
            )
        )
        sens_e = compute_jacobian(
            CallableForwardModel(lambda th, r=rows: r @ th, params3, spec_e), scaling=ScalingMode.RAW
        )
        res_e = optimize_sensor_placement(
            sens_e,
            budget=2,
            criterion=OptimalityCriterion.E_OPTIMAL,
            existing_sensors=["S0"],
        )
        picked = {s.element_id for s in res_e.selected_sensors}
        assert picked == {"S1", "S2"}, f"Trial {trial} picked {picked}"
        assert res_e.final_identifiability is not None
        assert res_e.final_identifiability.numerical_rank == 3
        assert res_e.trajectory[-1].condition_number == pytest.approx(
            res_e.final_identifiability.condition_number, rel=1e-10
        )

    # 3. Khuller et al. (1999) single-sensor safeguard under non-uniform costs
    mat_k = np.array(
        [
            [2.0, 0.0],     # S_cheap: cost=1.0, covers p0 only
            [100.0, 0.0],   # S_power (row 1): cost=10.0, covers BOTH p0 and p1 strongly!
            [0.0, 100.0],   # S_power (row 2)
        ],
        dtype=np.float64,
    )
    spec_k = ObservationSpec(
        channels=(
            ObservationChannel(kind=ObservationKind.PRESSURE, element_id="S_cheap", timestep_s=0, noise_std=1.0),
            ObservationChannel(kind=ObservationKind.PRESSURE, element_id="S_power", timestep_s=0, noise_std=1.0),
            ObservationChannel(kind=ObservationKind.PRESSURE, element_id="S_power", timestep_s=3600, noise_std=1.0),
        )
    )
    sens_k = compute_jacobian(
        CallableForwardModel(lambda th: mat_k @ th, params2, spec_k), scaling=ScalingMode.RAW
    )
    res_k = optimize_sensor_placement(
        sens_k,
        budget=10.0,
        criterion=OptimalityCriterion.D_OPTIMAL,
        sensor_costs={"S_cheap": 1.0, "S_power": 10.0},
    )
    assert [s.element_id for s in res_k.selected_sensors] == ["S_power"]
    assert res_k.total_cost == pytest.approx(10.0)


def test_c2_svd_cramer_rao_high_condition_and_nullspace() -> None:
    """C2: SVD-based Cramer-Rao remains accurate at cond=1e9 and consistent with numerical_rank."""
    params = tuple(
        ParameterGroup(name=f"p{j}", kind=ParameterKind.DEMAND_MULTIPLIER, element_ids=(f"J{j}",), nominal=1.0, scale=1.0)
        for j in range(3)
    )
    # Orthogonal matrix with singular values [1e5, 1.0, 1e-4] -> cond = 1e9
    q_mat, _ = np.linalg.qr(np.array([[1.0, 2.0, 3.0], [4.0, -1.0, 2.0], [-2.0, 3.0, 1.0]]))
    svals_true = np.array([1e5, 1.0, 1e-4])
    a_mat = q_mat @ np.diag(svals_true)
    spec = ObservationSpec(
        channels=tuple(
            ObservationChannel(kind=ObservationKind.PRESSURE, element_id=f"S{i}", timestep_s=0, noise_std=1.0)
            for i in range(3)
        )
    )
    sens = compute_jacobian(
        CallableForwardModel(lambda th: a_mat @ th, params, spec), scaling=ScalingMode.RAW
    )
    # With rank_rtol=1e-12, all 3 singular values are active and exact SEs = 1 / svals_true
    rep_full = analyze_identifiability(sens, rank_rtol=1e-12)
    assert rep_full.numerical_rank == 3
    assert rep_full.condition_number == pytest.approx(1e9, rel=1e-4)
    np.testing.assert_allclose(
        [d.cramer_rao_std for d in rep_full.parameter_diagnostics],
        1.0 / svals_true,
        rtol=1e-4,
    )

    # With default rank_rtol=1e-8, s[2]=1e-4 < 1e-8 * 1e5 = 1e-3 -> rank=2, cond=inf, p2 SE=inf!
    rep_def = analyze_identifiability(sens, rank_rtol=1e-8)
    assert rep_def.numerical_rank == 2
    assert math.isinf(rep_def.condition_number)
    assert rep_def.parameter_diagnostics[0].cramer_rao_std == pytest.approx(1e-5, rel=1e-5)
    assert rep_def.parameter_diagnostics[1].cramer_rao_std == pytest.approx(1.0, rel=1e-5)
    assert math.isinf(rep_def.parameter_diagnostics[2].cramer_rao_std)


def test_m1_darcy_weisbach_smooth_pvc_roughness_derivative() -> None:
    """M1: Default abs_step=1e-12 accurately differentiates Darcy-Weisbach PVC roughness (1.5e-6 m)."""
    import warnings

    wn = wntr.network.WaterNetworkModel()
    wn.options.time.duration = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        wn.options.hydraulic.headloss = "D-W"
    wn.add_reservoir("R1", base_head=80.0)
    wn.add_junction("J1", base_demand=0.05, elevation=20.0)
    wn.add_pipe("P1", "R1", "J1", length=1000.0, diameter=0.20, roughness=1.5e-6)

    # Exact analytical EPANET Swamee-Jain derivative dp / d(eps) at eps = 1.5e-6 m
    length_m, diam_m, flow_m3s = 1000.0, 0.20, 0.05
    g_si = 32.174 * 0.3048
    nu_si = 1.1e-5 * (0.3048**2)
    vel = flow_m3s / (math.pi * diam_m**2 / 4.0)
    re_num = vel * diam_m / nu_si

    def _headloss(eps: float) -> float:
        denom = math.log10(eps / (3.7 * diam_m) + 5.74 / (re_num**0.9))
        f_darcy = 0.25 / (denom**2)
        return f_darcy * (length_m / diam_m) * (vel**2 / (2.0 * g_si))

    eps0 = 1.5e-6
    h_ana = 1e-11
    exact_deriv = -(_headloss(eps0 + h_ana) - _headloss(eps0 - h_ana)) / (2.0 * h_ana)

    params = roughness_groups_by_diameter(wn)
    spec = ObservationSpec.from_sensors(pressure_nodes=("J1",), timesteps_s=(0,))
    model = EpanetForwardModel(wn, params, spec)

    sens_default = compute_jacobian(model, scaling=ScalingMode.RAW)
    assert sens_default.effective_schemes == ("central",)
    assert sens_default.step_sizes[0] == pytest.approx(1.5e-9, rel=1e-6)
    assert sens_default.raw_jacobian[0, 0] == pytest.approx(exact_deriv, rel=2e-2)

    # At rel_step=1e-2 (well above EPANET's float32 .bin quantization floor), error is < 0.5%
    sens_rel2 = compute_jacobian(model, scaling=ScalingMode.RAW, rel_step=1e-2)
    assert sens_rel2.raw_jacobian[0, 0] == pytest.approx(exact_deriv, rel=5e-3)


def test_m2_unbalanced_continue_raises_simulation_error() -> None:
    """M2: UNBALANCED CONTINUE non-convergence must raise SimulationError when convergence_error=True."""
    wn = wntr.network.WaterNetworkModel()
    wn.options.time.duration = 0
    wn.options.hydraulic.trials = 1
    wn.options.hydraulic.unbalanced = "CONTINUE"
    wn.add_reservoir("R1", base_head=80.0)
    wn.add_junction("J1", base_demand=0.05, elevation=20.0)
    wn.add_junction("J2", base_demand=0.05, elevation=18.0)
    wn.add_pipe("P1", "R1", "J1", length=500.0, diameter=0.2, roughness=100.0)
    wn.add_pipe("P2", "J1", "J2", length=500.0, diameter=0.15, roughness=90.0)

    params = roughness_groups_by_diameter(wn)
    spec = ObservationSpec.from_sensors(pressure_nodes=("J1", "J2"), timesteps_s=(0,))
    model_strict = EpanetForwardModel(wn, params, spec, convergence_error=True)
    with pytest.raises(SimulationError, match="unbalanced|convergence"):
        model_strict.evaluate(model_strict.nominal_theta())


def test_m3_evaluate_from_readonly_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """M3: EpanetForwardModel runs cleanly when caller cwd is read-only (0o555) with zero stray files."""
    ro_dir = tmp_path / "readonly_cwd"
    ro_dir.mkdir()
    ro_dir.chmod(stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)
    try:
        monkeypatch.chdir(ro_dir)
        wn = build_confounded_zone_network()
        params = [*roughness_groups_by_diameter(wn), uniform_demand_group(wn)]
        spec = ObservationSpec.from_sensors(pressure_nodes=("J4",), timesteps_s=(0,))
        model = EpanetForwardModel(wn, params, spec)
        out = model.evaluate(model.nominal_theta())
        assert out.shape == (1,)
        assert math.isfinite(float(out[0]))
        assert list(ro_dir.iterdir()) == []
    finally:
        monkeypatch.chdir(tmp_path)
        ro_dir.chmod(0o755)


def test_m4_epanet_version_pdd_rejection_and_thread_safe_property() -> None:
    """M4: Reject epanet_version < 2.2 for PDD/PDA and expose thread_safe property."""
    wn = build_confounded_zone_network()
    params = roughness_groups_by_diameter(wn)
    spec = ObservationSpec.from_sensors(pressure_nodes=("J4",), timesteps_s=(0,))

    m22 = EpanetForwardModel(wn, params, spec, epanet_version=2.2)
    assert m22.thread_safe is True

    m20 = EpanetForwardModel(wn, params, spec, epanet_version=2.0)
    assert m20.thread_safe is False

    wn.options.hydraulic.demand_model = "PDD"
    with pytest.raises(ValueError, match="does not support pressure-driven demand"):
        EpanetForwardModel(wn, params, spec, epanet_version=2.0)


def test_m5_valve_gpv_rejection_negative_setting_and_type_units() -> None:
    """M5: Exclude/reject GPV valves, reject negative FCV/TCV/PBV settings, and emit exact units."""
    wn = wntr.network.WaterNetworkModel()
    wn.options.time.duration = 0
    wn.add_reservoir("R1", base_head=80.0)
    for idx, jid in enumerate(("J1", "J2", "J3", "J4", "J5", "J6")):
        wn.add_junction(jid, base_demand=0.005, elevation=20.0 - idx)
    wn.add_pipe("P1", "R1", "J1", length=200.0, diameter=0.25, roughness=110.0)
    wn.add_curve("HLOSS", "HEADLOSS", [(0.0, 0.0), (0.05, 10.0)])

    wn.add_valve("V_PRV", "J1", "J2", diameter=0.2, valve_type="PRV", initial_setting=35.0)
    wn.add_valve("V_FCV", "J2", "J3", diameter=0.2, valve_type="FCV", initial_setting=0.02)
    wn.add_valve("V_TCV", "J3", "J4", diameter=0.2, valve_type="TCV", initial_setting=2.0)
    wn.add_valve("V_PBV", "J4", "J5", diameter=0.2, valve_type="PBV", initial_setting=3.0)
    wn.add_valve("V_GPV", "J5", "J6", diameter=0.2, valve_type="GPV", initial_setting="HLOSS")

    groups = per_element_groups(wn, ParameterKind.VALVE_SETTING)
    by_name = {g.name: g for g in groups}
    assert set(by_name) == {"valve_V_PRV", "valve_V_FCV", "valve_V_TCV", "valve_V_PBV"}
    assert by_name["valve_V_PRV"].unit == "m"
    assert by_name["valve_V_FCV"].unit == "m^3/s"
    assert by_name["valve_V_TCV"].unit == "dimensionless (minor loss K)"
    assert by_name["valve_V_PBV"].unit == "m"
    assert by_name["valve_V_FCV"].bounds is not None and by_name["valve_V_FCV"].bounds[0] == 0.0
    assert by_name["valve_V_TCV"].bounds is not None and by_name["valve_V_TCV"].bounds[0] == 0.0
    assert by_name["valve_V_PBV"].bounds is not None and by_name["valve_V_PBV"].bounds[0] == 0.0

    with pytest.raises(ValueError, match="GPV"):
        per_element_groups(wn, ParameterKind.VALVE_SETTING, element_ids=["V_GPV"])

    spec = ObservationSpec.from_sensors(pressure_nodes=("J2", "J3"), timesteps_s=(0,))
    gpv_group = ParameterGroup(
        name="bad_gpv", kind=ParameterKind.VALVE_SETTING, element_ids=("V_GPV",), nominal=1.0
    )
    with pytest.raises(ValueError, match="GPV"):
        EpanetForwardModel(wn, [gpv_group], spec)

    fcv_model = EpanetForwardModel(wn, [by_name["valve_V_FCV"]], spec)
    with pytest.raises(SimulationError, match="must be >= 0"):
        fcv_model.evaluate(np.array([-0.001]))


def test_m6_non_half_emitter_exponent_exact_discharge() -> None:
    """M6: emitter_exponent=1.0 produces exact SI discharge Q = C * p^1.0 even under default GPM inpfile_units."""
    wn = wntr.network.WaterNetworkModel()
    wn.options.time.duration = 0
    wn.options.hydraulic.emitter_exponent = 1.0
    wn.options.hydraulic.inpfile_units = "GPM"
    wn.add_reservoir("R1", base_head=50.0)
    wn.add_junction("J1", base_demand=0.0, elevation=10.0)
    wn.add_pipe("P1", "R1", "J1", length=10.0, diameter=0.5, roughness=130.0)

    emitter_group = ParameterGroup(
        name="emit_J1",
        kind=ParameterKind.EMITTER_COEFF,
        element_ids=("J1",),
        nominal=1e-4,
        bounds=(0.0, 0.01),
        scale=1e-4,
    )
    spec = ObservationSpec.from_sensors(pressure_nodes=("J1",), flow_links=("P1",), timesteps_s=(0,))
    model = EpanetForwardModel(wn, [emitter_group], spec)
    y = model.evaluate(np.array([1e-4]))
    p_j1, q_p1 = float(y[0]), float(y[1])
    assert q_p1 == pytest.approx(1e-4 * (p_j1**1.0), rel=1e-4)


def test_m7_m8_m9_m10_cli_and_linearized_fixes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """M7, M8, M9, M10: Stratified UQ split, timestep inference, pump/valve flows, and scaled FOSM."""
    # M8: _infer_timesteps respects report_start, statistic, and max_steps cap
    wn_t = wntr.network.WaterNetworkModel()
    wn_t.options.time.duration = 100 * 3600
    wn_t.options.time.report_timestep = 3600
    wn_t.options.time.report_start = 10 * 3600
    wn_t.options.time.statistic = "NONE"
    ts_sub = _infer_timesteps(wn_t, max_steps=10)
    assert len(ts_sub) <= 10
    assert ts_sub[0] == 10 * 3600
    assert ts_sub[-1] == 100 * 3600

    wn_t.options.time.statistic = "MAXIMUM"
    assert _infer_timesteps(wn_t, max_steps=10) == (11 * 3600,)

    # M9: place-sensors accepts explicit flow:<pump_id> without rejecting non-pipe links
    wn_pump = wntr.network.WaterNetworkModel()
    wn_pump.options.time.duration = 2 * 3600
    wn_pump.options.time.hydraulic_timestep = 3600
    wn_pump.options.time.report_timestep = 3600
    wn_pump.add_reservoir("R1", base_head=20.0)
    wn_pump.add_junction("J1", base_demand=0.005, elevation=15.0)
    wn_pump.add_junction("J2", base_demand=0.008, elevation=15.0)
    wn_pump.add_curve("PUMP_CURVE", "HEAD", [(0.0, 50.0), (0.02, 40.0), (0.04, 20.0)])
    wn_pump.add_pump("PUMP1", "R1", "J1", pump_type="HEAD", pump_parameter="PUMP_CURVE")
    wn_pump.add_pipe("P1", "J1", "J2", length=400.0, diameter=0.20, roughness=100.0)
    pump_inp = tmp_path / "pump.inp"
    wntr.network.io.write_inpfile(wn_pump, str(pump_inp))

    rc = main(
        [
            "place-sensors",
            str(pump_inp),
            "--budget",
            "1",
            "--existing",
            "flow:PUMP1",
            "--format",
            "json",
        ]
    )
    assert rc == 0
    place_data = json.loads(capsys.readouterr().out)
    assert place_data["existing_sensors"][0]["sensor_id"] == "flow:PUMP1"

    # M7 & M1 CLI: mixed pressure+flow observed CSV uses stratified split + rejects bad CV
    inp_path = write_benchmark_inp(tmp_path / "zone.inp", network="confounded")
    rc_bad = main(["uq", str(inp_path), "--roughness-cv", "0"])
    assert rc_bad == 1
    capsys.readouterr()

    wn_z = build_confounded_zone_network()
    params_z = [*roughness_groups_by_diameter(wn_z), uniform_demand_group(wn_z)]
    spec_z = ObservationSpec.from_sensors(
        pressure_nodes=("J4",),
        flow_links=("P1",),
        timesteps_s=tuple(h * 3600 for h in range(0, 13)),
        noise_pressure_m=0.2,
        noise_flow_m3s=0.002,
    )
    y_nom = EpanetForwardModel(wn_z, params_z, spec_z).evaluate(np.array([100.0, 1.0]))
    obs_csv = tmp_path / "mixed_obs.csv"
    with obs_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["kind", "element_id", "timestep_s", "value"])
        for ch, val in zip(spec_z.channels, y_nom, strict=True):
            # Also exercise N1: uppercase kind in CSV
            writer.writerow([ch.kind.value.upper(), ch.element_id, ch.timestep_s, f"{val:.6f}"])

    rc_uq = main(
        [
            "uq",
            str(inp_path),
            "--samples",
            "10",
            "--sensors",
            "J4",
            "--flow-sensors",
            "P1",
            "--observed",
            str(obs_csv),
            "--format",
            "json",
        ]
    )
    assert rc_uq == 0
    uq_payload = json.loads(capsys.readouterr().out)
    assert "exchangeability_note" in uq_payload
    assert uq_payload["conformal_calibration"]["n_calibration"] == 12
    assert uq_payload["coverage_evaluation"]["n_points"] == 14

    # M10: propagate_linearized(..., param_cov_scaled=True) works for SEMI_RELATIVE & RELATIVE, rejects RAW
    a_mat = np.array([[2.0, -1.0], [0.5, 3.0]], dtype=np.float64)
    p_m10 = (
        ParameterGroup(name="a", kind=ParameterKind.ROUGHNESS, element_ids=("P1",), nominal=10.0),
        ParameterGroup(name="b", kind=ParameterKind.DEMAND_MULTIPLIER, element_ids=("J1",), nominal=2.0),
    )
    s_m10 = ObservationSpec.from_sensors(pressure_nodes=("J1", "J2"), timesteps_s=(0,))
    m_m10 = CallableForwardModel(lambda th: a_mat @ th, p_m10, s_m10)
    cov_rel = np.diag([0.04, 0.09])

    sens_semi = compute_jacobian(m_m10, scaling=ScalingMode.SEMI_RELATIVE)
    sens_rel = compute_jacobian(m_m10, scaling=ScalingMode.RELATIVE)
    sens_raw = compute_jacobian(m_m10, scaling=ScalingMode.RAW)

    f_semi = propagate_linearized(sens_semi, cov_rel, param_cov_scaled=True)
    f_rel = propagate_linearized(sens_rel, cov_rel, param_cov_scaled=True)
    np.testing.assert_allclose(f_semi.covariance, f_rel.covariance, rtol=1e-12, atol=1e-12)
    with pytest.raises(ValueError, match="RAW scaling"):
        propagate_linearized(sens_raw, cov_rel, param_cov_scaled=True)


def test_minor_and_nit_validations(tmp_path: Path) -> None:
    """m1-m8 & N1-N4: Edge-case input validation, bounds intersection, NaN rejection, and JSON safety."""
    # m1: evaluate_coverage rejects NaN in lower/upper, allows +/-inf
    with pytest.raises(ValueError, match="NaN"):
        evaluate_coverage([1.0, 2.0], [0.0, float("nan")], [2.0, 3.0])
    rep_inf = evaluate_coverage([1.0, 2.0], [-math.inf, 0.0], [math.inf, 3.0])
    assert rep_inf.empirical_coverage == 1.0

    # m2: PriorSpec strips name, checks support overlap, intersects bounds, MC rejects < 2 succeeded
    ps = PriorSpec.normal("  alpha  ", mean=1.0, std=0.2, bounds=(0.5, 2.0))
    assert ps.parameter_name == "alpha"
    with pytest.raises(ValueError, match="empty overlap"):
        PriorSpec.uniform("u", low=1.0, high=2.0, bounds=(3.0, 4.0))
    with pytest.raises(ValueError, match="does not overlap"):
        PriorSpec.lognormal("ln", mean=1.0, std=0.2, bounds=(-2.0, 0.0))

    rng = np.random.default_rng(1)
    draws = ps.sample(rng, 200, fallback_bounds=(0.8, 1.2))
    assert np.all((draws >= 0.8) & (draws <= 1.2))
    with pytest.raises(ValueError, match="empty intersection"):
        ps.sample(rng, 10, fallback_bounds=(3.0, 4.0))

    # MC with only 1 succeeding sample raises SimulationError
    one_param = (
        ParameterGroup(name="x", kind=ParameterKind.DEMAND_MULTIPLIER, element_ids=("J1",), nominal=1.0),
    )
    one_spec = ObservationSpec.from_sensors(pressure_nodes=("J1",), timesteps_s=(0,))
    counter = {"n": 0}

    def almost_always_fail(th: np.ndarray) -> np.ndarray:
        counter["n"] += 1
        if counter["n"] > 1:
            raise SimulationError("fail")
        return np.array([10.0])

    with pytest.raises(SimulationError, match="need at least 2"):
        propagate_monte_carlo(
            CallableForwardModel(almost_always_fail, one_param, one_spec),
            [PriorSpec.uniform("x", low=0.5, high=1.5)],
            n_samples=5,
            seed=1,
        )

    # m3 & m4: Overlapping non-demand element_ids and duplicate ObservationSpec channels rejected
    wn = build_confounded_zone_network()
    g1 = ParameterGroup(name="r1", kind=ParameterKind.ROUGHNESS, element_ids=("P1", "P2"), nominal=100.0)
    g2 = ParameterGroup(name="r2", kind=ParameterKind.ROUGHNESS, element_ids=("P2", "P3"), nominal=100.0)
    with pytest.raises(ValueError, match="Overlapping roughness element 'P2'"):
        EpanetForwardModel(wn, [g1, g2], ObservationSpec.from_sensors(pressure_nodes=("J4",)))

    ch = ObservationChannel(kind=ObservationKind.PRESSURE, element_id="J4", timestep_s=0, noise_std=0.2)
    with pytest.raises(ValueError, match="Duplicate observation channel"):
        ObservationSpec(channels=(ch, ch))

    # m7 & m8: _expand_bounds_for_nominal for tiny positive nominal & sub-mm diameter_bins uniqueness
    lo, hi = _expand_bounds_for_nominal((1e-6, 0.05), 1e-11)
    assert lo < 1e-11 < hi
    wn_sub = wntr.network.WaterNetworkModel()
    wn_sub.add_junction("J1")
    wn_sub.add_junction("J2")
    wn_sub.add_junction("J3")
    wn_sub.add_pipe("P1", "J1", "J2", length=10.0, diameter=0.1002, roughness=100.0)
    wn_sub.add_pipe("P2", "J2", "J3", length=10.0, diameter=0.1006, roughness=100.0)
    sub_groups = roughness_groups_by_diameter(wn_sub, diameter_bins=(0.100, 0.1004, 0.101))
    assert len({g.name for g in sub_groups}) == 2

    # N1: _read_observed_csv rejects unknown sensor and duplicate rows
    spec_csv = ObservationSpec.from_sensors(pressure_nodes=("J4",), timesteps_s=(0, 3600))
    bad_dup = tmp_path / "dup.csv"
    bad_dup.write_text("sensor_id,timestep_s,value\npressure:J4,0,30.0\npressure:J4,0,30.1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate observation"):
        _read_observed_csv(bad_dup, spec_csv)

    bad_unk = tmp_path / "unk.csv"
    bad_unk.write_text("kind,element_id,timestep_s,value\npressure,UNKNOWN,0,30.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown sensor"):
        _read_observed_csv(bad_unk, spec_csv)

    # N3 & N4: ConformalCalibration.to_dict handles -inf/nan; upfront executor validation even at n_workers=1
    cc_nan = ConformalCalibration(
        alpha=0.1,
        target_coverage=0.9,
        method="split",
        quantile=float("-inf"),
        n_calibration=1,
        scale_floor=1e-6,
        scores=np.array([1.0]),
    )
    assert cc_nan.to_dict(json_safe=True)["quantile"] == "-Infinity"

    with pytest.raises(ValueError, match="Unsupported executor"):
        compute_jacobian(
            CallableForwardModel(lambda th: np.array([th[0]]), one_param, one_spec),
            n_workers=1,
            executor="invalid",  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="Unsupported executor"):
        propagate_monte_carlo(
            CallableForwardModel(lambda th: np.array([th[0]]), one_param, one_spec),
            [PriorSpec.uniform("x", low=0.5, high=1.5)],
            n_samples=4,
            n_workers=1,
            executor="invalid",  # type: ignore[arg-type]
        )
