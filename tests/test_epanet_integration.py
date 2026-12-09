"""Real EPANET 2.2 / WNTR integration tests across all four pillars."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

from epanet_ident import (
    DifferenceScheme,
    EpanetForwardModel,
    ObservationSpec,
    OptimalityCriterion,
    ParameterGroup,
    ParameterKind,
    PriorSpec,
    ScalingMode,
    analyze_identifiability,
    build_confounded_zone_network,
    build_looped_benchmark_network,
    calibrate_conformal,
    compute_jacobian,
    default_benchmark_parameters,
    default_benchmark_timesteps,
    evaluate_coverage,
    optimize_sensor_placement,
    per_element_groups,
    propagate_linearized,
    propagate_monte_carlo,
    roughness_groups_by_diameter,
    uniform_demand_group,
)
from epanet_ident.sensors import _objective_value


def test_epanet_central_vs_forward_jacobian_and_no_stray_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    wn = build_confounded_zone_network()
    params = [*roughness_groups_by_diameter(wn), uniform_demand_group(wn)]
    spec = ObservationSpec.from_sensors(
        pressure_nodes=("J2", "J4"),
        flow_links=("P1",),
        timesteps_s=(0, 4 * 3600, 8 * 3600),
        noise_pressure_m=0.15,
        noise_flow_m3s=0.001,
    )
    model = EpanetForwardModel(wn, params, spec)

    sens_central = compute_jacobian(
        model,
        scheme=DifferenceScheme.CENTRAL,
        scaling=ScalingMode.SEMI_RELATIVE,
        rel_step=1e-3,
    )
    sens_forward = compute_jacobian(
        model,
        scheme=DifferenceScheme.FORWARD,
        scaling=ScalingMode.SEMI_RELATIVE,
        rel_step=1e-3,
    )
    sens_parallel = compute_jacobian(
        model,
        scheme=DifferenceScheme.CENTRAL,
        scaling=ScalingMode.SEMI_RELATIVE,
        rel_step=1e-3,
        n_workers=2,
    )

    np.testing.assert_allclose(
        sens_central.jacobian, sens_forward.jacobian, rtol=2e-2, atol=1e-3
    )
    np.testing.assert_allclose(
        sens_central.jacobian, sens_parallel.jacobian, rtol=1e-12, atol=1e-12
    )
    # Zero stray .inp/.rpt/.bin files created in working directory
    assert list(tmp_path.iterdir()) == []


def test_roughness_vs_demand_confounding_and_flow_meter_resolution() -> None:
    """In a pressure-only zone, H-W headloss ~ (Q/C)^1.852 makes C and Q collinear."""
    wn = build_confounded_zone_network()
    params = [*roughness_groups_by_diameter(wn), uniform_demand_group(wn)]
    spec = ObservationSpec.from_sensors(
        pressure_nodes=("J4",),
        flow_links=("P1",),
        timesteps_s=tuple(h * 3600 for h in range(0, 13, 2)),
        noise_pressure_m=0.15,
        noise_flow_m3s=0.001,
    )
    model = EpanetForwardModel(wn, params, spec)
    full_sens = compute_jacobian(model, scaling=ScalingMode.SEMI_RELATIVE)

    # Pressure-only: roughness and demand must be strongly confounded!
    p_only_report = analyze_identifiability(
        full_sens.subset_sensors(["pressure:J4"]), gamma_max=15.0
    )
    assert p_only_report.full_set_collinearity > 50.0
    assert p_only_report.pairwise_collinearity[0].confounded is True
    assert p_only_report.pairwise_collinearity[0].cosine_similarity < -0.99
    assert len(p_only_report.largest_identifiable_subset.parameter_names) == 1

    # Adding the inlet flow meter breaks the collinearity below gamma_max=15!
    both_report = analyze_identifiability(full_sens, gamma_max=15.0)
    assert both_report.full_set_collinearity < 15.0
    assert len(both_report.largest_identifiable_subset.parameter_names) == 2
    assert both_report.condition_number < p_only_report.condition_number * 0.1
    assert both_report.parameter_diagnostics[0].cramer_rao_std_raw < 1.0


def test_looped_network_sensor_placement_beats_random_and_reduces_uncertainty() -> None:
    wn = build_looped_benchmark_network()
    params = default_benchmark_parameters(wn)
    timesteps = default_benchmark_timesteps(step_hours=3)

    spec = ObservationSpec.from_sensors(
        pressure_nodes=sorted(wn.junction_name_list),
        flow_links=("P1", "P4", "P16"),
        timesteps_s=timesteps,
        noise_pressure_m=0.15,
        noise_flow_m3s=0.001,
    )
    model = EpanetForwardModel(wn, params, spec)
    sens = compute_jacobian(model, scaling=ScalingMode.SEMI_RELATIVE, n_workers=2)

    # Sparse baseline at pressure:J12
    sparse = analyze_identifiability(sens.subset_sensors(["pressure:J12"]), gamma_max=15.0)
    assert sparse.full_set_collinearity > 15.0
    assert len(sparse.largest_identifiable_subset.parameter_names) < len(params)

    # D, A, E optimal placement adding 3 sensors
    d_place = optimize_sensor_placement(
        sens,
        budget=3,
        criterion=OptimalityCriterion.D_OPTIMAL,
        existing_sensors=["pressure:J12"],
    )
    a_place = optimize_sensor_placement(
        sens,
        budget=3,
        criterion=OptimalityCriterion.A_OPTIMAL,
        existing_sensors=["pressure:J12"],
    )
    e_place = optimize_sensor_placement(
        sens,
        budget=3,
        criterion=OptimalityCriterion.E_OPTIMAL,
        existing_sensors=["pressure:J12"],
    )

    assert d_place.final_identifiability is not None
    assert a_place.final_identifiability is not None
    assert e_place.final_identifiability is not None

    # Every optimality criterion reduces full-set collinearity and max Cramer-Rao std sharply
    for placed in (d_place, a_place, e_place):
        assert placed.trajectory[-1].collinearity_all < sparse.full_set_collinearity
        assert placed.trajectory[-1].max_cramer_rao_std < placed.trajectory[0].max_cramer_rao_std

    assert d_place.final_identifiability.full_set_collinearity <= 15.0
    assert len(d_place.final_identifiability.largest_identifiable_subset.parameter_names) == len(params)

    # Compare D-optimal objective against 30 random 3-sensor placements
    rng = np.random.default_rng(123)
    row_map = sens.observation_spec.sensor_row_indices()
    blocks = {
        sid: sens.whitened_jacobian[rows, :].T @ sens.whitened_jacobian[rows, :]
        for sid, rows in row_map.items()
    }
    candidates = [sid for sid in sens.observation_spec.sensor_ids() if sid != "pressure:J12"]
    d_opt_val = d_place.trajectory[-1].objective_value
    random_vals = []
    for _ in range(30):
        picked = rng.choice(candidates, size=3, replace=False)
        fim_rand = blocks["pressure:J12"].copy()
        for sid in picked:
            fim_rand = fim_rand + blocks[str(sid)]
        random_vals.append(_objective_value(fim_rand, OptimalityCriterion.D_OPTIMAL, 1e-9))

    assert d_opt_val >= float(np.median(random_vals))
    assert d_opt_val >= float(np.max(random_vals)) - 1e-6


def test_monte_carlo_conformal_coverage_and_seeded_defect_detection() -> None:
    wn = build_looped_benchmark_network()
    params = default_benchmark_parameters(wn)
    timesteps = default_benchmark_timesteps(step_hours=3)
    spec = ObservationSpec.from_sensors(
        pressure_nodes=("J3", "J9", "J12"),
        flow_links=("P1",),
        timesteps_s=timesteps,
        noise_pressure_m=0.15,
        noise_flow_m3s=0.001,
    )
    model = EpanetForwardModel(wn, params, spec)
    nominal = model.nominal_theta()

    priors = [
        PriorSpec.lognormal(
            p.name,
            mean=float(nom),
            std=float(nom) * (0.06 if p.kind == ParameterKind.ROUGHNESS else 0.08),
            bounds=p.bounds,
        )
        for p, nom in zip(params, nominal, strict=True)
    ]
    ensemble = propagate_monte_carlo(model, priors, n_samples=24, seed=42, alpha=0.10, n_workers=2)
    assert ensemble.failed_samples == 0
    assert ensemble.samples.shape == (24, spec.n_observations)

    # Also verify linearized FOSM matches MC scale in the right ballpark
    sens = compute_jacobian(model, scaling=ScalingMode.SEMI_RELATIVE)
    prior_cov = np.diag([float(p.std or 1.0) ** 2 for p in priors])
    fosm = propagate_linearized(sens, prior_cov, alpha=0.10, include_obs_noise=False)
    assert float(np.corrcoef(fosm.std, ensemble.std)[0, 1]) > 0.90

    # Generate exchangeable calibration and held-out noisy observations
    rng = np.random.default_rng(777)
    noise_vec = spec.noise_std_vector()
    local_scale = np.sqrt(ensemble.std**2 + noise_vec**2)

    cal_obs = []
    test_obs = []
    for idx in range(10):
        th_true = np.asarray(
            [priors[j].sample(rng, 1, fallback_bounds=params[j].bounds)[0] for j in range(len(params))],
            dtype=np.float64,
        )
        y_obs = model.evaluate(th_true) + rng.normal(0.0, noise_vec)
        if idx < 5:
            cal_obs.append(y_obs)
        else:
            test_obs.append(y_obs)

    cal = calibrate_conformal(
        np.concatenate(cal_obs),
        np.tile(ensemble.mean, 5),
        alpha=0.10,
        scale_cal=np.tile(local_scale, 5),
    )
    lo, hi = cal.predict_interval(np.tile(ensemble.mean, 5), scale=np.tile(local_scale, 5))
    nominal_cov = evaluate_coverage(np.concatenate(test_obs), lo, hi, alpha=0.10)
    assert nominal_cov.empirical_coverage >= 0.80

    # Seeded defect: close pipe P4 -> strong out-of-band residual spike
    wn_defect = copy.deepcopy(wn)
    wn_defect.get_link("P4").initial_status = "Closed"
    defect_model = EpanetForwardModel(wn_defect, params, spec)
    y_defect = defect_model.evaluate(nominal) + rng.normal(0.0, noise_vec)
    def_lo, def_hi = cal.predict_interval(ensemble.mean, scale=local_scale)
    defect_cov = evaluate_coverage(y_defect, def_lo, def_hi, alpha=0.10)

    assert defect_cov.n_anomalies >= 10
    assert defect_cov.empirical_coverage < nominal_cov.empirical_coverage - 0.30
    assert defect_cov.max_normalized_residual > 2.0


def test_emitter_and_valve_parameters_through_epanet() -> None:
    wn = build_confounded_zone_network()
    # Add a downstream PRV valve set at 20 m (active across all demand hours)
    wn.add_junction("J5", base_demand=0.005, demand_pattern="pat_zone", elevation=12.0)
    wn.add_valve("V1", "J4", "J5", diameter=0.15, valve_type="PRV", initial_setting=20.0)

    emit_params = per_element_groups(wn, ParameterKind.EMITTER_COEFF, element_ids=["J3"])
    valve_params = [
        ParameterGroup(
            name="valve_V1",
            kind=ParameterKind.VALVE_SETTING,
            element_ids=("V1",),
            nominal=20.0,
            bounds=(10.0, 40.0),
        )
    ]
    spec = ObservationSpec.from_sensors(
        pressure_nodes=("J3", "J5"),
        flow_links=("P1",),
        timesteps_s=(0, 4 * 3600),
    )
    model = EpanetForwardModel(wn, [*emit_params, *valve_params], spec)
    sens = compute_jacobian(model, scheme=DifferenceScheme.CENTRAL, scaling=ScalingMode.SEMI_RELATIVE)

    # Emitter starts at lower bound 0.0 -> forward difference; valve is interior -> central
    assert sens.effective_schemes == ("forward", "central")
    # Increasing emitter leakage increases inlet flow P1 and drops J3 pressure
    flow_rows = spec.sensor_row_indices()["flow:P1"]
    j3_rows = spec.sensor_row_indices()["pressure:J3"]
    j5_rows = spec.sensor_row_indices()["pressure:J5"]
    assert np.all(sens.raw_jacobian[flow_rows, 0] > 0.0)
    assert np.all(sens.raw_jacobian[j3_rows, 0] < 0.0)
    # Increasing active PRV setting raises downstream J5 pressure ~1:1
    np.testing.assert_allclose(sens.raw_jacobian[j5_rows, 1], np.ones(len(j5_rows)), atol=0.05)
