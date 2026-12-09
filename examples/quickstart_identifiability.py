"""End-to-end quickstart demonstrating all four pillars of epanet-ident.

Runs purely on a self-contained synthetic 2-loop, 12-junction, 16-pipe 24-hour
EPS water distribution network using real EPANET 2.2 via WNTR.
"""

from __future__ import annotations

import copy

import numpy as np

from epanet_ident import (
    DifferenceScheme,
    EpanetForwardModel,
    ObservationSpec,
    OptimalityCriterion,
    ParameterKind,
    PriorSpec,
    ScalingMode,
    analyze_identifiability,
    build_looped_benchmark_network,
    calibrate_conformal,
    compute_jacobian,
    default_benchmark_parameters,
    default_benchmark_timesteps,
    evaluate_coverage,
    optimize_sensor_placement,
    propagate_linearized,
    propagate_monte_carlo,
)


def main() -> None:
    # 1. Build a self-contained 2-loop 24h EPS water network (SI units)
    wn = build_looped_benchmark_network()
    params = default_benchmark_parameters(wn)
    timesteps = default_benchmark_timesteps(step_hours=2)

    candidate_spec = ObservationSpec.from_sensors(
        pressure_nodes=sorted(wn.junction_name_list),
        flow_links=("P1", "P4", "P16"),
        timesteps_s=timesteps,
        noise_pressure_m=0.15,
        noise_flow_m3s=0.001,
    )
    model = EpanetForwardModel(wn, params, candidate_spec)

    # 2. Compute central finite-difference semi-relative sensitivity Jacobian
    sens = compute_jacobian(
        model,
        scheme=DifferenceScheme.CENTRAL,
        scaling=ScalingMode.SEMI_RELATIVE,
        n_workers=2,
    )
    print(f"Computed Jacobian {sens.jacobian.shape} in {sens.n_evaluations} EPANET 2.2 runs.")
    print("Top parameter sensitivities (delta_msqr):")
    for name, score in sens.msqr_ranking():
        print(f"  {name:<22} delta_msqr={score:.2f}")

    # 3. Diagnose sparse 1-sensor baseline (pressure:J12 only)
    sparse_report = analyze_identifiability(sens.subset_sensors(["pressure:J12"]), gamma_max=15.0)
    print("\n" + sparse_report.to_text())

    # 4. Optimize +3 calibration sensors via D-optimality
    placement = optimize_sensor_placement(
        sens,
        budget=3,
        criterion=OptimalityCriterion.D_OPTIMAL,
        existing_sensors=["pressure:J12"],
        gamma_max=15.0,
    )
    print("\n" + placement.to_text())

    # 5. Linearized FOSM + Monte Carlo ensemble + locally-scaled conformal bands
    deployed = [
        *[s.sensor_id for s in placement.existing_sensors],
        *[s.sensor_id for s in placement.selected_sensors],
    ]
    deployed_spec, _ = candidate_spec.subset_sensors(deployed)
    deployed_model = EpanetForwardModel(wn, params, deployed_spec)
    deployed_sens = sens.subset_sensors(deployed)

    nominal = deployed_model.nominal_theta()
    prior_stds = np.asarray(
        [
            float(nom) * (0.06 if p.kind == ParameterKind.ROUGHNESS else 0.08)
            for p, nom in zip(params, nominal, strict=True)
        ],
        dtype=np.float64,
    )
    fosm = propagate_linearized(
        deployed_sens,
        np.diag(prior_stds**2),
        alpha=0.10,
        include_obs_noise=True,
    )

    priors = [
        PriorSpec.lognormal(
            p.name,
            mean=float(nom),
            std=float(std),
            bounds=p.bounds,
        )
        for p, nom, std in zip(params, nominal, prior_stds, strict=True)
    ]
    ensemble = propagate_monte_carlo(
        deployed_model,
        priors,
        n_samples=30,
        seed=42,
        alpha=0.10,
        n_workers=2,
    )
    print(
        f"\nFOSM mean std={float(np.mean(fosm.std)):.4f} | "
        f"MC ensemble mean std={float(np.mean(ensemble.std)):.4f} "
        f"({ensemble.n_succeeded}/{ensemble.n_requested} succeeded)"
    )

    # Calibrate locally-scaled conformal bands against 12 independent synthetic SCADA episodes
    rng = np.random.default_rng(142)
    noise_vec = deployed_spec.noise_std_vector()
    local_scale = np.sqrt(ensemble.std**2 + noise_vec**2)

    n_cal_runs = 12
    n_test_runs = 12
    cal_y: list[np.ndarray] = []
    test_y: list[np.ndarray] = []
    for idx in range(n_cal_runs + n_test_runs):
        theta_draw = np.asarray(
            [priors[j].sample(rng, 1, fallback_bounds=params[j].bounds)[0] for j in range(len(params))],
            dtype=np.float64,
        )
        obs = deployed_model.evaluate(theta_draw) + rng.normal(0.0, noise_vec)
        if idx < n_cal_runs:
            cal_y.append(obs)
        else:
            test_y.append(obs)

    conformal = calibrate_conformal(
        np.concatenate(cal_y),
        np.tile(ensemble.mean, n_cal_runs),
        alpha=0.10,
        scale_cal=np.tile(local_scale, n_cal_runs),
    )
    lo, hi = conformal.predict_interval(
        np.tile(ensemble.mean, n_test_runs), scale=np.tile(local_scale, n_test_runs)
    )
    nominal_cov = evaluate_coverage(np.concatenate(test_y), lo, hi, alpha=0.10)
    print("\nNominal held-out conformal coverage:")
    print(nominal_cov.to_text())

    # Seeded defect: close interior pipe P4 and verify out-of-band anomaly detection
    wn_defect = copy.deepcopy(wn)
    wn_defect.get_link("P4").initial_status = "Closed"
    defect_model = EpanetForwardModel(wn_defect, params, deployed_spec)
    y_defect = defect_model.evaluate(nominal) + rng.normal(0.0, noise_vec)
    def_lo, def_hi = conformal.predict_interval(ensemble.mean, scale=local_scale)
    defect_cov = evaluate_coverage(y_defect, def_lo, def_hi, alpha=0.10)
    print("\nSeeded pipe-closure defect (P4 closed):")
    print(defect_cov.to_text())


if __name__ == "__main__":
    main()
