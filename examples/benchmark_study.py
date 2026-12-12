"""Publication-grade reproducible benchmark suite for epanet-ident.

Supports two execution modes:
1. ``--mode synthetic`` (default, 100% self-contained and offline reproducible):
   - 20-trial nonlinear calibration parameter recovery comparing 1-sensor baseline,
     +3 random sensors, +3 D-optimal sensors, and +3 A-optimal sensors on the
     2-loop 24h EPS benchmark network using ``scipy.optimize.least_squares``.
   - Uncertainty calibration comparison (uncalibrated FOSM, raw Monte Carlo
     quantiles, split-conformal, and locally-scaled conformal) across 12
     calibration episodes, 12 held-out nominal test episodes, and two seeded
     hydraulic defects (closed interior pipe ``P4`` and hidden leak emitter on ``J7``).

2. ``--mode ltown --ltown-dir /path/to/battledim``:
   - Real-world L-Town / BattLeDIM (CC BY 4.0) benchmark runner.
   - Download the dataset externally from Zenodo DOI ``10.5281/zenodo.4017659``
     (contains ``L-TOWN.inp``, ``2018_SCADA_Pressures.csv``,
     ``2018_SCADA_Flows.csv``, ``2019_SCADA_Pressures.csv``,
     ``2019_SCADA_Flows.csv``; never bundled in this repository).
"""

from __future__ import annotations

import argparse
import copy
import csv
import math
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares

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
    roughness_groups_by_diameter,
    uniform_demand_group,
)
from epanet_ident.reports import to_json_string


def _recover_parameters_nls(
    model: EpanetForwardModel,
    y_obs: NDArray[np.float64],
    *,
    diff_step: float = 5e-3,
    max_nfev: int = 30,
) -> NDArray[np.float64]:
    """Recover calibration parameters by noise-weighted nonlinear least squares."""
    theta0 = model.nominal_theta()
    noise = model.observation_spec.noise_std_vector()
    lo_z = np.empty_like(theta0)
    hi_z = np.empty_like(theta0)
    for j, param in enumerate(model.parameters):
        if param.bounds is not None:
            lo_z[j] = param.bounds[0] / theta0[j]
            hi_z[j] = param.bounds[1] / theta0[j]
        else:
            lo_z[j] = 0.2
            hi_z[j] = 3.0

    def _residuals(z: NDArray[np.float64]) -> NDArray[np.float64]:
        theta = z * theta0
        y_pred = model.evaluate(theta)
        return (y_pred - y_obs) / noise

    sol = least_squares(
        _residuals,
        x0=np.ones_like(theta0),
        bounds=(lo_z, hi_z),
        diff_step=diff_step,
        ftol=1e-6,
        xtol=1e-6,
        gtol=1e-6,
        max_nfev=max_nfev,
    )
    return np.asarray(sol.x * theta0, dtype=np.float64)


def _rel_rmse(theta_hat: NDArray[np.float64], theta_true: NDArray[np.float64]) -> float:
    rel_err = (theta_hat - theta_true) / theta_true
    return float(np.sqrt(np.mean(rel_err**2)))


def run_synthetic_benchmark(
    *,
    trials: int = 20,
    seed: int = 42,
    n_workers: int = 1,
    n_mc_samples: int = 40,
    n_cal_episodes: int = 20,
    n_test_episodes: int = 20,
) -> dict[str, Any]:
    """Run the complete offline synthetic calibration recovery & UQ benchmark."""
    t_start = time.perf_counter()
    wn = build_looped_benchmark_network()
    params = default_benchmark_parameters(wn)
    timesteps = default_benchmark_timesteps(step_hours=3)

    all_pressure_nodes = sorted(wn.junction_name_list)
    candidate_flows = ("P1", "P4", "P16")
    full_spec = ObservationSpec.from_sensors(
        pressure_nodes=all_pressure_nodes,
        flow_links=candidate_flows,
        timesteps_s=timesteps,
        noise_pressure_m=0.15,
        noise_flow_m3s=0.001,
    )
    full_model = EpanetForwardModel(wn, params, full_spec)
    full_sens = compute_jacobian(
        full_model,
        scheme=DifferenceScheme.CENTRAL,
        scaling=ScalingMode.SEMI_RELATIVE,
        n_workers=n_workers,
    )

    existing = ["pressure:J12"]
    d_place = optimize_sensor_placement(
        full_sens,
        budget=3,
        criterion=OptimalityCriterion.D_OPTIMAL,
        existing_sensors=existing,
        gamma_max=15.0,
    )
    a_place = optimize_sensor_placement(
        full_sens,
        budget=3,
        criterion=OptimalityCriterion.A_OPTIMAL,
        existing_sensors=existing,
        gamma_max=15.0,
    )

    d_sensors = [*existing, *(s.sensor_id for s in d_place.selected_sensors)]
    a_sensors = [*existing, *(s.sensor_id for s in a_place.selected_sensors)]
    pool_remaining = [sid for sid in full_spec.sensor_ids() if sid not in set(existing)]

    # Precompute static models and identifiability diagnostics for fixed designs
    fixed_designs: dict[str, list[str]] = {
        "baseline_1_sensor": existing,
        "d_optimal_plus_3": d_sensors,
        "a_optimal_plus_3": a_sensors,
    }
    fixed_models: dict[str, tuple[EpanetForwardModel, list[int]]] = {}
    design_ident: dict[str, dict[str, Any]] = {}
    for label, sids in fixed_designs.items():
        sub_spec, rows = full_spec.subset_sensors(sids)
        fixed_models[label] = (EpanetForwardModel(wn, params, sub_spec), rows)
        rep = analyze_identifiability(full_sens.subset_sensors(sids), gamma_max=15.0)
        design_ident[label] = {
            "sensors": sids,
            "brun_gamma": rep.full_set_collinearity,
            "condition_number": rep.condition_number,
            "identifiable_count": len(rep.largest_identifiable_subset.parameter_names),
            "max_cramer_rao_rel": float(max(d.cramer_rao_std for d in rep.parameter_diagnostics)),
        }

    # Part A: Multi-trial nonlinear calibration parameter recovery
    rng = np.random.default_rng(seed)
    theta0 = full_model.nominal_theta()
    full_noise = full_spec.noise_std_vector()

    rmse_records: dict[str, list[float]] = {
        "baseline_1_sensor": [],
        "random_plus_3": [],
        "d_optimal_plus_3": [],
        "a_optimal_plus_3": [],
    }
    random_gammas: list[float] = []

    for _ in range(trials):
        pert = rng.uniform(-0.15, 0.15, size=theta0.shape)
        theta_true = theta0 * (1.0 + pert)
        for j, param in enumerate(params):
            if param.bounds is not None:
                theta_true[j] = float(np.clip(theta_true[j], param.bounds[0], param.bounds[1]))

        y_obs_full = full_model.evaluate(theta_true) + rng.normal(0.0, full_noise)

        for label, (sub_model, rows) in fixed_models.items():
            y_sub = y_obs_full[np.asarray(rows, dtype=np.intp)]
            theta_hat = _recover_parameters_nls(sub_model, y_sub, diff_step=5e-3)
            rmse_records[label].append(_rel_rmse(theta_hat, theta_true))

        rand_add = [str(s) for s in rng.choice(pool_remaining, size=3, replace=False)]
        rand_sids = [*existing, *rand_add]
        rand_rep = analyze_identifiability(full_sens.subset_sensors(rand_sids), gamma_max=15.0)
        random_gammas.append(rand_rep.full_set_collinearity)
        rand_spec, rand_rows = full_spec.subset_sensors(rand_sids)
        rand_model = EpanetForwardModel(wn, params, rand_spec)
        theta_hat_rand = _recover_parameters_nls(
            rand_model, y_obs_full[np.asarray(rand_rows, dtype=np.intp)], diff_step=5e-3
        )
        rmse_records["random_plus_3"].append(_rel_rmse(theta_hat_rand, theta_true))

    recovery_summary: dict[str, dict[str, Any]] = {}
    for label in ("baseline_1_sensor", "random_plus_3", "d_optimal_plus_3", "a_optimal_plus_3"):
        arr = np.asarray(rmse_records[label], dtype=np.float64)
        meta = (
            design_ident[label]
            if label in design_ident
            else {
                "sensors": ["pressure:J12", "<3 random per trial>"],
                "brun_gamma": float(np.median(random_gammas)),
                "condition_number": math.nan,
                "identifiable_count": None,
                "max_cramer_rao_rel": math.nan,
            }
        )
        recovery_summary[label] = {
            **meta,
            "trials": trials,
            "mean_rel_rmse": float(np.mean(arr)),
            "median_rel_rmse": float(np.median(arr)),
            "p90_rel_rmse": float(np.quantile(arr, 0.90)),
            "max_rel_rmse": float(np.max(arr)),
        }

    # Part B: Uncertainty calibration & dual seeded-defect detection on D-optimal 4-sensor network
    deployed_model, _ = fixed_models["d_optimal_plus_3"]
    deployed_spec = deployed_model.observation_spec
    deployed_sens = full_sens.subset_sensors(d_sensors)
    noise_dep = deployed_spec.noise_std_vector()

    prior_stds = np.asarray(
        [
            float(nom) * (0.06 if p.kind == ParameterKind.ROUGHNESS else 0.08)
            for p, nom in zip(params, theta0, strict=True)
        ],
        dtype=np.float64,
    )
    priors = [
        PriorSpec.lognormal(p.name, mean=float(nom), std=float(sd), bounds=p.bounds)
        for p, nom, sd in zip(params, theta0, prior_stds, strict=True)
    ]

    alpha = 0.10
    fosm = propagate_linearized(
        deployed_sens,
        np.diag(prior_stds**2),
        alpha=alpha,
        include_obs_noise=True,
    )
    mc = propagate_monte_carlo(
        deployed_model,
        priors,
        n_samples=n_mc_samples,
        seed=seed,
        alpha=alpha,
        n_workers=n_workers,
    )

    uq_rng = np.random.default_rng(seed + 500)
    cal_y_list: list[NDArray[np.float64]] = []
    test_y_list: list[NDArray[np.float64]] = []
    for ep in range(n_cal_episodes + n_test_episodes):
        th_ep = np.asarray(
            [priors[j].sample(uq_rng, 1, fallback_bounds=params[j].bounds)[0] for j in range(len(params))],
            dtype=np.float64,
        )
        y_ep = deployed_model.evaluate(th_ep) + uq_rng.normal(0.0, noise_dep)
        if ep < n_cal_episodes:
            cal_y_list.append(y_ep)
        else:
            test_y_list.append(y_ep)

    y_cal = np.concatenate(cal_y_list)
    y_test = np.concatenate(test_y_list)
    y_hat_cal = np.tile(mc.mean, n_cal_episodes)
    y_hat_test = np.tile(mc.mean, n_test_episodes)
    local_scale_single = np.sqrt(mc.std**2 + noise_dep**2)
    scale_cal = np.tile(local_scale_single, n_cal_episodes)
    scale_test = np.tile(local_scale_single, n_test_episodes)

    split_cal = calibrate_conformal(y_cal, y_hat_cal, alpha=alpha)
    local_cal = calibrate_conformal(y_cal, y_hat_cal, alpha=alpha, scale_cal=scale_cal)

    # Defect 1: Closed interior pipe P4
    wn_closed = copy.deepcopy(wn)
    wn_closed.get_link("P4").initial_status = "Closed"
    y_def_closed = EpanetForwardModel(wn_closed, params, deployed_spec).evaluate(theta0) + uq_rng.normal(
        0.0, noise_dep
    )

    # Defect 2: Hidden burst leak emitter on J7 (C_emit = 5e-3 m^3/(s*m^0.5), ~13-24 L/s burst)
    wn_leak = copy.deepcopy(wn)
    wn_leak.get_node("J7").emitter_coefficient = 5e-3
    y_def_leak = EpanetForwardModel(wn_leak, params, deployed_spec).evaluate(theta0) + uq_rng.normal(
        0.0, noise_dep
    )

    def _single_intervals(method_name: str) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        if method_name == "fosm_uncalibrated":
            return fosm.lower, fosm.upper
        if method_name == "mc_raw_quantiles":
            return mc.lower, mc.upper
        if method_name == "split_conformal":
            return split_cal.predict_interval(mc.mean)
        return local_cal.predict_interval(mc.mean, scale=local_scale_single)

    uq_comparison: dict[str, dict[str, Any]] = {}
    for method_name in (
        "fosm_uncalibrated",
        "mc_raw_quantiles",
        "split_conformal",
        "locally_scaled_conformal",
    ):
        lo_1, hi_1 = _single_intervals(method_name)
        lo_test = np.tile(lo_1, n_test_episodes)
        hi_test = np.tile(hi_1, n_test_episodes)
        if method_name == "locally_scaled_conformal":
            lo_test, hi_test = local_cal.predict_interval(y_hat_test, scale=scale_test)
        elif method_name == "split_conformal":
            lo_test, hi_test = split_cal.predict_interval(y_hat_test)

        nom_rep = evaluate_coverage(y_test, lo_test, hi_test, alpha=alpha)
        def1_rep = evaluate_coverage(y_def_closed, lo_1, hi_1, alpha=alpha)
        def2_rep = evaluate_coverage(y_def_leak, lo_1, hi_1, alpha=alpha)

        uq_comparison[method_name] = {
            "nominal_coverage": nom_rep.empirical_coverage,
            "nominal_mean_width": nom_rep.mean_width,
            "nominal_winkler": nom_rep.winkler_score,
            "defect_P4_closed_anomaly_rate": def1_rep.n_anomalies / def1_rep.n_points,
            "defect_P4_closed_winkler": def1_rep.winkler_score,
            "defect_P4_closed_max_norm_res": def1_rep.max_normalized_residual,
            "defect_J7_leak_anomaly_rate": def2_rep.n_anomalies / def2_rep.n_points,
            "defect_J7_leak_winkler": def2_rep.winkler_score,
            "defect_J7_leak_max_norm_res": def2_rep.max_normalized_residual,
        }

    elapsed_s = time.perf_counter() - t_start
    return {
        "mode": "synthetic",
        "seed": seed,
        "trials": trials,
        "elapsed_seconds": round(elapsed_s, 2),
        "network": {
            "n_junctions": len(wn.junction_name_list),
            "n_pipes": len(wn.pipe_name_list),
            "n_parameters": len(params),
            "n_timesteps": len(timesteps),
            "n_candidate_sensors": len(full_spec.sensor_ids()),
        },
        "calibration_recovery": recovery_summary,
        "uncertainty_comparison": uq_comparison,
        "conformal_quantiles": {
            "split": split_cal.quantile,
            "locally_scaled": local_cal.quantile,
        },
    }


def _parse_scada_float(raw: str) -> float:
    return float(raw.strip().replace(",", "."))


def load_ltown_scada_csv(
    csv_path: Path,
    *,
    max_rows: int | None = None,
) -> tuple[list[str], dict[str, NDArray[np.float64]]]:
    """Load a BattLeDIM / L-Town SCADA CSV (supporting ``;`` or ``,`` delimiters).

    Returns ``(timestamps, {sensor_col: float64_array})``.
    """
    if not csv_path.is_file():
        raise FileNotFoundError(f"SCADA CSV not found: {csv_path}")

    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        first_line = handle.readline()
        if not first_line:
            raise ValueError(f"Empty SCADA CSV: {csv_path}")
        delimiter = ";" if first_line.count(";") >= first_line.count(",") else ","
        handle.seek(0)
        reader = csv.DictReader(handle, delimiter=delimiter)
        if reader.fieldnames is None or len(reader.fieldnames) < 2:
            raise ValueError(f"Malformed SCADA CSV header in {csv_path}")

        ts_col = reader.fieldnames[0]
        sensor_cols = [c.strip() for c in reader.fieldnames[1:] if c and c.strip()]
        timestamps: list[str] = []
        buffers: dict[str, list[float]] = {col: [] for col in sensor_cols}

        for row_idx, row in enumerate(reader):
            if max_rows is not None and row_idx >= max_rows:
                break
            timestamps.append(str(row[ts_col]).strip())
            for orig_col, clean_col in zip(reader.fieldnames[1:], sensor_cols, strict=False):
                raw_val = row.get(orig_col, "")
                buffers[clean_col].append(
                    _parse_scada_float(raw_val) if raw_val and raw_val.strip() else math.nan
                )

    return timestamps, {col: np.asarray(vals, dtype=np.float64) for col, vals in buffers.items()}


def _find_ltown_file(ltown_dir: Path, candidates: Sequence[str]) -> Path | None:
    lower_map = {p.name.lower(): p for p in ltown_dir.iterdir() if p.is_file()}
    for name in candidates:
        if name.lower() in lower_map:
            return lower_map[name.lower()]
    return None


def run_ltown_benchmark(
    ltown_dir: Path,
    *,
    budget: int = 6,
    n_workers: int = 1,
    alpha: float = 0.10,
    max_scada_rows: int = 288,
) -> dict[str, Any]:
    """Run identifiability, sensor placement, and 2018->2019 conformal UQ on L-Town (BattLeDIM).

    Download L-Town (CC BY 4.0) from Zenodo DOI ``10.5281/zenodo.4017659`` and
    extract ``L-TOWN.inp`` and ``2018_SCADA_*.csv`` / ``2019_SCADA_*.csv`` into
    ``ltown_dir``.
    """
    import wntr

    if not ltown_dir.is_dir():
        raise FileNotFoundError(
            f"L-Town directory '{ltown_dir}' does not exist. "
            "Download the CC BY 4.0 BattLeDIM dataset from Zenodo DOI 10.5281/zenodo.4017659 "
            "and pass --ltown-dir <extracted_folder>."
        )

    inp_file = _find_ltown_file(ltown_dir, ("L-TOWN.inp", "L-TOWN_Real.inp", "ltown.inp"))
    if inp_file is None:
        inp_candidates = sorted(ltown_dir.glob("*.inp"))
        if not inp_candidates:
            raise FileNotFoundError(
                f"No EPANET .inp file found in '{ltown_dir}'. Expected L-TOWN.inp "
                "(Zenodo DOI 10.5281/zenodo.4017659)."
            )
        inp_file = inp_candidates[0]

    wn = wntr.network.WaterNetworkModel(str(inp_file))
    # Cap EPS duration to 24h for tractable Jacobian sensitivity if the .inp spans longer.
    sim_duration = min(int(wn.options.time.duration) or 24 * 3600, 24 * 3600)
    wn.options.time.duration = sim_duration
    rep_step = max(int(wn.options.time.report_timestep) or 3600, 3600)
    wn.options.time.report_timestep = rep_step
    timesteps = tuple(range(0, sim_duration + 1, rep_step))

    p2018_path = _find_ltown_file(ltown_dir, ("2018_SCADA_Pressures.csv",))
    f2018_path = _find_ltown_file(ltown_dir, ("2018_SCADA_Flows.csv",))
    p2019_path = _find_ltown_file(ltown_dir, ("2019_SCADA_Pressures.csv",))
    f2019_path = _find_ltown_file(ltown_dir, ("2019_SCADA_Flows.csv",))

    node_set = set(wn.node_name_list)
    link_set = set(wn.link_name_list)
    p2018_data: dict[str, NDArray[np.float64]] = {}
    f2018_data: dict[str, NDArray[np.float64]] = {}
    p2019_data: dict[str, NDArray[np.float64]] = {}
    f2019_data: dict[str, NDArray[np.float64]] = {}

    if p2018_path is not None:
        _, p2018_data = load_ltown_scada_csv(p2018_path, max_rows=max_scada_rows)
    if f2018_path is not None:
        _, f2018_data = load_ltown_scada_csv(f2018_path, max_rows=max_scada_rows)
    if p2019_path is not None:
        _, p2019_data = load_ltown_scada_csv(p2019_path, max_rows=max_scada_rows)
    if f2019_path is not None:
        _, f2019_data = load_ltown_scada_csv(f2019_path, max_rows=max_scada_rows)

    pressure_nodes = [c for c in p2018_data if c in node_set] or sorted(wn.junction_name_list)[:10]
    flow_links = [c for c in f2018_data if c in link_set]

    diameters = [float(wn.get_link(pid).diameter) for pid in wn.pipe_name_list]
    if len(set(round(d * 1000) for d in diameters)) > 6:
        max_d = max(diameters)
        bins = tuple([0.0, *(e for e in (0.11, 0.21, 0.31) if e < max_d), max_d + 0.05])
        r_groups = roughness_groups_by_diameter(wn, diameter_bins=bins)
    else:
        r_groups = roughness_groups_by_diameter(wn)
    params = [*r_groups, uniform_demand_group(wn)]

    spec = ObservationSpec.from_sensors(
        pressure_nodes=pressure_nodes,
        flow_links=flow_links,
        timesteps_s=timesteps,
        noise_pressure_m=0.2,
        noise_flow_m3s=0.002,
    )
    model = EpanetForwardModel(wn, params, spec)
    sens = compute_jacobian(
        model,
        scheme=DifferenceScheme.CENTRAL,
        scaling=ScalingMode.SEMI_RELATIVE,
        n_workers=n_workers,
    )
    ident = analyze_identifiability(sens, gamma_max=15.0)
    placements = {
        crit.value: optimize_sensor_placement(
            sens,
            budget=min(budget, len(spec.sensor_ids())),
            criterion=crit,
            gamma_max=15.0,
        ).to_dict(json_safe=True)
        for crit in (
            OptimalityCriterion.D_OPTIMAL,
            OptimalityCriterion.A_OPTIMAL,
            OptimalityCriterion.E_OPTIMAL,
        )
    }

    # 2018 calibration -> 2019 conformal anomaly evaluation when SCADA series are provided
    conformal_eval: dict[str, Any] | None = None
    if p2018_data and p2019_data:
        y_nom = sens.nominal_output
        row_map = spec.sensor_row_indices()
        cal_y: list[float] = []
        cal_hat: list[float] = []
        cal_scale: list[float] = []
        eval_y: list[float] = []
        eval_hat: list[float] = []
        eval_scale: list[float] = []

        n_steps = len(timesteps)
        for sid, rows in row_map.items():
            kind_str, elem_id = sid.split(":", 1)
            src_2018 = p2018_data if kind_str == "pressure" else f2018_data
            src_2019 = p2019_data if kind_str == "pressure" else f2019_data
            if elem_id not in src_2018 or elem_id not in src_2019:
                continue
            s18 = src_2018[elem_id]
            s19 = src_2019[elem_id]
            nom_series = y_nom[np.asarray(rows, dtype=np.intp)]
            # Local residual scale from nominal variability + measurement noise
            noise_s = spec.channels[rows[0]].noise_std
            s_std = max(float(np.std(nom_series)), noise_s)

            for idx_val, val in enumerate(s18):
                if math.isfinite(float(val)):
                    cal_y.append(float(val))
                    cal_hat.append(float(nom_series[idx_val % n_steps]))
                    cal_scale.append(s_std)
            for idx_val, val in enumerate(s19):
                if math.isfinite(float(val)):
                    eval_y.append(float(val))
                    eval_hat.append(float(nom_series[idx_val % n_steps]))
                    eval_scale.append(s_std)

        if cal_y and eval_y:
            cal_obj = calibrate_conformal(
                cal_y, cal_hat, alpha=alpha, scale_cal=cal_scale
            )
            lo_19, hi_19 = cal_obj.predict_interval(eval_hat, scale=eval_scale)
            cov_19 = evaluate_coverage(eval_y, lo_19, hi_19, alpha=alpha)
            conformal_eval = {
                "calibration_2018": cal_obj.to_dict(json_safe=True),
                "evaluation_2019": cov_19.to_dict(json_safe=True),
            }

    return {
        "mode": "ltown",
        "inp_file": str(inp_file),
        "network": {
            "n_junctions": len(wn.junction_name_list),
            "n_pipes": len(wn.pipe_name_list),
            "n_parameters": len(params),
            "n_matched_pressure_sensors": len(pressure_nodes),
            "n_matched_flow_sensors": len(flow_links),
        },
        "identifiability": ident.to_dict(json_safe=True),
        "sensor_placements": placements,
        "scada_conformal_2018_to_2019": conformal_eval,
    }


def format_synthetic_markdown(results: dict[str, Any]) -> str:
    """Render publication-ready Markdown tables for the synthetic benchmark study."""
    rec = results["calibration_recovery"]
    uq = results["uncertainty_comparison"]

    lines: list[str] = [
        "# epanet-ident Benchmark Study (Synthetic 2-Loop 24h EPS)",
        "",
        f"- **Network:** {results['network']['n_junctions']} junctions, "
        f"{results['network']['n_pipes']} pipes, {results['network']['n_parameters']} parameters, "
        f"{results['network']['n_candidate_sensors']} candidate sensors",
        f"- **Trials:** {results['trials']} (seed `{results['seed']}`, elapsed `{results['elapsed_seconds']} s`)",
        "",
        "## 1. Nonlinear Calibration Parameter Recovery (Relative RMSE)",
        "",
        "| Monitoring Design | Brun `gamma` | Mean Rel RMSE | Median Rel RMSE | P90 Rel RMSE | Max Rel RMSE |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    labels = {
        "baseline_1_sensor": "Baseline 1 sensor (`pressure:J12`)",
        "random_plus_3": "+3 Random sensors (per trial)",
        "d_optimal_plus_3": "+3 D-Optimal (`epanet-ident`)",
        "a_optimal_plus_3": "+3 A-Optimal (`epanet-ident`)",
    }
    for key, pretty in labels.items():
        row = rec[key]
        lines.append(
            f"| {pretty} | {row['brun_gamma']:.2f} | {row['mean_rel_rmse']:.2%} "
            f"| {row['median_rel_rmse']:.2%} | {row['p90_rel_rmse']:.2%} | {row['max_rel_rmse']:.2%} |"
        )

    lines.extend(
        [
            "",
            "## 2. Uncertainty Calibration & Seeded Defect Detection (Target Coverage = 90.0%)",
            "",
            "| Method | Nominal Coverage | Mean Width | Nominal Winkler | Defect 1 (`P4` closed) Flag Rate | Defect 1 Winkler | Defect 2 (`J7` leak) Flag Rate | Defect 2 Winkler |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    uq_labels = {
        "fosm_uncalibrated": "Uncalibrated FOSM (+obs noise)",
        "mc_raw_quantiles": "Monte Carlo raw quantiles",
        "split_conformal": "Split-conformal (90%)",
        "locally_scaled_conformal": "Locally-scaled conformal (90%)",
    }
    for key, pretty in uq_labels.items():
        row = uq[key]
        lines.append(
            f"| {pretty} | {row['nominal_coverage']:.1%} | {row['nominal_mean_width']:.3f} "
            f"| {row['nominal_winkler']:.3f} | {row['defect_P4_closed_anomaly_rate']:.1%} "
            f"| {row['defect_P4_closed_winkler']:.2f} | {row['defect_J7_leak_anomaly_rate']:.1%} "
            f"| {row['defect_J7_leak_winkler']:.2f} |"
        )
    return "\n".join(lines)


def _format_ltown_markdown(results: dict[str, Any]) -> str:
    net = results["network"]
    ident = results["identifiability"]
    lines = [
        "# epanet-ident L-Town / BattLeDIM Benchmark Summary",
        "",
        f"- **Model:** `{results['inp_file']}` ({net['n_junctions']} junctions, {net['n_pipes']} pipes)",
        f"- **Matched SCADA sensors:** {net['n_matched_pressure_sensors']} pressure, {net['n_matched_flow_sensors']} flow",
        f"- **Parameters:** {net['n_parameters']} | Numerical rank: {ident['numerical_rank']}/{net['n_parameters']} | Full Brun `gamma`: `{ident['full_set_collinearity']}`",
    ]
    conf = results.get("scada_conformal_2018_to_2019")
    if conf is not None:
        ev = conf["evaluation_2019"]
        lines.append(
            f"- **2018 -> 2019 Conformal Evaluation:** empirical coverage `{ev['empirical_coverage']:.1%}`, "
            f"anomalies `{ev['n_anomalies']}/{ev['n_points']}`, Winkler `{ev['winkler_score']:.3f}`"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run reproducible synthetic or L-Town/BattLeDIM benchmarks for epanet-ident."
    )
    parser.add_argument("--mode", choices=("synthetic", "ltown"), default="synthetic")
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-workers", type=int, default=1)
    parser.add_argument("--budget", type=int, default=6)
    parser.add_argument("--ltown-dir", default="")
    parser.add_argument("--out-json", default="")
    parser.add_argument("--out-md", default="")
    args = parser.parse_args(argv)

    if args.mode == "synthetic":
        results = run_synthetic_benchmark(
            trials=args.trials,
            seed=args.seed,
            n_workers=args.n_workers,
        )
        md_text = format_synthetic_markdown(results)
    else:
        if not args.ltown_dir:
            parser.error(
                "--ltown-dir is required for --mode ltown. Download L-Town (CC BY 4.0) from "
                "Zenodo DOI 10.5281/zenodo.4017659."
            )
        results = run_ltown_benchmark(
            Path(args.ltown_dir),
            budget=args.budget,
            n_workers=args.n_workers,
        )
        md_text = _format_ltown_markdown(results)

    print(md_text)

    if args.out_json:
        # Sanitize NaN/Inf before writing strict JSON
        def _sanitize(obj: Any) -> Any:
            if isinstance(obj, float):
                if math.isnan(obj):
                    return None
                if math.isinf(obj):
                    return "Infinity" if obj > 0 else "-Infinity"
                return obj
            if isinstance(obj, dict):
                return {k: _sanitize(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_sanitize(v) for v in obj]
            return obj

        out_j = Path(args.out_json)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(to_json_string(_sanitize(results)), encoding="utf-8")

    if args.out_md:
        out_m = Path(args.out_md)
        out_m.parent.mkdir(parents=True, exist_ok=True)
        out_m.write_text(md_text + "\n", encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
