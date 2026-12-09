"""Command-line interface for ``epanet-ident``."""

from __future__ import annotations

import argparse
import copy
import csv
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from epanet_ident.identifiability import analyze_identifiability
from epanet_ident.parameters import (
    ParameterGroup,
    ParameterKind,
    per_element_groups,
    roughness_groups_by_diameter,
    uniform_demand_group,
)
from epanet_ident.reports import to_json_string
from epanet_ident.sensitivity import DifferenceScheme, ScalingMode, compute_jacobian
from epanet_ident.sensors import OptimalityCriterion, optimize_sensor_placement
from epanet_ident.simulator import EpanetForwardModel, ObservationSpec
from epanet_ident.synthetic import (
    build_looped_benchmark_network,
    default_benchmark_parameters,
    default_benchmark_timesteps,
    write_benchmark_inp,
)
from epanet_ident.uncertainty import (
    PriorSpec,
    calibrate_conformal,
    evaluate_coverage,
    propagate_monte_carlo,
)


def _split_csv_arg(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [item.strip() for item in raw.split(",") if item.strip()]


def _infer_timesteps(wn: Any, max_steps: int = 25) -> tuple[int, ...]:
    """Infer EPANET reporting timesteps honoring ``report_start`` and ``statistic``."""
    if max_steps < 1:
        raise ValueError(f"max_steps must be >= 1, got {max_steps}.")
    duration = int(wn.options.time.duration)
    step = int(wn.options.time.report_timestep)
    start = int(getattr(wn.options.time, "report_start", 0))
    stat = str(getattr(wn.options.time, "statistic", "NONE")).strip().upper()

    if duration <= 0 or step <= 0:
        return (0,)
    if stat in ("MINIMUM", "MAXIMUM", "RANGE", "AVERAGED"):
        return (start + step,)

    raw = list(range(start, duration + 1, step))
    if not raw:
        return (duration,)
    if len(raw) <= max_steps:
        return tuple(raw)
    if max_steps == 1:
        return (raw[0],)

    # Evenly subsample at most max_steps indices while preserving first and last step.
    stride = math.ceil(len(raw) / max_steps)
    sampled = raw[::stride]
    if sampled[-1] != raw[-1]:
        if len(sampled) >= max_steps:
            sampled[-1] = raw[-1]
        else:
            sampled.append(raw[-1])
    return tuple(sampled)


def _build_parameters(wn: Any, group_by: str) -> list[ParameterGroup]:
    if group_by == "diameter":
        groups = roughness_groups_by_diameter(wn)
    elif group_by == "all":
        groups = per_element_groups(wn, ParameterKind.ROUGHNESS)
    else:
        raise ValueError(f"Unsupported --group-by value '{group_by}'.")
    groups.append(uniform_demand_group(wn))
    return groups


def _load_network(model_path: str) -> Any:
    import wntr

    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"EPANET model file not found: {path}")
    return wntr.network.WaterNetworkModel(str(path))


def _cmd_diagnose(args: argparse.Namespace) -> int:
    wn = _load_network(args.model)
    params = _build_parameters(wn, args.group_by)
    pressure_nodes = _split_csv_arg(args.sensors)
    flow_links = _split_csv_arg(args.flow_sensors)
    if not pressure_nodes and not flow_links:
        pressure_nodes = sorted(wn.junction_name_list)

    timesteps = _infer_timesteps(wn)
    spec = ObservationSpec.from_sensors(
        pressure_nodes=pressure_nodes,
        flow_links=flow_links,
        timesteps_s=timesteps,
        noise_pressure_m=args.noise_pressure,
        noise_flow_m3s=args.noise_flow,
    )
    model = EpanetForwardModel(wn, params, spec)
    sens = compute_jacobian(
        model,
        scheme=DifferenceScheme(args.scheme),
        scaling=ScalingMode(args.scaling),
    )
    report = analyze_identifiability(sens, gamma_max=args.gamma_max)

    if args.format == "json":
        print(to_json_string(report.to_dict(json_safe=True)))
    elif args.format == "markdown":
        print(report.to_markdown())
    else:
        print(report.to_text())
    return 0


def _cmd_place_sensors(args: argparse.Namespace) -> int:
    wn = _load_network(args.model)
    params = _build_parameters(wn, args.group_by)
    existing = _split_csv_arg(args.existing)
    candidates = _split_csv_arg(args.candidates)

    pressure_nodes = sorted(wn.junction_name_list)
    node_set = set(wn.node_name_list)
    link_set = set(wn.link_name_list)
    flow_links: list[str] = []
    if args.include_flows:
        flow_links = sorted(wn.link_name_list)
    else:
        for token in [*existing, *candidates]:
            if token.startswith("flow:"):
                link_id = token.split(":", 1)[1]
                if link_id in link_set and link_id not in flow_links:
                    flow_links.append(link_id)
            elif ":" not in token and token in link_set and token not in node_set and token not in flow_links:
                flow_links.append(token)

    timesteps = _infer_timesteps(wn)
    spec = ObservationSpec.from_sensors(
        pressure_nodes=pressure_nodes,
        flow_links=flow_links,
        timesteps_s=timesteps,
        noise_pressure_m=args.noise_pressure,
        noise_flow_m3s=args.noise_flow,
    )
    model = EpanetForwardModel(wn, params, spec)
    sens = compute_jacobian(model, scheme=DifferenceScheme.CENTRAL, scaling=ScalingMode.SEMI_RELATIVE)
    placement = optimize_sensor_placement(
        sens,
        budget=args.budget,
        criterion=OptimalityCriterion(args.criterion.upper()),
        existing_sensors=existing,
        candidate_sensors=candidates if candidates else None,
        gamma_max=args.gamma_max,
    )

    if args.format == "json":
        print(to_json_string(placement.to_dict(json_safe=True)))
    elif args.format == "markdown":
        print(placement.to_markdown())
    else:
        print(placement.to_text())
    return 0


def _read_observed_csv(
    csv_path: Path,
    spec: ObservationSpec,
) -> tuple[list[int], np.ndarray]:
    """Read observed values from CSV and align to ObservationSpec channel indices.

    Accepts columns ``(sensor_id, timestep_s, value)`` or
    ``(kind, element_id, timestep_s, value)`` (``kind`` is case-insensitive).
    Raises ``ValueError`` for unknown sensors or duplicate ``(sensor_id, timestep_s)`` rows.
    """
    channel_lookup = {
        (ch.sensor_id, ch.timestep_s): idx for idx, ch in enumerate(spec.channels)
    }
    matched_idx: list[int] = []
    matched_vals: list[float] = []
    seen_keys: set[tuple[str, int]] = set()

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"Observed CSV '{csv_path}' is empty.")
        fields = set(reader.fieldnames)
        for row_num, row in enumerate(reader, start=2):
            if "sensor_id" in fields and row.get("sensor_id"):
                raw_sid = row["sensor_id"].strip()
                if ":" in raw_sid:
                    prefix, elem = raw_sid.split(":", 1)
                    raw_sid = f"{prefix.strip().lower()}:{elem.strip()}"
                sid = spec.resolve_sensor_id(raw_sid)
            elif {"kind", "element_id"}.issubset(fields):
                kind_norm = row["kind"].strip().lower()
                elem_norm = row["element_id"].strip()
                sid = spec.resolve_sensor_id(f"{kind_norm}:{elem_norm}")
            else:
                raise ValueError(
                    "Observed CSV must contain 'sensor_id,timestep_s,value' or "
                    "'kind,element_id,timestep_s,value'."
                )
            t_s = int(float(row["timestep_s"]))
            val = float(row["value"])
            if not math.isfinite(val):
                raise ValueError(f"Non-finite observation value on CSV row {row_num}.")
            key = (sid, t_s)
            if key in seen_keys:
                raise ValueError(
                    f"Duplicate observation for ({sid}, timestep_s={t_s}) on CSV row {row_num}."
                )
            seen_keys.add(key)
            if key in channel_lookup:
                matched_idx.append(channel_lookup[key])
                matched_vals.append(val)

    if len(matched_idx) < 4:
        raise ValueError(
            f"Matched only {len(matched_idx)} observations from '{csv_path}' "
            "(need at least 4 for split-conformal calibration + evaluation)."
        )
    return matched_idx, np.asarray(matched_vals, dtype=np.float64)


def _stratified_split_indices(
    obs_channel_indices: Sequence[int],
    spec: ObservationSpec,
    *,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Randomly split matched observations ~50/50 stratified by physical sensor."""
    rng = np.random.default_rng(seed)
    by_sensor: dict[str, list[int]] = {}
    for pos, ch_idx in enumerate(obs_channel_indices):
        sid = spec.channels[ch_idx].sensor_id
        by_sensor.setdefault(sid, []).append(pos)

    cal_pos: list[int] = []
    test_pos: list[int] = []
    for sid in sorted(by_sensor):
        positions = list(by_sensor[sid])
        rng.shuffle(positions)
        mid = len(positions) // 2
        if mid == 0 and len(positions) == 1:
            if len(cal_pos) <= len(test_pos):
                cal_pos.extend(positions)
            else:
                test_pos.extend(positions)
        else:
            cal_pos.extend(positions[:mid])
            test_pos.extend(positions[mid:])

    return np.asarray(cal_pos, dtype=np.intp), np.asarray(test_pos, dtype=np.intp)


def _cmd_uq(args: argparse.Namespace) -> int:
    if not math.isfinite(args.roughness_cv) or args.roughness_cv <= 0.0:
        raise ValueError(f"--roughness-cv must be finite and > 0, got {args.roughness_cv}.")
    if not math.isfinite(args.demand_cv) or args.demand_cv <= 0.0:
        raise ValueError(f"--demand-cv must be finite and > 0, got {args.demand_cv}.")

    wn = _load_network(args.model)
    params = _build_parameters(wn, args.group_by)
    pressure_nodes = _split_csv_arg(args.sensors)
    flow_links = _split_csv_arg(args.flow_sensors)
    if not pressure_nodes and not flow_links:
        pressure_nodes = sorted(wn.junction_name_list)

    timesteps = _infer_timesteps(wn)
    spec = ObservationSpec.from_sensors(
        pressure_nodes=pressure_nodes,
        flow_links=flow_links,
        timesteps_s=timesteps,
        noise_pressure_m=args.noise_pressure,
        noise_flow_m3s=args.noise_flow,
    )
    model = EpanetForwardModel(wn, params, spec)
    nominal = model.nominal_theta()

    priors: list[PriorSpec] = []
    for param, nom_val in zip(params, nominal, strict=True):
        cv = args.roughness_cv if param.kind == ParameterKind.ROUGHNESS else args.demand_cv
        nom_f = float(nom_val)
        std_val = abs(nom_f) * cv if abs(nom_f) > 0.0 else 1e-12
        priors.append(
            PriorSpec.lognormal(
                param.name,
                mean=nom_f,
                std=std_val,
                bounds=param.bounds,
            )
        )

    ensemble = propagate_monte_carlo(
        model,
        priors,
        n_samples=args.samples,
        seed=args.seed,
        alpha=args.alpha,
    )

    payload: dict[str, Any] = {
        "ensemble": ensemble.to_dict(),
    }
    coverage_report = None
    exchangeability_note = ""
    if args.observed:
        obs_idx, obs_vals = _read_observed_csv(Path(args.observed), spec)
        idx_arr = np.asarray(obs_idx, dtype=np.intp)
        pred_mean = ensemble.mean[idx_arr]
        noise_vec = spec.noise_std_vector()[idx_arr]
        pred_scale = np.sqrt(ensemble.std[idx_arr] ** 2 + noise_vec**2)

        cal_pos, test_pos = _stratified_split_indices(obs_idx, spec, seed=args.seed + 1)
        cal = calibrate_conformal(
            obs_vals[cal_pos],
            pred_mean[cal_pos],
            alpha=args.alpha,
            scale_cal=pred_scale[cal_pos],
            scale_floor=1e-12,
        )
        lo, hi = cal.predict_interval(pred_mean[test_pos], scale=pred_scale[test_pos])
        coverage_report = evaluate_coverage(obs_vals[test_pos], lo, hi, alpha=args.alpha)

        min_cal_recommended = math.ceil(1.0 / args.alpha) - 1
        note_parts = [
            "Conformal calibration uses a seeded sensor-stratified 50/50 split with "
            "total predictive scale sqrt(ensemble_std^2 + noise_std^2). "
            "Finite-sample coverage guarantees assume exchangeable calibration/test units."
        ]
        if cal.n_calibration < min_cal_recommended:
            note_parts.append(
                f"Warning: n_calibration={cal.n_calibration} < {min_cal_recommended} for "
                f"alpha={args.alpha:g}; quantile is infinite (+inf) to preserve finite-sample validity."
            )
        exchangeability_note = " ".join(note_parts)

        payload["conformal_calibration"] = cal.to_dict(json_safe=True)
        payload["coverage_evaluation"] = coverage_report.to_dict(json_safe=True)
        payload["exchangeability_note"] = exchangeability_note

    if args.format == "json":
        print(to_json_string(payload))
    elif args.format == "markdown":
        lines = [
            "## Monte Carlo Ensemble Uncertainty Summary",
            "",
            f"- **Samples succeeded:** {ensemble.n_succeeded}/{ensemble.n_requested} "
            f"(failed: {ensemble.failed_samples}, seed: `{ensemble.seed}`)",
            f"- **Interval target (`1 - alpha`):** {1.0 - ensemble.alpha:.1%}",
            f"- **Mean predictive std across {len(ensemble.channels)} channels:** "
            f"`{float(np.mean(ensemble.std)):.4f}`",
            f"- **Mean empirical interval width:** `{float(np.mean(ensemble.upper - ensemble.lower)):.4f}`",
        ]
        if coverage_report is not None:
            lines.extend(["", coverage_report.to_markdown(), "", f"> {exchangeability_note}"])
        print("\n".join(lines))
    else:
        lines = [
            "=== Monte Carlo Ensemble Uncertainty Summary ===",
            f"Samples succeeded: {ensemble.n_succeeded}/{ensemble.n_requested} "
            f"(failed: {ensemble.failed_samples}, seed={ensemble.seed})",
            f"Channels: {len(ensemble.channels)} | Target: {1.0 - ensemble.alpha:.1%}",
            f"Mean predictive std: {float(np.mean(ensemble.std)):.4f} | "
            f"Mean empirical band width: {float(np.mean(ensemble.upper - ensemble.lower)):.4f}",
        ]
        if coverage_report is not None:
            lines.extend(["", coverage_report.to_text(), f"Note: {exchangeability_note}"])
        print("\n".join(lines))
    return 0


def run_demo_workflow(*, seed: int = 42, out_dir: Path | None = None) -> dict[str, Any]:
    """Run the self-contained 4-pillar synthetic benchmark workflow end to end."""
    wn = build_looped_benchmark_network()
    params = default_benchmark_parameters(wn)
    timesteps = default_benchmark_timesteps(step_hours=2)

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
    )

    sparse_sens = full_sens.subset_sensors(["pressure:J12"])
    sparse_report = analyze_identifiability(sparse_sens, gamma_max=15.0)

    placement = optimize_sensor_placement(
        full_sens,
        budget=3,
        criterion=OptimalityCriterion.D_OPTIMAL,
        existing_sensors=["pressure:J12"],
        gamma_max=15.0,
    )
    deployed_sensors = [
        *[s.sensor_id for s in placement.existing_sensors],
        *[s.sensor_id for s in placement.selected_sensors],
    ]
    deployed_spec, deployed_rows = full_spec.subset_sensors(deployed_sensors)
    deployed_model = EpanetForwardModel(wn, params, deployed_spec)

    nominal = deployed_model.nominal_theta()
    priors = [
        PriorSpec.lognormal(
            param.name,
            mean=float(nom),
            std=float(nom) * (0.06 if param.kind == ParameterKind.ROUGHNESS else 0.08),
            bounds=param.bounds,
        )
        for param, nom in zip(params, nominal, strict=True)
    ]
    ensemble = propagate_monte_carlo(
        deployed_model,
        priors,
        n_samples=36,
        seed=seed,
        alpha=0.10,
    )

    # Use 12 independent calibration episodes (>= ceil(1/alpha)-1 = 10 at alpha=0.10)
    # and 12 held-out test episodes to reflect episode-level exchangeability.
    rng = np.random.default_rng(seed + 100)
    noise_vec = deployed_spec.noise_std_vector()
    n_cal_runs = 12
    n_test_runs = 12
    cal_y_list: list[np.ndarray] = []
    cal_hat_list: list[np.ndarray] = []
    cal_scale_list: list[np.ndarray] = []
    test_y_list: list[np.ndarray] = []
    test_hat_list: list[np.ndarray] = []
    test_scale_list: list[np.ndarray] = []

    local_scale = np.sqrt(ensemble.std**2 + noise_vec**2)
    for run_idx in range(n_cal_runs + n_test_runs):
        theta_true = np.asarray(
            [
                priors[j].sample(rng, 1, fallback_bounds=params[j].bounds)[0]
                for j in range(len(params))
            ],
            dtype=np.float64,
        )
        y_obs = deployed_model.evaluate(theta_true) + rng.normal(0.0, noise_vec)
        if run_idx < n_cal_runs:
            cal_y_list.append(y_obs)
            cal_hat_list.append(ensemble.mean)
            cal_scale_list.append(local_scale)
        else:
            test_y_list.append(y_obs)
            test_hat_list.append(ensemble.mean)
            test_scale_list.append(local_scale)

    conformal = calibrate_conformal(
        np.concatenate(cal_y_list),
        np.concatenate(cal_hat_list),
        alpha=0.10,
        scale_cal=np.concatenate(cal_scale_list),
    )
    test_lo, test_hi = conformal.predict_interval(
        np.concatenate(test_hat_list),
        scale=np.concatenate(test_scale_list),
    )
    nominal_coverage = evaluate_coverage(
        np.concatenate(test_y_list), test_lo, test_hi, alpha=0.10
    )

    wn_defect = copy.deepcopy(wn)
    wn_defect.get_link("P4").initial_status = "Closed"
    defect_model = EpanetForwardModel(wn_defect, params, deployed_spec)
    y_defect = defect_model.evaluate(nominal) + rng.normal(0.0, noise_vec)
    def_lo, def_hi = conformal.predict_interval(ensemble.mean, scale=local_scale)
    defect_coverage = evaluate_coverage(y_defect, def_lo, def_hi, alpha=0.10)

    summary_payload: dict[str, Any] = {
        "network": {
            "name": "synthetic_2loop_12j_16p_24h",
            "n_junctions": len(wn.junction_name_list),
            "n_pipes": len(wn.pipe_name_list),
            "n_parameters": len(params),
            "n_candidate_sensors": len(full_spec.sensor_ids()),
            "n_deployed_channels": len(deployed_rows),
        },
        "sparse_identifiability": sparse_report.to_dict(json_safe=True),
        "sensor_placement": placement.to_dict(json_safe=True),
        "conformal_calibration": conformal.to_dict(json_safe=True),
        "nominal_coverage": nominal_coverage.to_dict(json_safe=True),
        "seeded_defect_P4_closed": defect_coverage.to_dict(json_safe=True),
    }

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        write_benchmark_inp(out_dir / "benchmark_network.inp", network="looped")
        (out_dir / "demo_report.json").write_text(
            to_json_string(summary_payload), encoding="utf-8"
        )
        md_sections = [
            "# epanet-ident Synthetic 2-Loop Benchmark Demo",
            "",
            "## 1. Baseline Sparse-Sensor Identifiability (`pressure:J12` only)",
            "",
            sparse_report.to_markdown(),
            "",
            "## 2. Optimal Sensor Placement (+3 Sensors, D-optimal)",
            "",
            placement.to_markdown(),
            "",
            "## 3. Locally-Scaled Conformal 90% Bands (Held-Out Nominal Observations)",
            "",
            nominal_coverage.to_markdown(),
            "",
            "## 4. Seeded Hydraulic Defect Detection (Pipe `P4` Closed)",
            "",
            defect_coverage.to_markdown(),
        ]
        (out_dir / "demo_report.md").write_text("\n".join(md_sections), encoding="utf-8")

    return {
        "payload": summary_payload,
        "sparse_report": sparse_report,
        "placement": placement,
        "conformal": conformal,
        "nominal_coverage": nominal_coverage,
        "defect_coverage": defect_coverage,
    }


def _cmd_demo(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir) if args.out_dir else None
    result = run_demo_workflow(seed=args.seed, out_dir=out_dir)

    if args.format == "json":
        print(to_json_string(result["payload"]))
    elif args.format == "markdown":
        sections = [
            "# epanet-ident Synthetic 2-Loop Benchmark Demo",
            "",
            result["sparse_report"].to_markdown(),
            "",
            result["placement"].to_markdown(),
            "",
            "### Held-Out Nominal Conformal Coverage",
            "",
            result["nominal_coverage"].to_markdown(),
            "",
            "### Seeded Pipe Closure Defect (`P4` Closed)",
            "",
            result["defect_coverage"].to_markdown(),
        ]
        print("\n".join(sections))
    else:
        sections = [
            "==============================================================",
            " epanet-ident Demo: Synthetic 2-Loop 24h EPS Water Network",
            "==============================================================",
            "",
            "[1] Sparse 1-Sensor Baseline (pressure:J12 only)",
            result["sparse_report"].to_text(),
            "",
            "[2] D-Optimal Calibration Sensor Placement (+3 Sensors)",
            result["placement"].to_text(),
            "",
            "[3] Held-Out Nominal Locally-Scaled Conformal 90% Bands",
            result["nominal_coverage"].to_text(),
            "",
            "[4] Seeded Hydraulic Defect (Interior Pipe P4 Closed)",
            result["defect_coverage"].to_text(),
        ]
        if out_dir is not None:
            sections.append(f"\nArtifacts written to: {out_dir}")
        print("\n".join(sections))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="epanet-ident",
        description=(
            "Practical parameter identifiability, optimal calibration sensor placement, "
            "and conformal uncertainty quantification for EPANET/WNTR models."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_diag = subparsers.add_parser(
        "diagnose",
        help="Compute sensitivity Jacobian and practical parameter identifiability report.",
    )
    p_diag.add_argument("model", help="Path to EPANET .inp file.")
    p_diag.add_argument("--sensors", default="", help="Comma-separated pressure sensor junction IDs.")
    p_diag.add_argument("--flow-sensors", default="", help="Comma-separated flow sensor link IDs.")
    p_diag.add_argument("--group-by", choices=("diameter", "all"), default="diameter")
    p_diag.add_argument("--noise-pressure", type=float, default=0.2)
    p_diag.add_argument("--noise-flow", type=float, default=0.002)
    p_diag.add_argument("--gamma-max", type=float, default=15.0)
    p_diag.add_argument("--scaling", choices=("semi_relative", "raw", "relative"), default="semi_relative")
    p_diag.add_argument("--scheme", choices=("central", "forward"), default="central")
    p_diag.add_argument("--format", choices=("text", "json", "markdown"), default="text")
    p_diag.set_defaults(func=_cmd_diagnose)

    p_place = subparsers.add_parser(
        "place-sensors",
        help="Optimize calibration sensor placement via D/A/E-optimality.",
    )
    p_place.add_argument("model", help="Path to EPANET .inp file.")
    p_place.add_argument("--budget", type=int, required=True)
    p_place.add_argument("--existing", default="")
    p_place.add_argument("--candidates", default="")
    p_place.add_argument("--include-flows", action="store_true")
    p_place.add_argument("--criterion", choices=("D", "A", "E", "d", "a", "e"), default="D")
    p_place.add_argument("--group-by", choices=("diameter", "all"), default="diameter")
    p_place.add_argument("--noise-pressure", type=float, default=0.2)
    p_place.add_argument("--noise-flow", type=float, default=0.002)
    p_place.add_argument("--gamma-max", type=float, default=15.0)
    p_place.add_argument("--format", choices=("text", "json", "markdown"), default="text")
    p_place.set_defaults(func=_cmd_place_sensors)

    p_uq = subparsers.add_parser(
        "uq",
        help="Run seeded Monte Carlo ensemble propagation and optional conformal calibration.",
    )
    p_uq.add_argument("model", help="Path to EPANET .inp file.")
    p_uq.add_argument("--samples", type=int, default=40)
    p_uq.add_argument("--alpha", type=float, default=0.10)
    p_uq.add_argument("--seed", type=int, default=42)
    p_uq.add_argument("--sensors", default="")
    p_uq.add_argument("--flow-sensors", default="")
    p_uq.add_argument("--observed", default="")
    p_uq.add_argument("--group-by", choices=("diameter", "all"), default="diameter")
    p_uq.add_argument("--roughness-cv", type=float, default=0.08)
    p_uq.add_argument("--demand-cv", type=float, default=0.12)
    p_uq.add_argument("--noise-pressure", type=float, default=0.2)
    p_uq.add_argument("--noise-flow", type=float, default=0.002)
    p_uq.add_argument("--format", choices=("text", "json", "markdown"), default="text")
    p_uq.set_defaults(func=_cmd_uq)

    p_demo = subparsers.add_parser(
        "demo",
        help="Run end-to-end 4-pillar benchmark demo on a self-contained synthetic network.",
    )
    p_demo.add_argument("--out-dir", default="")
    p_demo.add_argument("--seed", type=int, default=42)
    p_demo.add_argument("--format", choices=("text", "json", "markdown"), default="text")
    p_demo.set_defaults(func=_cmd_demo)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``epanet-ident`` console script."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
