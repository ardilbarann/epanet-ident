"""Plain-text, Markdown, and JSON-safe report formatters."""

from __future__ import annotations

import json
import math
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from epanet_ident.identifiability import IdentifiabilityReport
    from epanet_ident.sensors import SensorPlacementResult
    from epanet_ident.uncertainty import CoverageReport


def _fmt_num(val: float, digits: int = 3) -> str:
    if math.isinf(val):
        return "inf" if val > 0 else "-inf"
    if math.isnan(val):
        return "nan"
    if abs(val) >= 1e4 or (0.0 < abs(val) < 1e-3):
        return f"{val:.{digits}e}"
    return f"{val:.{digits}f}"


def to_json_string(payload: Any, *, indent: int = 2) -> str:
    """Serialize a dictionary payload to strict RFC 8259 JSON."""
    return json.dumps(payload, indent=indent, allow_nan=False)


def format_identifiability_text(report: IdentifiabilityReport) -> str:
    """Render an :class:`IdentifiabilityReport` as readable terminal text."""
    lines: list[str] = [
        "=== Practical Parameter Identifiability Report ===",
        f"Observations: {report.n_observations} | Parameters: {report.n_parameters} "
        f"| Scaling: {report.scaling.value}",
        f"Numerical rank: {report.numerical_rank}/{report.n_parameters} "
        f"| Condition number: {_fmt_num(report.condition_number, 2)} "
        f"| Full-set Brun gamma: {_fmt_num(report.full_set_collinearity, 2)} "
        f"(threshold={report.gamma_threshold:g})",
        f"Diagnosis: {report.summary_diagnosis}",
        "",
        "Per-parameter diagnostics (Cramer-Rao lower bounds in physical parameter units):",
        f"  {'Parameter':<22} {'Nominal':>10} {'delta_msqr':>11} {'CR_std(scaled)':>14} {'CR_std(raw)':>12}  Unit",
    ]
    for diag in report.parameter_diagnostics:
        lines.append(
            f"  {diag.name:<22} {_fmt_num(diag.nominal, 3):>10} "
            f"{_fmt_num(diag.msqr_sensitivity, 3):>11} "
            f"{_fmt_num(diag.cramer_rao_std, 3):>14} "
            f"{_fmt_num(diag.cramer_rao_std_raw, 3):>12}  {diag.unit}"
        )

    if report.pairwise_collinearity:
        lines.append("")
        lines.append("Worst pairwise Brun collinearity:")
        for pair in report.pairwise_collinearity[:8]:
            status = "CONFOUNDED" if pair.confounded else "ok"
            lines.append(
                f"  ({pair.param_a}, {pair.param_b}): "
                f"gamma={_fmt_num(pair.gamma, 2)}, cos={pair.cosine_similarity:+.3f} [{status}]"
            )

    sub = report.largest_identifiable_subset
    lines.append("")
    lines.append(
        f"Largest identifiable subset ({len(sub.parameter_names)}/{report.n_parameters}, "
        f"gamma={_fmt_num(sub.collinearity_index, 2)}): "
        + (", ".join(sub.parameter_names) if sub.parameter_names else "(none)")
    )
    if sub.excluded_parameters:
        lines.append("Excluded parameters:")
        for name in sub.excluded_parameters:
            lines.append(f"  - {name}: {sub.excluded_reasons.get(name, 'excluded')}")
    return "\n".join(lines)


def format_identifiability_markdown(report: IdentifiabilityReport) -> str:
    """Render an :class:`IdentifiabilityReport` as GitHub-flavored Markdown."""
    lines: list[str] = [
        "## Practical Parameter Identifiability Report",
        "",
        f"- **Observations / Parameters:** {report.n_observations} / {report.n_parameters} (`{report.scaling.value}`)",
        f"- **Numerical rank:** {report.numerical_rank} / {report.n_parameters}",
        f"- **Condition number:** `{_fmt_num(report.condition_number, 2)}`",
        f"- **Full-set Brun collinearity (`gamma`):** `{_fmt_num(report.full_set_collinearity, 2)}` (threshold `{report.gamma_threshold:g}`)",
        f"- **Diagnosis:** {report.summary_diagnosis}",
        "",
        "### Per-Parameter Diagnostics",
        "",
        "| Parameter | Nominal | `delta_msqr` | CR Std (scaled) | CR Std (raw) | 95% CR CI (raw) | Unit |",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    for diag in report.parameter_diagnostics:
        ci_str = f"[{_fmt_num(diag.cramer_rao_ci95[0], 3)}, {_fmt_num(diag.cramer_rao_ci95[1], 3)}]"
        lines.append(
            f"| `{diag.name}` | {_fmt_num(diag.nominal, 3)} | {_fmt_num(diag.msqr_sensitivity, 3)} "
            f"| {_fmt_num(diag.cramer_rao_std, 3)} | {_fmt_num(diag.cramer_rao_std_raw, 3)} "
            f"| {ci_str} | {diag.unit} |"
        )

    if report.pairwise_collinearity:
        lines.extend(
            [
                "",
                "### Top Pairwise Collinearity",
                "",
                "| Parameter A | Parameter B | Brun `gamma` | Cosine | Status |",
                "|---|---|---:|---:|---|",
            ]
        )
        for pair in report.pairwise_collinearity[:8]:
            status = "**CONFOUNDED**" if pair.confounded else "ok"
            lines.append(
                f"| `{pair.param_a}` | `{pair.param_b}` | {_fmt_num(pair.gamma, 2)} "
                f"| {pair.cosine_similarity:+.3f} | {status} |"
            )

    sub = report.largest_identifiable_subset
    lines.extend(
        [
            "",
            "### Largest Identifiable Subset",
            "",
            f"- **Selected ({len(sub.parameter_names)}/{report.n_parameters}):** "
            + (", ".join(f"`{p}`" for p in sub.parameter_names) if sub.parameter_names else "_none_"),
            f"- **Subset Brun `gamma`:** `{_fmt_num(sub.collinearity_index, 2)}`",
        ]
    )
    if sub.excluded_parameters:
        lines.append("- **Excluded parameters:**")
        for name in sub.excluded_parameters:
            lines.append(f"  - `{name}`: {sub.excluded_reasons.get(name, 'excluded')}")
    return "\n".join(lines)


def format_sensor_placement_text(result: SensorPlacementResult) -> str:
    """Render a :class:`SensorPlacementResult` as readable terminal text."""
    existing_str = ", ".join(s.sensor_id for s in result.existing_sensors) or "(none)"
    selected_str = ", ".join(s.sensor_id for s in result.selected_sensors) or "(none)"
    lines: list[str] = [
        f"=== Optimal Calibration Sensor Placement ({result.criterion.value}-optimal) ===",
        f"Existing sensors ({len(result.existing_sensors)}): {existing_str}",
        f"Selected sensors ({len(result.selected_sensors)}, cost={result.total_cost:g}): {selected_str}",
        "",
        f"  {'Step':>4} {'Added Sensor':<18} {'Objective':>12} {'Gain':>10} {'Cond':>10} {'Max CR':>10} {'Gamma':>10}",
    ]
    for step in result.trajectory:
        added = step.added_sensor.sensor_id if step.added_sensor else "(baseline)"
        lines.append(
            f"  {step.step:>4} {added:<18} {_fmt_num(step.objective_value, 3):>12} "
            f"{_fmt_num(step.marginal_gain, 3):>10} {_fmt_num(step.condition_number, 2):>10} "
            f"{_fmt_num(step.max_cramer_rao_std, 3):>10} {_fmt_num(step.collinearity_all, 2):>10}"
        )
    if result.final_identifiability is not None:
        lines.append("")
        lines.append(f"Final diagnosis: {result.final_identifiability.summary_diagnosis}")
    return "\n".join(lines)


def format_sensor_placement_markdown(result: SensorPlacementResult) -> str:
    """Render a :class:`SensorPlacementResult` as Markdown."""
    existing_str = ", ".join(f"`{s.sensor_id}`" for s in result.existing_sensors) or "_none_"
    selected_str = ", ".join(f"`{s.sensor_id}`" for s in result.selected_sensors) or "_none_"
    lines: list[str] = [
        f"## Optimal Calibration Sensor Placement ({result.criterion.value}-optimal)",
        "",
        f"- **Existing sensors ({len(result.existing_sensors)}):** {existing_str}",
        f"- **Selected sensors ({len(result.selected_sensors)}, cost `{result.total_cost:g}`):** {selected_str}",
        "",
        "| Step | Added Sensor | Total Sensors | Objective | Marginal Gain | Condition # | Max CR Std | Full `gamma` |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for step in result.trajectory:
        added = f"`{step.added_sensor.sensor_id}`" if step.added_sensor else "_baseline_"
        lines.append(
            f"| {step.step} | {added} | {step.n_sensors} | {_fmt_num(step.objective_value, 3)} "
            f"| {_fmt_num(step.marginal_gain, 3)} | {_fmt_num(step.condition_number, 2)} "
            f"| {_fmt_num(step.max_cramer_rao_std, 3)} | {_fmt_num(step.collinearity_all, 2)} |"
        )
    if result.final_identifiability is not None:
        lines.extend(["", f"**Final diagnosis:** {result.final_identifiability.summary_diagnosis}"])
    return "\n".join(lines)


def format_coverage_text(report: CoverageReport) -> str:
    """Render a :class:`CoverageReport` as readable terminal text."""
    return "\n".join(
        [
            "=== Prediction Interval Coverage & Anomaly Report ===",
            f"Points: {report.n_points} | Target coverage: {report.target_coverage:.1%} "
            f"| Empirical coverage: {report.empirical_coverage:.1%} "
            f"(gap: {report.coverage_gap:+.1%})",
            f"Mean width: {_fmt_num(report.mean_width, 4)} | Median width: {_fmt_num(report.median_width, 4)} "
            f"| Winkler score: {_fmt_num(report.winkler_score, 4)}",
            f"Out-of-band anomalies: {report.n_anomalies}/{report.n_points} "
            f"| Max normalized residual: {_fmt_num(report.max_normalized_residual, 3)}",
        ]
    )


def format_coverage_markdown(report: CoverageReport) -> str:
    """Render a :class:`CoverageReport` as Markdown."""
    return "\n".join(
        [
            "## Prediction Interval Coverage & Anomaly Report",
            "",
            "| Metric | Value |",
            "|---|---:|",
            f"| Evaluation points | {report.n_points} |",
            f"| Target coverage (`1 - alpha`) | {report.target_coverage:.1%} |",
            f"| Empirical coverage | {report.empirical_coverage:.1%} ({report.coverage_gap:+.1%}) |",
            f"| Mean / Median width | {_fmt_num(report.mean_width, 4)} / {_fmt_num(report.median_width, 4)} |",
            f"| Winkler interval score | {_fmt_num(report.winkler_score, 4)} |",
            f"| Out-of-band anomalies | {report.n_anomalies} / {report.n_points} |",
            f"| Max normalized residual | {_fmt_num(report.max_normalized_residual, 3)} |",
        ]
    )
