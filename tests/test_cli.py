"""End-to-end tests for the epanet-ident CLI subcommands."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from epanet_ident import (
    EpanetForwardModel,
    ObservationSpec,
    build_confounded_zone_network,
    roughness_groups_by_diameter,
    uniform_demand_group,
    write_benchmark_inp,
)
from epanet_ident.cli import main


def test_cli_diagnose_place_sensors_and_uq(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    inp_path = write_benchmark_inp(tmp_path / "zone.inp", network="confounded")

    # 1. diagnose (JSON)
    rc = main(
        [
            "diagnose",
            str(inp_path),
            "--sensors",
            "J2,J4",
            "--flow-sensors",
            "P1",
            "--group-by",
            "diameter",
            "--format",
            "json",
        ]
    )
    assert rc == 0
    diag_data = json.loads(capsys.readouterr().out)
    assert diag_data["n_parameters"] == 2
    assert diag_data["numerical_rank"] == 2

    # 2. place-sensors (Markdown)
    rc = main(
        [
            "place-sensors",
            str(inp_path),
            "--budget",
            "2",
            "--existing",
            "J4",
            "--include-flows",
            "--criterion",
            "D",
            "--format",
            "markdown",
        ]
    )
    assert rc == 0
    md_out = capsys.readouterr().out
    assert "## Optimal Calibration Sensor Placement (D-optimal)" in md_out
    assert "flow:P1" in md_out or "pressure:" in md_out

    # 3. uq with synthetic observed CSV
    wn = build_confounded_zone_network()
    params = [*roughness_groups_by_diameter(wn), uniform_demand_group(wn)]
    timesteps = tuple(h * 3600 for h in range(0, 13))
    spec = ObservationSpec.from_sensors(pressure_nodes=("J2", "J4"), timesteps_s=timesteps)
    model = EpanetForwardModel(wn, params, spec)
    y_nom = model.evaluate(model.nominal_theta())
    rng = np.random.default_rng(11)
    y_obs = y_nom + rng.normal(0.0, 0.2, size=y_nom.shape)

    obs_csv = tmp_path / "obs.csv"
    with obs_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sensor_id", "timestep_s", "value"])
        for ch, val in zip(spec.channels, y_obs, strict=True):
            writer.writerow([ch.sensor_id, ch.timestep_s, f"{val:.6f}"])

    rc = main(
        [
            "uq",
            str(inp_path),
            "--samples",
            "12",
            "--alpha",
            "0.10",
            "--seed",
            "42",
            "--sensors",
            "J2,J4",
            "--observed",
            str(obs_csv),
            "--format",
            "json",
        ]
    )
    assert rc == 0
    uq_data = json.loads(capsys.readouterr().out)
    assert uq_data["ensemble"]["n_succeeded"] == 12
    assert "conformal_calibration" in uq_data
    assert "coverage_evaluation" in uq_data
    assert uq_data["conformal_calibration"]["n_calibration"] == 12
    assert uq_data["coverage_evaluation"]["n_points"] == 14


def test_cli_demo_with_out_dir_and_formats(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_dir = tmp_path / "demo_artifacts"
    rc = main(["demo", "--out-dir", str(out_dir), "--format", "json", "--seed", "42"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["network"]["n_junctions"] == 12
    assert payload["network"]["n_pipes"] == 16
    assert payload["sparse_identifiability"]["full_set_collinearity"] > 15.0
    assert payload["sensor_placement"]["final_identifiability"]["full_set_collinearity"] <= 15.0
    assert payload["seeded_defect_P4_closed"]["n_anomalies"] > 0

    assert (out_dir / "benchmark_network.inp").is_file()
    assert (out_dir / "demo_report.json").is_file()
    assert (out_dir / "demo_report.md").is_file()
