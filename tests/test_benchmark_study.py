"""Tests for the reproducible benchmark runner (synthetic & mocked L-Town/BattLeDIM)."""

from __future__ import annotations

import json
import sys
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

# Import examples/benchmark_study.py cleanly without mutating package layout
_EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"
if str(_EXAMPLES_DIR) not in sys.path:
    sys.path.insert(0, str(_EXAMPLES_DIR))

import benchmark_study  # noqa: E402


def test_load_ltown_scada_csv_semicolon_and_comma_decimals(tmp_path: Path) -> None:
    csv_semi = tmp_path / "2018_SCADA_Pressures.csv"
    csv_semi.write_text(
        "Timestamp;J2;J4\n"
        "2018-01-01 00:00:00;48,50;45,10\n"
        "2018-01-01 01:00:00;47,25;\n",
        encoding="utf-8",
    )
    ts, data = benchmark_study.load_ltown_scada_csv(csv_semi)
    assert len(ts) == 2
    assert data["J2"][0] == pytest.approx(48.50)
    assert data["J4"][0] == pytest.approx(45.10)
    assert np.isnan(data["J4"][1])

    ts_1, data_1 = benchmark_study.load_ltown_scada_csv(csv_semi, max_rows=1)
    assert len(ts_1) == 1
    assert data_1["J2"].shape == (1,)


def test_run_ltown_benchmark_on_mock_battledim_directory(tmp_path: Path) -> None:
    """Exercise full --mode ltown pipeline on a synthetic L-Town-shaped folder."""
    ltown_dir = tmp_path / "battledim_mock"
    ltown_dir.mkdir()
    write_benchmark_inp(ltown_dir / "L-TOWN.inp", network="confounded")

    wn = build_confounded_zone_network()
    params = [*roughness_groups_by_diameter(wn), uniform_demand_group(wn)]
    timesteps = tuple(h * 3600 for h in range(0, 13))
    spec = ObservationSpec.from_sensors(
        pressure_nodes=("J2", "J4"),
        flow_links=("P1",),
        timesteps_s=timesteps,
    )
    model = EpanetForwardModel(wn, params, spec)
    y_nom = model.evaluate(model.nominal_theta())
    row_map = spec.sensor_row_indices()
    p_j2 = y_nom[row_map["pressure:J2"]]
    p_j4 = y_nom[row_map["pressure:J4"]]
    q_p1 = y_nom[row_map["flow:P1"]]

    rng = np.random.default_rng(17)

    # Write 2018 (nominal calibration) and 2019 (anomalous pressure drop) semicolon CSVs
    def _write_scada(
        path: Path, cols: dict[str, np.ndarray], *, shift: float, noise: float
    ) -> None:
        header = "Timestamp;" + ";".join(cols.keys())
        lines = [header]
        names = list(cols.keys())
        n_rows = 26  # two 13-step cycles
        for idx in range(n_rows):
            vals = [
                f"{cols[name][idx % len(cols[name])] + shift + rng.normal(0.0, noise):.4f}".replace(".", ",")
                for name in names
            ]
            lines.append(f"2018-01-01 {idx % 24:02d}:00:00;" + ";".join(vals))
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    _write_scada(
        ltown_dir / "2018_SCADA_Pressures.csv", {"J2": p_j2, "J4": p_j4}, shift=0.0, noise=0.05
    )
    _write_scada(
        ltown_dir / "2018_SCADA_Flows.csv", {"P1": q_p1}, shift=0.0, noise=0.0005
    )
    _write_scada(
        ltown_dir / "2019_SCADA_Pressures.csv", {"J2": p_j2, "J4": p_j4}, shift=-6.0, noise=0.05
    )
    _write_scada(
        ltown_dir / "2019_SCADA_Flows.csv", {"P1": q_p1}, shift=0.0, noise=0.0005
    )

    out_json = tmp_path / "ltown_out.json"
    out_md = tmp_path / "ltown_out.md"
    rc = benchmark_study.main(
        [
            "--mode",
            "ltown",
            "--ltown-dir",
            str(ltown_dir),
            "--budget",
            "2",
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
        ]
    )
    assert rc == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["mode"] == "ltown"
    assert payload["network"]["n_matched_pressure_sensors"] == 2
    assert payload["network"]["n_matched_flow_sensors"] == 1
    assert set(payload["sensor_placements"]) == {"D", "A", "E"}
    eval_2019 = payload["scada_conformal_2018_to_2019"]["evaluation_2019"]
    # 6 m pressure drop in 2019 triggers out-of-band conformal anomaly flags!
    assert eval_2019["n_anomalies"] > 20
    assert out_md.is_file()


def test_synthetic_benchmark_smoke_and_exports(tmp_path: Path) -> None:
    out_json = tmp_path / "synth.json"
    out_md = tmp_path / "synth.md"
    rc = benchmark_study.main(
        [
            "--mode",
            "synthetic",
            "--trials",
            "2",
            "--seed",
            "42",
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
        ]
    )
    assert rc == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["trials"] == 2
    rec = payload["calibration_recovery"]
    assert set(rec) == {
        "baseline_1_sensor",
        "random_plus_3",
        "d_optimal_plus_3",
        "a_optimal_plus_3",
    }
    assert rec["d_optimal_plus_3"]["mean_rel_rmse"] < rec["baseline_1_sensor"]["mean_rel_rmse"]
    assert set(payload["uncertainty_comparison"]) == {
        "fosm_uncalibrated",
        "mc_raw_quantiles",
        "split_conformal",
        "locally_scaled_conformal",
    }
    assert "## 1. Nonlinear Calibration Parameter Recovery" in out_md.read_text(encoding="utf-8")
