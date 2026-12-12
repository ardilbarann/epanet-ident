"""Generate publication-quality (300 DPI) figures for the epanet-ident JOSS paper.

Reads JSON outputs produced by ``examples/benchmark_study.py``:
  - ``--synthetic-json`` -> ``fig1_calibration_and_uq.png``
  - ``--ltown-json``     -> ``fig2_ltown_sensor_design.png``
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Colorblind-safe Okabe-Ito palette
PALETTE = {
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "purple": "#CC79A7",
    "grey": "#6B7280",
}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "legend.frameon": False,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def _finite_float(val: Any) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def plot_synthetic_figure(data: dict[str, Any], out_path: Path) -> None:
    """Two-panel figure: (a) 20-trial calibration recovery, (b) 90% UQ & defect detection."""
    _configure_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4))

    # --- Panel (a): 20-trial nonlinear calibration RMSE ---
    cal = data["calibration_recovery"]
    designs = [
        ("baseline_1_sensor", "Baseline\n(1 sensor)", PALETTE["grey"]),
        ("random_plus_3", "+3 Random\n(per trial)", PALETTE["orange"]),
        ("d_optimal_plus_3", "+3 D-Optimal\n(epanet-ident)", PALETTE["blue"]),
        ("a_optimal_plus_3", "+3 A-Optimal\n(epanet-ident)", PALETTE["green"]),
    ]

    x = np.arange(len(designs))
    means = [100.0 * float(cal[k]["mean_rel_rmse"]) for k, _, _ in designs]
    p90s = [100.0 * float(cal[k]["p90_rel_rmse"]) for k, _, _ in designs]
    medians = [100.0 * float(cal[k]["median_rel_rmse"]) for k, _, _ in designs]
    gammas = [
        float(cal[k].get("brun_gamma", cal[k].get("median_brun_gamma", float("nan"))))
        for k, _, _ in designs
    ]
    colors = [c for _, _, c in designs]
    labels = [lbl for _, lbl, _ in designs]

    ax1.bar(x, means, width=0.56, color=colors, edgecolor="#1F2937", linewidth=0.7, zorder=3)
    # Whisker from median to P90 to show spread across the 20 trials
    ax1.vlines(x, medians, p90s, color="#111827", linewidth=1.6, zorder=4)
    ax1.scatter(x, p90s, color="#111827", s=22, marker="_", linewidths=1.8, zorder=5, label="P90 across 20 trials")
    ax1.scatter(x, medians, color="#FFFFFF", edgecolor="#111827", s=24, zorder=5, label="Median")

    for xi, mean_v, p90_v, g in zip(x, means, p90s, gammas, strict=True):
        top_y = max(mean_v, p90_v) + 0.8
        ax1.text(
            xi,
            top_y,
            f"{mean_v:.2f}%\n(γ={g:.1f})",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold" if xi >= 2 else "normal",
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Relative Parameter RMSE (%)")
    ax1.set_ylim(0, max(p90s) * 1.28)
    ax1.set_title("(a) 20-Trial Nonlinear Calibration Recovery")
    ax1.legend(loc="upper right", fontsize=8.3)

    # --- Panel (b): 90% UQ Winkler score vs J7 burst-leak detection ---
    uq = data["uncertainty_comparison"]
    methods = [
        ("fosm_uncalibrated", "Uncal.\nFOSM"),
        ("mc_raw_quantiles", "Raw MC\nQuantiles"),
        ("split_conformal", "Split\nConformal"),
        ("locally_scaled_conformal", "Locally-Scaled\nConformal"),
    ]
    xm = np.arange(len(methods))
    winkler = [float(uq[k]["nominal_winkler"]) for k, _ in methods]
    leak_rate = [100.0 * float(uq[k]["defect_J7_leak_anomaly_rate"]) for k, _ in methods]
    cov_pct = [100.0 * float(uq[k]["nominal_coverage"]) for k, _ in methods]

    w = 0.36
    b1 = ax2.bar(
        xm - w / 2,
        winkler,
        width=w,
        color=PALETTE["sky"],
        edgecolor="#1F2937",
        linewidth=0.7,
        label="Nominal Winkler score (lower = sharper)",
        zorder=3,
    )
    ax2.set_ylabel("Nominal Winkler Score (90% bands)", color=PALETTE["blue"])
    ax2.tick_params(axis="y", labelcolor=PALETTE["blue"])
    ax2.set_ylim(0, max(winkler) * 1.32)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.grid(False)
    b2 = ax2_r.bar(
        xm + w / 2,
        leak_rate,
        width=w,
        color=PALETTE["vermilion"],
        edgecolor="#1F2937",
        linewidth=0.7,
        label="J7 burst-leak flag rate (%)",
        zorder=3,
    )
    ax2_r.set_ylabel("J7 Burst-Leak Flag Rate (%)", color=PALETTE["vermilion"])
    ax2_r.tick_params(axis="y", labelcolor=PALETTE["vermilion"])
    ax2_r.set_ylim(0, 75)

    for bar, val, cov in zip(b1, winkler, cov_pct, strict=True):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.18,
            f"{val:.2f}\n({cov:.0f}%)",
            ha="center",
            va="bottom",
            fontsize=7.6,
            color="#1E3A8A",
        )
    for bar, val in zip(b2, leak_rate, strict=True):
        ax2_r.text(
            bar.get_x() + bar.get_width() / 2,
            val + 1.4,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold",
            color="#9A3412",
        )

    ax2.set_xticks(xm)
    ax2.set_xticklabels([lbl for _, lbl in methods])
    ax2.set_title("(b) 90% UQ Sharpness (Coverage) & Burst Detection")

    handles1, labels1 = ax2.get_legend_handles_labels()
    handles2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(handles1 + handles2, labels1 + labels2, loc="upper left", fontsize=7.8)

    fig.tight_layout(w_pad=2.4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_ltown_figure(data: dict[str, Any], out_path: Path) -> None:
    """Two-panel figure on real L-Town (782 junctions, 905 pipes): (a) identifiability, (b) sensor placement."""
    _configure_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4))

    # --- Panel (a): L-Town Parameter Identifiability (all 36 SCADA sensors) ---
    p_diags = data["identifiability"]["parameter_diagnostics"]
    short_names = [
        p["name"]
        .replace("roughness_", "C ")
        .replace("_", "–")
        .replace("demand–global", "Global\nDemand")
        for p in p_diags
    ]
    cr_pct = [100.0 * _finite_float(p["cramer_rao_std"]) for p in p_diags]
    msqr = [float(p["msqr_sensitivity"]) for p in p_diags]

    y_pos = np.arange(len(short_names))
    bar_colors = [
        PALETTE["vermilion"] if v > 50.0 else PALETTE["blue"]
        for v in cr_pct
    ]
    bars = ax1.barh(
        y_pos,
        cr_pct,
        height=0.55,
        color=bar_colors,
        edgecolor="#1F2937",
        linewidth=0.7,
        zorder=3,
    )
    ax1.set_xscale("log")
    ax1.axvline(20.0, color="#6B7280", linestyle=":", linewidth=1.3, label="20% relative SE reference")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(short_names)
    ax1.invert_yaxis()
    ax1.set_xlabel("Cramér–Rao Relative Std Error (%, log scale)")
    ax1.set_xlim(0.5, max(cr_pct) * 5.0)
    ax1.set_title("(a) L-Town (782 Junctions): Parameter Uncertainty\nwith All 36 SCADA Sensors")

    for bar, val, ms in zip(bars, cr_pct, msqr, strict=True):
        ax1.text(
            val * 1.18,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}% (δ={ms:.2f})",
            va="center",
            ha="left",
            fontsize=8.2,
            fontweight="bold" if val > 50.0 else "normal",
            color="#9A3412" if val > 50.0 else "#111827",
        )
    ax1.legend(loc="lower right", fontsize=8.0)

    # --- Panel (b): Greedy D/A/E Sensor Placement Trajectory on L-Town (1..6 of 36) ---
    styles = [
        ("D", "D-optimal (log det FIM)", PALETTE["blue"], "o"),
        ("A", "A-optimal (-tr FIM⁻¹)", PALETTE["green"], "s"),
        ("E", "E-optimal (λ_min FIM)", PALETTE["orange"], "^"),
    ]
    for crit, label, color, marker in styles:
        traj = data["sensor_placements"][crit]["trajectory"]
        steps = [int(t["n_sensors"]) for t in traj if int(t["n_sensors"]) >= 1]
        gammas = [_finite_float(t["collinearity_all"]) for t in traj if int(t["n_sensors"]) >= 1]
        ax2.plot(
            steps,
            gammas,
            color=color,
            marker=marker,
            linewidth=2.0,
            markersize=6.2,
            label=f"{label} (final γ={gammas[-1]:.2f})",
            zorder=4,
        )

    ax2.axhline(
        15.0,
        color=PALETTE["vermilion"],
        linestyle="--",
        linewidth=1.3,
        label="Practical threshold (γ_max = 15)",
        zorder=2,
    )
    ax2.set_yscale("log")
    ax2.set_xticks(range(1, 7))
    ax2.set_xlabel("Number of Selected SCADA Sensors (out of 36)")
    ax2.set_ylabel("Full-Set Brun Collinearity Index γ (log scale)")
    ax2.set_title("(b) Optimal Calibration Subset Selection on L-Town")
    ax2.legend(loc="upper right", fontsize=7.9)

    fig.tight_layout(w_pad=2.4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate JOSS paper figures for epanet-ident.")
    parser.add_argument("--synthetic-json", type=Path, help="JSON from benchmark_study.py --mode synthetic")
    parser.add_argument("--ltown-json", type=Path, help="JSON from benchmark_study.py --mode ltown")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("paper/figures"),
        help="Output directory for 300-DPI PNG figures (default: paper/figures)",
    )
    args = parser.parse_args()

    if args.synthetic_json is not None:
        syn_data = json.loads(args.synthetic_json.read_text(encoding="utf-8"))
        out1 = args.out_dir / "fig1_calibration_and_uq.png"
        plot_synthetic_figure(syn_data, out1)
        print(f"Wrote {out1}")

    if args.ltown_json is not None:
        lt_data = json.loads(args.ltown_json.read_text(encoding="utf-8"))
        out2 = args.out_dir / "fig2_ltown_sensor_design.png"
        plot_ltown_figure(lt_data, out2)
        print(f"Wrote {out2}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
