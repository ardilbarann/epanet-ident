"""Exact analytical tests for FIM, Brun collinearity, Cramér-Rao bounds, and subset search."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from epanet_ident.identifiability import (
    analyze_identifiability,
    collinearity_index,
    compute_fim,
)
from epanet_ident.parameters import ParameterGroup, ParameterKind
from epanet_ident.reports import to_json_string
from epanet_ident.sensitivity import ScalingMode, compute_jacobian
from epanet_ident.simulator import (
    CallableForwardModel,
    ObservationChannel,
    ObservationKind,
    ObservationSpec,
)


def _linear_model(design_matrix: np.ndarray, noise_std: float = 1.0) -> CallableForwardModel:
    m, p = design_matrix.shape
    params = tuple(
        ParameterGroup(
            name=f"p{j}",
            kind=ParameterKind.DEMAND_MULTIPLIER,
            element_ids=(f"J{j}",),
            nominal=1.0,
            scale=1.0,
        )
        for j in range(p)
    )
    channels = tuple(
        ObservationChannel(
            kind=ObservationKind.PRESSURE,
            element_id=f"S{i}",
            timestep_s=0,
            noise_std=noise_std,
        )
        for i in range(m)
    )
    return CallableForwardModel(
        lambda th: design_matrix @ th,
        params,
        ObservationSpec(channels=channels),
    )


def test_exact_fim_and_orthogonal_collinearity() -> None:
    # Orthogonal columns with norms 2.0, 3.0, 5.0
    a_mat = np.array(
        [
            [2.0, 0.0, 0.0],
            [0.0, 3.0, 0.0],
            [0.0, 0.0, 5.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    model = _linear_model(a_mat, noise_std=0.5)
    sens = compute_jacobian(model, scaling=ScalingMode.RAW)
    fim = compute_fim(sens)

    # Whitened columns have norms 4, 6, 10 -> FIM diagonal is [16, 36, 100]
    np.testing.assert_allclose(fim, np.diag([16.0, 36.0, 100.0]), rtol=1e-7, atol=1e-9)
    assert collinearity_index(sens) == pytest.approx(1.0, abs=1e-12)

    report = analyze_identifiability(sens, gamma_max=15.0)
    assert report.numerical_rank == 3
    assert report.condition_number == pytest.approx(10.0 / 4.0, rel=1e-6)
    assert report.full_set_collinearity == pytest.approx(1.0, abs=1e-12)
    assert [d.cramer_rao_std for d in report.parameter_diagnostics] == pytest.approx(
        [0.25, 1.0 / 6.0, 0.1], rel=1e-6
    )
    assert report.largest_identifiable_subset.parameter_names == ("p0", "p1", "p2")


def test_exact_brun_collinearity_formula_and_exact_collinear_nullspace() -> None:
    # Two columns separated by exact angle phi => gamma = 1 / sqrt(1 - |cos(phi)|)
    phi = 0.04  # near-collinear radians
    a_near = np.array(
        [
            [1.0, math.cos(phi)],
            [0.0, math.sin(phi)],
            [0.0, 0.0],
        ],
        dtype=np.float64,
    )
    sens_near = compute_jacobian(_linear_model(a_near), scaling=ScalingMode.RAW)
    expected_gamma = 1.0 / math.sqrt(1.0 - abs(math.cos(phi)))
    assert collinearity_index(sens_near) == pytest.approx(expected_gamma, rel=1e-6)
    assert expected_gamma > 20.0

    # Exact collinearity on p1/p2 while p0 is orthogonal and p3 is insensitive (zero column)
    a_mixed = np.array(
        [
            [4.0, 0.0, 0.0, 0.0],
            [0.0, 3.0, 6.0, 0.0],
            [0.0, 4.0, 8.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    sens_mixed = compute_jacobian(_linear_model(a_mixed), scaling=ScalingMode.RAW)
    assert math.isinf(collinearity_index(sens_mixed))
    assert math.isinf(collinearity_index(sens_mixed, [1, 2]))
    assert collinearity_index(sens_mixed, [0, 2]) == pytest.approx(1.0, abs=1e-12)

    report = analyze_identifiability(sens_mixed, gamma_max=15.0)
    assert report.numerical_rank == 2
    assert math.isinf(report.condition_number)

    # Nullspace-aware Cramer-Rao: p0 keeps exact finite SE=0.25; p1, p2, p3 must be inf!
    diags = {d.name: d for d in report.parameter_diagnostics}
    assert diags["p0"].cramer_rao_std == pytest.approx(0.25, rel=1e-6)
    assert math.isinf(diags["p1"].cramer_rao_std)
    assert math.isinf(diags["p2"].cramer_rao_std)
    assert math.isinf(diags["p3"].cramer_rao_std)
    assert diags["p3"].identifiable_alone is False

    # Subset search must pick {p0, p2} (p2 has larger delta_msqr than p1!)
    sub = report.largest_identifiable_subset
    assert set(sub.parameter_names) == {"p0", "p2"}
    assert "negligible sensitivity" in sub.excluded_reasons["p3"]
    assert "confounded" in sub.excluded_reasons["p1"]

    # JSON serialization must remain strictly RFC 8259 compliant even with infinities
    parsed = json.loads(to_json_string(report.to_dict(json_safe=True)))
    assert parsed["condition_number"] == "Infinity"
    assert "Practical Parameter Identifiability Report" in report.to_markdown()
    assert "Practical Parameter Identifiability Report" in report.to_text()


def test_underdetermined_and_large_p_greedy_subset_search() -> None:
    # Underdetermined: m=2 observations, p=3 parameters -> full-set gamma must be inf
    a_under = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]], dtype=np.float64)
    sens_under = compute_jacobian(_linear_model(a_under), scaling=ScalingMode.RAW)
    assert math.isinf(collinearity_index(sens_under))

    # Large p (> 12) triggers greedy + 1-swap branch cleanly
    rng = np.random.default_rng(7)
    base = np.eye(14, dtype=np.float64)
    # Add 2 duplicate near-collinear columns -> p = 16, m = 20
    extra = np.column_stack([base[:, 0] + 1e-4 * rng.normal(size=14), base[:, 1] + 1e-4 * rng.normal(size=14)])
    a_large = np.vstack([np.hstack([base, extra]), np.zeros((6, 16))])
    sens_large = compute_jacobian(_linear_model(a_large), scaling=ScalingMode.RAW)
    report_large = analyze_identifiability(sens_large, gamma_max=15.0)
    assert len(report_large.largest_identifiable_subset.parameter_names) == 14
    assert report_large.largest_identifiable_subset.collinearity_index <= 15.0
