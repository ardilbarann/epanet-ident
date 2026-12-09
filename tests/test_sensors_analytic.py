"""Analytical tests for D/A/E-optimal calibration sensor placement and submodularity."""

from __future__ import annotations

import numpy as np
import pytest

from epanet_ident.parameters import ParameterGroup, ParameterKind
from epanet_ident.sensitivity import ScalingMode, compute_jacobian
from epanet_ident.sensors import (
    OptimalityCriterion,
    _objective_value,
    optimize_sensor_placement,
)
from epanet_ident.simulator import (
    CallableForwardModel,
    ObservationChannel,
    ObservationKind,
    ObservationSpec,
)


def _sensor_design_model() -> CallableForwardModel:
    # 3 parameters; 5 physical sensors each with 2 timesteps:
    # S0: observes p0 strongly
    # S1: observes p1 strongly
    # S2: observes p2 strongly
    # S3: noisy duplicate of p0
    # S4: weak combination of p0 + p1 + p2
    params = tuple(
        ParameterGroup(
            name=f"p{j}",
            kind=ParameterKind.DEMAND_MULTIPLIER,
            element_ids=(f"J{j}",),
            nominal=1.0,
            scale=1.0,
        )
        for j in range(3)
    )
    rows = np.array(
        [
            # S0 (t=0, 3600)
            [3.0, 0.0, 0.0],
            [2.5, 0.1, 0.0],
            # S1 (t=0, 3600)
            [0.0, 4.0, 0.0],
            [0.1, 3.0, 0.0],
            # S2 (t=0, 3600)
            [0.0, 0.0, 2.0],
            [0.0, 0.0, 2.5],
            # S3 (t=0, 3600) - redundant copy of p0
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            # S4 (t=0, 3600) - weak mixed sensor (rank-1)
            [0.4, 0.4, 0.4],
            [0.4, 0.4, 0.4],
        ],
        dtype=np.float64,
    )
    channels: list[ObservationChannel] = []
    for s_idx in range(5):
        for t_s in (0, 3600):
            channels.append(
                ObservationChannel(
                    kind=ObservationKind.PRESSURE,
                    element_id=f"S{s_idx}",
                    timestep_s=t_s,
                    noise_std=1.0,
                )
            )
    return CallableForwardModel(
        lambda th: rows @ th,
        params,
        ObservationSpec(channels=tuple(channels)),
    )


def test_d_optimal_selects_orthogonal_spanning_set_and_diminishing_returns() -> None:
    model = _sensor_design_model()
    sens = compute_jacobian(model, scaling=ScalingMode.RAW)

    res = optimize_sensor_placement(sens, budget=4, criterion=OptimalityCriterion.D_OPTIMAL)
    chosen_ids = [s.element_id for s in res.selected_sensors]
    # First 3 sensors must span all 3 parameters: {S0, S1, S2}
    assert set(chosen_ids[:3]) == {"S0", "S1", "S2"}
    assert len(res.trajectory) == 5  # step 0 + 4 steps

    # Strict monotonicity and diminishing marginal returns (submodularity)
    gains = [step.marginal_gain for step in res.trajectory[1:]]
    assert all(g > 0.0 for g in gains)
    for idx in range(len(gains) - 1):
        assert gains[idx] >= gains[idx + 1] - 1e-9

    assert res.final_identifiability is not None
    assert res.final_identifiability.numerical_rank == 3
    assert res.final_identifiability.full_set_collinearity < 2.0


def test_d_optimality_exact_submodularity_inequality() -> None:
    model = _sensor_design_model()
    sens = compute_jacobian(model, scaling=ScalingMode.RAW)
    row_map = sens.observation_spec.sensor_row_indices()
    blocks = {
        sid: sens.whitened_jacobian[rows, :].T @ sens.whitened_jacobian[rows, :]
        for sid, rows in row_map.items()
    }
    ridge = 1e-6
    f_a = blocks["pressure:S0"]
    f_b = blocks["pressure:S0"] + blocks["pressure:S1"]  # A subset of B
    for cand in ("pressure:S2", "pressure:S3", "pressure:S4"):
        delta_a = _objective_value(f_a + blocks[cand], OptimalityCriterion.D_OPTIMAL, ridge) - _objective_value(
            f_a, OptimalityCriterion.D_OPTIMAL, ridge
        )
        delta_b = _objective_value(f_b + blocks[cand], OptimalityCriterion.D_OPTIMAL, ridge) - _objective_value(
            f_b, OptimalityCriterion.D_OPTIMAL, ridge
        )
        assert delta_a >= delta_b - 1e-12
        assert delta_b >= -1e-12


def test_a_and_e_optimality_and_existing_plus_cost_budget() -> None:
    model = _sensor_design_model()
    sens = compute_jacobian(model, scaling=ScalingMode.RAW)

    # With S0 and S1 already deployed, E-optimality and A-optimality must pick S2 first!
    for crit in (OptimalityCriterion.A_OPTIMAL, OptimalityCriterion.E_OPTIMAL):
        res = optimize_sensor_placement(
            sens,
            budget=1,
            criterion=crit,
            existing_sensors=["S0", "S1"],
        )
        assert [s.element_id for s in res.existing_sensors] == ["S0", "S1"]
        assert [s.element_id for s in res.selected_sensors] == ["S2"]
        assert res.trajectory[1].marginal_gain > 0.0

    # Cost-aware placement: make S0 prohibitively expensive (cost 5.0), budget 2.5
    res_cost = optimize_sensor_placement(
        sens,
        budget=2.5,
        criterion="D",
        sensor_costs={"S0": 5.0, "S1": 1.0, "S2": 1.0, "S3": 0.5, "S4": 1.0},
    )
    assert res_cost.total_cost <= 2.5 + 1e-12
    chosen = {s.element_id for s in res_cost.selected_sensors}
    assert "S0" not in chosen
    assert {"S1", "S2", "S3"} == chosen  # S3 covers p0 cheaply (cost 0.5)!

    assert "Optimal Calibration Sensor Placement" in res_cost.to_text()
    assert "Optimal Calibration Sensor Placement" in res_cost.to_markdown()
    payload = res_cost.to_dict(json_safe=True)
    assert payload["total_cost"] == pytest.approx(2.5)
