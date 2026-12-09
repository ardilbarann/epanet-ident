"""Tests for typed calibration parameter definitions and non-mutating WNTR builders."""

from __future__ import annotations

import copy

import pytest

from epanet_ident.parameters import (
    ParameterGroup,
    ParameterKind,
    demand_groups_by_zones,
    per_element_groups,
    resolve_nominal_vector,
    roughness_groups_by_diameter,
    uniform_demand_group,
)
from epanet_ident.synthetic import build_looped_benchmark_network


def test_parameter_group_validation_and_effective_scale() -> None:
    p = ParameterGroup(
        name="emitter_j1",
        kind=ParameterKind.EMITTER_COEFF,
        element_ids=("J1",),
        nominal=0.0,
        bounds=(0.0, 0.01),
        scale=1e-4,
    )
    assert p.effective_scale() == pytest.approx(1e-4)
    assert "m^3" in p.unit

    # Zero-nominal parameter without explicit scale must raise a clear error
    p_no_scale = ParameterGroup(
        name="emitter_zero",
        kind=ParameterKind.EMITTER_COEFF,
        element_ids=("J1",),
        nominal=0.0,
    )
    with pytest.raises(ValueError, match="no explicit positive 'scale'"):
        p_no_scale.effective_scale()

    # Non-zero nominal falls back to abs(nominal)
    p_rough = ParameterGroup(
        name="r_main",
        kind=ParameterKind.ROUGHNESS,
        element_ids=("P1", "P2"),
        nominal=110.0,
        bounds=(40.0, 160.0),
    )
    assert p_rough.effective_scale() == pytest.approx(110.0)


def test_parameter_group_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        ParameterGroup(name="", kind=ParameterKind.ROUGHNESS, element_ids=("P1",))
    with pytest.raises(ValueError):
        ParameterGroup(name="dup", kind=ParameterKind.ROUGHNESS, element_ids=("P1", "P1"))
    with pytest.raises(ValueError):
        ParameterGroup(
            name="bad_bounds",
            kind=ParameterKind.ROUGHNESS,
            element_ids=("P1",),
            bounds=(100.0, 50.0),
        )
    with pytest.raises(ValueError):
        ParameterGroup(
            name="outside",
            kind=ParameterKind.ROUGHNESS,
            element_ids=("P1",),
            nominal=200.0,
            bounds=(40.0, 150.0),
        )


def test_wntr_builders_do_not_mutate_network() -> None:
    wn = build_looped_benchmark_network()
    # Add one PRV valve on a copy to test per_element_groups for VALVE_SETTING
    wn_with_valve = copy.deepcopy(wn)
    wn_with_valve.add_junction("J_VALVE", base_demand=0.002, elevation=20.0)
    wn_with_valve.add_valve(
        "V1", "J12", "J_VALVE", diameter=0.15, valve_type="PRV", initial_setting=35.0
    )

    before_roughness = {pid: wn.get_link(pid).roughness for pid in wn.pipe_name_list}
    before_demands = {
        jid: [ts.base_value for ts in wn.get_node(jid).demand_timeseries_list]
        for jid in wn.junction_name_list
    }

    r_groups = roughness_groups_by_diameter(wn)
    assert [g.name for g in r_groups] == [
        "roughness_150mm",
        "roughness_200mm",
        "roughness_300mm",
    ]
    assert [g.nominal for g in r_groups] == [90.0, 105.0, 120.0]

    binned = roughness_groups_by_diameter(wn, diameter_bins=(0.0, 0.18, 0.35))
    assert len(binned) == 2
    assert sum(len(g.element_ids) for g in binned) == len(wn.pipe_name_list)

    dem_global = uniform_demand_group(wn)
    assert len(dem_global.element_ids) == 12
    assert dem_global.nominal == pytest.approx(1.0)

    zoned = demand_groups_by_zones(wn, {"north": ["J5", "J6"], "south": ["J9", "J10"]})
    assert [g.name for g in zoned] == ["north", "south"]

    emitters = per_element_groups(wn, ParameterKind.EMITTER_COEFF, element_ids=["J4", "J12"])
    assert len(emitters) == 2
    assert all(e.nominal == 0.0 and e.scale == pytest.approx(1e-4) for e in emitters)

    valves = per_element_groups(wn_with_valve, ParameterKind.VALVE_SETTING)
    assert len(valves) == 1
    assert valves[0].name == "valve_V1"
    assert valves[0].nominal == pytest.approx(35.0)

    theta0 = resolve_nominal_vector(wn, [*r_groups, dem_global])
    assert list(theta0) == pytest.approx([90.0, 105.0, 120.0, 1.0])

    # Confirm zero mutation to wn
    assert {pid: wn.get_link(pid).roughness for pid in wn.pipe_name_list} == before_roughness
    assert {
        jid: [ts.base_value for ts in wn.get_node(jid).demand_timeseries_list]
        for jid in wn.junction_name_list
    } == before_demands
