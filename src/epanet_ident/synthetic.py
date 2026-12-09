"""Programmatic synthetic EPANET/WNTR benchmark networks for identifiability studies.

All networks are constructed purely in Python through the WNTR API in strict SI
units (meters for head/pressure/length/diameter, ``m^3/s`` for demand/flow,
dimensionless Hazen-Williams ``C``) with zero external ``.inp`` dependencies.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from epanet_ident.parameters import (
    ParameterGroup,
    demand_groups_by_zones,
    roughness_groups_by_diameter,
)

RESIDENTIAL_PATTERN: tuple[float, ...] = (
    0.55, 0.50, 0.48, 0.50, 0.60, 0.85,
    1.25, 1.45, 1.30, 1.05, 0.95, 0.92,
    0.95, 0.90, 0.88, 0.95, 1.15, 1.40,
    1.50, 1.35, 1.15, 0.95, 0.78, 0.65,
)

COMMERCIAL_PATTERN: tuple[float, ...] = (
    0.40, 0.35, 0.35, 0.38, 0.45, 0.65,
    0.95, 1.25, 1.45, 1.55, 1.60, 1.55,
    1.50, 1.55, 1.50, 1.40, 1.20, 0.95,
    0.75, 0.60, 0.50, 0.45, 0.42, 0.40,
)

RESIDENTIAL_JUNCTIONS: tuple[str, ...] = ("J1", "J2", "J5", "J6", "J9", "J10")
COMMERCIAL_JUNCTIONS: tuple[str, ...] = ("J3", "J4", "J7", "J8", "J11", "J12")


def build_looped_benchmark_network() -> Any:
    """Build a realistic 2-loop, 12-junction, 1-reservoir, 1-tank, 16-pipe 24h EPS network.

    Features:
    - Three pipe diameter / roughness cohorts:
      300 mm trunks (``C=120``), 200 mm primaries (``C=105``), 150 mm secondaries (``C=90``)
    - Two demand zones with distinct residential and commercial diurnal patterns
    - Realistic urban pressures (~26 to 53 m) and smooth balancing-tank cycling
      (~5.5 to 8.8 m) with zero negative pressures or convergence warnings.
    """
    import wntr

    wn = wntr.network.WaterNetworkModel()
    wn.options.time.duration = 24 * 3600
    wn.options.time.hydraulic_timestep = 3600
    wn.options.time.report_timestep = 3600
    wn.options.time.pattern_timestep = 3600
    wn.options.hydraulic.headloss = "H-W"

    wn.add_pattern("pat_res", list(RESIDENTIAL_PATTERN))
    wn.add_pattern("pat_com", list(COMMERCIAL_PATTERN))

    wn.add_reservoir("R1", base_head=85.0, coordinates=(0.0, 500.0))
    wn.add_tank(
        "T1",
        elevation=64.0,
        init_level=6.0,
        min_level=1.5,
        max_level=12.0,
        diameter=18.0,
        coordinates=(1800.0, 900.0),
    )

    junctions: tuple[tuple[str, float, str, float, tuple[float, float]], ...] = (
        ("J1", 0.008, "pat_res", 32.0, (400.0, 500.0)),
        ("J2", 0.010, "pat_res", 30.0, (800.0, 500.0)),
        ("J3", 0.012, "pat_com", 28.0, (1200.0, 500.0)),
        ("J4", 0.009, "pat_com", 27.0, (1600.0, 500.0)),
        ("J5", 0.009, "pat_res", 35.0, (400.0, 900.0)),
        ("J6", 0.011, "pat_res", 33.0, (800.0, 900.0)),
        ("J7", 0.013, "pat_com", 31.0, (1200.0, 900.0)),
        ("J8", 0.008, "pat_com", 30.0, (1600.0, 900.0)),
        ("J9", 0.010, "pat_res", 29.0, (400.0, 100.0)),
        ("J10", 0.014, "pat_res", 26.0, (800.0, 100.0)),
        ("J11", 0.012, "pat_com", 25.0, (1200.0, 100.0)),
        ("J12", 0.015, "pat_com", 24.0, (1600.0, 100.0)),
    )
    for jid, dem, pat, elev, coord in junctions:
        wn.add_junction(
            jid,
            base_demand=dem,
            demand_pattern=pat,
            elevation=elev,
            coordinates=coord,
        )

    pipes: tuple[tuple[str, str, str, float, float, float], ...] = (
        ("P1", "R1", "J1", 600.0, 0.30, 120.0),
        ("P2", "J1", "J2", 500.0, 0.30, 120.0),
        ("P3", "J2", "J3", 500.0, 0.30, 120.0),
        ("P4", "J3", "J4", 500.0, 0.20, 105.0),
        ("P5", "J1", "J5", 450.0, 0.20, 105.0),
        ("P6", "J5", "J6", 450.0, 0.20, 105.0),
        ("P7", "J6", "J7", 450.0, 0.20, 105.0),
        ("P8", "J7", "J8", 450.0, 0.20, 105.0),
        ("P9", "J4", "J8", 450.0, 0.15, 90.0),
        ("P10", "J2", "J6", 450.0, 0.15, 90.0),
        ("P11", "J1", "J9", 450.0, 0.20, 105.0),
        ("P12", "J9", "J10", 450.0, 0.15, 90.0),
        ("P13", "J10", "J11", 450.0, 0.15, 90.0),
        ("P14", "J11", "J12", 450.0, 0.15, 90.0),
        ("P15", "J4", "J12", 450.0, 0.15, 90.0),
        ("P16", "J8", "T1", 350.0, 0.30, 120.0),
    )
    for pid, u, v, length_m, diam_m, rough_c in pipes:
        wn.add_pipe(
            pid,
            u,
            v,
            length=length_m,
            diameter=diam_m,
            roughness=rough_c,
        )

    return wn


def build_confounded_zone_network() -> Any:
    """Build a compact 4-junction zone exhibiting textbook roughness-vs-demand confounding.

    Under Hazen-Williams headloss ``dh ~ (Q / C)^1.852``, scaling uniform pipe
    roughness ``C`` and uniform demand ``Q`` by the same factor leaves all nodal
    pressures invariant when no flow meter is installed. Adding a single inlet
    flow meter on ``P1`` immediately breaks this collinearity.
    """
    import wntr

    wn = wntr.network.WaterNetworkModel()
    wn.options.time.duration = 12 * 3600
    wn.options.time.hydraulic_timestep = 3600
    wn.options.time.report_timestep = 3600
    wn.options.time.pattern_timestep = 3600
    wn.options.hydraulic.headloss = "H-W"

    pattern = [0.6, 0.7, 0.9, 1.1, 1.3, 1.4, 1.3, 1.1, 1.0, 1.2, 1.35, 1.0]
    wn.add_pattern("pat_zone", pattern)

    wn.add_reservoir("R1", base_head=75.0, coordinates=(0.0, 0.0))
    wn.add_junction("J1", base_demand=0.010, demand_pattern="pat_zone", elevation=20.0, coordinates=(400.0, 0.0))
    wn.add_junction("J2", base_demand=0.012, demand_pattern="pat_zone", elevation=18.0, coordinates=(800.0, 0.0))
    wn.add_junction("J3", base_demand=0.010, demand_pattern="pat_zone", elevation=16.0, coordinates=(1200.0, 0.0))
    wn.add_junction("J4", base_demand=0.015, demand_pattern="pat_zone", elevation=15.0, coordinates=(1600.0, 0.0))

    wn.add_pipe("P1", "R1", "J1", length=500.0, diameter=0.20, roughness=100.0)
    wn.add_pipe("P2", "J1", "J2", length=500.0, diameter=0.20, roughness=100.0)
    wn.add_pipe("P3", "J2", "J3", length=500.0, diameter=0.20, roughness=100.0)
    wn.add_pipe("P4", "J3", "J4", length=500.0, diameter=0.20, roughness=100.0)
    return wn


def default_benchmark_parameters(wn: Any) -> list[ParameterGroup]:
    """Return the 5 canonical calibration parameters for the looped benchmark network."""
    roughness_groups = roughness_groups_by_diameter(wn)
    demand_groups = demand_groups_by_zones(
        wn,
        {
            "demand_residential": RESIDENTIAL_JUNCTIONS,
            "demand_commercial": COMMERCIAL_JUNCTIONS,
        },
    )
    return [*roughness_groups, *demand_groups]


def default_benchmark_timesteps(step_hours: int = 2) -> tuple[int, ...]:
    """Return evenly spaced 24-hour EPS report timesteps in seconds."""
    if step_hours < 1 or 24 % step_hours != 0:
        raise ValueError(f"step_hours must divide 24 evenly, got {step_hours}.")
    return tuple(h * 3600 for h in range(0, 25, step_hours))


def write_benchmark_inp(
    path: str | Path,
    *,
    network: Literal["looped", "confounded"] = "looped",
) -> Path:
    """Write a synthetic benchmark network to an EPANET ``.inp`` file."""
    import wntr

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wn = (
        build_looped_benchmark_network()
        if network == "looped"
        else build_confounded_zone_network()
    )
    wntr.network.io.write_inpfile(wn, str(out_path))
    return out_path
