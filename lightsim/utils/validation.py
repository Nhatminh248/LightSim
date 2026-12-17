"""Validation utilities for LightSim networks, state, and demand."""

from __future__ import annotations

import logging
from typing import Sequence

import numpy as np

from ..core.engine import SimulationEngine
from ..core.network import CompiledNetwork, Network
from ..core.demand import DemandProfile
from ..core.types import FLOAT, LinkID, NodeID, NodeType, TurnType

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Network-level validation helpers
# ---------------------------------------------------------------------------

def validate_network(network: Network) -> list[str]:
    """Run all validation checks on a ``Network`` and return warnings.

    This is a convenience wrapper around ``network.validate()``.
    """
    return network.validate()


def check_density_health(density: np.ndarray, net: CompiledNetwork) -> list[str]:
    """Check a density array for non-finite values and out-of-range entries.

    Returns a list of warning strings (empty means healthy).
    """
    warnings: list[str] = []
    bad = ~np.isfinite(density)
    if bad.any():
        warnings.append(
            f"{int(bad.sum())} cells have NaN/Inf density"
        )
    over = density > net.kj
    if over.any():
        warnings.append(
            f"{int(over.sum())} cells exceed jam density"
        )
    neg = density < 0
    if neg.any():
        warnings.append(
            f"{int(neg.sum())} cells have negative density"
        )
    return warnings


def validate_demand_profiles(
    profiles: Sequence[DemandProfile],
) -> list[str]:
    """Validate a list of demand profiles and return warning strings.

    Checks that all flow rates are non-negative and that time_points
    are monotonically non-decreasing.
    """
    warnings: list[str] = []
    for p in profiles:
        rates = np.asarray(p.flow_rates)
        if (rates < 0).any():
            warnings.append(
                f"DemandProfile link {p.link_id}: "
                f"negative flow_rates detected"
            )
        tp = np.asarray(p.time_points)
        if len(tp) > 1 and (np.diff(tp) < 0).any():
            warnings.append(
                f"DemandProfile link {p.link_id}: "
                f"time_points are not monotonically non-decreasing"
            )
    return warnings


def validate_fundamental_diagram(
    vf: float = 13.89,
    w: float = 5.56,
    kj: float = 0.15,
    capacity: float = 0.5,
    lanes: int = 1,
    dt: float = 1.0,
    n_density_points: int = 50,
    sim_steps: int = 200,
) -> tuple[np.ndarray, np.ndarray]:
    """Run single-link simulations at various demand levels and return (k, q).

    Verifies that the CTM reproduces the triangular fundamental diagram.

    Returns
    -------
    densities : ndarray
        Observed average densities (veh/m/lane).
    flows : ndarray
        Observed average flows (veh/s).
    """
    n_ff = max(1, n_density_points // 2)
    n_cg = max(1, n_density_points - n_ff)
    cell_len = max(vf, w) * dt

    densities: list[float] = []
    flows: list[float] = []

    # --- 1. Free-flow branch: demand-driven on an unobstructed 10-cell link ---
    for rate in np.linspace(0.0, capacity * lanes, n_ff):
        net = Network()
        net.add_node(NodeID(0), NodeType.ORIGIN)
        net.add_node(NodeID(1), NodeType.DESTINATION)
        net.add_link(
            LinkID(0),
            from_node=NodeID(0),
            to_node=NodeID(1),
            length=cell_len * 10,
            lanes=lanes,
            n_cells=10,
            free_flow_speed=vf,
            wave_speed=w,
            jam_density=kj,
            capacity=capacity,
        )
        profile = DemandProfile(
            link_id=LinkID(0),
            time_points=[0.0],
            flow_rates=[float(rate)],
        )
        engine = SimulationEngine(
            network=net,
            dt=dt,
            demand_profiles=[profile],
        )
        engine.reset()
        for _ in range(sim_steps):
            engine.step()

        mid_cells = list(range(3, 7))
        k = float(engine.state.density[mid_cells].mean())
        q = float(engine.flow_model._intra_flow[mid_cells].mean() / dt)
        densities.append(k)
        flows.append(q)

    # --- 2. Congested branch: dynamic downstream bottleneck sweep Q -> 0 ---
    k_crit = capacity / vf
    for cap_down in np.linspace(capacity * lanes, 0.0, n_cg):
        net = Network()
        net.add_node(NodeID(0), NodeType.ORIGIN)
        net.add_node(NodeID(1), NodeType.UNSIGNALIZED)
        net.add_node(NodeID(2), NodeType.DESTINATION)
        net.add_link(
            LinkID(0),
            from_node=NodeID(0),
            to_node=NodeID(1),
            length=cell_len * 8,
            lanes=lanes,
            n_cells=8,
            free_flow_speed=vf,
            wave_speed=w,
            jam_density=kj,
            capacity=capacity,
        )
        net.add_link(
            LinkID(1),
            from_node=NodeID(1),
            to_node=NodeID(2),
            length=cell_len * 2,
            lanes=lanes,
            n_cells=2,
            free_flow_speed=vf,
            wave_speed=w,
            jam_density=kj,
            capacity=max(float(cap_down) / lanes, 1e-9),
        )
        net.add_movement(
            LinkID(0),
            LinkID(1),
            NodeID(1),
            TurnType.THROUGH,
            turn_ratio=1.0,
            saturation_rate=float(cap_down),
        )
        profile = DemandProfile(
            link_id=LinkID(0),
            time_points=[0.0],
            flow_rates=[capacity * lanes * 1.2],
        )
        engine = SimulationEngine(
            network=net,
            dt=dt,
            demand_profiles=[profile],
        )
        engine.reset()
        # Seed upstream link near congested equilibrium so even weak bottlenecks
        # settle cleanly within sim_steps, then measure true engine flux.
        k_eq = min(kj, max(k_crit, kj - float(cap_down) / (w * lanes)))
        engine.state.density[:8] = k_eq
        for _ in range(sim_steps):
            engine.step()

        mid_cells = list(range(2, 6))
        k = float(engine.state.density[mid_cells].mean())
        q = float(engine.flow_model._intra_flow[mid_cells].mean() / dt)
        densities.append(k)
        flows.append(q)

    return np.array(densities), np.array(flows)
