"""Diagnostic test suite for the minimalist 1D PCE mixed-traffic wrapper.

Each test corresponds directly to one diagnostic case (TC-Mix-1 .. TC-Mix-4)
used in Phase 1 to verify mathematical invariants and objectively demonstrate
the structural limitations of 1D single-class PCE scaling for car-motorcycle
streams:

- TC-Mix-1: Boundary invariants, mass conservation, and the single-PCU
  algebraic cancellation trap (w increases non-physically as vf drops).
- TC-Mix-2: Macroscopic signal-control sensitivity across alpha_mc and
  adaptive control gain (FixedTime vs. EfficientMaxPressure / SOTL).
- TC-Mix-3: Blind spot #1 -- zero longitudinal seepage when downstream cell
  reaches jam density k_j(alpha_mc).
- TC-Mix-4: Blind spot #2 -- rigid binary diverge behavior (0% vs. 100%
  through discharge) under FIFO vs. non-FIFO single-class CTM.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from lightsim.benchmarks.single_intersection import create_single_intersection
from lightsim.core.demand import DemandProfile
from lightsim.core.engine import SimulationEngine
from lightsim.core.flow_model import CTMFlowModel
from lightsim.core.mixed_traffic import (
    MixedTrafficSpec,
    apply_mixed_traffic_fd,
    compute_mixed_fd,
)
from lightsim.core.network import Network
from lightsim.core.signal import (
    EfficientMaxPressureController,
    FixedTimeController,
    SOTLController,
)
from lightsim.core.types import LinkID, NodeID, NodeType, TurnType


def _build_corridor(n_cells: int = 4, cell_length: float = 15.0, lanes: int = 1) -> Network:
    """Create a simple origin -> destination single-link corridor."""
    net = Network()
    net.add_node(NodeID(0), NodeType.ORIGIN, x=0.0, y=0.0)
    net.add_node(NodeID(1), NodeType.DESTINATION, x=n_cells * cell_length, y=0.0)
    net.add_link(
        LinkID(0),
        NodeID(0),
        NodeID(1),
        length=n_cells * cell_length,
        lanes=lanes,
        n_cells=n_cells,
    )
    return net


def _build_diverge_junction(
    cell_length: float = 15.0,
    through_ratio: float = 0.70,
    left_ratio: float = 0.30,
) -> Network:
    """Create a 1-to-2 diverge node (1 inbound cell -> through & left cells)."""
    net = Network()
    net.add_node(NodeID(0), NodeType.ORIGIN, x=0.0, y=0.0)
    net.add_node(NodeID(1), NodeType.SIGNALIZED, x=cell_length, y=0.0)
    net.add_node(NodeID(2), NodeType.DESTINATION, x=2.0 * cell_length, y=0.0)
    net.add_node(NodeID(3), NodeType.DESTINATION, x=cell_length, y=cell_length)

    net.add_link(LinkID(0), NodeID(0), NodeID(1), length=cell_length, lanes=1, n_cells=1)
    net.add_link(LinkID(1), NodeID(1), NodeID(2), length=cell_length, lanes=1, n_cells=1)
    net.add_link(LinkID(2), NodeID(1), NodeID(3), length=cell_length, lanes=1, n_cells=1)

    m_through = net.add_movement(
        LinkID(0), LinkID(1), NodeID(1), TurnType.THROUGH, turn_ratio=through_ratio
    )
    m_left = net.add_movement(
        LinkID(0), LinkID(2), NodeID(1), TurnType.LEFT, turn_ratio=left_ratio
    )
    net.add_phase(NodeID(1), [m_through.movement_id, m_left.movement_id])
    return net


def test_tc_mix1_invariants_and_single_pcu_trap() -> None:
    """TC-Mix-1: Verify FD invariants, mass conservation, and single-PCU wave anomaly."""
    # Defensive input guards
    for bad_alpha in (-0.01, 1.01, math.nan):
        with pytest.raises(ValueError, match="alpha_mc"):
            compute_mixed_fd(bad_alpha)
    with pytest.raises(ValueError, match="mode"):
        compute_mixed_fd(0.5, mode="invalid_mode")

    alphas = (0.0, 0.30, 0.60, 0.85, 1.0)
    spec = MixedTrafficSpec()
    single_fds = [compute_mixed_fd(a, mode="single_pcu", spec=spec) for a in alphas]
    dual_fds = [compute_mixed_fd(a, mode="dual_factor", spec=spec) for a in alphas]

    # Exact degeneration to the SUMO Krauss-aligned pure-car baseline at alpha = 0
    pure_car_w = spec.q_car / (spec.kj_car - spec.q_car / spec.vf_car)
    for fd in (single_fds[0], dual_fds[0]):
        assert fd.vf == pytest.approx(spec.vf_car, rel=1e-12)
        assert fd.q_max == pytest.approx(spec.q_car, rel=1e-12)
        assert fd.kj == pytest.approx(spec.kj_car, rel=1e-12)
        assert fd.w == pytest.approx(pure_car_w, rel=1e-12)
        assert fd.tau_lost_eff == pytest.approx(spec.tau_lost_car, rel=1e-12)

    # Strict triangular FD identity across all alpha levels and both modes
    for fd in single_fds + dual_fds:
        q_apex = (fd.vf * fd.w * fd.kj) / (fd.vf + fd.w)
        assert q_apex == pytest.approx(fd.q_max, rel=1e-12)
        assert 0.0 < fd.k_crit < fd.kj

    # Single-PCU algebraic cancellation trap: w rises non-physically as vf drops
    w_single = [fd.w for fd in single_fds]
    for i in range(len(w_single) - 1):
        assert w_single[i] < w_single[i + 1], (
            f"Expected single_pcu w to rise monotonically, got {w_single}"
        )

    # Dual-factor correction: w remains sub-free-flow and decreases monotonically
    w_dual = [fd.w for fd in dual_fds]
    for fd in dual_fds:
        assert 0.0 < fd.w < fd.vf
    for i in range(len(w_dual) - 1):
        assert w_dual[i] > w_dual[i + 1], (
            f"Expected dual_factor w to decrease monotonically, got {w_dual}"
        )

    # Closed-system conservation under oversaturated demand at alpha_mc = 0.85
    net = _build_corridor(n_cells=4, cell_length=15.0, lanes=1)
    params = apply_mixed_traffic_fd(net, alpha_mc=0.85, mode="dual_factor")
    assert net.validate() == []

    dt = 1.0
    rate = 1.8  # > Q(0.85) ~= 1.4401 veh/s to engage source virtual queue
    steps = 200
    engine = SimulationEngine(
        network=net,
        dt=dt,
        demand_profiles=[DemandProfile(LinkID(0), [0.0], [rate])],
    )

    # Discretization grid must remain invariant across alpha sweeps
    assert engine.net.n_cells == 4
    assert np.allclose(engine.net.length, 15.0)
    assert float((np.maximum(engine.net.vf, engine.net.w) * dt / engine.net.length).max()) <= 1.0

    engine.reset()
    for _ in range(steps):
        engine.step()

    total_generated = rate * steps * dt
    virtual_queue = engine.demand_manager.get_total_virtual_queue()
    in_network = engine.get_total_vehicles()
    exited = engine.state.total_exited

    assert params.q_max < rate
    assert virtual_queue > 0.0
    assert engine.state.total_clamped == pytest.approx(0.0, abs=1e-12)
    assert abs(total_generated - (virtual_queue + in_network + exited)) < 1e-11


def test_tc_mix2_signal_sensitivity_at_high_motorcycle_share() -> None:
    """TC-Mix-2: Macroscopic sensitivity across alpha_mc and adaptive control gain."""
    # Asymmetric mixed-traffic demand: heavy NS (0.90 veh/s/leg), light EW (0.25 veh/s/leg)
    asymmetric_demand = [
        DemandProfile(LinkID(0), [0.0], [0.90]),
        DemandProfile(LinkID(1), [0.0], [0.90]),
        DemandProfile(LinkID(2), [0.0], [0.25]),
        DemandProfile(LinkID(3), [0.0], [0.25]),
    ]
    steps = 600
    dt = 1.0
    total_generated = (0.90 + 0.90 + 0.25 + 0.25) * steps * dt

    def _run(alpha_mc: float, controller) -> tuple[float, float]:
        net, _ = create_single_intersection(lanes=1, link_length=150.0, n_cells=10)
        params = apply_mixed_traffic_fd(
            net, alpha_mc=alpha_mc, mode="dual_factor", apply_lost_time=True
        )
        assert net.validate() == []

        engine = SimulationEngine(
            network=net,
            dt=dt,
            controller=controller,
            demand_profiles=asymmetric_demand,
        )
        assert engine.net.n_cells == 80
        assert np.allclose(engine.net.length, 15.0)
        assert np.allclose(engine.net.phase_lost_time, params.tau_lost_eff)

        engine.reset()
        for _ in range(steps):
            engine.step()

        assert engine.state.total_clamped == pytest.approx(0.0, abs=1e-12)
        vq = engine.demand_manager.get_total_virtual_queue()
        in_net = engine.get_total_vehicles()
        exited = engine.state.total_exited
        assert abs(total_generated - (vq + in_net + exited)) < 1e-10
        return exited, in_net + vq

    # 1. Macroscopic capacity shift: higher motorcycle share raises throughput under FixedTime
    ft_exited_car, ft_resid_car = _run(0.0, FixedTimeController({NodeID(0): [30.0, 30.0]}))
    ft_exited_mix, ft_resid_mix = _run(0.85, FixedTimeController({NodeID(0): [30.0, 30.0]}))
    assert ft_exited_mix > ft_exited_car
    assert ft_resid_mix < ft_resid_car

    # 2. Adaptive controllers outperform symmetric FixedTime under asymmetric alpha=0.85 load
    emp_exited, emp_resid = _run(0.85, EfficientMaxPressureController())
    sotl_exited, sotl_resid = _run(0.85, SOTLController(theta=0.2))
    assert emp_exited > ft_exited_mix
    assert emp_resid < ft_resid_mix
    assert sotl_exited > ft_exited_mix
    assert sotl_resid < ft_resid_mix

    # 3. Verify apply_lost_time=False preserves original phase lost_time values
    net_keep, _ = create_single_intersection(lanes=1, link_length=150.0, n_cells=10)
    before_lost = [p.lost_time for n in net_keep.nodes.values() for p in n.phases]
    apply_mixed_traffic_fd(net_keep, alpha_mc=0.85, mode="dual_factor", apply_lost_time=False)
    after_lost = [p.lost_time for n in net_keep.nodes.values() for p in n.phases]
    assert after_lost == before_lost


def test_tc_mix3_blindspot_no_seepage_at_jam() -> None:
    """TC-Mix-3 (Blind spot #1): 1D CTM halts all flow at jam density (no seepage)."""
    net = _build_corridor(n_cells=4, cell_length=15.0, lanes=1)
    params = apply_mixed_traffic_fd(net, alpha_mc=0.85, mode="dual_factor")
    compiled = net.compile(dt=1.0)

    # Cells 0-1 carry dense mixed flow; downstream cells 2-3 are jammed at kj(0.85).
    density = np.array([0.20, 0.20, params.kj, params.kj], dtype=float)
    fm = CTMFlowModel()
    sending = fm.compute_sending_flow(density, compiled)
    receiving = fm.compute_receiving_flow(density, compiled)
    intra_flow, _ = fm.compute_flow(
        density, sending, receiving, np.empty(0, dtype=bool), compiled, dt=1.0
    )

    assert sending[1] == pytest.approx(params.q_max, rel=1e-9)
    assert receiving[2] == pytest.approx(0.0, abs=1e-12)
    assert intra_flow[1] == pytest.approx(0.0, abs=1e-12)


def test_tc_mix4_blindspot_binary_fifo_diverge() -> None:
    """TC-Mix-4 (Blind spot #2): 1D diverge is rigidly binary (0% vs. 100% discharge)."""
    through_ratio = 0.70
    left_ratio = 0.30
    net = _build_diverge_junction(
        cell_length=15.0, through_ratio=through_ratio, left_ratio=left_ratio
    )
    params = apply_mixed_traffic_fd(net, alpha_mc=0.85, mode="dual_factor")
    assert net.validate() == []
    compiled = net.compile(dt=1.0)

    # Cell 0 saturated (> k_crit ~= 0.125), through cell 1 empty, left cell 2 jammed.
    density = np.array([0.25, 0.0, params.kj], dtype=float)
    signal_mask = np.array([True, True], dtype=bool)

    fm_fifo = CTMFlowModel(fifo_diverge=True)
    S_fifo = fm_fifo.compute_sending_flow(density, compiled)
    R_fifo = fm_fifo.compute_receiving_flow(density, compiled)
    _, mov_fifo = fm_fifo.compute_flow(
        density, S_fifo, R_fifo, signal_mask, compiled, dt=1.0
    )

    fm_nonfifo = CTMFlowModel(fifo_diverge=False)
    S_nf = fm_nonfifo.compute_sending_flow(density, compiled)
    R_nf = fm_nonfifo.compute_receiving_flow(density, compiled)
    _, mov_nonfifo = fm_nonfifo.compute_flow(
        density, S_nf, R_nf, signal_mask, compiled, dt=1.0
    )

    # FIFO blocks 100% of through vehicles when left-turn pocket jams (0% discharge)
    assert mov_fifo[0] == pytest.approx(0.0, abs=1e-12)
    assert mov_fifo[1] == pytest.approx(0.0, abs=1e-12)

    # Non-FIFO releases 100% of through demand with zero lateral friction
    assert mov_nonfifo[0] == pytest.approx(through_ratio * params.q_max * 1.0, rel=1e-6)
    assert mov_nonfifo[1] == pytest.approx(0.0, abs=1e-12)
