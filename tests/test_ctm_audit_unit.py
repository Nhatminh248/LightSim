"""Unit tests auditing CTM mathematical, boundary, topology, and signal bugs in LightSim.

Expected TDD lifecycle:
  - Phase RED  (before Chặng 1.3 patches): 13/13 tests FAIL, exposing each bug.
  - Phase GREEN (after Chặng 1.3 patches): 13/13 tests PASS with exact invariants.
"""

from __future__ import annotations

import numpy as np
import pytest

from lightsim.benchmarks.single_intersection import create_single_intersection
from lightsim.core.demand import DemandProfile
from lightsim.core.engine import SimulationEngine
from lightsim.core.ev import EVTracker
from lightsim.core.flow_model import CTMFlowModel
from lightsim.core.network import Network
from lightsim.core.signal import SignalController, SignalState, WebsterController
from lightsim.core.types import FLOAT, LinkID, NodeID, NodeType, TurnType
from lightsim.networks.arterial import create_arterial_network
from lightsim.networks.grid import create_grid_network
from lightsim.utils.metrics import compute_link_delay, compute_mfd
from lightsim.utils.travel_time import estimate_link_travel_time
from scripts.phase1_config import PURE_CAR_FD


class TestAudit1CFLAndWaveValidation:
    """Group 1: Two-sided CFL (max(vf, w) * dt <= dx) and FD parameter validation."""

    def test_cfl_rejects_backward_wave_exceeding_cell_length(self) -> None:
        """When w > vf and cell_length < w * dt, compile() must raise ValueError."""
        net = Network()
        net.add_node(NodeID(0), NodeType.ORIGIN)
        net.add_node(NodeID(1), NodeType.DESTINATION)
        # vf * dt = 10 m <= 12 m (passes one-sided check), but w * dt = 15 m > 12 m
        net.add_link(
            LinkID(0),
            NodeID(0),
            NodeID(1),
            length=12.0,
            lanes=1,
            n_cells=1,
            free_flow_speed=10.0,
            wave_speed=15.0,
            jam_density=0.15,
            capacity=0.5,
        )
        with pytest.raises(ValueError, match="CFL"):
            net.compile(dt=1.0)

    def test_validate_flags_non_positive_wave_speed_and_invalid_kcrit(self) -> None:
        """Network.validate() must flag wave_speed <= 0 and k_crit >= jam_density."""
        net = Network()
        net.add_node(NodeID(0), NodeType.ORIGIN)
        net.add_node(NodeID(1), NodeType.DESTINATION)
        # Link 0: wave_speed = 0.0 (non-positive)
        net.add_link(
            LinkID(0),
            NodeID(0),
            NodeID(1),
            length=50.0,
            lanes=1,
            n_cells=1,
            free_flow_speed=10.0,
            wave_speed=0.0,
            jam_density=0.15,
            capacity=0.5,
        )
        # Link 1: k_crit = Q / vf = 2.0 / 10.0 = 0.20 >= kj (0.15)
        net.add_link(
            LinkID(1),
            NodeID(0),
            NodeID(1),
            length=50.0,
            lanes=1,
            n_cells=1,
            free_flow_speed=10.0,
            wave_speed=5.0,
            jam_density=0.15,
            capacity=2.0,
        )
        errors = net.validate()
        assert any("wave_speed" in e for e in errors), f"Missing wave_speed error: {errors}"
        assert any("k_crit" in e or "jam_density" in e for e in errors), (
            f"Missing k_crit >= jam_density error: {errors}"
        )


class TestAudit2TurnRatioConservation:
    """Group 2: Turn ratios per outbound approach must sum to 1.0 without U-turns."""

    def test_validate_flags_incomplete_turn_ratios(self) -> None:
        """If outbound movements from a link sum to != 1.0, validate() must report an error."""
        net = Network()
        net.add_node(NodeID(0), NodeType.ORIGIN)
        net.add_node(NodeID(1), NodeType.UNSIGNALIZED)
        net.add_node(NodeID(2), NodeType.DESTINATION)
        net.add_node(NodeID(3), NodeType.DESTINATION)

        net.add_link(LinkID(0), NodeID(0), NodeID(1), length=50.0, n_cells=1)
        net.add_link(LinkID(1), NodeID(1), NodeID(2), length=50.0, n_cells=1)
        net.add_link(LinkID(2), NodeID(1), NodeID(3), length=50.0, n_cells=1)

        # 0.3 + 0.4 = 0.7 != 1.0 (30% of vehicles vanish at junction)
        net.add_movement(LinkID(0), LinkID(1), NodeID(1), TurnType.THROUGH, turn_ratio=0.3)
        net.add_movement(LinkID(0), LinkID(2), NodeID(1), TurnType.RIGHT, turn_ratio=0.4)

        errors = net.validate()
        assert any("turn_ratio" in e.lower() for e in errors), (
            f"Expected turn_ratio sum error, got {errors}"
        )

    def test_grid_and_arterial_generators_sum_turn_ratios_to_one(self) -> None:
        """Grid and arterial generators must pass validate() (sum beta == 1.0) with no U-turns."""
        grid_net = create_grid_network(rows=2, cols=2)
        assert grid_net.validate() == [], f"Grid failed validation: {grid_net.validate()}"

        art_net = create_arterial_network(n_intersections=3)
        assert art_net.validate() == [], f"Arterial failed validation: {art_net.validate()}"
        for mov in art_net.movements.values():
            in_from = art_net.nodes[art_net.links[mov.from_link].from_node]
            out_to = art_net.nodes[art_net.links[mov.to_link].to_node]
            assert not (abs(in_from.x - out_to.x) < 1e-6 and abs(in_from.y - out_to.y) < 1e-6), (
                f"Movement {mov.movement_id} is an unintended U-turn"
            )


class TestAudit3SourceBoundaryAndVirtualQueue:
    """Group 3: Source boundary must follow R_0(k_0) * dt and preserve excess in virtual queue."""

    def test_source_injection_capped_by_ctm_receiving_flow(self) -> None:
        """Near jam density, source injection cannot exceed w * (kj - k_0) * lanes * dt."""
        net = Network()
        net.add_node(NodeID(0), NodeType.ORIGIN)
        net.add_node(NodeID(1), NodeType.DESTINATION)
        # dx = 50 m, w = 5 m/s, dt = 1 s => physical space is 10x larger than wave supply
        net.add_link(
            LinkID(0),
            NodeID(0),
            NodeID(1),
            length=50.0,
            lanes=1,
            n_cells=1,
            free_flow_speed=15.0,
            wave_speed=5.0,
            jam_density=0.15,
            capacity=0.5,
        )
        demand = [DemandProfile(LinkID(0), [0.0], [10.0])]
        engine = SimulationEngine(net, dt=1.0, demand_profiles=demand)
        engine.reset()

        # At k = 0.14: physical space = (0.15 - 0.14)*50 = 0.50 veh,
        # but CTM receiving limit R_0*dt = min(0.5, 5.0*(0.15 - 0.14))*1.0 = 0.05 veh.
        engine.state.density[0] = 0.14
        inj = engine.demand_manager.get_injection(t=0.0, dt=1.0, density=engine.state.density)
        np.testing.assert_allclose(inj[0], 0.05, rtol=1e-6)

    def test_virtual_queue_exact_mass_conservation(self) -> None:
        """Excess demand above R_0(k_0)*dt must be stored in virtual queue, conserving all vehicles."""
        fd = PURE_CAR_FD
        net = Network()
        net.add_node(NodeID(0), NodeType.ORIGIN)
        net.add_node(NodeID(1), NodeType.DESTINATION)
        net.add_link(
            LinkID(0),
            NodeID(0),
            NodeID(1),
            length=fd.cell_length * 4,
            lanes=1,
            n_cells=4,
            free_flow_speed=fd.vf,
            wave_speed=fd.w,
            jam_density=fd.kj,
            capacity=fd.q_max,
        )
        # Rate = 1.0 veh/s = 2 * Q => 0.5 veh/s enters, 0.5 veh/s must accumulate in virtual queue
        rate = 1.0
        n_steps = 50
        engine = SimulationEngine(
            net, dt=fd.dt, demand_profiles=[DemandProfile(LinkID(0), [0.0], [rate])]
        )
        engine.reset()
        for _ in range(n_steps):
            engine.step()

        assert hasattr(engine.demand_manager, "get_total_virtual_queue"), (
            "DemandManager is missing get_total_virtual_queue()"
        )
        d_generated = rate * n_steps * fd.dt
        n_virtual = engine.demand_manager.get_total_virtual_queue()
        n_network = engine.get_total_vehicles()
        n_exited = engine.state.total_exited

        assert n_virtual == pytest.approx(25.0, abs=1e-6)
        assert abs(d_generated - (n_virtual + n_network + n_exited)) < 1e-11


class TestAudit4FlowModelNonNegativityStopbarAndFIFO:
    """Group 4: Non-negative R(k), stop-bar capacity_factor scaling, and optional FIFO diverge."""

    def test_receiving_flow_non_negative_above_jam(self) -> None:
        """Floating-point overshoot k > kj must clamp receiving flow to 0.0, never negative."""
        net = Network()
        net.add_node(NodeID(0), NodeType.ORIGIN)
        net.add_node(NodeID(1), NodeType.DESTINATION)
        net.add_link(
            LinkID(0),
            NodeID(0),
            NodeID(1),
            length=40.0,
            lanes=1,
            n_cells=2,
            free_flow_speed=15.0,
            wave_speed=5.0,
            jam_density=0.15,
            capacity=0.5,
        )
        compiled = net.compile(dt=1.0)
        model = CTMFlowModel()
        density = np.array([0.10, 0.15 + 1e-4], dtype=FLOAT)
        r = model.compute_receiving_flow(density, compiled)
        assert (r >= 0.0).all(), f"Negative receiving flow produced: {r}"
        assert r[1] == 0.0

    def test_capacity_factor_scales_stopbar_saturation_rate(self) -> None:
        """Start-up lost-time capacity_factor must scale mov_sat_rate at the stop bar."""
        net = Network()
        net.add_node(NodeID(0), NodeType.ORIGIN)
        net.add_node(NodeID(1), NodeType.SIGNALIZED)
        net.add_node(NodeID(2), NodeType.DESTINATION)
        net.add_link(
            LinkID(0),
            NodeID(0),
            NodeID(1),
            length=30.0,
            lanes=2,
            n_cells=1,
            free_flow_speed=15.0,
            wave_speed=5.0,
            jam_density=0.15,
            capacity=0.5,
        )
        net.add_link(
            LinkID(1),
            NodeID(1),
            NodeID(2),
            length=30.0,
            lanes=2,
            n_cells=1,
            free_flow_speed=15.0,
            wave_speed=5.0,
            jam_density=0.15,
            capacity=0.5,
        )
        m0 = net.add_movement(
            LinkID(0),
            LinkID(1),
            NodeID(1),
            TurnType.THROUGH,
            turn_ratio=1.0,
            saturation_rate=0.4,
        )
        net.add_phase(NodeID(1), [m0.movement_id])
        compiled = net.compile(dt=1.0)

        model = CTMFlowModel()
        density = np.array([0.10, 0.0], dtype=FLOAT)
        s = model.compute_sending_flow(density, compiled)
        r = model.compute_receiving_flow(density, compiled)
        mask = np.ones(compiled.n_movements, dtype=FLOAT)
        cap_factor = np.array([0.5], dtype=FLOAT)

        # Expected stop-bar flow = min(S_0 * beta, sat_rate * cap_factor) = min(1.0, 0.4 * 0.5) = 0.2
        _, mov_flow = model.compute_flow(
            density, s, r, mask, compiled, dt=1.0, capacity_factor=cap_factor
        )
        np.testing.assert_allclose(mov_flow[0], 0.2, rtol=1e-6)

    def test_optional_strict_fifo_diverge(self) -> None:
        """CTMFlowModel(fifo_diverge=True) must block sibling branch when one branch is jammed."""
        net = Network()
        net.add_node(NodeID(0), NodeType.ORIGIN)
        net.add_node(NodeID(1), NodeType.UNSIGNALIZED)
        net.add_node(NodeID(2), NodeType.DESTINATION)
        net.add_node(NodeID(3), NodeType.DESTINATION)

        net.add_link(LinkID(0), NodeID(0), NodeID(1), length=50.0, n_cells=1)
        net.add_link(LinkID(1), NodeID(1), NodeID(2), length=50.0, n_cells=1)
        net.add_link(LinkID(2), NodeID(1), NodeID(3), length=50.0, n_cells=1)

        net.add_movement(LinkID(0), LinkID(1), NodeID(1), TurnType.THROUGH, turn_ratio=0.5)
        net.add_movement(LinkID(0), LinkID(2), NodeID(1), TurnType.LEFT, turn_ratio=0.5)

        compiled = net.compile(dt=1.0)
        # Cell 0 at saturation, cell 1 empty, cell 2 jammed => FIFO scale = 0 for both movements
        density = np.array([0.10, 0.0, compiled.kj[2]], dtype=FLOAT)
        mask = np.ones(compiled.n_movements, dtype=FLOAT)

        fifo_model = CTMFlowModel(fifo_diverge=True)
        s = fifo_model.compute_sending_flow(density, compiled)
        r = fifo_model.compute_receiving_flow(density, compiled)
        _, mov_flow = fifo_model.compute_flow(density, s, r, mask, compiled, dt=1.0)
        np.testing.assert_allclose(mov_flow, [0.0, 0.0], atol=1e-12)


class TestAudit5SpeedDelayAndClampingAccounting:
    """Group 5: Congested branch speed/delay/MFD at jam density and SimState.total_clamped."""

    def test_congested_speed_delay_mfd_at_jam_and_clamping_counter(self) -> None:
        """At k = kj, speed must hit 0.1 m/s floor (not Q/kj = 3.33 m/s), MFD q == 0, and total_clamped exists."""
        net = Network()
        net.add_node(NodeID(0), NodeType.ORIGIN)
        net.add_node(NodeID(1), NodeType.DESTINATION)
        net.add_link(
            LinkID(0),
            NodeID(0),
            NodeID(1),
            length=100.0,
            lanes=1,
            n_cells=5,
            free_flow_speed=15.0,
            wave_speed=5.0,
            jam_density=0.15,
            capacity=0.5,
        )
        engine = SimulationEngine(net, dt=1.0)
        engine.reset()
        assert hasattr(engine.state, "total_clamped"), "SimState is missing total_clamped"

        engine.state.density[:] = engine.net.kj
        speed = engine.get_link_speed(LinkID(0))
        tt = estimate_link_travel_time(engine, LinkID(0))
        delay = compute_link_delay(engine, LinkID(0))
        _, avg_flow = compute_mfd(engine)

        assert speed == pytest.approx(0.1, abs=1e-6)
        assert tt == pytest.approx(100.0 / 0.1, rel=1e-5)
        assert delay > 900.0
        assert avg_flow == pytest.approx(0.0, abs=1e-9)


class _FixedJumpController(SignalController):
    """Test controller: stays on phase 0 for 5 s, requests 0 -> 2, tries flipping to 1 mid-yellow."""

    def get_phase_index(
        self, node_id: NodeID, state: SignalState, net, density: np.ndarray
    ) -> int:
        if state.current_phase_idx == 0:
            if state.in_yellow:
                return 1  # attempts to change target mid-yellow
            if state.time_in_phase >= 5.0:
                return 2  # non-sequential jump 0 -> 2
            return 0
        return state.current_phase_idx


class TestAudit6SignalTransitionAndEVSafety:
    """Group 6: SignalManager target_phase_idx locking across yellow and EV yellow/all-red safety."""

    def test_signal_remembers_target_phase_across_yellow_and_ev_stops(self) -> None:
        """Target phase locked at yellow onset must persist, all_red must use prev phase, and EV must stop."""
        net, _ = create_single_intersection()
        net.nodes[NodeID(0)].phases[0].yellow = 2.0
        net.nodes[NodeID(0)].phases[0].all_red = 4.0
        movs_p1 = list(net.nodes[NodeID(0)].phases[1].movements)
        net.add_phase(NodeID(0), movs_p1[:1], yellow=2.0, all_red=1.0)

        engine = SimulationEngine(net, dt=1.0, controller=_FixedJumpController())
        engine.reset()

        ev = EVTracker(engine, route=[LinkID(0), LinkID(5)])
        ev.state.progress = 0.90

        for _ in range(5):
            engine.step()

        sig = engine.signal_manager.states[NodeID(0)]
        assert sig.in_yellow is True
        assert ev._is_green_for_ev(LinkID(0), NodeID(0)) is False, "EV ran a yellow light"

        engine.step()
        engine.step()
        assert sig.in_yellow is False
        assert sig.in_all_red is True
        assert sig.current_phase_idx == 2, f"Expected locked target phase 2, got {sig.current_phase_idx}"
        assert ev._is_green_for_ev(LinkID(0), NodeID(0)) is False, "EV ran an all-red light"

        # Phase 0 had all_red=4.0s, whereas Phase 1 had all_red=2.0s; after 3 steps still in all-red
        for _ in range(3):
            engine.step()
        assert sig.in_all_red is True, "SignalManager used wrong phase's all_red after non-sequential jump"


class TestAudit7GridBypassAndWebster:
    """Group 7: Boundary bypass links in grid.py and flow-ratio inflation in WebsterController."""

    def test_grid_4x4_has_no_boundary_bypass_or_duplicate_links(self) -> None:
        """create_grid_network(4, 4) must not connect ORIGIN directly to DESTINATION or duplicate links."""
        net = create_grid_network(rows=4, cols=4, n_cells_per_link=3)

        bypass_links = [
            lid
            for lid, link in net.links.items()
            if net.nodes[link.from_node].node_type == NodeType.ORIGIN
            and net.nodes[link.to_node].node_type == NodeType.DESTINATION
        ]
        assert len(bypass_links) == 0, (
            f"Found {len(bypass_links)} ORIGIN->DESTINATION boundary bypass links in grid-4x4"
        )

        # Also check no duplicate directed (from_node, to_node) edges
        edge_pairs = [(link.from_node, link.to_node) for link in net.links.values()]
        assert len(edge_pairs) == len(set(edge_pairs)), (
            f"Found {len(edge_pairs) - len(set(edge_pairs))} duplicate directed links in grid-4x4"
        )

    def test_webster_flow_ratio_capped_by_saturation_at_jam(self) -> None:
        """WebsterController._optimize() must not inflate flow = k * vf > sat_rate on jammed stop-bar cells."""
        net, _ = create_single_intersection(
            lanes=1,
            free_flow_speed=PURE_CAR_FD.vf,
            wave_speed=PURE_CAR_FD.w,
            jam_density=PURE_CAR_FD.kj,
            capacity=PURE_CAR_FD.q_max,
        )
        ctrl = WebsterController()
        engine = SimulationEngine(net, dt=1.0, controller=ctrl)
        engine.reset()

        # At jam density k = 1/7.5: buggy flow = k * vf = 1.852 => ratio = 1.852 / 0.5 = 3.704!
        # True discharge flow cannot exceed sat_rate = 0.50 => ratio <= 1.0.
        engine.state.density[:] = PURE_CAR_FD.kj
        ctrl._optimize(NodeID(0), engine.net, engine.state.density)

        y_vals = ctrl._ema_y[NodeID(0)]
        assert all(y <= 1.0 + 1e-9 for y in y_vals), (
            f"Webster flow ratio inflated above 1.0 at jam density: {y_vals}"
        )
