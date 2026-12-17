"""Fundamental Diagram (FD) audit stress tests and extreme engine stress tests.

Exercises Daganzo's triangular Fundamental Diagram (q-k, v-k, and network MFD)
under dynamic bottlenecks, boundary overload, backward Rankine-Hugoniot
shockwaves, and long-horizon endurance to verify physical correctness and
zero-allocation invariants.
"""

from __future__ import annotations

import numpy as np
import pytest

from lightsim.benchmarks.single_intersection import create_single_intersection
from lightsim.core.demand import DemandProfile
from lightsim.core.engine import SimulationEngine
from lightsim.core.network import Network
from lightsim.core.signal import FixedTimeController, SignalController, SignalState
from lightsim.core.types import LinkID, NodeID, NodeType, TurnType
from lightsim.networks.grid import create_grid_network
from lightsim.utils.metrics import compute_link_delay, compute_mfd
from lightsim.utils.travel_time import estimate_link_travel_time
from lightsim.utils.validation import validate_fundamental_diagram


class _ChatteringController(SignalController):
    """Stress controller requesting a phase flip on every step."""

    def get_phase_index(
        self, node_id: NodeID, state: SignalState, net, density: np.ndarray
    ) -> int:
        n_phases = net.n_phases_per_node.get(node_id, 1)
        return (state.current_phase_idx + 1) % max(n_phases, 1)


class TestFundamentalDiagramAuditAndStress:
    """Five Fundamental-Diagram stress tests exposing unpatched FD and MFD bugs."""

    def test_fd1_dynamic_bottleneck_congested_branch_mfd_and_validation(self) -> None:
        """Under downstream bottleneck stress, MFD and FD validation must follow q = w*(kj - k) to 0."""
        vf, w, kj, Q, lanes, dt = 15.0, 5.0, 0.15, 0.5, 1, 1.0

        bottleneck_caps = np.linspace(0.0, Q, 12)
        for cap_down in bottleneck_caps:
            net = Network()
            net.add_node(NodeID(0), NodeType.ORIGIN)
            net.add_node(NodeID(1), NodeType.UNSIGNALIZED)
            net.add_node(NodeID(2), NodeType.DESTINATION)

            net.add_link(
                LinkID(0),
                NodeID(0),
                NodeID(1),
                length=vf * dt * 8,
                lanes=lanes,
                n_cells=8,
                free_flow_speed=vf,
                wave_speed=w,
                jam_density=kj,
                capacity=Q,
            )
            net.add_link(
                LinkID(1),
                NodeID(1),
                NodeID(2),
                length=vf * dt * 2,
                lanes=lanes,
                n_cells=2,
                free_flow_speed=vf,
                wave_speed=w,
                jam_density=kj,
                capacity=max(float(cap_down), 1e-9),
            )
            net.add_movement(
                LinkID(0),
                LinkID(1),
                NodeID(1),
                TurnType.THROUGH,
                turn_ratio=1.0,
                saturation_rate=float(cap_down),
            )

            demand = [DemandProfile(LinkID(0), [0.0], [Q * 1.2])]
            engine = SimulationEngine(net, dt=dt, demand_profiles=demand)
            engine.reset()
            for _ in range(400):
                engine.step()

            if cap_down == 0.0:
                mid_k = float(engine.state.density[2:6].mean())
                assert mid_k == pytest.approx(kj, abs=1e-3)
                _, mfd_q = compute_mfd(engine)
                assert mfd_q < 0.05, f"MFD reported phantom flow {mfd_q:.4f} under total jam"

        ks, qs = validate_fundamental_diagram(vf=vf, w=w, kj=kj, capacity=Q, lanes=lanes, dt=dt)
        k_crit = Q / vf
        assert (ks > k_crit * 1.5).any(), (
            "validate_fundamental_diagram() never exercised the congested branch (k > k_crit)"
        )
        for k_val, q_val in zip(ks, qs):
            expected_q = min(vf * k_val, Q, w * max(kj - k_val, 0.0)) * lanes
            assert abs(q_val - expected_q) < 1e-2, (
                f"FD mismatch at k={k_val:.4f}: got q={q_val:.4f}, expected {expected_q:.4f}"
            )

    def test_fd2_speed_density_fundamental_relation_sweep(self) -> None:
        """Sweep density k in (0, kj] and verify v(k) = max(0.1, min(vf*k, Q, w*(kj-k)) / k)."""
        vf, w, kj, Q = 15.0, 5.0, 0.15, 0.5
        net = Network()
        net.add_node(NodeID(0), NodeType.ORIGIN)
        net.add_node(NodeID(1), NodeType.DESTINATION)
        net.add_link(
            LinkID(0),
            NodeID(0),
            NodeID(1),
            length=150.0,
            lanes=1,
            n_cells=10,
            free_flow_speed=vf,
            wave_speed=w,
            jam_density=kj,
            capacity=Q,
        )
        engine = SimulationEngine(net, dt=1.0)
        engine.reset()

        for k_val in np.linspace(0.01, kj, 15):
            engine.state.density[:] = k_val
            true_q = min(vf * k_val, Q, w * max(kj - k_val, 0.0))
            expected_v = max(0.1, true_q / k_val)
            expected_tt = 150.0 / expected_v
            expected_delay = max(0.0, expected_tt - 150.0 / vf)

            assert engine.get_link_speed(LinkID(0)) == pytest.approx(expected_v, rel=1e-4)
            assert estimate_link_travel_time(engine, LinkID(0)) == pytest.approx(
                expected_tt, rel=1e-4
            )
            assert compute_link_delay(engine, LinkID(0)) == pytest.approx(
                expected_delay, rel=1e-4
            )

    def test_fd3_source_cell_injection_never_exceeds_fd_receiving_envelope(self) -> None:
        """Under V/C = 3.0 against a red signal, source injection rate must stay <= R_0(k_0)."""
        vf, w, kj, Q, dt = 15.0, 5.0, 0.15, 0.5, 1.0
        net = Network()
        net.add_node(NodeID(0), NodeType.ORIGIN)
        net.add_node(NodeID(1), NodeType.SIGNALIZED)
        net.add_node(NodeID(2), NodeType.DESTINATION)
        net.add_node(NodeID(3), NodeType.ORIGIN)
        net.add_node(NodeID(4), NodeType.DESTINATION)

        for lid, fn, tn in [(0, 0, 1), (1, 1, 2), (2, 3, 1), (3, 1, 4)]:
            net.add_link(
                LinkID(lid),
                NodeID(fn),
                NodeID(tn),
                length=90.0,
                lanes=1,
                n_cells=2,
                free_flow_speed=vf,
                wave_speed=w,
                jam_density=kj,
                capacity=Q,
            )
        m0 = net.add_movement(LinkID(0), LinkID(1), NodeID(1), TurnType.THROUGH, 1.0)
        m1 = net.add_movement(LinkID(2), LinkID(3), NodeID(1), TurnType.THROUGH, 1.0)
        net.add_phase(NodeID(1), [m0.movement_id])
        net.add_phase(NodeID(1), [m1.movement_id])

        demand = [DemandProfile(LinkID(0), [0.0], [1.5])]  # V/C = 3.0
        ctrl = FixedTimeController({NodeID(1): [10.0, 40.0]})
        engine = SimulationEngine(net, dt=dt, controller=ctrl, demand_profiles=demand)
        engine.reset()

        src_cid = engine.net.link_first_cell[LinkID(0)]
        for _ in range(300):
            k_before = float(engine.state.density[src_cid])
            r_envelope = min(Q, w * max(0.0, kj - k_before))
            entered_before = engine.state.total_entered
            engine.step()
            q_injected_rate = (engine.state.total_entered - entered_before) / dt
            assert q_injected_rate <= r_envelope + 1e-9, (
                f"FD envelope violated at source cell: k0={k_before:.4f}, "
                f"injected_rate={q_injected_rate:.4f} > R0(k0)={r_envelope:.4f}"
            )

    def test_fd4_high_backward_wave_and_super_jam_perturbation_stability(self) -> None:
        """Verify two-sided CFL when w > vf and non-negative intra-link flow under k = kj + eps."""
        vf, w, kj, Q, dt = 8.0, 16.0, 0.20, 0.85, 1.0
        bad_net = Network()
        bad_net.add_node(NodeID(0), NodeType.ORIGIN)
        bad_net.add_node(NodeID(1), NodeType.DESTINATION)
        bad_net.add_link(
            LinkID(0),
            NodeID(0),
            NodeID(1),
            length=50.0,
            lanes=1,
            n_cells=5,  # dx = 10 m < w * dt = 16 m
            free_flow_speed=vf,
            wave_speed=w,
            jam_density=kj,
            capacity=Q,
        )
        with pytest.raises(ValueError, match="CFL"):
            bad_net.compile(dt=dt)

        ok_net = Network()
        ok_net.add_node(NodeID(0), NodeType.ORIGIN)
        ok_net.add_node(NodeID(1), NodeType.DESTINATION)
        ok_net.add_link(
            LinkID(0),
            NodeID(0),
            NodeID(1),
            length=80.0,
            lanes=1,
            n_cells=5,  # dx = 16 m == max(vf, w) * dt
            free_flow_speed=vf,
            wave_speed=w,
            jam_density=kj,
            capacity=Q,
        )
        engine = SimulationEngine(
            ok_net, dt=dt, demand_profiles=[DemandProfile(LinkID(0), [0.0], [0.6])]
        )
        engine.reset()
        engine.state.density[-1] = kj + 1e-7
        engine.step()
        assert (engine.flow_model._intra_flow >= 0.0).all(), "Negative intra-link flow occurred"

    def test_fd5_grid4x4_network_mfd_collapse_and_throughput(self) -> None:
        """Grid-4x4 must deliver uncongested throughput (turn_ratio=1.0) and MFD -> 0 at jam."""
        net = create_grid_network(rows=4, cols=4, n_cells_per_link=3)
        origins = [
            link.link_id
            for link in net.links.values()
            if net.nodes[link.from_node].node_type == NodeType.ORIGIN
        ]
        demand = [DemandProfile(lid, [0.0], [0.20]) for lid in origins[:8]]
        engine = SimulationEngine(net, dt=1.0, demand_profiles=demand)
        engine.reset()
        for _ in range(1200):
            engine.step()

        assert engine.state.total_exited > engine.state.total_entered * 0.65, (
            f"Grid throughput throttled: exited={engine.state.total_exited:.1f} "
            f"of entered={engine.state.total_entered:.1f}"
        )

        engine.state.density[:] = engine.net.kj
        avg_k, avg_q = compute_mfd(engine)
        assert avg_k == pytest.approx(0.15, abs=1e-6)
        assert avg_q == pytest.approx(0.0, abs=1e-9)


class TestExtremeEngineStress:
    """Four extreme stress tests verifying IEEE-754 conservation, shockwave speed, and zero-alloc."""

    def test_stress1_extreme_gridlock_exact_mass_conservation(self) -> None:
        """V/C = 3.0 overload with throttled exits over 3,600 steps must lose zero vehicles."""
        net, _ = create_single_intersection()
        for lid in [LinkID(4), LinkID(5), LinkID(6), LinkID(7)]:
            for cell in net.links[lid].cells:
                cell.capacity = 0.05

        demand = [DemandProfile(LinkID(i), [0.0], [3.0]) for i in range(4)]
        engine = SimulationEngine(net, dt=1.0, demand_profiles=demand)
        engine.reset(seed=123)

        for _ in range(3600):
            engine.step()

        assert np.isfinite(engine.state.density).all()
        assert (engine.state.density >= 0.0).all()
        assert (engine.state.density <= engine.net.kj + 1e-12).all()
        assert engine.state.total_clamped == pytest.approx(0.0, abs=1e-9)
        np.testing.assert_allclose(
            engine.state.total_entered - engine.state.total_exited,
            engine.get_total_vehicles(),
            atol=1e-9,
        )

    def test_stress2_rapid_phase_chattering_and_dirac_demand_drain(self) -> None:
        """1 s phase chattering + 30 s Dirac burst must conserve mass and drain completely."""
        net, _ = create_single_intersection()
        demand = [DemandProfile(LinkID(i), [0.0, 30.0], [2.0, 0.0]) for i in range(4)]
        engine = SimulationEngine(
            net, dt=1.0, controller=_ChatteringController(), demand_profiles=demand
        )
        engine.reset(seed=7)

        for _ in range(2500):
            engine.step()

        assert engine.get_total_vehicles() < 1e-4, (
            f"Network failed to drain after demand ended; remaining={engine.get_total_vehicles():.4f}"
        )
        assert engine.state.total_clamped == pytest.approx(0.0, abs=1e-9)
        np.testing.assert_allclose(
            engine.state.total_entered,
            engine.state.total_exited + engine.get_total_vehicles(),
            atol=1e-9,
        )

    @pytest.mark.parametrize("dt", [0.5, 1.0, 2.0, 5.0])
    def test_stress3_rankine_hugoniot_shockwave_across_timesteps(self, dt: float) -> None:
        """Backward shockwave distance from a permanently red stop bar must match Rankine-Hugoniot."""
        vf, w, kj, Q = 15.0, 5.0, 0.15, 0.5
        n_cells = 20
        dx = max(vf, w) * dt
        net = Network()
        net.add_node(NodeID(0), NodeType.ORIGIN)
        net.add_node(NodeID(1), NodeType.SIGNALIZED)
        net.add_node(NodeID(2), NodeType.DESTINATION)
        net.add_link(
            LinkID(0),
            NodeID(0),
            NodeID(1),
            length=dx * n_cells,
            lanes=1,
            n_cells=n_cells,
            free_flow_speed=vf,
            wave_speed=w,
            jam_density=kj,
            capacity=Q,
        )
        net.add_link(
            LinkID(1),
            NodeID(1),
            NodeID(2),
            length=dx * 2,
            lanes=1,
            n_cells=2,
            free_flow_speed=vf,
            wave_speed=w,
            jam_density=kj,
            capacity=Q,
        )
        net.add_movement(LinkID(0), LinkID(1), NodeID(1), TurnType.THROUGH, 1.0)
        net.add_phase(NodeID(1), [])  # permanently RED stop bar

        # Analytical Rankine-Hugoniot shock speed: u = |q_R - q_L| / |k_R - k_L| = q_in / (kj - k_1)
        q_in = 0.30
        k_1 = q_in / vf
        u_shock = q_in / (kj - k_1)

        engine = SimulationEngine(
            net, dt=dt, demand_profiles=[DemandProfile(LinkID(0), [0.0], [q_in])]
        )
        engine.reset()
        engine.state.density[:n_cells] = k_1

        sim_time = (dx * 8) / u_shock
        n_steps = int(round(sim_time / dt))
        for _ in range(n_steps):
            engine.step()

        expected_shock_dist = u_shock * (n_steps * dt)
        excess_mass = float(((engine.state.density[:n_cells] - k_1) * dx).sum())
        measured_shock_dist = excess_mass / (kj - k_1)
        assert abs(measured_shock_dist - expected_shock_dist) <= 1.5 * dx
        assert engine.state.total_clamped == pytest.approx(0.0, abs=1e-9)

    def test_stress4_long_horizon_endurance_and_zero_buffer_reallocation(self) -> None:
        """10,000 steps on grid-4x4 must keep pre-allocated buffer IDs intact and conserve mass."""
        net = create_grid_network(rows=4, cols=4, n_cells_per_link=3)
        origins = [
            link.link_id
            for link in net.links.values()
            if net.nodes[link.from_node].node_type == NodeType.ORIGIN
        ]
        demand = [DemandProfile(lid, [0.0], [0.15]) for lid in origins[:8]]
        engine = SimulationEngine(net, dt=1.0, demand_profiles=demand, stochastic=True)
        engine.reset(seed=42)

        engine.step()
        buf_intra_id = id(engine.flow_model._intra_flow)
        buf_veh_id = id(engine._vehicles)

        for _ in range(9999):
            engine.step()

        assert id(engine.flow_model._intra_flow) == buf_intra_id
        assert id(engine._vehicles) == buf_veh_id
        assert engine.state.total_clamped == pytest.approx(0.0, abs=1e-8)
        np.testing.assert_allclose(
            engine.state.total_entered - engine.state.total_exited,
            engine.get_total_vehicles(),
            atol=1e-8,
        )
