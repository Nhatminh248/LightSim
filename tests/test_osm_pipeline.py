"""Offline unit & integration tests for the OSM Graph ETL pipeline.

All core tests run 100% offline using synthetic NetworkX MultiDiGraphs (zero
Overpass API calls) to verify tag sanitation, undirected node classification,
two-sided CFL clamping, exact turn-ratio conservation, relative-angle phasing
on 45-degree tilted grids, and osmnx 2.x bbox compatibility.
"""

from __future__ import annotations

import math
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

import lightsim.networks.osm as osm_mod
from lightsim.core.engine import SimulationEngine
from lightsim.core.types import NodeType
from lightsim.networks.osm import (
    _parse_edge_lanes,
    _parse_lanes,
    _parse_maxspeed,
    from_osm_bbox,
    from_osm_graph,
    generate_demand,
)


def _add_two_way_edge(
    G: nx.MultiDiGraph,
    u: int,
    v: int,
    length: float | None = None,
    **attrs,
) -> None:
    """Add bidirectional edges between u and v with Euclidean length fallback."""
    if length is None:
        length = math.hypot(
            G.nodes[v]["x"] - G.nodes[u]["x"],
            G.nodes[v]["y"] - G.nodes[u]["y"],
        )
    G.add_edge(u, v, length=length, **attrs)
    G.add_edge(v, u, length=length, **attrs)


def _build_4way_graph(angles_deg: tuple[float, float, float, float], arm_len: float = 100.0) -> nx.MultiDiGraph:
    """Build a 1-intersection, 4-arm two-way graph at arbitrary leg angles."""
    G = nx.MultiDiGraph()
    G.add_node(0, x=0.0, y=0.0, highway="traffic_signals")
    for idx, deg in enumerate(angles_deg, start=1):
        rad = math.radians(deg)
        G.add_node(idx, x=arm_len * math.cos(rad), y=arm_len * math.sin(rad))
        _add_two_way_edge(G, 0, idx, length=arm_len, lanes="2", maxspeed="50")
    return G


def test_parse_lanes_and_maxspeed_sanitation() -> None:
    """Dirty OSM lanes and maxspeed tags must parse cleanly without raising."""
    # Lanes
    assert _parse_lanes(None) == (1, True)
    assert _parse_lanes(True) == (1, True)
    assert _parse_lanes(2) == (2, False)
    assert _parse_lanes("3") == (3, False)
    assert _parse_lanes("2;3") == (2, True)
    assert _parse_lanes(["2", "3"]) == (2, True)
    assert _parse_lanes("bad_tag") == (1, True)
    assert _parse_lanes(0) == (1, True)

    # Maxspeed (km/h, mph, semicolon strings, lists, out-of-range clamps)
    v_none, dirty = _parse_maxspeed(None, default_mps=13.89)
    assert v_none == pytest.approx(13.89) and dirty

    v_kmh, dirty = _parse_maxspeed("50 km/h")
    assert v_kmh == pytest.approx(50.0 / 3.6, rel=1e-6) and not dirty

    v_semi, dirty = _parse_maxspeed("40;50")
    assert v_semi == pytest.approx(40.0 / 3.6, rel=1e-6) and dirty

    v_mph, dirty = _parse_maxspeed("30 mph")
    assert v_mph == pytest.approx(30.0 * 0.44704, rel=1e-6) and not dirty

    v_list, dirty = _parse_maxspeed(["50", "40"])
    assert v_list == pytest.approx(50.0 / 3.6, rel=1e-6) and dirty

    v_text, dirty = _parse_maxspeed("VN:urban", default_mps=11.11)
    assert v_text == pytest.approx(11.11) and dirty

    v_huge, dirty = _parse_maxspeed("500", max_mps=33.33)
    assert v_huge == pytest.approx(33.33) and dirty

    v_tiny, dirty = _parse_maxspeed("1", min_mps=2.78)
    assert v_tiny == pytest.approx(2.78) and dirty


def test_undirected_degree_separates_t_junction_from_4way() -> None:
    """A two-way T-junction (directed degree 6) must NOT be misclassified as 4-way."""
    G = nx.MultiDiGraph()
    # Two interior junctions connected horizontally:
    # Node 10: 4-way intersection (neighbors: 1, 2, 3, 20)
    # Node 20: T-junction (neighbors: 10, 4, 5) -> directed degree = 6, undirected = 3
    G.add_node(10, x=0.0, y=0.0)
    G.add_node(20, x=120.0, y=0.0)
    G.add_node(1, x=-100.0, y=0.0)
    G.add_node(2, x=0.0, y=100.0)
    G.add_node(3, x=0.0, y=-100.0)
    G.add_node(4, x=220.0, y=0.0)
    G.add_node(5, x=120.0, y=100.0)

    for u, v in [(10, 1), (10, 2), (10, 3), (10, 20), (20, 4), (20, 5)]:
        _add_two_way_edge(G, u, v, lanes=2, maxspeed="50")

    net_thresh4 = from_osm_graph(G, dt=1.0, signal_degree_threshold=4)
    assert net_thresh4.validate() == []
    sig_xy = {(n.x, n.y) for n in net_thresh4.nodes.values() if n.node_type == NodeType.SIGNALIZED}
    unsig_xy = {(n.x, n.y) for n in net_thresh4.nodes.values() if n.node_type == NodeType.UNSIGNALIZED}
    assert (0.0, 0.0) in sig_xy
    assert (120.0, 0.0) in unsig_xy

    # Confirm signal_degree_threshold=3 actually propagates to _classify_node
    net_thresh3 = from_osm_graph(G, dt=1.0, signal_degree_threshold=3)
    assert net_thresh3.validate() == []
    sig_xy3 = {(n.x, n.y) for n in net_thresh3.nodes.values() if n.node_type == NodeType.SIGNALIZED}
    assert (0.0, 0.0) in sig_xy3 and (120.0, 0.0) in sig_xy3


def test_two_sided_cfl_and_short_edge_clamping() -> None:
    """Short urban edges (8m, 4m) and slow maxspeed edges must compile cleanly."""
    G = nx.MultiDiGraph()
    G.add_node(0, x=0.0, y=0.0)
    G.add_node(1, x=8.0, y=0.0)     # 8 m edge (< vf*dt = 13.89)
    G.add_node(2, x=12.0, y=0.0)    # 4 m edge (< w*dt = 5.56 AND < vf*dt)
    G.add_node(3, x=112.0, y=0.0)   # 100 m edge with very slow maxspeed "10 km/h"

    G.add_edge(0, 1, length=8.0, lanes="2", maxspeed="50")
    G.add_edge(1, 2, length=4.0, lanes="2;1", maxspeed="50")
    G.add_edge(2, 3, length=100.0, lanes="1", maxspeed="10 km/h")
    # Self-loop should be stripped cleanly
    G.add_edge(1, 1, length=5.0)

    stats: dict = {}
    net = from_osm_graph(
        G,
        dt=1.0,
        free_flow_speed=13.89,
        wave_speed=5.56,
        jam_density=1.0 / 7.5,
        capacity=0.50,
        stats_out=stats,
    )

    assert stats["self_loops_removed"] == 1
    assert stats["short_edges_cfl_clamped"] == 2
    assert stats["validation_errors"] == 0
    assert net.validate() == []

    compiled = net.compile(dt=1.0)
    assert np.all(np.maximum(compiled.vf, compiled.w) * 1.0 <= compiled.length + 1e-9)
    assert np.all((compiled.Q / compiled.vf) < compiled.kj)


def test_turn_ratio_conservation_no_boundary_uturn_leak() -> None:
    """4-way intersection must drop U-turns (incl. boundary counterparts) and conserve mass."""
    G = _build_4way_graph((0.0, 90.0, 180.0, 270.0), arm_len=90.0)
    stats: dict = {}
    net = from_osm_graph(
        G,
        dt=1.0,
        free_flow_speed=13.89,
        wave_speed=5.136842,
        jam_density=1.0 / 7.5,
        capacity=0.50,
        stats_out=stats,
    )

    assert net.validate() == []
    assert stats["validation_errors"] == 0
    assert stats["orphan_nodes_removed"] == 0

    # Each of the 4 inbound links must have exactly 3 movements (no U-turn), summing to 1.0
    by_from: dict = {}
    for mov in net.movements.values():
        by_from.setdefault(mov.from_link, []).append(mov)
    assert len(by_from) == 4
    for lid, movs in by_from.items():
        assert len(movs) == 3, f"Link {lid} expected 3 turns (no U-turn), got {len(movs)}"
        assert sum(m.turn_ratio for m in movs) == pytest.approx(1.0, abs=1e-12)

    # Full CTM simulation conservation check
    demand = generate_demand(net, rate=0.35)
    assert len(demand) == 4
    engine = SimulationEngine(network=net, dt=1.0, demand_profiles=demand)
    engine.reset()
    steps = 200
    for _ in range(steps):
        engine.step()

    total_gen = len(demand) * 0.35 * steps * 1.0
    accounted = (
        engine.demand_manager.get_total_virtual_queue()
        + engine.get_total_vehicles()
        + engine.state.total_exited
    )
    assert engine.state.total_clamped == pytest.approx(0.0, abs=1e-12)
    assert abs(total_gen - accounted) < 1e-11


def test_oneway_exit_stays_destination_no_contraflow_link() -> None:
    """OSM-1: Pure one-way exits (out_deg==0) must become DESTINATION without contraflow links."""
    G = nx.MultiDiGraph()
    G.add_node(0, x=0.0, y=0.0)
    G.add_node(1, x=100.0, y=0.0)
    G.add_node(2, x=200.0, y=0.0)
    G.add_edge(0, 1, length=100.0, oneway=True, lanes="3", maxspeed="50")
    G.add_edge(1, 2, length=100.0, oneway=True, lanes="3", maxspeed="50")

    stats: dict = {}
    net = from_osm_graph(G, dt=1.0, stats_out=stats)
    assert net.validate() == []
    assert stats["links_created"] == 2
    assert stats["node_counts"]["ORIGIN"] == 1
    assert stats["node_counts"]["DESTINATION"] == 1
    assert len(generate_demand(net, rate=0.25)) == 1


def test_two_way_lanes_halved_and_directional_tags() -> None:
    """OSM-2: Two-way OSM lanes tag represents both directions combined."""
    assert _parse_edge_lanes({"oneway": False, "lanes": "2"}) == (1, False, True)
    assert _parse_edge_lanes({"oneway": False, "lanes": "4"}) == (2, False, True)
    assert _parse_edge_lanes({"oneway": True, "lanes": "3"}) == (3, False, False)
    assert _parse_edge_lanes(
        {"oneway": False, "lanes": "4", "lanes:forward": "3", "lanes:backward": "1", "reversed": False}
    ) == (3, False, False)
    assert _parse_edge_lanes(
        {"oneway": False, "lanes": "4", "lanes:forward": "3", "lanes:backward": "1", "reversed": True}
    ) == (1, False, False)


def test_boundary_bypass_removed_and_single_phase_downgraded() -> None:
    """OSM-3 & OSM-4: Drop ORIGIN->DESTINATION bypasses and downgrade 1-phase signals."""
    G = nx.MultiDiGraph()
    # Direct boundary-to-boundary bypass edge (10 -> 11) plus collinear 1-axis tagged signal (2)
    G.add_node(10, x=0.0, y=200.0)
    G.add_node(11, x=100.0, y=200.0)
    G.add_edge(10, 11, length=100.0, oneway=True, lanes="2", maxspeed="50")

    G.add_node(1, x=0.0, y=0.0)
    G.add_node(2, x=100.0, y=0.0, highway="traffic_signals")
    G.add_node(3, x=200.0, y=0.0)
    _add_two_way_edge(G, 1, 2, length=100.0, oneway=False, lanes="2", maxspeed="50")
    _add_two_way_edge(G, 2, 3, length=100.0, oneway=False, lanes="2", maxspeed="50")

    stats: dict = {}
    net = from_osm_graph(G, dt=1.0, stats_out=stats)
    assert net.validate() == []
    assert stats["boundary_bypass_removed"] == 1
    assert stats["single_phase_downgraded"] == 1
    assert stats["node_counts"]["SIGNALIZED"] == 0
    for link in net.links.values():
        assert not (
            net.nodes[link.from_node].node_type == NodeType.ORIGIN
            and net.nodes[link.to_node].node_type == NodeType.DESTINATION
        )


def test_relative_angle_phasing_on_45_degree_tilted_grid() -> None:
    """Tilted 45-degree intersection (with jitter) must pair opposite approaches cleanly."""
    # Mirror HCMC District 1 / District 3 road axes (~45 deg / 135 deg) with realistic jitter
    G = _build_4way_graph((43.0, 134.0, 226.0, 317.0), arm_len=100.0)
    net = from_osm_graph(G, dt=1.0)
    assert net.validate() == []

    sig_nodes = [n for n in net.nodes.values() if n.node_type == NodeType.SIGNALIZED]
    assert len(sig_nodes) == 1
    center = sig_nodes[0]
    assert len(center.phases) == 2

    # For each phase, verify all inbound origin positions are collinear (~180 deg apart)
    for phase in center.phases:
        from_links = {net.movements[mid].from_link for mid in phase.movements}
        assert len(from_links) == 2
        angles = []
        for lid in from_links:
            src = net.nodes[net.links[lid].from_node]
            angles.append(math.degrees(math.atan2(center.y - src.y, center.x - src.x)) % 360.0)
        sep = abs(angles[0] - angles[1])
        sep = min(sep, 360.0 - sep)
        assert abs(sep - 180.0) < 10.0, (
            f"Phase {phase.phase_id} mixed non-opposite approaches: angles={angles}"
        )


def test_osmnx_v2_bbox_argument_order(monkeypatch: pytest.MonkeyPatch) -> None:
    """from_osm_bbox must call osmnx 2.x with bbox=(west, south, east, north)."""
    if not osm_mod.HAS_OSMNX:
        pytest.skip("osmnx not installed")

    captured: dict = {}

    def _fake_graph_from_bbox(*, bbox, network_type="all", simplify=True):
        captured["bbox"] = bbox
        captured["network_type"] = network_type
        captured["simplify"] = simplify
        return _build_4way_graph((0.0, 90.0, 180.0, 270.0), arm_len=80.0)

    monkeypatch.setattr(osm_mod.ox, "graph_from_bbox", _fake_graph_from_bbox)
    net = from_osm_bbox(
        north=10.780,
        south=10.774,
        east=106.696,
        west=106.690,
        consolidate_tolerance=None,
    )
    assert captured["bbox"] == (106.690, 10.774, 106.696, 10.780)
    assert net.validate() == []


def test_frozen_graphml_offline_etl_if_present() -> None:
    """Validate 100% offline ETL + mass conservation on the frozen Phase 1 OSM demo map."""
    graphml_path = (
        Path(__file__).resolve().parents[1]
        / "results"
        / "phase1"
        / "osm_demo"
        / "osm_raw.graphml"
    )
    if not graphml_path.exists():
        pytest.skip("Frozen OSM snapshot not generated yet (run scripts/prepare_osm_demo.py)")
    if not osm_mod.HAS_OSMNX:
        pytest.skip("osmnx not installed")

    G = osm_mod.ox.load_graphml(graphml_path)
    stats: dict = {}
    net = from_osm_graph(
        G,
        dt=1.0,
        free_flow_speed=13.89,
        wave_speed=5.136842,
        jam_density=1.0 / 7.5,
        capacity=0.50,
        consolidate_tolerance=15.0,
        stats_out=stats,
    )
    assert stats["validation_errors"] == 0
    assert net.validate() == []
    assert stats["links_created"] <= stats["consolidated_edges"]
    assert stats["two_way_lanes_halved"] > 0

    mov_from = {m.from_link for m in net.movements.values()}
    for lid, link in net.links.items():
        if net.nodes[link.to_node].node_type != NodeType.DESTINATION:
            assert lid in mov_from, f"OSM link {lid} has 0 outbound movements"

    demand = generate_demand(net, rate=0.25)
    assert len(demand) > 0
    engine = SimulationEngine(network=net, dt=1.0, demand_profiles=demand)
    engine.reset()
    steps = 120
    for _ in range(steps):
        engine.step()

    total_gen = len(demand) * 0.25 * steps * 1.0
    accounted = (
        engine.demand_manager.get_total_virtual_queue()
        + engine.get_total_vehicles()
        + engine.state.total_exited
    )
    assert engine.state.total_clamped == pytest.approx(0.0, abs=1e-12)
    assert abs(total_gen - accounted) < 1e-11


def test_oneway_exit_stays_destination_no_contraflow_link() -> None:
    """OSM-1: Pure one-way exits (out_deg==0) must become DESTINATION without contraflow links."""
    G = nx.MultiDiGraph()
    G.add_node(0, x=0.0, y=0.0)
    G.add_node(1, x=100.0, y=0.0)
    G.add_node(2, x=200.0, y=0.0)
    G.add_edge(0, 1, length=100.0, oneway=True, lanes="3", maxspeed="50")
    G.add_edge(1, 2, length=100.0, oneway=True, lanes="3", maxspeed="50")

    stats: dict = {}
    net = from_osm_graph(G, dt=1.0, stats_out=stats)
    assert net.validate() == []
    assert stats["links_created"] == 2
    assert stats["node_counts"]["ORIGIN"] == 1
    assert stats["node_counts"]["DESTINATION"] == 1
    assert len(generate_demand(net, rate=0.25)) == 1


def test_two_way_lanes_halved_and_directional_tags() -> None:
    """OSM-2: Two-way OSM lanes tag represents both directions combined."""
    assert _parse_edge_lanes({"oneway": False, "lanes": "2"}) == (1, False, True)
    assert _parse_edge_lanes({"oneway": False, "lanes": "4"}) == (2, False, True)
    assert _parse_edge_lanes({"oneway": True, "lanes": "3"}) == (3, False, False)
    assert _parse_edge_lanes(
        {"oneway": False, "lanes": "4", "lanes:forward": "3", "lanes:backward": "1", "reversed": False}
    ) == (3, False, False)
    assert _parse_edge_lanes(
        {"oneway": False, "lanes": "4", "lanes:forward": "3", "lanes:backward": "1", "reversed": True}
    ) == (1, False, False)


def test_boundary_bypass_removed_and_single_phase_downgraded() -> None:
    """OSM-3 & OSM-4: Drop ORIGIN->DESTINATION bypasses and downgrade 1-phase signals."""
    G = nx.MultiDiGraph()
    # Direct boundary-to-boundary bypass edge (10 -> 11) plus collinear 1-axis tagged signal (2)
    G.add_node(10, x=0.0, y=200.0)
    G.add_node(11, x=100.0, y=200.0)
    G.add_edge(10, 11, length=100.0, oneway=True, lanes="2", maxspeed="50")

    G.add_node(1, x=0.0, y=0.0)
    G.add_node(2, x=100.0, y=0.0, highway="traffic_signals")
    G.add_node(3, x=200.0, y=0.0)
    _add_two_way_edge(G, 1, 2, length=100.0, oneway=False, lanes="2", maxspeed="50")
    _add_two_way_edge(G, 2, 3, length=100.0, oneway=False, lanes="2", maxspeed="50")

    stats: dict = {}
    net = from_osm_graph(G, dt=1.0, stats_out=stats)
    assert net.validate() == []
    assert stats["boundary_bypass_removed"] == 1
    assert stats["single_phase_downgraded"] == 1
    assert stats["node_counts"]["SIGNALIZED"] == 0
    for link in net.links.values():
        assert not (
            net.nodes[link.from_node].node_type == NodeType.ORIGIN
            and net.nodes[link.to_node].node_type == NodeType.DESTINATION
        )
