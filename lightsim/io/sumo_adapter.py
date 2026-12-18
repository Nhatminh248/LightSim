"""SUMO / RESCO XML adapter for LightSim.

Converts a SUMO road network (``.net.xml``) and expanded route file
(``.rou.xml`` with ``<vehicle><route edges="..."/></vehicle>``) into a
validated LightSim ``Network`` with time-varying ``DemandProfile`` objects,
empirical turning ratios, and native ``FixedTime`` signal schedules.

Design principles (zero-tuning physical alignment):
  - Free-flow speed ``vf`` is read directly from each SUMO edge.
  - Jam density ``kj`` is derived analytically from the SUMO ``<vType>``
    (``1 / (length + minGap)``) when not overridden.
  - Backward wave speed ``w`` enforces a strict triangular FD per link
    (``w = Q / (kj - Q / vf)``) with two-sided CFL clamping
    (``max(vf, w) * dt <= dx``) and ``k_crit < kj``.
  - Mixed-arrival edges (edges where some vehicles finish their trip while
    others continue downstream) attach a 1-cell sink stub with exact
    empirical exit probability so network throughput matches SUMO cleanly.
"""

from __future__ import annotations

import math
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..core.demand import DemandProfile
from ..core.network import Network
from ..core.types import LinkID, MovementID, NodeID, NodeType, TurnType

try:
    import sumolib
    HAS_SUMOLIB = True
except ImportError:
    HAS_SUMOLIB = False


_GREEN_CHARS = frozenset(("G", "g", "s"))


@dataclass
class SumoAdapterResult:
    """Bundle returned by :func:`load_sumo_network`."""

    network: Network
    demand_profiles: list[DemandProfile]
    fixed_green_times: dict[NodeID, list[float]]
    edge_to_link: dict[str, LinkID]
    tl_to_node: dict[str, NodeID]
    node_to_tl: dict[NodeID, str]
    phase_map: dict[str, list[int]]
    stats: dict[str, Any] = field(default_factory=dict)


def _parse_vtype_jam_density(rou_xml: Path, default_kj: float = 1.0 / 7.5) -> tuple[float, dict[str, float]]:
    """Extract ``kj = 1 / (length + minGap)`` from the first ``<vType>`` in *rou_xml*."""
    root = ET.parse(rou_xml).getroot()
    vt = root.find("vType")
    if vt is None:
        return default_kj, {"length": 5.0, "minGap": 2.5, "kj": default_kj}
    length = float(vt.attrib.get("length", "5.0"))
    min_gap = float(vt.attrib.get("minGap", "2.5"))
    spacing = max(length + min_gap, 1e-6)
    kj = 1.0 / spacing
    return kj, {"length": length, "minGap": min_gap, "kj": kj}


def _compute_link_fd_and_cells(
    length: float,
    vf_raw: float,
    jam_density: float,
    capacity_per_lane: float,
    dt: float,
    min_cell_length: float,
) -> tuple[float, int, float, float, float, bool]:
    """Compute strict triangular FD parameters and two-sided CFL cell count.

    Returns ``(safe_len, n_cells, vf_eff, w_eff, cap_eff, was_clamped)``.
    """
    safe_len = max(float(length), 1.0)
    vf = max(float(vf_raw), 1.0)

    # Guarantee k_crit = Q / vf < kj with strict triangular wave speed w = Q / (kj - k_crit)
    cap_eff = float(capacity_per_lane)
    if cap_eff / vf >= 0.90 * jam_density:
        cap_eff = 0.70 * vf * jam_density
    k_crit = cap_eff / vf
    w = cap_eff / max(jam_density - k_crit, 1e-9)

    cfl_min = max(vf, w) * dt
    target_dx = max(float(min_cell_length), cfl_min)

    if safe_len >= cfl_min:
        n_cells = max(1, int(safe_len / target_dx))
        while n_cells > 1 and (safe_len / n_cells) < cfl_min - 1e-9:
            n_cells -= 1
        vf_eff, w_eff, was_clamped = vf, w, False
    else:
        max_speed = (safe_len / dt) * 0.95
        vf_eff = min(vf, max_speed)
        w_eff = min(w, max_speed)
        n_cells = 1
        was_clamped = True

    # Re-verify k_crit < kj after any short-edge speed clamping
    if cap_eff / vf_eff >= jam_density:
        q_tri_max = (vf_eff * w_eff * jam_density) / (vf_eff + w_eff)
        cap_eff = min(cap_eff, 0.95 * q_tri_max)

    return safe_len, n_cells, vf_eff, w_eff, cap_eff, was_clamped


def _extract_tl_green_phases(tl: Any, dt: float) -> list[dict[str, Any]]:
    """Extract green phases and their following clearance intervals from a SUMO TL.

    LightSim's ``SignalManager`` executes ``ceil(yellow/dt)`` yellow ticks plus
    ``max(1, ceil(all_red/dt))`` all-red ticks on each transition. When SUMO has
    a pure yellow phase of duration ``Y >= 2*dt`` and ``all_red == 0``, mapping
    ``(yellow = Y - dt, all_red = dt)`` reproduces SUMO's exact ``Y``-second
    intergreen clearance.
    """
    progs = tl.getPrograms()
    if not progs:
        return []
    prog = progs.get("0") or next(iter(progs.values()))
    phases = prog.getPhases()
    if not phases:
        return []

    def _is_green(state: str) -> bool:
        return any(c in _GREEN_CHARS for c in state) and ("y" not in state)

    green_indices = [i for i, p in enumerate(phases) if _is_green(p.state)]
    if not green_indices:
        return []

    n = len(phases)
    extracted: list[dict[str, Any]] = []
    for pos, g_idx in enumerate(green_indices):
        gp = phases[g_idx]
        next_g = green_indices[(pos + 1) % len(green_indices)]
        y_dur = 0.0
        ar_dur = 0.0
        k = (g_idx + 1) % n
        while k != next_g and k != g_idx:
            st = phases[k].state
            dur = float(phases[k].duration)
            if "y" in st:
                y_dur += dur
            elif set(st) <= {"r"}:
                ar_dur += dur
            k = (k + 1) % n

        if y_dur >= 2.0 * dt and ar_dur == 0.0:
            ls_yellow = y_dur - dt
            ls_all_red = dt
        else:
            ls_yellow = y_dur
            ls_all_red = ar_dur

        extracted.append({
            "sumo_phase_idx": g_idx,
            "duration": float(gp.duration),
            "state": gp.state,
            "sumo_yellow": y_dur,
            "sumo_all_red": ar_dur,
            "ls_yellow": ls_yellow,
            "ls_all_red": ls_all_red,
        })
    return extracted


def _parse_sumo_routes(
    rou_xml: Path,
    valid_edges: set[str],
    begin_time: float,
    end_time: float,
    bin_size_s: float,
) -> dict[str, Any]:
    """Extract binned departures, empirical transitions, and edge arrivals."""
    horizon = max(end_time - begin_time, bin_size_s)
    n_bins = max(1, int(math.ceil(horizon / bin_size_s)))

    departures: dict[str, list[int]] = defaultdict(lambda: [0] * n_bins)
    transitions: Counter[tuple[str, str]] = Counter()
    arrivals: Counter[str] = Counter()

    root = ET.parse(rou_xml).getroot()
    if root.find("vehicle") is None and root.find("trip") is not None:
        raise ValueError(
            f"Route file {rou_xml} contains unexpanded <trip> elements. "
            "Run duarouter first to produce explicit <route edges='...'/>."
        )

    total_in_window = 0
    valid_vehicles = 0
    for veh in root.findall("vehicle"):
        dep = float(veh.attrib.get("depart", "-1"))
        if not (begin_time <= dep < end_time):
            continue
        total_in_window += 1
        rt = veh.find("route")
        if rt is None:
            continue
        edges = [eid for eid in rt.attrib.get("edges", "").split() if eid in valid_edges]
        if not edges:
            continue

        valid_vehicles += 1
        bin_idx = min(n_bins - 1, int((dep - begin_time) // bin_size_s))
        departures[edges[0]][bin_idx] += 1
        arrivals[edges[-1]] += 1
        for e_from, e_to in zip(edges, edges[1:]):
            transitions[(e_from, e_to)] += 1

    return {
        "n_bins": n_bins,
        "departures": departures,
        "transitions": transitions,
        "arrivals": arrivals,
        "total_in_window": total_in_window,
        "valid_vehicles": valid_vehicles,
    }


def load_sumo_network(
    net_xml: str | Path,
    rou_xml: str | Path,
    *,
    begin_time: float = 0.0,
    end_time: float = 3600.0,
    bin_size_s: float = 300.0,
    dt: float = 1.0,
    min_cell_length: float = 15.0,
    capacity_per_lane: float = 0.50,
    jam_density: float | None = None,
    lost_time: float = 2.0,
    vclass: str = "passenger",
) -> SumoAdapterResult:
    """Load a SUMO ``.net.xml`` + expanded ``.rou.xml`` into a validated LightSim Network."""
    if not HAS_SUMOLIB:
        raise ImportError("sumolib is required for load_sumo_network().")

    t0 = time.perf_counter()
    net_path = Path(net_xml)
    rou_path = Path(rou_xml)

    parsed_kj, vtype_info = _parse_vtype_jam_density(rou_path)
    kj_val = float(jam_density) if jam_density is not None else parsed_kj

    snet = sumolib.net.readNet(str(net_path), withPrograms=True)
    passenger_edges = [
        e for e in snet.getEdges()
        if not e.isSpecial() and e.allows(vclass) and e.getFromNode().getID() != e.getToNode().getID()
    ]
    edge_map = {e.getID(): e for e in passenger_edges}
    valid_edge_ids = set(edge_map.keys())

    route_data = _parse_sumo_routes(
        rou_path, valid_edge_ids, begin_time=begin_time, end_time=end_time, bin_size_s=bin_size_s
    )
    departures: dict[str, list[int]] = route_data["departures"]
    transitions: Counter[tuple[str, str]] = route_data["transitions"]
    arrivals: Counter[str] = route_data["arrivals"]

    # Pre-compute per-edge continuation totals and legal SUMO outgoing targets
    cont_by_edge: dict[str, dict[str, int]] = defaultdict(dict)
    for (e_from, e_to), cnt in transitions.items():
        if cnt > 0 and e_from in valid_edge_ids and e_to in valid_edge_ids:
            cont_by_edge[e_from][e_to] = cnt

    sumo_legal_out: dict[str, list[str]] = {}
    for eid, edge in edge_map.items():
        fn_id = edge.getFromNode().getID()
        outs = [o.getID() for o in edge.getOutgoing() if o.getID() in valid_edge_ids]
        non_uturn = [oid for oid in outs if edge_map[oid].getToNode().getID() != fn_id]
        sumo_legal_out[eid] = non_uturn if non_uturn else outs

    # Map SUMO traffic lights and their green phases
    tl_by_id: dict[str, Any] = {}
    tl_green_phases: dict[str, list[dict[str, Any]]] = {}
    for tl in snet.getTrafficLights():
        g_phases = _extract_tl_green_phases(tl, dt=dt)
        if len(g_phases) >= 2:
            tl_by_id[tl.getID()] = tl
            tl_green_phases[tl.getID()] = g_phases

    # Build logical LightSim Network
    ls_net = Network()
    node_id_map: dict[str, NodeID] = {}
    next_nid = 0

    def _get_or_add_node(junc_id: str, ntype: NodeType, x: float, y: float) -> NodeID:
        nonlocal next_nid
        if junc_id not in node_id_map:
            nid = NodeID(next_nid)
            next_nid += 1
            node_id_map[junc_id] = nid
            ls_net.add_node(nid, ntype, x=x, y=y)
        return node_id_map[junc_id]

    def _add_aux_node(ntype: NodeType, x: float, y: float) -> NodeID:
        nonlocal next_nid
        nid = NodeID(next_nid)
        next_nid += 1
        ls_net.add_node(nid, ntype, x=x, y=y)
        return nid

    # Determine which edges are pure sinks (vehicles end here and none continue, or dead-end)
    pure_sink_edges: set[str] = set()
    mixed_sink_edges: set[str] = set()
    for eid in valid_edge_ids:
        has_cont = bool(cont_by_edge.get(eid))
        has_arr = arrivals.get(eid, 0) > 0
        if has_arr and not has_cont:
            pure_sink_edges.add(eid)
        elif has_arr and has_cont:
            mixed_sink_edges.add(eid)
        elif not has_cont and not sumo_legal_out.get(eid):
            pure_sink_edges.add(eid)

    # Identify junction incoming/outgoing connectivity to classify ORIGIN vs UNSIGNALIZED
    junc_in_count: Counter[str] = Counter()
    junc_out_count: Counter[str] = Counter()
    for eid, edge in edge_map.items():
        junc_out_count[edge.getFromNode().getID()] += 1
        if eid not in pure_sink_edges:
            junc_in_count[edge.getToNode().getID()] += 1

    tl_to_node: dict[str, NodeID] = {}
    node_to_tl: dict[NodeID, str] = {}
    for edge in passenger_edges:
        for node_obj in (edge.getFromNode(), edge.getToNode()):
            jid = node_obj.getID()
            if jid in node_id_map:
                continue
            x, y = node_obj.getCoord()[:2]
            if jid in tl_by_id:
                ntype = NodeType.SIGNALIZED
            elif junc_in_count[jid] == 0:
                ntype = NodeType.ORIGIN
            elif junc_out_count[jid] == 0:
                ntype = NodeType.DESTINATION
            else:
                ntype = NodeType.UNSIGNALIZED
            nid = _get_or_add_node(jid, ntype, float(x), float(y))
            if jid in tl_by_id:
                tl_to_node[jid] = nid
                node_to_tl[nid] = jid

    # Create LightSim links for all passenger edges
    edge_to_link: dict[str, LinkID] = {}
    link_counter = 0
    short_edges_clamped = 0

    for edge in passenger_edges:
        eid = edge.getID()
        from_nid = node_id_map[edge.getFromNode().getID()]
        to_junc = edge.getToNode()
        if eid in pure_sink_edges:
            tx, ty = to_junc.getCoord()[:2]
            to_nid = _add_aux_node(NodeType.DESTINATION, float(tx), float(ty))
        else:
            to_nid = node_id_map[to_junc.getID()]

        safe_len, n_cells, vf_eff, w_eff, cap_eff, was_clamped = _compute_link_fd_and_cells(
            length=edge.getLength(),
            vf_raw=edge.getSpeed(),
            jam_density=kj_val,
            capacity_per_lane=capacity_per_lane,
            dt=dt,
            min_cell_length=min_cell_length,
        )
        if was_clamped:
            short_edges_clamped += 1

        lid = LinkID(link_counter)
        link_counter += 1
        edge_to_link[eid] = lid
        ls_net.add_link(
            lid,
            from_node=from_nid,
            to_node=to_nid,
            length=safe_len,
            lanes=max(1, int(edge.getLaneNumber())),
            n_cells=n_cells,
            free_flow_speed=vf_eff,
            wave_speed=w_eff,
            jam_density=kj_val,
            capacity=cap_eff,
        )

    # Add 1-cell sink stubs for mixed-arrival edges and create all movements with sum(turn_ratio)==1
    edge_pair_to_mov: dict[tuple[str, str], MovementID] = {}
    always_green_movs_by_node: dict[NodeID, list[MovementID]] = defaultdict(list)
    sink_stubs_created = 0

    for edge in passenger_edges:
        eid = edge.getID()
        if eid in pure_sink_edges:
            continue

        from_lid = edge_to_link[eid]
        to_nid = ls_net.links[from_lid].to_node
        if ls_net.nodes[to_nid].node_type == NodeType.DESTINATION:
            continue

        cont_counts = cont_by_edge.get(eid, {})
        arr_cnt = arrivals.get(eid, 0) if eid in mixed_sink_edges else 0

        # Keep only continuation edges whose from_node matches to_nid (valid topology)
        valid_cont = {
            out_eid: cnt for out_eid, cnt in cont_counts.items()
            if ls_net.links[edge_to_link[out_eid]].from_node == to_nid
        }

        total_obs = sum(valid_cont.values()) + arr_cnt
        if total_obs > 0:
            ratios: list[tuple[str | None, float]] = [
                (out_eid, cnt / total_obs) for out_eid, cnt in valid_cont.items()
            ]
            if arr_cnt > 0:
                ratios.append((None, arr_cnt / total_obs))
        else:
            fallback_outs = [
                out_eid for out_eid in sumo_legal_out.get(eid, [])
                if ls_net.links[edge_to_link[out_eid]].from_node == to_nid
            ]
            if not fallback_outs:
                # Re-point truly dead-end zero-traffic link to a DESTINATION node
                tx, ty = edge.getToNode().getCoord()[:2]
                ls_net.links[from_lid].to_node = _add_aux_node(
                    NodeType.DESTINATION, float(tx), float(ty)
                )
                continue
            share = 1.0 / len(fallback_outs)
            ratios = [(out_eid, share) for out_eid in fallback_outs]

        # Normalize to exact 1.0 to avoid floating-point drift
        r_sum = sum(r for _, r in ratios)
        ratios = [(target, r / r_sum) for target, r in ratios]

        for out_eid, tr in ratios:
            if out_eid is None:
                # Create 1-cell sink stub link for vehicles finishing their trip on this edge
                to_obj = ls_net.nodes[to_nid]
                dest_nid = _add_aux_node(NodeType.DESTINATION, to_obj.x, to_obj.y)
                stub_lid = LinkID(link_counter)
                link_counter += 1
                sink_stubs_created += 1
                src_cell = ls_net.links[from_lid].cells[-1]
                stub_len = max(min_cell_length, max(src_cell.free_flow_speed, src_cell.wave_speed) * dt * 1.05)
                ls_net.add_link(
                    stub_lid,
                    from_node=to_nid,
                    to_node=dest_nid,
                    length=stub_len,
                    lanes=max(2, src_cell.lanes),
                    n_cells=1,
                    free_flow_speed=src_cell.free_flow_speed,
                    wave_speed=src_cell.wave_speed,
                    jam_density=kj_val,
                    capacity=src_cell.capacity,
                )
                mov = ls_net.add_movement(
                    from_link=from_lid,
                    to_link=stub_lid,
                    node_id=to_nid,
                    turn_type=TurnType.THROUGH,
                    turn_ratio=tr,
                )
                always_green_movs_by_node[to_nid].append(mov.movement_id)
            else:
                to_lid = edge_to_link[out_eid]
                mov = ls_net.add_movement(
                    from_link=from_lid,
                    to_link=to_lid,
                    node_id=to_nid,
                    turn_type=TurnType.THROUGH,
                    turn_ratio=tr,
                )
                edge_pair_to_mov[(eid, out_eid)] = mov.movement_id

    # Map SUMO <tlLogic> green phases -> LightSim Phases + FixedTime schedules
    fixed_green_times: dict[NodeID, list[float]] = {}
    phase_map: dict[str, list[int]] = {}

    for tl_id, tl in tl_by_id.items():
        nid = tl_to_node[tl_id]
        g_phases = tl_green_phases[tl_id]

        # Build tl_link_index -> set of LightSim MovementIDs
        link_idx_to_movs: dict[int, set[MovementID]] = defaultdict(set)
        for conn in tl.getConnections():
            in_lane, out_lane, tl_idx = conn[0], conn[1], int(conn[2])
            pair = (in_lane.getEdge().getID(), out_lane.getEdge().getID())
            mid = edge_pair_to_mov.get(pair)
            if mid is not None:
                link_idx_to_movs[tl_idx].add(mid)

        # Collect all movements at this signalized node to ensure none are permanently unserved
        node_all_movs = {
            m.movement_id for m in ls_net.movements.values() if m.node_id == nid
        }
        served_anywhere: set[MovementID] = set()
        phase_mov_sets: list[set[MovementID]] = []

        for gp in g_phases:
            state = gp["state"]
            movs_in_phase: set[MovementID] = set(always_green_movs_by_node.get(nid, []))
            for li, ch in enumerate(state):
                if ch in _GREEN_CHARS:
                    movs_in_phase.update(link_idx_to_movs.get(li, ()))
            served_anywhere.update(movs_in_phase)
            phase_mov_sets.append(movs_in_phase)

        # Any uncontrolled legal movement at this junction (e.g. free right turn) stays green
        unserved = node_all_movs - served_anywhere
        if unserved:
            for mset in phase_mov_sets:
                mset.update(unserved)

        greens: list[float] = []
        sumo_indices: list[int] = []
        for gp, mset in zip(g_phases, phase_mov_sets):
            ls_net.add_phase(
                nid,
                sorted(mset),
                min_green=5.0,
                max_green=60.0,
                yellow=gp["ls_yellow"],
                all_red=gp["ls_all_red"],
                lost_time=lost_time,
            )
            greens.append(gp["duration"])
            sumo_indices.append(gp["sumo_phase_idx"])

        fixed_green_times[nid] = greens
        phase_map[tl_id] = sumo_indices

    # Prune orphan nodes
    connected_nids: set[NodeID] = set()
    for link in ls_net.links.values():
        connected_nids.add(link.from_node)
        connected_nids.add(link.to_node)
    for nid in [n for n in list(ls_net.nodes) if n not in connected_nids]:
        del ls_net.nodes[nid]

    # Build time-varying 300s-binned DemandProfiles (relative time 0 .. horizon)
    n_bins = route_data["n_bins"]
    horizon = max(end_time - begin_time, bin_size_s)
    time_points = [i * bin_size_s for i in range(n_bins)]
    bin_durations = [
        min(bin_size_s, max(1.0, horizon - i * bin_size_s)) for i in range(n_bins)
    ]

    demand_profiles: list[DemandProfile] = []
    total_demand_vehicles = 0.0
    for eid, counts in sorted(departures.items()):
        lid = edge_to_link.get(eid)
        if lid is None:
            continue
        rates = [cnt / dur for cnt, dur in zip(counts, bin_durations)]
        if sum(rates) <= 0.0:
            continue
        total_demand_vehicles += float(sum(counts))
        demand_profiles.append(
            DemandProfile(link_id=lid, time_points=list(time_points), flow_rates=rates)
        )

    etl_ms = (time.perf_counter() - t0) * 1000.0
    val_errors = ls_net.validate()

    t_comp = time.perf_counter()
    compiled = ls_net.compile(dt=dt)
    compile_ms = (time.perf_counter() - t_comp) * 1000.0
    max_cfl = float((np.maximum(compiled.vf, compiled.w) * dt / compiled.length).max()) if compiled.n_cells > 0 else 0.0

    # Non-U-turn fringe coverage telemetry
    fringe_in_edges = {
        eid for eid, e in edge_map.items()
        if not [
            inc for inc in e.getIncoming()
            if inc.getID() in valid_edge_ids and inc.getFromNode().getID() != e.getToNode().getID()
        ]
    }
    fringe_out_edges = {
        eid for eid, e in edge_map.items()
        if not [
            out for out in e.getOutgoing()
            if out.getID() in valid_edge_ids and out.getToNode().getID() != e.getFromNode().getID()
        ]
    }
    fringe_dep = sum(sum(c) for eid, c in departures.items() if eid in fringe_in_edges)
    fringe_arr = sum(cnt for eid, cnt in arrivals.items() if eid in fringe_out_edges)
    valid_v = max(route_data["valid_vehicles"], 1)

    stats = {
        "net_xml": str(net_path.name),
        "rou_xml": str(rou_path.name),
        "begin_time_s": begin_time,
        "end_time_s": end_time,
        "bin_size_s": bin_size_s,
        "vtype": vtype_info,
        "jam_density_used": round(kj_val, 6),
        "capacity_per_lane": capacity_per_lane,
        "lost_time_s": lost_time,
        "raw_passenger_edges": len(passenger_edges),
        "short_edges_cfl_clamped": short_edges_clamped,
        "sink_stubs_created": sink_stubs_created,
        "n_nodes": len(ls_net.nodes),
        "n_links": len(ls_net.links),
        "n_cells": compiled.n_cells,
        "n_movements": compiled.n_movements,
        "n_signalized": len(tl_to_node),
        "n_phases": sum(len(g) for g in fixed_green_times.values()),
        "n_demand_profiles": len(demand_profiles),
        "total_vehicles_in_window": route_data["total_in_window"],
        "valid_vehicles_mapped": route_data["valid_vehicles"],
        "total_demand_vehicles": round(total_demand_vehicles, 2),
        "fringe_origin_pct": round(100.0 * fringe_dep / valid_v, 1),
        "fringe_dest_pct": round(100.0 * fringe_arr / valid_v, 1),
        "validation_errors": len(val_errors),
        "max_two_sided_cfl": round(max_cfl, 4),
        "etl_ms": round(etl_ms, 2),
        "compile_ms": round(compile_ms, 3),
    }

    return SumoAdapterResult(
        network=ls_net,
        demand_profiles=demand_profiles,
        fixed_green_times=fixed_green_times,
        edge_to_link=edge_to_link,
        tl_to_node=tl_to_node,
        node_to_tl=node_to_tl,
        phase_map=phase_map,
        stats=stats,
    )
