"""OpenStreetMap Graph ETL importer for LightSim.

Converts an OSM road graph (downloaded via ``osmnx`` or loaded offline from a
frozen ``.graphml`` snapshot) into a validated LightSim ``Network`` ready for
SoA compilation.

Pipeline stages (Extract -> Transform -> Load):
  1. Extract: download via osmnx 2.x (or accept an offline NetworkX graph).
  2. Project & consolidate: UTM projection + optional dual-carriageway merge.
  3. Sanitize tags: parse dirty ``lanes`` / ``maxspeed`` strings safely.
  4. Discretize: enforce two-sided CFL (``max(vf, w) * dt <= dx``) and
     ``k_crit < kj`` on short urban edges.
  5. Topology & phasing: undirected degree classification, exact turn-ratio
     conservation (``sum == 1.0``), relative-angle two-phase grouping (handles
     tilted urban grids), and orphan/phase-less node cleanup.

Requires: ``pip install lightsim[osm]`` (installs osmnx).
"""

from __future__ import annotations

import math
import re
import time
from typing import Any

from ..core.network import Network
from ..core.types import LinkID, NodeID, NodeType, TurnType

try:
    import osmnx as ox
    HAS_OSMNX = True
except ImportError:
    HAS_OSMNX = False

_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
_DEFAULT_SIGNAL_TAGS: set[str] = {"traffic_signals", "traffic_signals;crossing"}


# ---------------------------------------------------------------------------
# Tag sanitation & graph topology helpers
# ---------------------------------------------------------------------------

def _parse_lanes(raw: Any, default: int = 1) -> tuple[int, bool]:
    """Parse an OSM ``lanes`` attribute safely.

    Returns ``(lanes, was_dirty_or_missing)``. Handles ints, floats, lists,
    semicolon-delimited strings (e.g. ``"2;3"``), and non-numeric garbage.
    """
    if raw is None or isinstance(raw, bool):
        return default, True

    if isinstance(raw, (list, tuple)):
        for item in raw:
            val, dirty = _parse_lanes(item, default=default)
            if not dirty:
                return val, len(raw) > 1
        return default, True

    if isinstance(raw, (int, float)):
        if math.isfinite(raw) and raw >= 1.0:
            return max(1, int(round(raw))), False
        return default, True

    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return default, True
        matches = _NUMBER_RE.findall(text)
        if not matches:
            return default, True
        val = float(matches[0])
        if not math.isfinite(val) or val < 1.0:
            return default, True
        is_clean = text.isdigit()
        return max(1, int(round(val))), not is_clean

    return default, True


def _parse_edge_lanes(edge_data: dict[str, Any], default: int = 1) -> tuple[int, bool, bool]:
    """Parse directional lane count from an OSM edge attribute dict.

    In OpenStreetMap, ``lanes`` on a two-way road (``oneway=False``) specifies
    the combined lane count across *both* directions. When OSMnx expands a
    two-way street into paired directed edges, we check ``lanes:forward`` /
    ``lanes:backward`` first and otherwise halve ``lanes`` (``max(1, n // 2)``)
    to avoid doubling link capacity.

    Returns ``(lanes_per_dir, was_dirty_or_missing, was_two_way_halved)``.
    """
    raw_oneway = edge_data.get("oneway", None)
    is_two_way = (
        raw_oneway is False
        or (isinstance(raw_oneway, str) and raw_oneway.strip().lower() in ("false", "no", "0"))
    )

    if is_two_way:
        raw_rev = edge_data.get("reversed", False)
        is_rev = (
            raw_rev is True
            or (isinstance(raw_rev, str) and raw_rev.strip().lower() in ("true", "yes", "1"))
        )
        dir_key = "lanes:backward" if is_rev else "lanes:forward"
        if edge_data.get(dir_key) is not None:
            lanes, dirty = _parse_lanes(edge_data.get(dir_key), default=default)
            return lanes, dirty, False

    raw_lanes = edge_data.get("lanes", None)
    lanes, dirty = _parse_lanes(raw_lanes, default=default)
    if is_two_way and raw_lanes is not None and lanes >= 2:
        return max(1, lanes // 2), dirty, True
    return lanes, dirty, False


def _parse_maxspeed(
    raw: Any,
    default_mps: float = 13.89,
    min_mps: float = 2.78,
    max_mps: float = 33.33,
) -> tuple[float, bool]:
    """Parse an OSM ``maxspeed`` tag into m/s.

    Returns ``(speed_mps, was_dirty_or_missing)``. Supports plain km/h
    numbers, ``"50 km/h"``, ``"50;40"``, ``"30 mph"``, and list values.
    Parsed speeds are clamped to ``[min_mps, max_mps]`` (10--120 km/h).
    """
    if raw is None or isinstance(raw, bool):
        return default_mps, True

    if isinstance(raw, (list, tuple)):
        for item in raw:
            val, dirty = _parse_maxspeed(
                item, default_mps=default_mps, min_mps=min_mps, max_mps=max_mps
            )
            if not dirty:
                return val, len(raw) > 1
        return default_mps, True

    if isinstance(raw, (int, float)):
        if math.isfinite(raw) and raw > 0.0:
            mps = float(raw) / 3.6
            clamped = min(max(mps, min_mps), max_mps)
            return clamped, (clamped != mps)
        return default_mps, True

    if isinstance(raw, str):
        text = raw.strip().lower()
        if not text:
            return default_mps, True
        matches = _NUMBER_RE.findall(text)
        if not matches:
            return default_mps, True
        num = float(matches[0])
        if not math.isfinite(num) or num <= 0.0:
            return default_mps, True

        if "mph" in text:
            mps = num * 0.44704
        elif "knot" in text:
            mps = num * 0.514444
        else:
            mps = num / 3.6

        clamped = min(max(mps, min_mps), max_mps)
        is_simple = bool(re.fullmatch(r"\d+(?:\.\d+)?(?:\s*(?:km/h|kph|mph))?", text))
        return clamped, (not is_simple or clamped != mps)

    return default_mps, True


def _undirected_degree(G: Any, node: Any) -> int:
    """Count distinct adjacent nodes to avoid MultiDiGraph double-counting.

    In a directed OSM graph, a two-way T-junction has 3 in-edges + 3 out-edges
    (``G.degree == 6``) even though only 3 road legs meet. Counting unique
    neighbors gives 3 for a T-junction and 4 for a 4-way intersection.
    Falls back to ``G.degree(node)`` for minimal mock graphs.
    """
    if hasattr(G, "predecessors") and hasattr(G, "successors"):
        neighbors = (set(G.predecessors(node)) | set(G.successors(node))) - {node}
        return len(neighbors)
    return int(G.degree(node))


def _has_signal_tag(data: dict[str, Any], signal_tags: set[str]) -> bool:
    """Check whether an OSM node attribute dict carries a traffic signal tag."""
    highway = data.get("highway", "")
    if isinstance(highway, (list, tuple, set)):
        return any(str(tag) in signal_tags for tag in highway)
    return str(highway) in signal_tags


def _classify_node(
    G: Any,
    node: Any,
    boundary_nodes: set[Any],
    signal_tags: set[str] | None = None,
    signal_degree_threshold: int = 4,
) -> NodeType:
    """Determine node type from OSM tags and undirected graph topology."""
    if node in boundary_nodes:
        # Pure one-way exit stubs (in > 0, out == 0) are DESTINATION sinks,
        # never ORIGIN entries (avoids fabricating contraflow entry links).
        if (
            hasattr(G, "in_degree")
            and hasattr(G, "out_degree")
            and G.in_degree(node) > 0
            and G.out_degree(node) == 0
        ):
            return NodeType.DESTINATION
        return NodeType.ORIGIN  # pure entries and two-way boundary nodes

    data = G.nodes[node]
    if signal_tags is None:
        signal_tags = _DEFAULT_SIGNAL_TAGS

    if _has_signal_tag(data, signal_tags):
        return NodeType.SIGNALIZED

    if _undirected_degree(G, node) >= signal_degree_threshold:
        return NodeType.SIGNALIZED

    return NodeType.UNSIGNALIZED


def _enforce_two_sided_cfl(
    length: float,
    vf: float,
    wave_speed: float,
    jam_density: float,
    capacity: float,
    dt: float,
    min_cell_length: float,
) -> tuple[float, int, float, float, float, bool]:
    """Discretize a link while guaranteeing two-sided CFL and ``k_crit < kj``.

    Returns ``(safe_length, n_cells, vf_eff, w_eff, cap_eff, was_clamped)``.
    """
    safe_length = max(float(length), 1.0)
    cfl_min = max(vf, wave_speed) * dt
    target_dx = max(min_cell_length, cfl_min)

    if safe_length >= cfl_min:
        n_cells = max(1, int(safe_length / target_dx))
        # Ensure floating-point division does not dip below cfl_min
        while n_cells > 1 and (safe_length / n_cells) < cfl_min - 1e-9:
            n_cells -= 1
        vf_eff, w_eff, was_clamped = vf, wave_speed, False
    else:
        # Short edge (< max(vf, w)*dt): collapse to 1 cell and cap speeds with 5% margin
        max_allowed_speed = (safe_length / dt) * 0.95
        vf_eff = min(vf, max_allowed_speed)
        w_eff = min(wave_speed, max_allowed_speed)
        n_cells = 1
        was_clamped = True

    # Guarantee k_crit = Q / vf_eff < kj (even on slow maxspeed or short clamped edges)
    cap_eff = capacity
    if cap_eff / vf_eff >= jam_density:
        q_tri_max = (vf_eff * w_eff * jam_density) / (vf_eff + w_eff)
        cap_eff = min(capacity, 0.99 * q_tri_max)

    return safe_length, n_cells, vf_eff, w_eff, cap_eff, was_clamped


def _relative_phase_group(in_angle_rad: float, ref_angle_rad: float) -> int:
    """Assign an inbound approach to phase group 0 (main axis) or 1 (cross axis).

    Uses angular deviation modulo 180 deg from ``ref_angle_rad`` so orthogonal
    roads stay cleanly separated even on 45-degree tilted urban grids.
    """
    diff_deg = (math.degrees(in_angle_rad - ref_angle_rad) + 90.0) % 180.0 - 90.0
    return 0 if abs(diff_deg) < 45.0 else 1


def _detect_boundary_nodes(G: Any, signal_tags: set[str]) -> set[Any]:
    """Identify entry/exit boundary nodes without swallowing interior junctions."""
    boundary_nodes: set[Any] = set()
    is_dir = G.is_directed() if hasattr(G, "is_directed") else True

    for node in G.nodes():
        if is_dir:
            in_deg = G.in_degree(node)
            out_deg = G.out_degree(node)
            if in_deg == 0 or out_deg == 0:
                boundary_nodes.add(node)
                continue
        if _undirected_degree(G, node) <= 1:
            boundary_nodes.add(node)

    # Spatial periphery fallback only for larger graphs or closed loops lacking stubs
    n_nodes = len(G.nodes())
    if n_nodes >= 20 or len(boundary_nodes) < 2:
        nodes_xy = [
            (n, float(G.nodes[n].get("x", 0.0)), float(G.nodes[n].get("y", 0.0)))
            for n in G.nodes()
        ]
        if nodes_xy:
            xs = [x for _, x, _ in nodes_xy]
            ys = [y for _, _, y in nodes_xy]
            x_min, x_max = min(xs), max(xs)
            y_min, y_max = min(ys), max(ys)
            span_x = max(x_max - x_min, 1.0)
            span_y = max(y_max - y_min, 1.0)
            per_side = max(1, min(3, n_nodes // 20)) if n_nodes >= 20 else 1

            edge_specs = [
                (lambda _, y: y - y_min, 0.08 * span_y),
                (lambda _, y: y_max - y, 0.08 * span_y),
                (lambda x, _: x - x_min, 0.08 * span_x),
                (lambda x, _: x_max - x, 0.08 * span_x),
            ]
            for dist_fn, tol in edge_specs:
                candidates = [
                    (n, dist_fn(x, y))
                    for n, x, y in nodes_xy
                    if not _has_signal_tag(G.nodes[n], signal_tags)
                    and dist_fn(x, y) <= tol
                ]
                candidates.sort(key=lambda item: item[1])
                for n, _ in candidates[:per_side]:
                    boundary_nodes.add(n)

    return boundary_nodes


# ---------------------------------------------------------------------------
# Pure Graph ETL core (100% offline capable)
# ---------------------------------------------------------------------------

def from_osm_graph(
    G: Any,
    *,
    free_flow_speed: float = 13.89,
    wave_speed: float = 5.56,
    jam_density: float = 0.15,
    capacity: float = 0.5,
    min_cell_length: float = 15.0,
    dt: float = 1.0,
    signal_degree_threshold: int = 4,
    consolidate_tolerance: float | None = None,
    stats_out: dict[str, Any] | None = None,
) -> Network:
    """Transform a NetworkX / OSMnx road graph into a validated LightSim Network.

    This pure ETL entry point performs no network I/O and can run 100% offline
    on a frozen ``.graphml`` file or synthetic NetworkX ``MultiDiGraph``.
    """
    t0 = time.perf_counter()
    raw_nodes = len(G.nodes())
    raw_edges = len(G.edges())

    # Auto-project geographic CRS (lat/lon) to local UTM metres if osmnx is available
    crs = G.graph.get("crs") if hasattr(G, "graph") else None
    if HAS_OSMNX and crs is not None:
        if not ox.projection.is_projected(crs):
            G = ox.project_graph(G)
        if consolidate_tolerance is not None and consolidate_tolerance > 0 and len(G.nodes()) > 0:
            G = ox.consolidate_intersections(
                G,
                tolerance=consolidate_tolerance,
                rebuild_graph=True,
                dead_ends=False,
            )

    consolidated_nodes = len(G.nodes())
    consolidated_edges = len(G.edges())

    # --- 1. Identify boundary nodes ---
    boundary_nodes = _detect_boundary_nodes(G, _DEFAULT_SIGNAL_TAGS)

    # --- 2. Add logical nodes (boundary DESTINATION nodes added lazily) ---
    net = Network()
    osm_to_nid: dict[Any, NodeID] = {}
    boundary_dest_offset = len(G.nodes()) + 1_000_000
    dest_to_base: dict[NodeID, NodeID] = {}

    for i, osm_node in enumerate(G.nodes()):
        nid = NodeID(i)
        osm_to_nid[osm_node] = nid
        data = G.nodes[osm_node]
        x = float(data.get("x", 0.0))
        y = float(data.get("y", 0.0))
        ntype = _classify_node(
            G,
            osm_node,
            boundary_nodes,
            signal_tags=_DEFAULT_SIGNAL_TAGS,
            signal_degree_threshold=signal_degree_threshold,
        )
        net.add_node(nid, ntype, x=x, y=y)

    # --- 3. Create links with tag sanitation & two-sided CFL ---
    link_counter = 0
    node_inbound: dict[NodeID, list[LinkID]] = {}
    node_outbound: dict[NodeID, list[LinkID]] = {}

    self_loops_removed = 0
    boundary_bypass_removed = 0
    missing_lanes_edges = 0
    two_way_lanes_halved = 0
    missing_maxspeed_edges = 0
    dirty_tag_edges = 0
    short_edges_clamped = 0

    for u, v, edge_data in G.edges(data=True):
        if u == v:
            self_loops_removed += 1
            continue

        from_nid = osm_to_nid[u]
        to_nid = osm_to_nid[v]

        # Route edges terminating at a two-way boundary ORIGIN to a paired DESTINATION node
        actual_to = to_nid
        if net.nodes[to_nid].node_type == NodeType.ORIGIN:
            dest_nid = NodeID(int(to_nid) + boundary_dest_offset)
            if dest_nid not in dest_to_base:
                to_node_obj = net.nodes[to_nid]
                net.add_node(dest_nid, NodeType.DESTINATION, x=to_node_obj.x, y=to_node_obj.y)
                dest_to_base[dest_nid] = to_nid
            actual_to = dest_nid

        # Drop direct ORIGIN -> DESTINATION boundary bypass links (skip all junctions)
        if (
            net.nodes[from_nid].node_type == NodeType.ORIGIN
            and net.nodes[actual_to].node_type == NodeType.DESTINATION
        ):
            boundary_bypass_removed += 1
            continue

        raw_lanes = edge_data.get("lanes", None)
        if raw_lanes is None:
            missing_lanes_edges += 1
        lanes, lanes_dirty, was_halved = _parse_edge_lanes(edge_data, default=1)
        if was_halved:
            two_way_lanes_halved += 1

        raw_maxspeed = edge_data.get("maxspeed", None)
        if raw_maxspeed is None:
            missing_maxspeed_edges += 1
        vf_raw, speed_dirty = _parse_maxspeed(raw_maxspeed, default_mps=free_flow_speed)

        if (raw_lanes is not None and lanes_dirty) or (raw_maxspeed is not None and speed_dirty):
            dirty_tag_edges += 1

        raw_length = edge_data.get("length", None)
        if raw_length is None:
            n_from = net.nodes[from_nid]
            n_to = net.nodes[actual_to]
            raw_length = math.hypot(n_to.x - n_from.x, n_to.y - n_from.y)

        safe_len, n_cells, vf_eff, w_eff, cap_eff, was_clamped = _enforce_two_sided_cfl(
            length=float(raw_length),
            vf=vf_raw,
            wave_speed=wave_speed,
            jam_density=jam_density,
            capacity=capacity,
            dt=dt,
            min_cell_length=min_cell_length,
        )
        if was_clamped:
            short_edges_clamped += 1

        lid = LinkID(link_counter)
        link_counter += 1

        net.add_link(
            lid,
            from_node=from_nid,
            to_node=actual_to,
            length=safe_len,
            lanes=lanes,
            n_cells=n_cells,
            free_flow_speed=vf_eff,
            wave_speed=w_eff,
            jam_density=jam_density,
            capacity=cap_eff,
        )

        node_inbound.setdefault(actual_to, []).append(lid)
        node_outbound.setdefault(from_nid, []).append(lid)

    # --- 4. Generate movements (exact turn_ratio sum == 1.0) & relative-angle phases ---
    dead_ends_converted_to_sink = 0
    single_phase_downgraded = 0
    for node_id, node in net.nodes.items():
        if node.node_type not in (NodeType.SIGNALIZED, NodeType.UNSIGNALIZED):
            continue

        inbound = node_inbound.get(node_id, [])
        outbound = node_outbound.get(node_id, [])
        if not inbound or not outbound:
            if inbound and not outbound:
                # Convert interior dead-end with inbound links into a clean sink
                node.node_type = NodeType.DESTINATION
                dead_ends_converted_to_sink += 1
            elif node.node_type == NodeType.SIGNALIZED:
                node.node_type = NodeType.UNSIGNALIZED
            continue

        # Compute inbound approach angles and choose a deterministic reference axis
        inbound_angles: dict[LinkID, float] = {}
        for in_lid in inbound:
            in_link = net.links[in_lid]
            from_obj = net.nodes[in_link.from_node]
            inbound_angles[in_lid] = math.atan2(node.y - from_obj.y, node.x - from_obj.x)

        # Anchor main axis on the widest (tie-break: lowest LinkID) inbound approach
        ref_lid = min(
            inbound,
            key=lambda lid: (-net.links[lid].cells[0].lanes, int(lid)),
        )
        ref_angle = inbound_angles[ref_lid]

        group_a_movs: list = []
        group_b_movs: list = []

        for in_lid in inbound:
            in_link = net.links[in_lid]
            in_base = dest_to_base.get(in_link.from_node, in_link.from_node)
            valid_outbound = [
                out_lid for out_lid in outbound
                if dest_to_base.get(
                    net.links[out_lid].to_node, net.links[out_lid].to_node
                ) != in_base
            ]
            # Cul-de-sac fallback: allow U-turn only when no other exit exists
            if not valid_outbound:
                valid_outbound = list(outbound)

            turn_ratio = 1.0 / len(valid_outbound)
            phase_group = _relative_phase_group(inbound_angles[in_lid], ref_angle)

            for out_lid in valid_outbound:
                mov = net.add_movement(
                    from_link=in_lid,
                    to_link=out_lid,
                    node_id=node_id,
                    turn_type=TurnType.THROUGH,
                    turn_ratio=turn_ratio,
                )
                if node.node_type == NodeType.SIGNALIZED:
                    if phase_group == 0:
                        group_a_movs.append(mov.movement_id)
                    else:
                        group_b_movs.append(mov.movement_id)

        if node.node_type == NodeType.SIGNALIZED:
            if group_a_movs and group_b_movs:
                net.add_phase(node_id, group_a_movs)
                net.add_phase(node_id, group_b_movs)
            else:
                # Only one approach axis present (no cross-street conflict): keep unsignalized
                node.node_type = NodeType.UNSIGNALIZED
                single_phase_downgraded += 1

    # --- 5. Prune orphan nodes so net.validate() stays strictly clean ---
    connected_nodes: set[NodeID] = set()
    for link in net.links.values():
        connected_nodes.add(link.from_node)
        connected_nodes.add(link.to_node)

    orphan_nids = [nid for nid in list(net.nodes) if nid not in connected_nodes]
    for nid in orphan_nids:
        del net.nodes[nid]

    etl_ms = (time.perf_counter() - t0) * 1000.0

    if stats_out is not None:
        node_counts = {t.name: 0 for t in NodeType}
        for n in net.nodes.values():
            node_counts[n.node_type.name] += 1
        stats_out.update({
            "raw_nodes": raw_nodes,
            "raw_edges": raw_edges,
            "consolidated_nodes": consolidated_nodes,
            "consolidated_edges": consolidated_edges,
            "self_loops_removed": self_loops_removed,
            "boundary_bypass_removed": boundary_bypass_removed,
            "orphan_nodes_removed": len(orphan_nids),
            "dead_ends_converted_to_sink": dead_ends_converted_to_sink,
            "single_phase_downgraded": single_phase_downgraded,
            "missing_lanes_edges": missing_lanes_edges,
            "two_way_lanes_halved": two_way_lanes_halved,
            "missing_maxspeed_edges": missing_maxspeed_edges,
            "dirty_tag_edges": dirty_tag_edges,
            "short_edges_cfl_clamped": short_edges_clamped,
            "node_counts": node_counts,
            "links_created": len(net.links),
            "cells_created": sum(link.num_cells for link in net.links.values()),
            "movements_created": len(net.movements),
            "phases_created": sum(len(n.phases) for n in net.nodes.values()),
            "validation_errors": len(net.validate()),
            "etl_ms": round(etl_ms, 3),
        })

    return net


# ---------------------------------------------------------------------------
# Online / convenience wrappers
# ---------------------------------------------------------------------------

def from_osm(
    query: str | tuple[float, float, float, float] | None = None,
    *,
    point: tuple[float, float] | None = None,
    dist: float = 1000.0,
    network_type: str = "drive",
    free_flow_speed: float = 13.89,
    wave_speed: float = 5.56,
    jam_density: float = 0.15,
    capacity: float = 0.5,
    min_cell_length: float = 15.0,
    dt: float = 1.0,
    signal_degree_threshold: int = 4,
    simplify: bool = True,
    consolidate_tolerance: float | None = 15.0,
    stats_out: dict[str, Any] | None = None,
) -> Network:
    """Download a road network from OpenStreetMap and run the Graph ETL pipeline.

    Parameters
    ----------
    query : str or (north, south, east, west), optional
        Place name (geocoded) or bounding box. Exactly one of ``query``
        or ``point`` must be given.
    point : (lat, lon), optional
        Centre point; used with ``dist`` to define a bounding box.
    dist : float
        Radius in metres (used with ``point``).
    network_type : str
        OSM network type passed to osmnx (``"drive"``, ``"walk"``, etc.).
    consolidate_tolerance : float or None
        If positive, merges divided-roadway intersection clusters within this
        distance (metres) via ``ox.consolidate_intersections``.
    """
    if not HAS_OSMNX:
        raise ImportError(
            "osmnx is required for OSM import. "
            "Install with: pip install lightsim[osm]"
        )

    if point is not None:
        G = ox.graph_from_point(
            point, dist=dist, network_type=network_type, simplify=simplify
        )
    elif isinstance(query, tuple) and len(query) == 4:
        north, south, east, west = query
        # osmnx >= 2.0 expects bbox=(left/west, bottom/south, right/east, top/north)
        try:
            G = ox.graph_from_bbox(
                bbox=(west, south, east, north),
                network_type=network_type,
                simplify=simplify,
            )
        except TypeError:
            G = ox.graph_from_bbox(
                north, south, east, west,
                network_type=network_type,
                simplify=simplify,
            )
    elif isinstance(query, str):
        G = ox.graph_from_place(
            query, network_type=network_type, simplify=simplify
        )
    else:
        raise ValueError("Provide either `query` (str or bbox) or `point`.")

    return from_osm_graph(
        G,
        free_flow_speed=free_flow_speed,
        wave_speed=wave_speed,
        jam_density=jam_density,
        capacity=capacity,
        min_cell_length=min_cell_length,
        dt=dt,
        signal_degree_threshold=signal_degree_threshold,
        consolidate_tolerance=consolidate_tolerance,
        stats_out=stats_out,
    )


def from_osm_bbox(
    north: float,
    south: float,
    east: float,
    west: float,
    **kwargs,
) -> Network:
    """Convenience wrapper: import from a lat/lon bounding box."""
    return from_osm(query=(north, south, east, west), **kwargs)


def from_osm_point(
    lat: float,
    lon: float,
    dist: float = 1000.0,
    **kwargs,
) -> Network:
    """Convenience wrapper: import from a centre point + radius."""
    return from_osm(point=(lat, lon), dist=dist, **kwargs)


def generate_demand(
    net: Network,
    rate: float = 0.3,
) -> list["DemandProfile"]:
    """Auto-generate constant demand for all origin links in the network."""
    from ..core.demand import DemandProfile

    profiles = []
    for link_id, link in net.links.items():
        from_node = net.nodes.get(link.from_node)
        if from_node is not None and from_node.node_type == NodeType.ORIGIN:
            profiles.append(DemandProfile(link_id, [0.0], [rate]))
    return profiles
