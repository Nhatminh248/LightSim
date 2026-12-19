"""Offline-first OSM Graph ETL preparation, simulation demo, and figure generator.

Downloads (once) and freezes a compact real urban subgrid from OpenStreetMap
(District 3, Ho Chi Minh City -- tilted ~45 deg grid around Vo Van Tan /
Nguyen Dinh Chieu / Pasteur / Nam Ky Khoi Nghia) into
``results/phase1/osm_demo/osm_raw.graphml`` so all subsequent runs, unit tests,
report builds, and live ``lightsim.viz`` demos execute 100% offline.

Outputs (under ``results/phase1/osm_demo/`` and ``results/phase1/figures/``):
  - ``osm_raw.graphml``        Frozen raw OSMnx MultiDiGraph
  - ``osm_clean_network.json`` Validated LightSim Network + DemandProfiles
  - ``osm_etl_stats.json``     Before/after ETL telemetry & SoA compile timing
  - ``osm_sim_results.json``   Controller KPIs (alpha=0.0 & alpha=0.85)
  - ``osm_replay.json``        Frame-by-frame recording for ``lightsim.viz``
  - ``fig_osm_etl_topology.pdf``  Vector PDF: Raw OSM vs. Compiled LightSim graph
  - ``fig_osm_demo_kpi.pdf``      Vector PDF: Controller throughput & residual load
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import osmnx as ox

from lightsim.core.engine import SimulationEngine
from lightsim.core.mixed_traffic import apply_mixed_traffic_fd, compute_mixed_fd
from lightsim.core.signal import (
    EfficientMaxPressureController,
    FixedTimeController,
    MaxPressureController,
    SOTLController,
)
from lightsim.core.types import NodeType
from lightsim.io.json_io import save_scenario
from lightsim.networks.osm import from_osm_graph, generate_demand
from lightsim.viz.recorder import Recorder
from scripts.phase1_config import PURE_CAR_FD
from scripts.plot_style import (
    AMBER,
    BLUE,
    INK,
    RED,
    SLATE,
    WHITE,
    apply_thesis_style,
    bar_style,
    save_figure_pdf,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = REPO_ROOT / "results" / "phase1" / "osm_demo"
DEFAULT_FIG_DIR = REPO_ROOT / "results" / "phase1" / "figures"

# District 3, HCMC tilted urban grid (Vo Van Tan / Nguyen Dinh Chieu / Pasteur / NKKN)
DEFAULT_LAT = 10.7785
DEFAULT_LON = 106.6935
DEFAULT_DIST_M = 400.0


OVERPASS_MIRRORS: tuple[str, ...] = (
    "https://maps.mail.ru/osm/tools/overpass/api",
    "https://overpass-api.de/api",
    "https://overpass.kumi.systems/api",
)


def load_or_fetch_graph(
    graphml_path: Path,
    lat: float,
    lon: float,
    dist: float,
    refresh: bool = False,
) -> tuple[Any, str]:
    """Load frozen .graphml offline, or download once via Overpass and freeze."""
    graphml_path.parent.mkdir(parents=True, exist_ok=True)
    if graphml_path.exists() and not refresh:
        return ox.load_graphml(graphml_path), "offline_graphml"

    ox.settings.requests_timeout = 30
    ox.settings.overpass_rate_limit = False
    last_err: Exception | None = None
    for mirror in OVERPASS_MIRRORS:
        ox.settings.overpass_url = mirror
        try:
            G = ox.graph_from_point(
                (lat, lon),
                dist=dist,
                network_type="drive",
                simplify=True,
            )
            ox.save_graphml(G, graphml_path)
            return G, f"overpass_downloaded_and_frozen ({mirror})"
        except Exception as exc:  # noqa: BLE001 - try next public Overpass mirror
            last_err = exc
            print(f"[warn] Overpass mirror {mirror} failed: {type(exc).__name__}: {exc}")

    raise RuntimeError(f"All Overpass mirrors failed; last error: {last_err}") from last_err


def _run_controller_benchmark(
    G: Any,
    alpha_mc: float,
    demand_rate: float,
    steps: int,
    dt: float,
    consolidate_tolerance: float,
    record_controller: str | None = None,
    replay_path: Path | None = None,
) -> dict[str, Any]:
    """Run all controllers on the OSM graph at a given motorcycle share."""
    fd = compute_mixed_fd(alpha_mc, mode="dual_factor")
    controllers = {
        "FixedTime": lambda: FixedTimeController(),
        "SOTL": lambda: SOTLController(theta=0.2),
        "EfficientMP": lambda: EfficientMaxPressureController(),
        "MaxPressure": lambda: MaxPressureController(min_green=5.0),
    }

    results: dict[str, Any] = {
        "alpha_mc": alpha_mc,
        "fd_params": {
            "vf": round(fd.vf, 4),
            "w": round(fd.w, 4),
            "kj": round(fd.kj, 6),
            "q_max": round(fd.q_max, 6),
            "tau_lost_eff": round(fd.tau_lost_eff, 3),
        },
        "demand_rate_per_origin": demand_rate,
        "steps": steps,
        "dt": dt,
        "controllers": {},
    }

    for name, make_ctrl in controllers.items():
        net = from_osm_graph(
            G,
            free_flow_speed=fd.vf,
            wave_speed=fd.w,
            jam_density=fd.kj,
            capacity=fd.q_max,
            min_cell_length=15.0,
            dt=dt,
            consolidate_tolerance=consolidate_tolerance,
        )
        if alpha_mc > 0.0:
            # Override raw OSM car maxspeed tags uniformly with Eq. (3.4) mixed FD
            # while preserving cell lengths and phase lost-time alignment.
            apply_mixed_traffic_fd(
                net,
                alpha_mc=alpha_mc,
                mode="dual_factor",
                apply_lost_time=True,
            )
        else:
            for node in net.nodes.values():
                for phase in node.phases:
                    phase.lost_time = fd.tau_lost_eff

        assert net.validate() == [], f"Validation failed at alpha={alpha_mc}: {net.validate()}"
        demand = generate_demand(net, rate=demand_rate)
        engine = SimulationEngine(
            network=net,
            dt=dt,
            controller=make_ctrl(),
            demand_profiles=demand,
        )
        engine.reset()

        should_record = record_controller == name and replay_path is not None
        recorder = Recorder(engine, max_frames=steps + 1) if should_record else None

        t0 = time.perf_counter()
        if recorder is not None:
            recorder.capture()
        tts_veh_s = 0.0
        vmt_veh_m = 0.0
        for _ in range(steps):
            engine.step()
            tts_veh_s += float(
                engine.get_total_vehicles() + engine.demand_manager.get_total_virtual_queue()
            )
            # Exact macroscopic vehicle-meters traveled (Edie VMT) across intra-link,
            # intersection movement, and sink outflows (immune to F1 static-FD bias).
            vmt_veh_m += float(
                (engine.flow_model._intra_flow[engine._has_ds] * engine.net.length[engine._has_ds]).sum()
            )
            if engine.net.n_movements > 0:
                vmt_veh_m += float(
                    (engine.flow_model._movement_flow * engine.net.length[engine.net.mov_from_cell]).sum()
                )
            vmt_veh_m += float((engine._sink_flow * engine.net.length).sum())
            if recorder is not None:
                recorder.capture()
        wall_s = time.perf_counter() - t0

        total_gen = len(demand) * demand_rate * steps * dt
        vq = float(engine.demand_manager.get_total_virtual_queue())
        in_net = float(engine.get_total_vehicles())
        exited = float(engine.state.total_exited)
        clamped = float(engine.state.total_clamped)
        mass_err = abs(total_gen - (vq + in_net + exited))

        # Edie space-mean speed: Total VMT / System TTS (m/s), reflecting signal stops & queues
        space_mean_speed_mps = vmt_veh_m / max(tts_veh_s, 1e-9)

        assert clamped == 0.0, f"Unexpected density clamping in OSM demo ({name}): {clamped}"
        assert mass_err < 1e-10, f"Mass conservation drift in OSM demo ({name}): {mass_err}"

        results["controllers"][name] = {
            "n_origin_links": len(demand),
            "total_generated": round(total_gen, 4),
            "total_exited": round(exited, 4),
            "in_network": round(in_net, 4),
            "virtual_queue": round(vq, 4),
            "residual_load": round(in_net + vq, 4),
            "tts_veh_h": round(tts_veh_s / 3600.0, 4),
            "vmt_veh_km": round(vmt_veh_m / 1000.0, 4),
            "space_mean_speed_mps": round(space_mean_speed_mps, 4),
            "avg_speed_mps": round(space_mean_speed_mps, 4),
            "total_clamped": clamped,
            "mass_conservation_error": mass_err,
            "wall_ms": round(wall_s * 1000.0, 2),
            "steps_per_sec": round(steps / max(wall_s, 1e-9), 1),
        }

        if recorder is not None and replay_path is not None:
            recorder.save(replay_path)

    return results


def plot_osm_etl_topology(
    G_raw: Any,
    net: Any,
    etl_stats: dict[str, Any],
    out_pdf: Path,
) -> Path:
    """Plot 2-panel vector PDF comparing raw projected OSM graph vs. compiled LightSim graph."""
    apply_thesis_style()
    G_proj = ox.project_graph(G_raw) if not ox.projection.is_projected(G_raw.graph["crs"]) else G_raw

    xs_raw = [float(G_proj.nodes[n]["x"]) for n in G_proj.nodes()]
    ys_raw = [float(G_proj.nodes[n]["y"]) for n in G_proj.nodes()]
    x0, y0 = min(xs_raw), min(ys_raw)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.4))

    # Panel (a): Raw OSM MultiDiGraph (highlight short edges < 15 m in RED)
    short_drawn = False
    normal_drawn = False
    for u, v, data in G_proj.edges(data=True):
        x_u, y_u = float(G_proj.nodes[u]["x"]) - x0, float(G_proj.nodes[u]["y"]) - y0
        x_v, y_v = float(G_proj.nodes[v]["x"]) - x0, float(G_proj.nodes[v]["y"]) - y0
        edge_len = float(data.get("length", 100.0))
        if edge_len < PURE_CAR_FD.vf * PURE_CAR_FD.dt:
            ax1.plot(
                [x_u, x_v], [y_u, y_v],
                color=RED, linewidth=2.2, zorder=3,
                label="Short edge (< $v_f\\Delta t$)" if not short_drawn else None,
            )
            short_drawn = True
        else:
            ax1.plot(
                [x_u, x_v], [y_u, y_v],
                color=SLATE, linewidth=1.2, alpha=0.75, zorder=2,
                label="Raw OSM edge" if not normal_drawn else None,
            )
            normal_drawn = True

    ax1.scatter(
        [x - x0 for x in xs_raw],
        [y - y0 for y in ys_raw],
        s=22, color=INK, edgecolor=WHITE, linewidth=0.5, zorder=4, label="Raw OSM node",
    )
    ax1.set_title(
        f"(a) Raw OSM Graph ({etl_stats['raw_nodes']} nodes, {etl_stats['raw_edges']} edges)"
    )
    ax1.set_xlabel("Local Easting (m)")
    ax1.set_ylabel("Local Northing (m)")
    ax1.set_aspect("equal", adjustable="box")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=8)

    # Panel (b): Cleaned LightSim Network after Graph ETL
    link_drawn = False
    for link in net.links.values():
        nf = net.nodes[link.from_node]
        nt = net.nodes[link.to_node]
        ax2.plot(
            [nf.x - x0, nt.x - x0],
            [nf.y - y0, nt.y - y0],
            color=BLUE, linewidth=1.6, alpha=0.85, zorder=2,
            label="Compiled CTM link" if not link_drawn else None,
        )
        link_drawn = True

    node_groups = [
        (NodeType.SIGNALIZED, RED, "s", 46, "Signalized (2-phase)"),
        (NodeType.UNSIGNALIZED, SLATE, "o", 30, "Unsignalized"),
        (NodeType.ORIGIN, AMBER, "^", 38, "Boundary origin"),
        (NodeType.DESTINATION, BLUE, "v", 34, "Pure sink exit"),
    ]
    for ntype, color, marker, size, label in node_groups:
        if ntype == NodeType.DESTINATION:
            origin_xy = {
                (round(n.x, 3), round(n.y, 3))
                for n in net.nodes.values()
                if n.node_type == NodeType.ORIGIN
            }
            pts = [
                (n.x - x0, n.y - y0)
                for n in net.nodes.values()
                if n.node_type == ntype and (round(n.x, 3), round(n.y, 3)) not in origin_xy
            ]
        else:
            pts = [(n.x - x0, n.y - y0) for n in net.nodes.values() if n.node_type == ntype]
        if pts:
            ax2.scatter(
                [p[0] for p in pts],
                [p[1] for p in pts],
                s=size, color=color, marker=marker, edgecolor=WHITE,
                linewidth=0.6, zorder=4, label=f"{label} ({len(pts)})",
            )

    ax2.set_title(
        f"(b) LightSim SoA Network ({etl_stats['links_created']} links, {etl_stats['cells_created']} cells)"
    )
    ax2.set_xlabel("Local Easting (m)")
    ax2.set_ylabel("Local Northing (m)")
    ax2.set_aspect("equal", adjustable="box")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=8)

    fig.tight_layout()
    return save_figure_pdf(fig, out_pdf)


def plot_osm_demo_kpi(sim_results: dict[str, Any], out_pdf: Path) -> Path:
    """Plot 2-panel vector PDF comparing controller KPIs on the OSM subgrid."""
    apply_thesis_style()
    ctrl_names = ["FixedTime", "SOTL", "EfficientMP", "MaxPressure"]
    x = np.arange(len(ctrl_names))
    width = 0.36

    car_ctrl = sim_results["pure_car"]["controllers"]
    mix_ctrl = sim_results["mixed_85"]["controllers"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.9))

    car_exit = [car_ctrl[c]["total_exited"] for c in ctrl_names]
    mix_exit = [mix_ctrl[c]["total_exited"] for c in ctrl_names]
    ax1.bar(x - width / 2, car_exit, width, label=r"Pure Car ($\alpha=0.00$)", **bar_style(0))
    ax1.bar(x + width / 2, mix_exit, width, label=r"Mixed 1D PCE ($\alpha=0.85$)", **bar_style(3))
    ax1.set_xticks(x)
    ax1.set_xticklabels(ctrl_names)
    ax1.set_ylabel("Total Exited Vehicles (veh / 600 s)")
    ax1.set_title("(a) Cumulative Throughput on HCMC Urban Subgrid")
    ax1.set_ylim(0, max(max(car_exit), max(mix_exit), 1.0) * 1.24)
    ax1.legend(loc="upper right")

    car_resid = [car_ctrl[c]["residual_load"] for c in ctrl_names]
    mix_resid = [mix_ctrl[c]["residual_load"] for c in ctrl_names]
    ax2.bar(x - width / 2, car_resid, width, label=r"Pure Car ($\alpha=0.00$)", **bar_style(2))
    ax2.bar(x + width / 2, mix_resid, width, label=r"Mixed 1D PCE ($\alpha=0.85$)", **bar_style(1))
    ax2.set_xticks(x)
    ax2.set_xticklabels(ctrl_names)
    ax2.set_ylabel("Residual Vehicles (In-Network + Virtual Queue)")
    ax2.set_title("(b) Residual Congestion at t = 600 s")
    ax2.set_ylim(0, max(max(car_resid), max(mix_resid), 1.0) * 1.24)
    ax2.legend(loc="upper right")

    fig.tight_layout()
    return save_figure_pdf(fig, out_pdf)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare offline OSM ETL demo for Phase 1.")
    parser.add_argument("--lat", type=float, default=DEFAULT_LAT)
    parser.add_argument("--lon", type=float, default=DEFAULT_LON)
    parser.add_argument("--dist", type=float, default=DEFAULT_DIST_M)
    parser.add_argument("--consolidate", type=float, default=15.0)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--dt", type=float, default=1.0)
    parser.add_argument("--refresh", action="store_true", help="Re-download from Overpass API")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--fig-dir", type=Path, default=DEFAULT_FIG_DIR)
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    fig_dir: Path = args.fig_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    graphml_path = out_dir / "osm_raw.graphml"
    G_raw, source_mode = load_or_fetch_graph(
        graphml_path, lat=args.lat, lon=args.lon, dist=args.dist, refresh=args.refresh
    )

    # Measure raw graph short edges (< vf*dt) prior to intersection consolidation
    G_proj_raw = (
        ox.project_graph(G_raw)
        if not ox.projection.is_projected(G_raw.graph["crs"])
        else G_raw
    )
    raw_short_edges = sum(
        1
        for _, _, d in G_proj_raw.edges(data=True)
        if float(d.get("length", 100.0)) < max(PURE_CAR_FD.vf, PURE_CAR_FD.w) * args.dt
    )

    # Run Graph ETL with PURE_CAR_FD baseline and collect telemetry
    etl_stats: dict[str, Any] = {
        "area": "District 3, Ho Chi Minh City (Vo Van Tan / Nguyen Dinh Chieu / Pasteur / NKKN)",
        "center_lat_lon": [args.lat, args.lon],
        "radius_m": args.dist,
        "consolidate_tolerance_m": args.consolidate,
        "source_mode": source_mode,
        "raw_short_edges_under_cfl": raw_short_edges,
    }
    net = from_osm_graph(
        G_raw,
        free_flow_speed=PURE_CAR_FD.vf,
        wave_speed=PURE_CAR_FD.w,
        jam_density=PURE_CAR_FD.kj,
        capacity=PURE_CAR_FD.q_max,
        min_cell_length=15.0,
        dt=args.dt,
        consolidate_tolerance=args.consolidate,
        stats_out=etl_stats,
    )
    errors = net.validate()
    assert not errors, f"Clean OSM network failed validate(): {errors}"

    t_compile = time.perf_counter()
    compiled = net.compile(dt=args.dt)
    compile_ms = (time.perf_counter() - t_compile) * 1000.0
    max_cfl = float((np.maximum(compiled.vf, compiled.w) * args.dt / compiled.length).max())

    etl_stats["compile_ms"] = round(compile_ms, 3)
    etl_stats["max_two_sided_cfl"] = round(max_cfl, 4)
    etl_stats["total_lane_km"] = round(compiled.summary()["total_lane_km"], 4)

    # Save cleaned scenario JSON (pure car baseline)
    base_demand = generate_demand(net, rate=0.25)
    save_scenario(out_dir / "osm_clean_network.json", net, base_demand)
    (out_dir / "osm_etl_stats.json").write_text(json.dumps(etl_stats, indent=2))

    # Run demo simulations (alpha=0.0 pure car & alpha=0.85 mixed 1D PCE) + record viz replay
    replay_path = out_dir / "osm_replay.json"
    sim_results = {
        "etl_summary": {
            "n_cells": compiled.n_cells,
            "n_links": len(net.links),
            "n_movements": compiled.n_movements,
            "n_signalized": etl_stats["node_counts"]["SIGNALIZED"],
        },
        "pure_car": _run_controller_benchmark(
            G_raw,
            alpha_mc=0.0,
            demand_rate=0.25,
            steps=args.steps,
            dt=args.dt,
            consolidate_tolerance=args.consolidate,
            record_controller="SOTL",
            replay_path=replay_path,
        ),
        "mixed_85": _run_controller_benchmark(
            G_raw,
            alpha_mc=0.85,
            demand_rate=0.60,
            steps=args.steps,
            dt=args.dt,
            consolidate_tolerance=args.consolidate,
        ),
    }
    (out_dir / "osm_sim_results.json").write_text(json.dumps(sim_results, indent=2))

    # Export vector PDF figures
    topo_pdf = plot_osm_etl_topology(
        G_raw, net, etl_stats, fig_dir / "fig_osm_etl_topology.pdf"
    )
    kpi_pdf = plot_osm_demo_kpi(sim_results, fig_dir / "fig_osm_demo_kpi.pdf")

    print("=== OSM Graph ETL Complete ===")
    print(json.dumps(etl_stats, indent=2))
    print("\n=== Simulation KPI Summary ===")
    for regime in ("pure_car", "mixed_85"):
        print(f"  [{regime}]")
        for cname, cdata in sim_results[regime]["controllers"].items():
            print(
                f"    {cname:12s}: exited={cdata['total_exited']:7.1f}  "
                f"resid={cdata['residual_load']:6.1f}  "
                f"err={cdata['mass_conservation_error']:.2e}  "
                f"speed={cdata['steps_per_sec']:7.1f} steps/s"
            )
    print(f"\nSaved replay: {replay_path}")
    print(f"Saved figures: {topo_pdf}, {kpi_pdf}")


if __name__ == "__main__":
    main()
