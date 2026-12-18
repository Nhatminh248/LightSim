"""Batch 3: Computer Engineering System Profiling of LightSim SoA Architecture.

Quantifies the systems-engineering properties of patched LightSim for Report
Sections 3.3 & 4.2:

  1. Network scaling & WCET step-latency distribution (p50/p95/p99/max) across
     1, 4, 16, 36, and 64 signalized intersections (single + 2x2..8x8 grids).
  2. Subsystem CPU hotspot decomposition via ``cProfile`` (flow_model vs.
     signal_control vs. demand_injection vs. engine_loop).
  3. Exact SoA NumPy memory footprint (L1/L2 cache residency) + ``tracemalloc``
     steady-state heap allocation audit inside the hot loop.
  4. O(1) execution-time invariance with respect to active vehicle count
     N_veh on ``grid-4x4`` across a 30x demand sweep.
  5. In-process LightSim vs. SUMO CLI (no IPC) vs. SUMO+TraCI TCP IPC wall-clock
     overhead decomposition on ``single-intersection`` and ``grid-4x4``.

Output:
  - ``results/phase1/profiling/ce_profiling_results.json``
"""

from __future__ import annotations

import cProfile
import json
import pstats
import subprocess
import tempfile
import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np

from lightsim.benchmarks.cross_validation import (
    _build_sumo_grid,
    _build_sumo_single_intersection,
    _phase_entry,
    _traci_maxpressure_step,
)
from lightsim.benchmarks.single_intersection import create_single_intersection
from lightsim.benchmarks.sumo_comparison import _find_sumo_binary
from lightsim.core.demand import DemandProfile
from lightsim.core.engine import SimulationEngine
from lightsim.core.network import CompiledNetwork
from lightsim.core.signal import (
    FixedTimeController,
    MaxPressureController,
    SOTLController,
)
from lightsim.core.types import NodeType
from lightsim.networks.grid import create_grid_network

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = REPO_ROOT / "results" / "phase1" / "profiling" / "ce_profiling_results.json"


def _build_grid_with_demand(rows: int, cols: int, rate: float = 0.15):
    if rows == 1 and cols == 1:
        net, demand = create_single_intersection()
        return net, demand
    net = create_grid_network(rows=rows, cols=cols, link_length=300.0, lanes=2, n_cells_per_link=3)
    demand = [
        DemandProfile(lid, [0.0], [rate])
        for lid, link in net.links.items()
        if net.nodes[link.from_node].node_type == NodeType.ORIGIN
    ]
    return net, demand


def _soa_nbytes(compiled: CompiledNetwork, engine: SimulationEngine) -> int:
    """Compute exact byte footprint of flat NumPy arrays in CompiledNetwork + Engine."""
    total = 0
    for val in compiled.__dict__.values():
        if isinstance(val, np.ndarray):
            total += int(val.nbytes)
        elif isinstance(val, dict):
            for sub in val.values():
                if isinstance(sub, np.ndarray):
                    total += int(sub.nbytes)
    for arr in (engine.state.density, engine._lane_length, engine._has_ds,
                engine._has_us, engine._us_src, engine._vehicles, engine._sink_flow):
        if isinstance(arr, np.ndarray):
            total += int(arr.nbytes)
    return total


def _bucket_cprofile(prof: cProfile.Profile) -> dict[str, float]:
    """Aggregate cProfile self-time (tottime) into architectural subsystems."""
    stats = pstats.Stats(prof)
    buckets = {
        "flow_model": 0.0,
        "signal_control": 0.0,
        "demand_injection": 0.0,
        "engine_loop": 0.0,
        "numpy_and_builtins": 0.0,
    }
    total_tt = 0.0
    for (filename, _line, _func), (_cc, _nc, tt, _ct, _callers) in stats.stats.items():
        total_tt += tt
        fn = filename.replace("\\", "/")
        if "flow_model.py" in fn:
            buckets["flow_model"] += tt
        elif "signal.py" in fn:
            buckets["signal_control"] += tt
        elif "demand.py" in fn:
            buckets["demand_injection"] += tt
        elif "engine.py" in fn:
            buckets["engine_loop"] += tt
        else:
            buckets["numpy_and_builtins"] += tt

    if total_tt <= 0.0:
        return {k: 0.0 for k in buckets}
    return {k: round(v / total_tt * 100.0, 2) for k, v in buckets.items()}


def _profile_scaling_and_wcet(n_steps: int = 2000) -> list[dict[str, Any]]:
    configs = [
        ("single-1x1", 1, 1),
        ("grid-2x2", 2, 2),
        ("grid-4x4", 4, 4),
        ("grid-6x6", 6, 6),
        ("grid-8x8", 8, 8),
    ]
    rows: list[dict[str, Any]] = []

    for label, r, c in configs:
        net, demand = _build_grid_with_demand(r, c, rate=0.15)
        t_c0 = time.perf_counter()
        compiled = net.compile(dt=1.0)
        compile_ms = (time.perf_counter() - t_c0) * 1000.0

        engine = SimulationEngine(
            network=net,
            dt=1.0,
            controller=MaxPressureController(min_green=10.0),
            demand_profiles=demand,
        )
        engine.reset(seed=42)

        # Warm-up 200 steps to stabilize JIT/cache & populate queues
        for _ in range(200):
            engine.step()

        # Measure per-step latency distribution (WCET)
        lat_ns = np.empty(n_steps, dtype=np.int64)
        t_all0 = time.perf_counter()
        for i in range(n_steps):
            t0 = time.perf_counter_ns()
            engine.step()
            lat_ns[i] = time.perf_counter_ns() - t0
        wall_s = time.perf_counter() - t_all0

        # cProfile subsystem breakdown
        prof = cProfile.Profile()
        prof.enable()
        for _ in range(n_steps):
            engine.step()
        prof.disable()
        cpu_pct = _bucket_cprofile(prof)

        # Hot-loop dynamic memory allocation audit (tracemalloc)
        tracemalloc.start()
        snap_before = tracemalloc.take_snapshot()
        for _ in range(500):
            engine.step()
        current_b, peak_b = tracemalloc.get_traced_memory()
        snap_after = tracemalloc.take_snapshot()
        tracemalloc.stop()
        net_alloc_b = sum(d.size_diff for d in snap_after.compare_to(snap_before, "lineno") if d.size_diff > 0)

        lat_us = lat_ns / 1000.0
        soa_bytes = _soa_nbytes(compiled, engine)
        steps_per_sec = n_steps / max(wall_s, 1e-9)

        rows.append({
            "label": label,
            "n_intersections": r * c,
            "n_cells": compiled.n_cells,
            "n_links": len(net.links),
            "n_movements": compiled.n_movements,
            "compile_ms": round(compile_ms, 3),
            "soa_bytes": soa_bytes,
            "soa_kb": round(soa_bytes / 1024.0, 2),
            "hotloop_peak_kb": round(peak_b / 1024.0, 2),
            "hotloop_net_alloc_bytes_500steps": int(net_alloc_b),
            "steps_per_sec": round(steps_per_sec, 1),
            "mean_us_per_step": round(float(lat_us.mean()), 2),
            "ns_per_cell_step": round(float(lat_ns.mean() / max(compiled.n_cells, 1)), 1),
            "p50_us": round(float(np.percentile(lat_us, 50)), 2),
            "p95_us": round(float(np.percentile(lat_us, 95)), 2),
            "p99_us": round(float(np.percentile(lat_us, 99)), 2),
            "p999_us": round(float(np.percentile(lat_us, 99.9)), 2),
            "max_us": round(float(lat_us.max()), 2),
            "cpu_breakdown_pct": cpu_pct,
        })

    return rows


def _profile_o1_vehicle_invariance(n_steps: int = 2000) -> list[dict[str, Any]]:
    """Prove O(1) step-time invariance as active vehicle count N_veh scales ~20x."""
    rates = (0.02, 0.08, 0.15, 0.30, 0.60)
    rows: list[dict[str, Any]] = []

    for rate in rates:
        net, demand = _build_grid_with_demand(4, 4, rate=rate)
        engine = SimulationEngine(
            network=net,
            dt=1.0,
            controller=FixedTimeController(),
            demand_profiles=demand,
        )
        engine.reset(seed=42)
        # Warm up 600 steps to reach distinct steady-state vehicle populations
        for _ in range(600):
            engine.step()

        veh_samples = []
        lat_ns = np.empty(n_steps, dtype=np.int64)
        t0_all = time.perf_counter()
        for i in range(n_steps):
            t0 = time.perf_counter_ns()
            engine.step()
            lat_ns[i] = time.perf_counter_ns() - t0
            if i % 100 == 0:
                veh_samples.append(engine.get_total_vehicles())
        wall_s = time.perf_counter() - t0_all

        rows.append({
            "demand_rate_per_origin": rate,
            "mean_active_vehicles": round(float(np.mean(veh_samples)), 1),
            "final_virtual_queue": round(float(engine.demand_manager.get_total_virtual_queue()), 1),
            "steps_per_sec": round(n_steps / max(wall_s, 1e-9), 1),
            "mean_us_per_step": round(float(lat_ns.mean() / 1000.0), 2),
            "p99_us": round(float(np.percentile(lat_ns, 99) / 1000.0), 2),
        })

    return rows


def _profile_ipc_vs_inprocess(sim_seconds: int = 600) -> list[dict[str, Any]]:
    """Compare LightSim in-process vs. SUMO CLI (no IPC) vs. SUMO+TraCI TCP IPC."""
    import traci

    sumo_bin = _find_sumo_binary()
    results: list[dict[str, Any]] = []

    for scenario, rows_n, cols_n in (("single-intersection", 1, 1), ("grid-4x4", 4, 4)):
        # 1. LightSim in-process (FixedTime & MaxPressure)
        net_ft, dem_ft = _build_grid_with_demand(rows_n, cols_n, rate=0.15)
        eng_ft = SimulationEngine(net_ft, dt=1.0, controller=FixedTimeController(), demand_profiles=dem_ft)
        eng_ft.reset(seed=42)
        t0 = time.perf_counter()
        for _ in range(sim_seconds):
            eng_ft.step()
        ls_ft_s = time.perf_counter() - t0

        net_mp, dem_mp = _build_grid_with_demand(rows_n, cols_n, rate=0.15)
        eng_mp = SimulationEngine(net_mp, dt=1.0, controller=MaxPressureController(min_green=15.0), demand_profiles=dem_mp)
        eng_mp.reset(seed=42)
        t0 = time.perf_counter()
        for _ in range(sim_seconds):
            eng_mp.step()
        ls_mp_s = time.perf_counter() - t0

        # 2. SUMO CLI (no TraCI IPC) & SUMO+TraCI (FixedTime + MaxPressure)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmppath = Path(tmpdir)
            if scenario == "single-intersection":
                cfg = _build_sumo_single_intersection(tmppath, sumo_bin, "FixedTimeController", sim_seconds)
            else:
                cfg = _build_sumo_grid(tmppath, sumo_bin, 4, 4, "FixedTimeController", sim_seconds, demand_rate=0.15)

            # 2a. SUMO pure C++ CLI (no IPC)
            t0 = time.perf_counter()
            subprocess.run(
                [sumo_bin, "-c", str(cfg), "--no-warnings", "true", "--seed", "42"],
                check=True,
                capture_output=True,
            )
            sumo_cli_s = time.perf_counter() - t0

            # 2b. SUMO + TraCI stepping only (FixedTime, 1 TCP roundtrip/step)
            t0 = time.perf_counter()
            traci.start([sumo_bin, "-c", str(cfg), "--no-warnings", "true", "--seed", "42"])
            for _ in range(sim_seconds):
                traci.simulationStep()
            traci.close()
            sumo_traci_ft_s = time.perf_counter() - t0

            # 2c. SUMO + TraCI closed-loop MaxPressure (multi-query TCP IPC/step)
            _phase_entry.clear()
            t0 = time.perf_counter()
            traci.start([sumo_bin, "-c", str(cfg), "--no-warnings", "true", "--seed", "42"])
            for step in range(sim_seconds):
                if step > 0:
                    _traci_maxpressure_step(traci, min_green=15.0)
                traci.simulationStep()
            traci.close()
            sumo_traci_mp_s = time.perf_counter() - t0

        results.append({
            "scenario": scenario,
            "sim_seconds": sim_seconds,
            "lightsim_fixedtime_ms": round(ls_ft_s * 1000.0, 2),
            "lightsim_maxpressure_ms": round(ls_mp_s * 1000.0, 2),
            "sumo_cli_no_ipc_ms": round(sumo_cli_s * 1000.0, 2),
            "sumo_traci_fixedtime_ms": round(sumo_traci_ft_s * 1000.0, 2),
            "sumo_traci_maxpressure_ms": round(sumo_traci_mp_s * 1000.0, 2),
            "lightsim_ft_steps_per_sec": round(sim_seconds / max(ls_ft_s, 1e-9), 1),
            "lightsim_mp_steps_per_sec": round(sim_seconds / max(ls_mp_s, 1e-9), 1),
            "sumo_cli_steps_per_sec": round(sim_seconds / max(sumo_cli_s, 1e-9), 1),
            "sumo_traci_ft_steps_per_sec": round(sim_seconds / max(sumo_traci_ft_s, 1e-9), 1),
            "sumo_traci_mp_steps_per_sec": round(sim_seconds / max(sumo_traci_mp_s, 1e-9), 1),
            "speedup_vs_sumo_cli_ft": round(sumo_cli_s / max(ls_ft_s, 1e-9), 1),
            "speedup_vs_traci_ft": round(sumo_traci_ft_s / max(ls_ft_s, 1e-9), 1),
            "speedup_vs_traci_mp": round(sumo_traci_mp_s / max(ls_mp_s, 1e-9), 1),
            "traci_ipc_overhead_pct_mp": round(
                max(0.0, (sumo_traci_mp_s - sumo_cli_s) / max(sumo_traci_mp_s, 1e-9) * 100.0), 1
            ),
        })

    return results


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    print("Running Batch 3: CE System Profiling...")
    scaling = _profile_scaling_and_wcet(n_steps=2000)
    o1_inv = _profile_o1_vehicle_invariance(n_steps=2000)
    ipc_vs_inproc = _profile_ipc_vs_inprocess(sim_seconds=600)

    payload = {
        "scaling_and_wcet": scaling,
        "o1_vehicle_invariance_grid4x4": o1_inv,
        "ipc_vs_inprocess_600s": ipc_vs_inproc,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2))

    print("\n=== Scaling & WCET Summary ===")
    for r in scaling:
        print(
            f"  {r['label']:10s} ({r['n_cells']:4d} cells, {r['soa_kb']:5.1f} KB): "
            f"{r['steps_per_sec']:8.1f} steps/s | p50={r['p50_us']:6.1f}us p99={r['p99_us']:6.1f}us | "
            f"flow={r['cpu_breakdown_pct']['flow_model']:4.1f}% sig={r['cpu_breakdown_pct']['signal_control']:4.1f}%"
        )
    print("\n=== O(1) Vehicle Invariance (grid-4x4) ===")
    for r in o1_inv:
        print(
            f"  rate={r['demand_rate_per_origin']:.2f} -> N_veh={r['mean_active_vehicles']:6.1f}: "
            f"{r['steps_per_sec']:7.1f} steps/s (p99={r['p99_us']:5.1f}us)"
        )
    print("\n=== In-Process LightSim vs. SUMO CLI vs. SUMO+TraCI (600 s) ===")
    for r in ipc_vs_inproc:
        print(
            f"  {r['scenario']:20s}: LightSim-MP={r['lightsim_maxpressure_ms']:6.1f}ms | "
            f"SUMO-CLI={r['sumo_cli_no_ipc_ms']:7.1f}ms | SUMO-TraCI-MP={r['sumo_traci_maxpressure_ms']:8.1f}ms | "
            f"Speedup={r['speedup_vs_traci_mp']:6.1f}x (IPC overhead={r['traci_ipc_overhead_pct_mp']:.1f}%)"
        )
    print(f"\nSaved: {OUT_PATH}")


if __name__ == "__main__":
    main()
