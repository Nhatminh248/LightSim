"""Batch 5: Quantitative Diagnostic Sweep for Minimalist 1D PCE Mixed Traffic.

Runs all 4 diagnostic studies corresponding to ``TC-Mix-1``..``TC-Mix-4`` and
exports structured JSON for Report Section 4.4 and ``generate_phase1_figures.py``:

  1. ``tc_mix1_fd_sweep``: Continuous sweep alpha_mc in [0.0, 1.0] contrasting
     ``single_pcu`` (algebraic cancellation trap -> w rises) vs. ``dual_factor``
     (physically decreasing w) + oversaturated mass conservation check.
  2. ``tc_mix2_signal_sensitivity``: Single intersection across alpha_mc in
     {0.0, 0.30, 0.60, 0.85} on BOTH fine (dx=15 m, n_cells=10) and coarse
     (dx=50 m, n_cells=3) grids comparing FixedTime, SOTL, EfficientMP,
     MaxPressure(mg=5), and Webster -- exposing single-cell myopia on fine grids.
  3. ``tc_mix3_no_seepage``: Downstream occupancy sweep k_down / kj in [0, 1]
     showing receiving flow and discharge collapsing identically to 0.0 at jam.
  4. ``tc_mix4_binary_diverge``: Left-turn branch occupancy sweep k_left / kj in
     [0, 1] comparing ``fifo_diverge=True`` (0% through at jam) vs.
     ``fifo_diverge=False`` (100% through regardless of lateral blockage).

Output:
  - ``results/phase1/mixed/mixed_minimal_results.json``
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from lightsim.benchmarks.single_intersection import create_single_intersection
from lightsim.core.demand import DemandProfile
from lightsim.core.engine import SimulationEngine
from lightsim.core.flow_model import CTMFlowModel
from lightsim.core.mixed_traffic import apply_mixed_traffic_fd, compute_mixed_fd
from lightsim.core.network import Network
from lightsim.core.signal import (
    EfficientMaxPressureController,
    FixedTimeController,
    MaxPressureController,
    SOTLController,
    WebsterController,
)
from lightsim.core.types import LinkID, NodeID, NodeType, TurnType
from scripts.phase1_config import MIXED_TRAFFIC_CONFIG

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = REPO_ROOT / "results" / "phase1" / "mixed" / "mixed_minimal_results.json"


def _study_tc_mix1() -> dict[str, Any]:
    alphas = [round(x, 2) for x in np.linspace(0.0, 1.0, 21).tolist()]
    if 0.85 not in alphas:
        alphas.append(0.85)
        alphas.sort()

    sweep = {
        mode: [asdict(compute_mixed_fd(a, mode=mode)) for a in alphas]
        for mode in ("single_pcu", "dual_factor")
    }

    # Verify conservation & CFL at key alpha levels on 4-cell 60m corridor
    conservation_checks: list[dict[str, Any]] = []
    for alpha in MIXED_TRAFFIC_CONFIG.alpha_levels:
        net = Network()
        net.add_node(NodeID(0), NodeType.ORIGIN, x=0.0, y=0.0)
        net.add_node(NodeID(1), NodeType.DESTINATION, x=60.0, y=0.0)
        net.add_link(LinkID(0), NodeID(0), NodeID(1), length=60.0, lanes=1, n_cells=4)
        fd = apply_mixed_traffic_fd(net, alpha_mc=alpha, mode="dual_factor")

        rate = fd.q_max * 1.25  # 125% oversaturated to engage virtual queue
        steps = 200
        eng = SimulationEngine(
            network=net,
            dt=1.0,
            demand_profiles=[DemandProfile(LinkID(0), [0.0], [rate])],
        )
        eng.reset()
        for _ in range(steps):
            eng.step()

        total_gen = rate * steps
        vq = float(eng.demand_manager.get_total_virtual_queue())
        in_net = float(eng.get_total_vehicles())
        exited = float(eng.state.total_exited)
        mass_err = abs(total_gen - (vq + in_net + exited))
        cfl_max = float((np.maximum(eng.net.vf, eng.net.w) * 1.0 / eng.net.length).max())

        conservation_checks.append({
            "alpha_mc": alpha,
            "q_max": round(fd.q_max, 6),
            "demand_rate": round(rate, 6),
            "cfl_max": round(cfl_max, 4),
            "virtual_queue": round(vq, 4),
            "total_clamped": float(eng.state.total_clamped),
            "mass_error": mass_err,
        })

    return {
        "alphas": alphas,
        "sweep": sweep,
        "conservation_checks": conservation_checks,
    }


def _study_tc_mix2() -> dict[str, Any]:
    asymmetric_demand = [
        DemandProfile(LinkID(0), [0.0], [0.90]),
        DemandProfile(LinkID(1), [0.0], [0.90]),
        DemandProfile(LinkID(2), [0.0], [0.25]),
        DemandProfile(LinkID(3), [0.0], [0.25]),
    ]
    steps = 600
    total_gen = (0.90 + 0.90 + 0.25 + 0.25) * steps

    controllers = {
        "FixedTime(30,30)": lambda: FixedTimeController({NodeID(0): [30.0, 30.0]}),
        "FixedTime(45,15)": lambda: FixedTimeController({NodeID(0): [45.0, 15.0]}),
        "MaxPressure(mg=5)": lambda: MaxPressureController(min_green=5.0),
        "EfficientMP": lambda: EfficientMaxPressureController(),
        "SOTL(0.2)": lambda: SOTLController(theta=0.2),
        "Webster": lambda: WebsterController(reoptimize_interval=60.0),
    }

    records: list[dict[str, Any]] = []
    for grid_label, n_cells in (("fine_dx15m", 10), ("coarse_dx50m", 3)):
        for alpha in MIXED_TRAFFIC_CONFIG.alpha_levels:
            for ctrl_name, make_ctrl in controllers.items():
                net, _ = create_single_intersection(lanes=1, link_length=150.0, n_cells=n_cells)
                apply_mixed_traffic_fd(net, alpha_mc=alpha, mode="dual_factor", apply_lost_time=True)
                eng = SimulationEngine(
                    network=net,
                    dt=1.0,
                    controller=make_ctrl(),
                    demand_profiles=asymmetric_demand,
                )
                eng.reset()

                switches = 0
                clearance_s = 0
                prev_phase = eng.signal_manager.states[NodeID(0)].current_phase_idx
                for _ in range(steps):
                    eng.step()
                    st = eng.signal_manager.states[NodeID(0)]
                    if st.current_phase_idx != prev_phase:
                        switches += 1
                        prev_phase = st.current_phase_idx
                    if st.in_yellow or st.in_all_red:
                        clearance_s += 1

                vq = float(eng.demand_manager.get_total_virtual_queue())
                in_net = float(eng.get_total_vehicles())
                exited = float(eng.state.total_exited)
                mass_err = abs(total_gen - (vq + in_net + exited))
                records.append({
                    "grid": grid_label,
                    "n_cells_per_link": n_cells,
                    "dx_m": 150.0 / n_cells,
                    "alpha_mc": alpha,
                    "controller": ctrl_name,
                    "total_exited": round(exited, 4),
                    "residual_load": round(in_net + vq, 4),
                    "virtual_queue": round(vq, 4),
                    "switches": switches,
                    "clearance_seconds": clearance_s,
                    "total_clamped": float(eng.state.total_clamped),
                    "mass_error": mass_err,
                })

    return {
        "steps": steps,
        "total_generated": total_gen,
        "records": records,
    }


def _study_tc_mix3() -> dict[str, Any]:
    occ_grid = [round(x, 2) for x in np.linspace(0.0, 1.0, 21).tolist()]
    fm = CTMFlowModel()
    curves: dict[str, list[dict[str, float]]] = {}

    for alpha in (0.0, 0.60, 0.85):
        net = Network()
        net.add_node(NodeID(0), NodeType.ORIGIN, x=0.0, y=0.0)
        net.add_node(NodeID(1), NodeType.DESTINATION, x=60.0, y=0.0)
        net.add_link(LinkID(0), NodeID(0), NodeID(1), length=60.0, lanes=1, n_cells=4)
        fd = apply_mixed_traffic_fd(net, alpha_mc=alpha, mode="dual_factor")
        compiled = net.compile(dt=1.0)

        pts = []
        k_up = min(0.5 * fd.kj, max(fd.k_crit * 1.5, 0.20))
        for occ in occ_grid:
            k_down = occ * fd.kj
            density = np.array([k_up, k_up, k_down, k_down], dtype=float)
            S = fm.compute_sending_flow(density, compiled)
            R = fm.compute_receiving_flow(density, compiled)
            intra, _ = fm.compute_flow(
                density, S, R, np.empty(0, dtype=bool), compiled, dt=1.0
            )
            pts.append({
                "downstream_occ": occ,
                "sending_1": round(float(S[1]), 6),
                "receiving_2": round(float(R[2]), 6),
                "boundary_flow_12": round(float(intra[1]), 6),
                "normalized_flow": round(float(intra[1] / fd.q_max), 6),
            })
        curves[f"alpha_{alpha:.2f}"] = pts

    return {"occ_grid": occ_grid, "curves": curves}


def _study_tc_mix4() -> dict[str, Any]:
    occ_grid = [round(x, 2) for x in np.linspace(0.0, 1.0, 21).tolist()]
    through_ratio, left_ratio = 0.70, 0.30

    net = Network()
    net.add_node(NodeID(0), NodeType.ORIGIN, x=0.0, y=0.0)
    net.add_node(NodeID(1), NodeType.SIGNALIZED, x=15.0, y=0.0)
    net.add_node(NodeID(2), NodeType.DESTINATION, x=30.0, y=0.0)
    net.add_node(NodeID(3), NodeType.DESTINATION, x=15.0, y=15.0)
    net.add_link(LinkID(0), NodeID(0), NodeID(1), length=15.0, lanes=1, n_cells=1)
    net.add_link(LinkID(1), NodeID(1), NodeID(2), length=15.0, lanes=1, n_cells=1)
    net.add_link(LinkID(2), NodeID(1), NodeID(3), length=15.0, lanes=1, n_cells=1)
    m_th = net.add_movement(LinkID(0), LinkID(1), NodeID(1), TurnType.THROUGH, turn_ratio=through_ratio)
    m_lt = net.add_movement(LinkID(0), LinkID(2), NodeID(1), TurnType.LEFT, turn_ratio=left_ratio)
    net.add_phase(NodeID(1), [m_th.movement_id, m_lt.movement_id])

    fd = apply_mixed_traffic_fd(net, alpha_mc=0.85, mode="dual_factor")
    compiled = net.compile(dt=1.0)
    mask = np.array([True, True], dtype=bool)
    max_through = through_ratio * fd.q_max

    fm_fifo = CTMFlowModel(fifo_diverge=True)
    fm_nonfifo = CTMFlowModel(fifo_diverge=False)

    rows = []
    for occ in occ_grid:
        density = np.array([0.25, 0.0, occ * fd.kj], dtype=float)
        S = fm_fifo.compute_sending_flow(density, compiled)
        R = fm_fifo.compute_receiving_flow(density, compiled)
        _, mov_fifo = fm_fifo.compute_flow(density, S, R, mask, compiled, dt=1.0)
        _, mov_nonfifo = fm_nonfifo.compute_flow(density, S, R, mask, compiled, dt=1.0)

        rows.append({
            "left_branch_occ": occ,
            "through_flow_fifo": round(float(mov_fifo[0]), 6),
            "through_pct_fifo": round(float(mov_fifo[0] / max_through * 100.0), 3),
            "through_flow_nonfifo": round(float(mov_nonfifo[0]), 6),
            "through_pct_nonfifo": round(float(mov_nonfifo[0] / max_through * 100.0), 3),
        })

    return {
        "alpha_mc": 0.85,
        "through_ratio": through_ratio,
        "left_ratio": left_ratio,
        "max_through_flow": round(max_through, 6),
        "rows": rows,
    }


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "tc_mix1_fd_sweep": _study_tc_mix1(),
        "tc_mix2_signal_sensitivity": _study_tc_mix2(),
        "tc_mix3_no_seepage": _study_tc_mix3(),
        "tc_mix4_binary_diverge": _study_tc_mix4(),
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2))
    print(f"Saved mixed-traffic diagnostic results to: {OUT_PATH}")
    print(
        f"  TC-Mix-1: w_single(0->1) = "
        f"{payload['tc_mix1_fd_sweep']['sweep']['single_pcu'][0]['w']:.4f} -> "
        f"{payload['tc_mix1_fd_sweep']['sweep']['single_pcu'][-1]['w']:.4f} m/s; "
        f"w_dual(0->1) = "
        f"{payload['tc_mix1_fd_sweep']['sweep']['dual_factor'][0]['w']:.4f} -> "
        f"{payload['tc_mix1_fd_sweep']['sweep']['dual_factor'][-1]['w']:.4f} m/s"
    )
    print(
        f"  TC-Mix-3 (alpha=0.85, occ=1.0): boundary_flow = "
        f"{payload['tc_mix3_no_seepage']['curves']['alpha_0.85'][-1]['boundary_flow_12']}"
    )
    print(
        f"  TC-Mix-4 (occ=1.0): FIFO={payload['tc_mix4_binary_diverge']['rows'][-1]['through_pct_fifo']:.1f}% "
        f"vs non-FIFO={payload['tc_mix4_binary_diverge']['rows'][-1]['through_pct_nonfifo']:.1f}%"
    )


if __name__ == "__main__":
    main()
