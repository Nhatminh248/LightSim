"""Batch 4: Scientific Cross-Validation of Patched LightSim vs. SUMO 1.28.0.

Implements the Phase 1 shared experimental protocol from ``scripts/phase1_config.py``:
  - Aligned pure-car triangular FD (PURE_CAR_FD: vf=13.89, kj=1/7.5, Q=0.50,
    w=5.1368 m/s) matching SUMO Krauss (length=5.0, minGap=2.5, maxSpeed=13.89).
  - 600 s warm-up discard + 3600 s evaluation window (total 4200 s).
  - 5 independent random seeds: (42, 123, 456, 789, 1024).
  - True trip-level delay from SUMO ``tripinfo.xml`` (``timeLoss``) and
    network-level Total Time Spent (TTS), GEH, Spearman rho, Kendall tau, RTF.

Two controlled experiments:
  - **4A (Single Intersection Demand Sweep):** 4 loading levels
    lambda in {0.15, 0.30, 0.45, 0.60} veh/s/leg under an aligned 70 s
    FixedTime cycle (30 s G / 3 s Y / 2 s AR per phase).
  - **4B (Arterial-5 Controller Ranking):** 4 controllers (FixedTime-30s,
    FixedTime-15s, SOTL, MaxPressure) on a 5-intersection arterial corridor
    testing rank preservation (Spearman rho, Kendall tau) and speedup (RTF).

Output:
  - ``results/phase1/sumo_cv/sumo_validation_results.json``
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import textwrap
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import kendalltau, spearmanr

from lightsim.benchmarks.cross_validation import (
    _phase_entry,
    _traci_maxpressure_step,
    _traci_sotl_step,
)
from lightsim.benchmarks.scenarios import get_scenario
from lightsim.benchmarks.single_intersection import create_single_intersection
from lightsim.benchmarks.sumo_comparison import _find_sumo_binary, _write_arterial
from lightsim.core.demand import DemandProfile
from lightsim.core.engine import SimulationEngine
from lightsim.core.signal import (
    FixedTimeController,
    MaxPressureController,
    SOTLController,
)
from lightsim.core.types import LinkID, NodeID
from scripts.phase1_config import EXPERIMENT_PROTOCOL, PURE_CAR_FD

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = REPO_ROOT / "results" / "phase1" / "sumo_cv" / "sumo_validation_results.json"


def compute_geh(modeled: float, observed: float) -> float:
    """UK DMRB / FHWA GEH statistic on hourly flows (< 5.0 = good agreement)."""
    denom = modeled + observed
    if denom <= 0.0:
        return 0.0
    return math.sqrt(2.0 * (modeled - observed) ** 2 / denom)


def _parse_tripinfo(
    tripinfo_xml: Path, warmup: float, end_time: float
) -> dict[str, float]:
    """Parse SUMO tripinfo.xml over trips completing inside [warmup, end_time]."""
    root = ET.parse(tripinfo_xml).getroot()
    time_losses: list[float] = []
    durations: list[float] = []
    wait_times: list[float] = []
    for trip in root.findall("tripinfo"):
        arrival = float(trip.attrib.get("arrival", "-1"))
        if warmup <= arrival <= end_time:
            time_losses.append(float(trip.attrib.get("timeLoss", "0")))
            durations.append(float(trip.attrib.get("duration", "0")))
            wait_times.append(float(trip.attrib.get("waitingTime", "0")))
    return {
        "n_arrived": float(len(time_losses)),
        "mean_time_loss_s": float(np.mean(time_losses)) if time_losses else 0.0,
        "mean_duration_s": float(np.mean(durations)) if durations else 0.0,
        "mean_waiting_s": float(np.mean(wait_times)) if wait_times else 0.0,
        "tts_veh_h": float(np.sum(durations) / 3600.0) if durations else 0.0,
    }


def _netconvert_bin(sumo_bin: str) -> str:
    return str(
        Path(sumo_bin).parent / ("netconvert.exe" if sys.platform == "win32" else "netconvert")
    )


# ---------------------------------------------------------------------------
# Experiment 4A: Single Intersection Demand Sweep (aligned 70s FixedTime)
# ---------------------------------------------------------------------------

def _run_lightsim_single(
    demand_rate: float,
    warmup: int,
    eval_sec: int,
    seeds: tuple[int, ...],
) -> dict[str, Any]:
    total_sec = warmup + eval_sec
    net, _ = create_single_intersection(
        lanes=2,
        link_length=300.0,
        n_cells=20,  # dx = 15.0 m matching PURE_CAR_FD
        free_flow_speed=PURE_CAR_FD.vf,
        wave_speed=PURE_CAR_FD.w,
        jam_density=PURE_CAR_FD.kj,
        capacity=PURE_CAR_FD.q_max,
    )
    for node in net.nodes.values():
        for phase in node.phases:
            phase.yellow = 3.0
            phase.all_red = 2.0
            phase.lost_time = 2.0

    demand = [
        DemandProfile(LinkID(0), [0.0], [demand_rate]),
        DemandProfile(LinkID(1), [0.0], [demand_rate]),
        DemandProfile(LinkID(2), [0.0], [demand_rate]),
        DemandProfile(LinkID(3), [0.0], [demand_rate]),
    ]
    # Free-flow travel time across 600 m (300 m inbound + 300 m outbound)
    ff_travel_s = 600.0 / PURE_CAR_FD.vf

    throughputs, tts_list, delay_list, wall_list = [], [], [], []
    for seed in seeds:
        eng = SimulationEngine(
            network=net,
            dt=1.0,
            controller=FixedTimeController({NodeID(0): [30.0, 30.0]}),
            demand_profiles=demand,
            stochastic=True,
        )
        eng.reset(seed=seed)

        t0 = time.perf_counter()
        exited_at_warmup = 0.0
        tts_veh_s = 0.0
        for step in range(total_sec):
            eng.step()
            if step == warmup - 1:
                exited_at_warmup = float(eng.state.total_exited)
            elif step >= warmup:
                tts_veh_s += float(eng.get_total_vehicles() + eng.demand_manager.get_total_virtual_queue())
        wall_s = time.perf_counter() - t0

        assert eng.state.total_clamped == 0.0
        exited_eval = float(eng.state.total_exited) - exited_at_warmup
        mean_tt = tts_veh_s / max(exited_eval, 1e-9)
        mean_delay = max(0.0, mean_tt - ff_travel_s)

        throughputs.append(exited_eval)
        tts_list.append(tts_veh_s / 3600.0)
        delay_list.append(mean_delay)
        wall_list.append(wall_s)

    mean_wall = float(np.mean(wall_list))
    return {
        "throughput_mean": round(float(np.mean(throughputs)), 2),
        "throughput_std": round(float(np.std(throughputs)), 2),
        "tts_veh_h_mean": round(float(np.mean(tts_list)), 3),
        "delay_s_mean": round(float(np.mean(delay_list)), 3),
        "delay_s_std": round(float(np.std(delay_list)), 3),
        "wall_s_mean": round(mean_wall, 4),
        "rtf": round(total_sec / max(mean_wall, 1e-9), 1),
    }


def _build_aligned_sumo_single(
    tmpdir: Path,
    sumo_bin: str,
    demand_rate: float,
    total_sec: int,
) -> tuple[Path, Path]:
    """Build Krauss-aligned single intersection with exact 30G/3Y/2AR phases."""
    nod_xml = tmpdir / "nodes.nod.xml"
    edg_xml = tmpdir / "edges.edg.xml"
    net_xml = tmpdir / "net.net.xml"
    rou_xml = tmpdir / "routes.rou.xml"
    tll_xml = tmpdir / "tls.add.xml"
    cfg_xml = tmpdir / "sim.sumocfg"
    trip_xml = tmpdir / "tripinfo.xml"

    nod_xml.write_text(textwrap.dedent("""\
        <nodes>
            <node id="C" x="0" y="0" type="traffic_light" tlType="static"/>
            <node id="N" x="0" y="300" type="priority"/>
            <node id="S" x="0" y="-300" type="priority"/>
            <node id="E" x="300" y="0" type="priority"/>
            <node id="W" x="-300" y="0" type="priority"/>
        </nodes>
    """))
    edg_xml.write_text(textwrap.dedent("""\
        <edges>
            <edge id="NC" from="N" to="C" numLanes="2" speed="13.89"/>
            <edge id="SC" from="S" to="C" numLanes="2" speed="13.89"/>
            <edge id="EC" from="E" to="C" numLanes="2" speed="13.89"/>
            <edge id="WC" from="W" to="C" numLanes="2" speed="13.89"/>
            <edge id="CN" from="C" to="N" numLanes="2" speed="13.89"/>
            <edge id="CS" from="C" to="S" numLanes="2" speed="13.89"/>
            <edge id="CE" from="C" to="E" numLanes="2" speed="13.89"/>
            <edge id="CW" from="C" to="W" numLanes="2" speed="13.89"/>
        </edges>
    """))
    subprocess.run(
        [_netconvert_bin(sumo_bin), "-n", str(nod_xml), "-e", str(edg_xml),
         "-o", str(net_xml), "--no-turnarounds", "true", "--no-warnings", "true"],
        check=True, capture_output=True,
    )

    # Read auto-generated tlLogic to mirror exact signal link string length with 30G/3Y/2AR
    net_root = ET.parse(net_xml).getroot()
    tl = net_root.find("tlLogic")
    phases = tl.findall("phase") if tl is not None else []
    # Extract the two major green phase strings (NS and EW)
    green_states = [p.attrib["state"] for p in phases if "G" in p.attrib["state"]]
    if len(green_states) >= 2:
        s_ns, s_ew = green_states[0], green_states[1]
        y_ns = s_ns.replace("G", "y").replace("g", "y")
        y_ew = s_ew.replace("G", "y").replace("g", "y")
        all_r = "r" * len(s_ns)
        tll_xml.write_text(textwrap.dedent(f"""\
            <additional>
                <tlLogic id="C" type="static" programID="aligned" offset="0">
                    <phase duration="30" state="{s_ns}"/>
                    <phase duration="3" state="{y_ns}"/>
                    <phase duration="2" state="{all_r}"/>
                    <phase duration="30" state="{s_ew}"/>
                    <phase duration="3" state="{y_ew}"/>
                    <phase duration="2" state="{all_r}"/>
                </tlLogic>
            </additional>
        """))
        add_tag = f'<additional-files value="{tll_xml.name}"/>'
    else:
        add_tag = ""

    # Match LightSim's conflict-free 2-phase protected discharge semantics:
    # send protected through traffic (identical to upstream cross_validation.py)
    # so opposing permissive left-turn yielding does not halve SUMO's 2-lane capacity.
    rou_xml.write_text(textwrap.dedent(f"""\
        <routes>
            <vType id="car" length="5.0" minGap="2.5" maxSpeed="13.89" accel="2.6" decel="4.5" tau="1.0"/>
            <flow id="N_S" type="car" from="NC" to="CS" begin="0" end="{total_sec}" probability="{demand_rate:.6f}" departLane="best" departSpeed="max"/>
            <flow id="S_N" type="car" from="SC" to="CN" begin="0" end="{total_sec}" probability="{demand_rate:.6f}" departLane="best" departSpeed="max"/>
            <flow id="E_W" type="car" from="EC" to="CW" begin="0" end="{total_sec}" probability="{demand_rate:.6f}" departLane="best" departSpeed="max"/>
            <flow id="W_E" type="car" from="WC" to="CE" begin="0" end="{total_sec}" probability="{demand_rate:.6f}" departLane="best" departSpeed="max"/>
        </routes>
    """))

    cfg_xml.write_text(textwrap.dedent(f"""\
        <configuration>
            <input>
                <net-file value="{net_xml.name}"/>
                <route-files value="{rou_xml.name}"/>
                {add_tag}
            </input>
            <time>
                <begin value="0"/>
                <end value="{total_sec}"/>
                <step-length value="1.0"/>
            </time>
            <output>
                <tripinfo-output value="{trip_xml.name}"/>
            </output>
            <processing>
                <no-step-log value="true"/>
            </processing>
            <report>
                <no-warnings value="true"/>
                <verbose value="false"/>
            </report>
        </configuration>
    """))
    return cfg_xml, trip_xml


def _run_sumo_single(
    sumo_bin: str,
    demand_rate: float,
    warmup: int,
    eval_sec: int,
    seeds: tuple[int, ...],
) -> dict[str, Any]:
    total_sec = warmup + eval_sec
    throughputs, tts_list, delay_list, wall_list = [], [], [], []

    with tempfile.TemporaryDirectory() as tmpdir:
        tmppath = Path(tmpdir)
        cfg, trip_xml = _build_aligned_sumo_single(tmppath, sumo_bin, demand_rate, total_sec)
        for seed in seeds:
            if trip_xml.exists():
                trip_xml.unlink()
            t0 = time.perf_counter()
            subprocess.run(
                [sumo_bin, "-c", str(cfg), "--seed", str(seed), "--no-warnings", "true"],
                check=True,
                capture_output=True,
            )
            wall_s = time.perf_counter() - t0
            ti = _parse_tripinfo(trip_xml, warmup=float(warmup), end_time=float(total_sec))
            throughputs.append(ti["n_arrived"])
            tts_list.append(ti["tts_veh_h"])
            delay_list.append(ti["mean_time_loss_s"])
            wall_list.append(wall_s)

    mean_wall = float(np.mean(wall_list))
    return {
        "throughput_mean": round(float(np.mean(throughputs)), 2),
        "throughput_std": round(float(np.std(throughputs)), 2),
        "tts_veh_h_mean": round(float(np.mean(tts_list)), 3),
        "delay_s_mean": round(float(np.mean(delay_list)), 3),
        "delay_s_std": round(float(np.std(delay_list)), 3),
        "wall_s_mean": round(mean_wall, 4),
        "rtf": round(total_sec / max(mean_wall, 1e-9), 1),
    }


def _experiment_4a_single_demand_sweep(sumo_bin: str) -> list[dict[str, Any]]:
    levels = (0.15, 0.30, 0.45, 0.60)
    warmup = EXPERIMENT_PROTOCOL.warmup_seconds
    eval_sec = EXPERIMENT_PROTOCOL.eval_seconds
    seeds = EXPERIMENT_PROTOCOL.seeds

    rows: list[dict[str, Any]] = []
    for lam in levels:
        ls = _run_lightsim_single(lam, warmup, eval_sec, seeds)
        su = _run_sumo_single(sumo_bin, lam, warmup, eval_sec, seeds)
        geh = compute_geh(ls["throughput_mean"], su["throughput_mean"])
        rows.append({
            "demand_rate_per_leg": lam,
            "hourly_input_vph": round(lam * 4 * 3600.0, 1),
            "lightsim": ls,
            "sumo": su,
            "geh_throughput": round(geh, 3),
            "throughput_rel_err_pct": round(
                abs(ls["throughput_mean"] - su["throughput_mean"])
                / max(su["throughput_mean"], 1e-9)
                * 100.0,
                2,
            ),
            "speedup_rtf_ratio": round(ls["rtf"] / max(su["rtf"], 1e-9), 1),
        })
    return rows


# ---------------------------------------------------------------------------
# Experiment 4B: Arterial-5 Controller Ranking Validation (5 seeds)
# ---------------------------------------------------------------------------

def _run_lightsim_arterial(
    controller_name: str,
    warmup: int,
    eval_sec: int,
    seeds: tuple[int, ...],
) -> dict[str, Any]:
    total_sec = warmup + eval_sec
    net, demand = get_scenario("arterial-5-v0")()
    for link in net.links.values():
        for cell in link.cells:
            cell.free_flow_speed = PURE_CAR_FD.vf
            cell.wave_speed = PURE_CAR_FD.w
            cell.jam_density = PURE_CAR_FD.kj
            cell.capacity = PURE_CAR_FD.q_max
    for node in net.nodes.values():
        for phase in node.phases:
            phase.lost_time = 2.0

    sig_nodes = [nid for nid, n in net.nodes.items() if len(n.phases) > 0]

    def _make_ctrl():
        if controller_name == "FixedTime-30s":
            return FixedTimeController({nid: [30.0, 30.0] for nid in sig_nodes})
        if controller_name == "FixedTime-15s":
            return FixedTimeController({nid: [15.0, 15.0] for nid in sig_nodes})
        if controller_name == "SOTL":
            return SOTLController(min_green=10.0, max_green=60.0, theta=0.2)
        if controller_name == "MaxPressure":
            return MaxPressureController(min_green=15.0)
        raise ValueError(controller_name)

    throughputs, tts_list, wall_list = [], [], []
    for seed in seeds:
        eng = SimulationEngine(
            network=net,
            dt=1.0,
            controller=_make_ctrl(),
            demand_profiles=demand,
            stochastic=True,
        )
        eng.reset(seed=seed)
        t0 = time.perf_counter()
        exited_warmup = 0.0
        tts_veh_s = 0.0
        for step in range(total_sec):
            eng.step()
            if step == warmup - 1:
                exited_warmup = float(eng.state.total_exited)
            elif step >= warmup:
                tts_veh_s += float(eng.get_total_vehicles() + eng.demand_manager.get_total_virtual_queue())
        wall_s = time.perf_counter() - t0
        assert eng.state.total_clamped == 0.0

        throughputs.append(float(eng.state.total_exited) - exited_warmup)
        tts_list.append(tts_veh_s / 3600.0)
        wall_list.append(wall_s)

    mean_wall = float(np.mean(wall_list))
    return {
        "throughput_mean": round(float(np.mean(throughputs)), 2),
        "throughput_std": round(float(np.std(throughputs)), 2),
        "tts_veh_h_mean": round(float(np.mean(tts_list)), 3),
        "wall_s_mean": round(mean_wall, 4),
        "rtf": round(total_sec / max(mean_wall, 1e-9), 1),
    }


def _run_sumo_arterial_5seeds(
    sumo_bin: str,
    controller_name: str,
    warmup: int,
    eval_sec: int,
    seeds: tuple[int, ...],
) -> dict[str, Any]:
    import traci

    total_sec = warmup + eval_sec
    throughputs, tts_list, delay_list, wall_list = [], [], [], []
    use_traci = controller_name in ("SOTL", "MaxPressure")

    with tempfile.TemporaryDirectory() as tmpdir:
        tmppath = Path(tmpdir)
        cfg = _write_arterial(tmppath, n_intersections=5, sim_seconds=total_sec, step_length=1.0)
        net_xml = tmppath / "net.net.xml"
        rou_xml = tmppath / "routes.rou.xml"
        trip_xml = tmppath / "tripinfo.xml"

        # Align routes with LightSim create_arterial_5:
        # 2 main approaches (0.40 veh/s each) + 10 side approaches (N_i & S_i, 0.10 veh/s each)
        flow_lines = [
            "<routes>",
            '    <vType id="car" length="5.0" minGap="2.5" maxSpeed="13.89" accel="2.6" decel="4.5" tau="1.0"/>',
            f'    <flow id="f_EB" type="car" from="W_I1" to="I5_E" begin="0" end="{total_sec}" probability="0.40" departLane="best" departSpeed="max"/>',
            f'    <flow id="f_WB" type="car" from="E_I5" to="I1_W" begin="0" end="{total_sec}" probability="0.40" departLane="best" departSpeed="max"/>',
        ]
        for i in range(1, 6):
            flow_lines.append(
                f'    <flow id="f_NS{i}" type="car" from="N{i}_I{i}" to="I{i}_S{i}" '
                f'begin="0" end="{total_sec}" probability="0.10" departLane="best" departSpeed="max"/>'
            )
            flow_lines.append(
                f'    <flow id="f_SN{i}" type="car" from="S{i}_I{i}" to="I{i}_N{i}" '
                f'begin="0" end="{total_sec}" probability="0.10" departLane="best" departSpeed="max"/>'
            )
        flow_lines.append("</routes>")
        rou_xml.write_text("\n".join(flow_lines))

        # Rewrite static green phase durations to match FixedTime-15s / FixedTime-30s
        if controller_name in ("FixedTime-15s", "FixedTime-30s") and net_xml.exists():
            g_dur = "15" if controller_name == "FixedTime-15s" else "30"
            tree = ET.parse(net_xml)
            for tl in tree.getroot().findall("tlLogic"):
                for ph in tl.findall("phase"):
                    if "G" in ph.attrib.get("state", ""):
                        ph.attrib["duration"] = g_dur
            tree.write(net_xml)

        for seed in seeds:
            if trip_xml.exists():
                trip_xml.unlink()
            cmd = [
                sumo_bin,
                "-c", str(cfg),
                "--seed", str(seed),
                "--tripinfo-output", str(trip_xml),
                "--no-warnings", "true",
            ]
            t0 = time.perf_counter()
            if not use_traci:
                subprocess.run(cmd, check=True, capture_output=True)
            else:
                _phase_entry.clear()
                traci.start(cmd)
                for step in range(total_sec):
                    if step > 0:
                        if controller_name == "MaxPressure":
                            _traci_maxpressure_step(traci, min_green=15.0)
                        elif controller_name == "SOTL":
                            _traci_sotl_step(traci, min_green=10.0, max_green=60.0)
                    traci.simulationStep()
                traci.close()
            wall_s = time.perf_counter() - t0

            ti = _parse_tripinfo(trip_xml, warmup=float(warmup), end_time=float(total_sec))
            throughputs.append(ti["n_arrived"])
            tts_list.append(ti["tts_veh_h"])
            delay_list.append(ti["mean_time_loss_s"])
            wall_list.append(wall_s)

    mean_wall = float(np.mean(wall_list))
    return {
        "throughput_mean": round(float(np.mean(throughputs)), 2),
        "throughput_std": round(float(np.std(throughputs)), 2),
        "tts_veh_h_mean": round(float(np.mean(tts_list)), 3),
        "delay_s_mean": round(float(np.mean(delay_list)), 3),
        "wall_s_mean": round(mean_wall, 4),
        "rtf": round(total_sec / max(mean_wall, 1e-9), 1),
    }


def _experiment_4b_arterial_ranking(sumo_bin: str) -> dict[str, Any]:
    controllers = ("FixedTime-30s", "FixedTime-15s", "SOTL", "MaxPressure")
    warmup = EXPERIMENT_PROTOCOL.warmup_seconds
    eval_sec = EXPERIMENT_PROTOCOL.eval_seconds
    seeds = EXPERIMENT_PROTOCOL.seeds

    rows: list[dict[str, Any]] = []
    for cname in controllers:
        ls = _run_lightsim_arterial(cname, warmup, eval_sec, seeds)
        su = _run_sumo_arterial_5seeds(sumo_bin, cname, warmup, eval_sec, seeds)
        rows.append({
            "controller": cname,
            "lightsim": ls,
            "sumo": su,
            "geh_throughput": round(compute_geh(ls["throughput_mean"], su["throughput_mean"]), 3),
            "speedup_rtf_ratio": round(ls["rtf"] / max(su["rtf"], 1e-9), 1),
        })

    ls_tp = [r["lightsim"]["throughput_mean"] for r in rows]
    su_tp = [r["sumo"]["throughput_mean"] for r in rows]
    ls_tts = [r["lightsim"]["tts_veh_h_mean"] for r in rows]
    su_tts = [r["sumo"]["tts_veh_h_mean"] for r in rows]

    rho_tp, p_tp = spearmanr(ls_tp, su_tp)
    tau_tp, _ = kendalltau(ls_tp, su_tp)
    rho_tts, p_tts = spearmanr(ls_tts, su_tts)
    tau_tts, _ = kendalltau(ls_tts, su_tts)

    return {
        "controllers": rows,
        "rank_correlation": {
            "throughput_spearman_rho": round(float(rho_tp), 4) if math.isfinite(rho_tp) else None,
            "throughput_spearman_p": round(float(p_tp), 4) if math.isfinite(p_tp) else None,
            "throughput_kendall_tau": round(float(tau_tp), 4) if math.isfinite(tau_tp) else None,
            "tts_spearman_rho": round(float(rho_tts), 4) if math.isfinite(rho_tts) else None,
            "tts_spearman_p": round(float(p_tts), 4) if math.isfinite(p_tts) else None,
            "tts_kendall_tau": round(float(tau_tts), 4) if math.isfinite(tau_tts) else None,
        },
    }


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    sumo_bin = _find_sumo_binary()

    print("Running Batch 4A: Single-Intersection Demand Sweep (5 seeds, 600s warmup + 3600s eval)...")
    exp4a = _experiment_4a_single_demand_sweep(sumo_bin)
    for r in exp4a:
        print(
            f"  lambda={r['demand_rate_per_leg']:.2f}: "
            f"LS={r['lightsim']['throughput_mean']:7.1f} vs SUMO={r['sumo']['throughput_mean']:7.1f} "
            f"| GEH={r['geh_throughput']:.2f} | Delay LS={r['lightsim']['delay_s_mean']:5.1f}s "
            f"SUMO={r['sumo']['delay_s_mean']:5.1f}s | Speedup={r['speedup_rtf_ratio']:.1f}x"
        )

    print("\nRunning Batch 4B: Arterial-5 Controller Ranking (5 seeds, 600s warmup + 3600s eval)...")
    exp4b = _experiment_4b_arterial_ranking(sumo_bin)
    for r in exp4b["controllers"]:
        print(
            f"  {r['controller']:14s}: LS={r['lightsim']['throughput_mean']:7.1f} "
            f"(TTS={r['lightsim']['tts_veh_h_mean']:6.1f}h) vs "
            f"SUMO={r['sumo']['throughput_mean']:7.1f} (TTS={r['sumo']['tts_veh_h_mean']:6.1f}h) "
            f"| GEH={r['geh_throughput']:.2f} | Speedup={r['speedup_rtf_ratio']:.1f}x"
        )
    print("  Rank correlations:", exp4b["rank_correlation"])

    payload = {
        "protocol": {
            "warmup_seconds": EXPERIMENT_PROTOCOL.warmup_seconds,
            "eval_seconds": EXPERIMENT_PROTOCOL.eval_seconds,
            "seeds": list(EXPERIMENT_PROTOCOL.seeds),
            "pure_car_fd": {
                "vf": PURE_CAR_FD.vf,
                "kj": PURE_CAR_FD.kj,
                "q_max": PURE_CAR_FD.q_max,
                "w": round(PURE_CAR_FD.w, 6),
            },
        },
        "exp4a_single_demand_sweep": exp4a,
        "exp4b_arterial_ranking": exp4b,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved: {OUT_PATH}")


if __name__ == "__main__":
    main()
