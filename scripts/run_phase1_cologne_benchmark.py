"""Batch 7 (Lean Zero-Tuning): RESCO Cologne Real-City Benchmark (LightSim vs. SUMO 1.28.0).

Evaluates patched LightSim (zero parameter tuning; physical FD derived directly
from SUMO XML: edge speed vf, pkw jam density kj = 1 / 5.8 = 0.172414,
standard HCM Q = 0.50 veh/s/lane, strict triangular w, lost_time = 2.0 s)
against SUMO 1.28.0 on three real-city RESCO benchmarks:
  - ``cologne1`` (1 signalized junction, morning peak 25200--28800 s)
  - ``cologne3`` (3 signalized junctions, morning peak 25200--28800 s)
  - ``cologne8`` (8 signalized junctions, morning peak 25200--28800 s)

Three aligned controllers are compared across both simulators:
  - ``FixedTime`` (native RESCO/Cologne <tlLogic> durations)
  - ``SOTL`` (min_green=10 s, max_green=60 s, theta=0.20)
  - ``MaxPressure`` (min_green=10 s, density pressure across all phases)

SUMO 1.28.0 reference outputs are cached in ``results/phase1/cologne/sumo_reference.json``
so downstream LightSim re-runs execute in seconds without re-running SUMO.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import tempfile
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import kendalltau, spearmanr

from lightsim.benchmarks.sumo_comparison import _find_sumo_binary
from lightsim.core.engine import SimulationEngine
from lightsim.core.signal import (
    FixedTimeController,
    MaxPressureController,
    SOTLController,
)
from lightsim.io.sumo_adapter import SumoAdapterResult, load_sumo_network
from scripts.phase1_config import EXPERIMENT_PROTOCOL

REPO_ROOT = Path(__file__).resolve().parents[1]
COLOGNE_DIR = REPO_ROOT / "results" / "phase1" / "cologne"
RAW_DIR = COLOGNE_DIR / "raw"
SUMO_CACHE_PATH = COLOGNE_DIR / "sumo_reference.json"
ADAPTER_STATS_PATH = COLOGNE_DIR / "cologne_adapter_stats.json"
RESULTS_PATH = COLOGNE_DIR / "cologne_benchmark_results.json"

SCENARIOS: tuple[str, ...] = ("cologne1", "cologne3", "cologne8")
CONTROLLERS: tuple[str, ...] = ("FixedTime", "SOTL", "MaxPressure")
GREEN_CHARS = frozenset(("G", "g", "s"))

SOTL_MIN_GREEN = 10.0
SOTL_MAX_GREEN = 60.0
SOTL_THETA = 0.20
MP_MIN_GREEN = 10.0
BIN_SIZE_S = 300.0
CAPACITY_PER_LANE = 0.50
LOST_TIME_S = 2.0


def compute_geh(modeled: float, observed: float) -> float:
    """UK DMRB / FHWA GEH statistic on hourly flows (< 5.0 = good agreement)."""
    denom = modeled + observed
    if denom <= 0.0:
        return 0.0
    return math.sqrt(2.0 * (modeled - observed) ** 2 / denom)


# ---------------------------------------------------------------------------
# Data preparation (offline-first; downloads once if raw XMLs are missing)
# ---------------------------------------------------------------------------

def ensure_resco_cologne_data() -> dict[str, dict[str, Any]]:
    """Ensure raw RESCO XMLs and duarouter-expanded routes exist locally."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    lic_path = RAW_DIR / "LICENSE"
    if not lic_path.exists():
        urllib.request.urlretrieve(
            "https://raw.githubusercontent.com/Pi-Star-Lab/RESCO/main/LICENSE",
            lic_path,
        )

    duarouter = shutil.which("duarouter")
    meta: dict[str, dict[str, Any]] = {}

    for scen in SCENARIOS:
        sdir = RAW_DIR / scen
        sdir.mkdir(parents=True, exist_ok=True)
        net_xml = sdir / f"{scen}.net.xml"
        rou_xml = sdir / f"{scen}.rou.xml"
        cfg_xml = sdir / f"{scen}.sumocfg"

        if not (net_xml.exists() and rou_xml.exists() and cfg_xml.exists()):
            api_url = (
                "https://api.github.com/repos/Pi-Star-Lab/RESCO/contents/"
                f"resco_benchmark/environments/{scen}"
            )
            req = urllib.request.Request(api_url, headers={"User-Agent": "LightSim-Phase1"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                items = json.loads(resp.read().decode())
            for it in items:
                if it["type"] == "file":
                    urllib.request.urlretrieve(it["download_url"], sdir / it["name"])

        cfg_root = ET.parse(cfg_xml).getroot()
        t_begin = float(cfg_root.find("./time/begin").attrib["value"])
        t_end = float(cfg_root.find("./time/end").attrib["value"])

        # Expand <trip> routes once with duarouter for adapter parsing
        exp_rou = sdir / f"{scen}.expanded.rou.xml"
        raw_root = ET.parse(rou_xml).getroot()
        if raw_root.find("trip") is not None:
            if not exp_rou.exists():
                if not duarouter:
                    raise FileNotFoundError("duarouter binary not found on PATH")
                subprocess.run(
                    [
                        duarouter,
                        "-n", str(net_xml),
                        "-r", str(rou_xml),
                        "-o", str(exp_rou),
                        "--ignore-errors", "true",
                        "--no-warnings", "true",
                    ],
                    check=True,
                    capture_output=True,
                )
            adapter_rou = exp_rou
        else:
            adapter_rou = rou_xml

        meta[scen] = {
            "dir": sdir,
            "net_xml": net_xml,
            "raw_rou_xml": rou_xml,
            "adapter_rou_xml": adapter_rou,
            "sumocfg": cfg_xml,
            "begin": t_begin,
            "end": t_end,
            "horizon": int(round(t_end - t_begin)),
        }
    return meta


# ---------------------------------------------------------------------------
# Phase-A: SUMO 1.28.0 reference runs (cached to sumo_reference.json)
# ---------------------------------------------------------------------------

def _parse_sumo_outputs(tripinfo_xml: Path, summary_xml: Path) -> dict[str, float]:
    """Parse exact arrived throughput, trip timeLoss/departDelay, and System TTS."""
    trips = ET.parse(tripinfo_xml).getroot().findall("tripinfo")
    time_losses = [float(t.attrib.get("timeLoss", "0")) for t in trips]
    depart_delays = [float(t.attrib.get("departDelay", "0")) for t in trips]

    steps = ET.parse(summary_xml).getroot().findall("step")
    tts_veh_s = sum(
        float(s.attrib.get("running", "0")) + float(s.attrib.get("waiting", "0"))
        for s in steps
    )
    last_running = float(steps[-1].attrib.get("running", "0")) if steps else 0.0
    last_waiting = float(steps[-1].attrib.get("waiting", "0")) if steps else 0.0

    return {
        "throughput": float(len(trips)),
        "tts_veh_h": tts_veh_s / 3600.0,
        "mean_time_loss_s": float(np.mean(time_losses)) if time_losses else 0.0,
        "mean_depart_delay_s": float(np.mean(depart_delays)) if depart_delays else 0.0,
        "end_running": last_running,
        "end_waiting": last_waiting,
    }


class _TraCICologneController:
    """Multi-phase TraCI controller aligned with LightSim's SOTL and MaxPressure."""

    def __init__(self, traci_mod: Any, mode: str, kj_pkw: float) -> None:
        self.traci = traci_mod
        self.mode = mode
        self.kj_pkw = kj_pkw
        self.tls_info: dict[str, dict[str, Any]] = {}

        for tls_id in traci_mod.trafficlight.getIDList():
            logic = traci_mod.trafficlight.getAllProgramLogics(tls_id)[0]
            phases = logic.phases
            n_phases = len(phases)

            green_indices = [
                i for i, p in enumerate(phases)
                if any(c in GREEN_CHARS for c in p.state) and ("y" not in p.state)
            ]
            if len(green_indices) < 2:
                continue

            # Map each green phase -> following yellow phase (if any) and controlled lane pairs
            controlled_links = traci_mod.trafficlight.getControlledLinks(tls_id)
            yellow_after: dict[int, tuple[int, int] | None] = {}
            phase_in_lanes: dict[int, list[tuple[str, float]]] = {}
            phase_lane_pairs: dict[int, list[tuple[str, float, str, float]]] = {}

            lane_len_cache: dict[str, float] = {}

            def _lane_len(lid: str) -> float:
                if lid not in lane_len_cache:
                    try:
                        lane_len_cache[lid] = max(float(traci_mod.lane.getLength(lid)), 1.0)
                    except Exception:
                        lane_len_cache[lid] = 50.0
                return lane_len_cache[lid]

            for pos, g_idx in enumerate(green_indices):
                nxt = (g_idx + 1) % n_phases
                if "y" in phases[nxt].state:
                    yellow_after[g_idx] = (nxt, max(1, int(round(float(phases[nxt].duration)))))
                else:
                    yellow_after[g_idx] = None

                st = phases[g_idx].state
                seen_in: set[str] = set()
                seen_pairs: set[tuple[str, str]] = set()
                in_list: list[tuple[str, float]] = []
                pair_list: list[tuple[str, float, str, float]] = []
                for li, link_group in enumerate(controlled_links):
                    if li < len(st) and st[li] in GREEN_CHARS:
                        for in_lane, out_lane, _ in link_group:
                            if in_lane and in_lane not in seen_in:
                                seen_in.add(in_lane)
                                in_list.append((in_lane, _lane_len(in_lane)))
                            if in_lane and out_lane and (in_lane, out_lane) not in seen_pairs:
                                seen_pairs.add((in_lane, out_lane))
                                pair_list.append(
                                    (in_lane, _lane_len(in_lane), out_lane, _lane_len(out_lane))
                                )
                phase_in_lanes[g_idx] = in_list
                phase_lane_pairs[g_idx] = pair_list

            # Pin starting green phase to manual duration so static timer does not interfere
            start_g = green_indices[0]
            traci_mod.trafficlight.setPhase(tls_id, start_g)
            traci_mod.trafficlight.setPhaseDuration(tls_id, 9999.0)

            self.tls_info[tls_id] = {
                "green_indices": green_indices,
                "yellow_after": yellow_after,
                "in_lanes": phase_in_lanes,
                "lane_pairs": phase_lane_pairs,
                "cur_pos": 0,
                "time_in_green": 0.0,
                "in_yellow": False,
                "yellow_rem": 0,
                "target_pos": 0,
            }

    def step(self) -> None:
        traci = self.traci
        lane_veh_cache: dict[str, int] = {}

        def _veh_cnt(lid: str) -> int:
            if lid not in lane_veh_cache:
                try:
                    lane_veh_cache[lid] = int(traci.lane.getLastStepVehicleNumber(lid))
                except Exception:
                    lane_veh_cache[lid] = 0
            return lane_veh_cache[lid]

        for tls_id, info in self.tls_info.items():
            if info["in_yellow"]:
                info["yellow_rem"] -= 1
                if info["yellow_rem"] <= 0:
                    info["in_yellow"] = False
                    info["cur_pos"] = info["target_pos"]
                    info["time_in_green"] = 0.0
                    g_idx = info["green_indices"][info["cur_pos"]]
                    traci.trafficlight.setPhase(tls_id, g_idx)
                    traci.trafficlight.setPhaseDuration(tls_id, 9999.0)
                continue

            info["time_in_green"] += 1.0
            cur_pos = info["cur_pos"]
            green_indices = info["green_indices"]
            cur_g = green_indices[cur_pos]
            desired_pos = cur_pos

            if self.mode == "SOTL":
                if info["time_in_green"] >= SOTL_MAX_GREEN:
                    desired_pos = (cur_pos + 1) % len(green_indices)
                elif info["time_in_green"] >= SOTL_MIN_GREEN:
                    in_lanes = info["in_lanes"][cur_g]
                    if in_lanes:
                        avg_occ = sum(
                            (_veh_cnt(lid) / (length * self.kj_pkw))
                            for lid, length in in_lanes
                        ) / len(in_lanes)
                    else:
                        avg_occ = 0.0
                    if avg_occ <= SOTL_THETA:
                        desired_pos = (cur_pos + 1) % len(green_indices)

            elif self.mode == "MaxPressure":
                if info["time_in_green"] >= MP_MIN_GREEN:
                    best_pos = cur_pos
                    best_p = -1e18
                    for pos, g_idx in enumerate(green_indices):
                        pressure = 0.0
                        for in_l, in_len, out_l, out_len in info["lane_pairs"][g_idx]:
                            k_in = _veh_cnt(in_l) / in_len
                            k_out = _veh_cnt(out_l) / out_len
                            pressure += (k_in - k_out)
                        if pressure > best_p:
                            best_p = pressure
                            best_pos = pos
                    desired_pos = best_pos

            if desired_pos != cur_pos:
                y_spec = info["yellow_after"][cur_g]
                if y_spec is not None:
                    y_idx, y_dur = y_spec
                    info["in_yellow"] = True
                    info["yellow_rem"] = y_dur
                    info["target_pos"] = desired_pos
                    traci.trafficlight.setPhase(tls_id, y_idx)
                    traci.trafficlight.setPhaseDuration(tls_id, float(y_dur + 5))
                else:
                    info["cur_pos"] = desired_pos
                    info["time_in_green"] = 0.0
                    new_g = green_indices[desired_pos]
                    traci.trafficlight.setPhase(tls_id, new_g)
                    traci.trafficlight.setPhaseDuration(tls_id, 9999.0)


def _run_sumo_one(
    sumo_bin: str,
    sumocfg: Path,
    horizon: int,
    controller: str,
    seed: int,
    kj_pkw: float,
    force_traci: bool = False,
) -> dict[str, float]:
    import traci

    use_traci = force_traci or (controller in ("SOTL", "MaxPressure"))
    with tempfile.TemporaryDirectory() as tmp:
        ti = Path(tmp) / "tripinfo.xml"
        sm = Path(tmp) / "summary.xml"
        cmd = [
            sumo_bin,
            "-c", str(sumocfg),
            "--seed", str(seed),
            "--tripinfo-output", str(ti),
            "--summary-output", str(sm),
            "--no-warnings", "true",
            "--no-step-log", "true",
        ]
        t0 = time.perf_counter()
        if not use_traci:
            subprocess.run(cmd, check=True, capture_output=True)
        else:
            traci.start(cmd)
            ctrl = (
                _TraCICologneController(traci, controller, kj_pkw=kj_pkw)
                if controller in ("SOTL", "MaxPressure")
                else None
            )
            for _ in range(horizon):
                if ctrl is not None:
                    ctrl.step()
                traci.simulationStep()
            traci.close()
        wall_s = time.perf_counter() - t0

        out = _parse_sumo_outputs(ti, sm)
        out["wall_s"] = wall_s
        return out


def run_or_load_sumo_reference(
    meta: dict[str, dict[str, Any]],
    seeds: tuple[int, ...],
    rerun: bool = False,
) -> dict[str, Any]:
    """Load cached SUMO 1.28.0 reference JSON, or execute once and cache."""
    if SUMO_CACHE_PATH.exists() and not rerun:
        cached = json.loads(SUMO_CACHE_PATH.read_text())
        if cached.get("seeds") == list(seeds) and cached.get("controllers") == list(CONTROLLERS):
            print(f"[SUMO] Loaded cached reference from {SUMO_CACHE_PATH}")
            return cached

    sumo_bin = _find_sumo_binary()
    kj_pkw = 1.0 / (4.3 + 1.5)
    payload: dict[str, Any] = {
        "sumo_binary": sumo_bin,
        "seeds": list(seeds),
        "controllers": list(CONTROLLERS),
        "scenarios": {},
    }

    for scen in SCENARIOS:
        info = meta[scen]
        horizon = info["horizon"]
        scen_data: dict[str, Any] = {"horizon_s": horizon, "controllers": {}}
        print(f"\n[SUMO 1.28.0] Running {scen} ({horizon}s x {len(seeds)} seeds)...")

        for cname in CONTROLLERS:
            runs = [
                _run_sumo_one(sumo_bin, info["sumocfg"], horizon, cname, seed, kj_pkw=kj_pkw)
                for seed in seeds
            ]
            mean_wall = float(np.mean([r["wall_s"] for r in runs]))
            rec: dict[str, Any] = {
                "mode": "cli_no_ipc" if cname == "FixedTime" else "traci_tcp_ipc",
                "throughput_mean": round(float(np.mean([r["throughput"] for r in runs])), 2),
                "throughput_std": round(float(np.std([r["throughput"] for r in runs])), 2),
                "tts_veh_h_mean": round(float(np.mean([r["tts_veh_h"] for r in runs])), 3),
                "tts_veh_h_std": round(float(np.std([r["tts_veh_h"] for r in runs])), 3),
                "time_loss_s_mean": round(float(np.mean([r["mean_time_loss_s"] for r in runs])), 2),
                "depart_delay_s_mean": round(float(np.mean([r["mean_depart_delay_s"] for r in runs])), 2),
                "end_running_mean": round(float(np.mean([r["end_running"] for r in runs])), 1),
                "end_waiting_mean": round(float(np.mean([r["end_waiting"] for r in runs])), 1),
                "wall_s_mean": round(mean_wall, 4),
                "rtf": round(horizon / max(mean_wall, 1e-9), 1),
            }

            # Measure TraCI wall-clock overhead on FixedTime (same first 2 seeds)
            if cname == "FixedTime":
                traci_runs = [
                    _run_sumo_one(
                        sumo_bin, info["sumocfg"], horizon, cname, seed,
                        kj_pkw=kj_pkw, force_traci=True,
                    )
                    for seed in seeds[:2]
                ]
                traci_wall = float(np.mean([r["wall_s"] for r in traci_runs]))
                rec["traci_wall_s_mean"] = round(traci_wall, 4)
                rec["traci_rtf"] = round(horizon / max(traci_wall, 1e-9), 1)

            scen_data["controllers"][cname] = rec
            print(
                f"  {cname:12s}: throughput={rec['throughput_mean']:7.1f} +/- {rec['throughput_std']:4.1f} | "
                f"TTS={rec['tts_veh_h_mean']:6.2f} veh-h | wall={rec['wall_s_mean']:.3f}s"
            )

        payload["scenarios"][scen] = scen_data

    COLOGNE_DIR.mkdir(parents=True, exist_ok=True)
    SUMO_CACHE_PATH.write_text(json.dumps(payload, indent=2))
    print(f"\n[SUMO] Cached reference saved to {SUMO_CACHE_PATH}")
    return payload


# ---------------------------------------------------------------------------
# Phase-B: Zero-Tuning LightSim evaluation
# ---------------------------------------------------------------------------

def _make_lightsim_controller(cname: str, adapter: SumoAdapterResult):
    if cname == "FixedTime":
        return FixedTimeController(adapter.fixed_green_times)
    if cname == "SOTL":
        return SOTLController(min_green=SOTL_MIN_GREEN, max_green=SOTL_MAX_GREEN, theta=SOTL_THETA)
    if cname == "MaxPressure":
        return MaxPressureController(min_green=MP_MIN_GREEN)
    raise ValueError(cname)


def _run_lightsim_scenario(
    adapter: SumoAdapterResult,
    cname: str,
    horizon: int,
    seeds: tuple[int, ...],
) -> dict[str, Any]:
    # Deterministic reference run (exact mass conservation assertion)
    det_eng = SimulationEngine(
        network=adapter.network,
        dt=1.0,
        controller=_make_lightsim_controller(cname, adapter),
        demand_profiles=adapter.demand_profiles,
        stochastic=False,
    )
    det_eng.reset()
    det_tts_s = 0.0
    t0 = time.perf_counter()
    for _ in range(horizon):
        det_eng.step()
        det_tts_s += float(det_eng.get_total_vehicles() + det_eng.demand_manager.get_total_virtual_queue())
    det_wall = time.perf_counter() - t0

    total_gen_det = sum(
        sum(p.get_rate(float(t)) for t in range(horizon))
        for p in adapter.demand_profiles
    )
    accounted_det = (
        det_eng.demand_manager.get_total_virtual_queue()
        + det_eng.get_total_vehicles()
        + det_eng.state.total_exited
    )
    mass_err_det = abs(total_gen_det - accounted_det)
    assert det_eng.state.total_clamped == 0.0, f"Unexpected clamping ({cname}): {det_eng.state.total_clamped}"
    assert mass_err_det < 1e-9, f"Mass conservation drift ({cname}): {mass_err_det}"

    # Multi-seed stochastic runs (Poisson arrivals matching Phase 1 protocol)
    throughputs, tts_list, in_net_list, vq_list, wall_list = [], [], [], [], []
    max_clamped = float(det_eng.state.total_clamped)
    for seed in seeds:
        eng = SimulationEngine(
            network=adapter.network,
            dt=1.0,
            controller=_make_lightsim_controller(cname, adapter),
            demand_profiles=adapter.demand_profiles,
            stochastic=True,
        )
        eng.reset(seed=seed)
        tts_s = 0.0
        ts = time.perf_counter()
        for _ in range(horizon):
            eng.step()
            tts_s += float(eng.get_total_vehicles() + eng.demand_manager.get_total_virtual_queue())
        wall_s = time.perf_counter() - ts

        max_clamped = max(max_clamped, float(eng.state.total_clamped))
        assert eng.state.total_clamped == 0.0
        throughputs.append(float(eng.state.total_exited))
        tts_list.append(tts_s / 3600.0)
        in_net_list.append(float(eng.get_total_vehicles()))
        vq_list.append(float(eng.demand_manager.get_total_virtual_queue()))
        wall_list.append(wall_s)

    mean_wall = float(np.mean(wall_list))
    return {
        "throughput_mean": round(float(np.mean(throughputs)), 2),
        "throughput_std": round(float(np.std(throughputs)), 2),
        "throughput_det": round(float(det_eng.state.total_exited), 2),
        "tts_veh_h_mean": round(float(np.mean(tts_list)), 3),
        "tts_veh_h_std": round(float(np.std(tts_list)), 3),
        "tts_veh_h_det": round(det_tts_s / 3600.0, 3),
        "end_in_network_mean": round(float(np.mean(in_net_list)), 1),
        "end_virtual_queue_mean": round(float(np.mean(vq_list)), 1),
        "total_clamped_max": max_clamped,
        "mass_conservation_err_det": mass_err_det,
        "wall_s_mean": round(mean_wall, 4),
        "wall_s_det": round(det_wall, 4),
        "rtf": round(horizon / max(mean_wall, 1e-9), 1),
    }


def _safe_corr(x: list[float], y: list[float]) -> tuple[float | None, float | None]:
    rho, _ = spearmanr(x, y)
    tau, _ = kendalltau(x, y)
    return (
        round(float(rho), 4) if math.isfinite(rho) else None,
        round(float(tau), 4) if math.isfinite(tau) else None,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run lean zero-tuning RESCO Cologne benchmark.")
    parser.add_argument("--rerun-sumo", action="store_true", help="Ignore cached SUMO reference and re-run SUMO")
    args = parser.parse_args()

    seeds = EXPERIMENT_PROTOCOL.seeds
    meta = ensure_resco_cologne_data()
    sumo_ref = run_or_load_sumo_reference(meta, seeds=seeds, rerun=args.rerun_sumo)

    adapter_stats: dict[str, Any] = {}
    bench_results: dict[str, Any] = {
        "protocol": {
            "mode": "zero_tuning_physical_alignment",
            "seeds": list(seeds),
            "controllers": list(CONTROLLERS),
            "capacity_per_lane": CAPACITY_PER_LANE,
            "lost_time_s": LOST_TIME_S,
            "bin_size_s": BIN_SIZE_S,
            "sotl": {"min_green": SOTL_MIN_GREEN, "max_green": SOTL_MAX_GREEN, "theta": SOTL_THETA},
            "max_pressure": {"min_green": MP_MIN_GREEN},
        },
        "scenarios": {},
    }

    for scen in SCENARIOS:
        info = meta[scen]
        adapter = load_sumo_network(
            info["net_xml"],
            info["adapter_rou_xml"],
            begin_time=info["begin"],
            end_time=info["end"],
            bin_size_s=BIN_SIZE_S,
            dt=1.0,
            min_cell_length=15.0,
            capacity_per_lane=CAPACITY_PER_LANE,
            lost_time=LOST_TIME_S,
        )
        assert adapter.stats["validation_errors"] == 0, f"{scen} failed validate()"
        adapter_stats[scen] = adapter.stats

        sumo_scen = sumo_ref["scenarios"][scen]["controllers"]
        horizon = info["horizon"]
        rows: list[dict[str, Any]] = []

        print(f"\n[LightSim Zero-Tuning] {scen} ({adapter.stats['n_signalized']} signals, {adapter.stats['n_cells']} cells):")
        for cname in CONTROLLERS:
            ls = _run_lightsim_scenario(adapter, cname, horizon, seeds)
            su = sumo_scen[cname]

            geh = compute_geh(ls["throughput_mean"], su["throughput_mean"])
            tp_rel = abs(ls["throughput_mean"] - su["throughput_mean"]) / max(su["throughput_mean"], 1e-9) * 100.0
            tts_rel = abs(ls["tts_veh_h_mean"] - su["tts_veh_h_mean"]) / max(su["tts_veh_h_mean"], 1e-9) * 100.0

            su_traci_wall = su.get("traci_wall_s_mean", su["wall_s_mean"])
            speedup_traci = su_traci_wall / max(ls["wall_s_mean"], 1e-9)
            speedup_cli = su["wall_s_mean"] / max(ls["wall_s_mean"], 1e-9) if cname == "FixedTime" else None

            row = {
                "controller": cname,
                "lightsim": ls,
                "sumo": su,
                "geh_throughput": round(geh, 3),
                "throughput_rel_err_pct": round(tp_rel, 2),
                "tts_rel_err_pct": round(tts_rel, 2),
                "speedup_vs_sumo_traci": round(speedup_traci, 1),
                "speedup_vs_sumo_cli": round(speedup_cli, 1) if speedup_cli is not None else None,
                "proj_1000_ep_lightsim_min": round(ls["wall_s_mean"] * 1000.0 / 60.0, 2),
                "proj_1000_ep_sumo_traci_hr": round(su_traci_wall * 1000.0 / 3600.0, 2),
            }
            rows.append(row)
            print(
                f"  {cname:12s}: LS={ls['throughput_mean']:7.1f} (TTS={ls['tts_veh_h_mean']:5.2f}h) vs "
                f"SUMO={su['throughput_mean']:7.1f} (TTS={su['tts_veh_h_mean']:5.2f}h) | "
                f"GEH={geh:4.2f} | Speedup(TraCI)={speedup_traci:5.1f}x"
            )

        # Compute % gain vs FixedTime and ranking correlations
        ft_row = next(r for r in rows if r["controller"] == "FixedTime")
        for r in rows:
            r["ls_tp_gain_vs_ft_pct"] = round(
                (r["lightsim"]["throughput_mean"] - ft_row["lightsim"]["throughput_mean"])
                / max(ft_row["lightsim"]["throughput_mean"], 1e-9) * 100.0, 2
            )
            r["sumo_tp_gain_vs_ft_pct"] = round(
                (r["sumo"]["throughput_mean"] - ft_row["sumo"]["throughput_mean"])
                / max(ft_row["sumo"]["throughput_mean"], 1e-9) * 100.0, 2
            )
            r["ls_tts_reduction_vs_ft_pct"] = round(
                (ft_row["lightsim"]["tts_veh_h_mean"] - r["lightsim"]["tts_veh_h_mean"])
                / max(ft_row["lightsim"]["tts_veh_h_mean"], 1e-9) * 100.0, 2
            )
            r["sumo_tts_reduction_vs_ft_pct"] = round(
                (ft_row["sumo"]["tts_veh_h_mean"] - r["sumo"]["tts_veh_h_mean"])
                / max(ft_row["sumo"]["tts_veh_h_mean"], 1e-9) * 100.0, 2
            )

        rho_tp, tau_tp = _safe_corr(
            [r["lightsim"]["throughput_mean"] for r in rows],
            [r["sumo"]["throughput_mean"] for r in rows],
        )
        rho_tts, tau_tts = _safe_corr(
            [r["lightsim"]["tts_veh_h_mean"] for r in rows],
            [r["sumo"]["tts_veh_h_mean"] for r in rows],
        )
        bench_results["scenarios"][scen] = {
            "adapter_summary": {
                "n_signalized": adapter.stats["n_signalized"],
                "n_phases": adapter.stats["n_phases"],
                "n_links": adapter.stats["n_links"],
                "n_cells": adapter.stats["n_cells"],
                "jam_density": adapter.stats["jam_density_used"],
                "max_two_sided_cfl": adapter.stats["max_two_sided_cfl"],
                "compile_ms": adapter.stats["compile_ms"],
            },
            "controllers": rows,
            "rank_correlation": {
                "throughput_spearman_rho": rho_tp,
                "throughput_kendall_tau": tau_tp,
                "tts_spearman_rho": rho_tts,
                "tts_kendall_tau": tau_tts,
            },
        }
        print(f"  Rankings: TP(rho={rho_tp}, tau={tau_tp}) | TTS(rho={rho_tts}, tau={tau_tts})")

    COLOGNE_DIR.mkdir(parents=True, exist_ok=True)
    ADAPTER_STATS_PATH.write_text(json.dumps(adapter_stats, indent=2))
    RESULTS_PATH.write_text(json.dumps(bench_results, indent=2))
    print(f"\nSaved adapter stats: {ADAPTER_STATS_PATH}")
    print(f"Saved benchmark results: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
