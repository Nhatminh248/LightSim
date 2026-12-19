"""Generate all Phase 1 publication-grade vector PDF figures.

Reads JSON outputs from Batches 2--6 under ``results/phase1/`` and produces
clean, color-only vector PDFs (fixed palette #00A1D5, #B24745, #374E55, #DF8F44;
pdf.fonttype = 42; zero busy hatches) into ``results/phase1/figures/`` and
optionally mirrors them into ``/Users/nhatleminh/thesis/latex_rp/figures/04-experiments/``.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from scripts.plot_style import (
    AMBER,
    BLUE,
    INK,
    RED,
    SLATE,
    WHITE,
    apply_thesis_style,
    bar_style,
    line_style,
    save_figure_pdf,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = REPO_ROOT / "results" / "phase1"
FIG_DIR = RESULTS_ROOT / "figures"
DEFAULT_LATEX_FIG_DIR = REPO_ROOT.parent / "latex_rp_en" / "figures" / "04-experiments"


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def fig_audit_fd_and_grid4x4(out_dir: Path) -> Path:
    fd_data = _load_json(RESULTS_ROOT / "patched" / "fundamental_diagram_patched.json")
    audit = _load_json(RESULTS_ROOT / "patched" / "audit_comparison.json")

    apply_thesis_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.1))

    # Panel (a): Dynamic two-branch FD (Strict triangular vs Upstream flat-top trapezoid)
    pc = fd_data["pure_car_triangular"]
    up = fd_data["upstream_trapezoidal"]

    ax1.plot(
        pc["densities"], pc["theoretical_flows"],
        color=SLATE, linestyle="--", linewidth=1.4, label="Triangular theory ($k_j=1/7.5$)"
    )
    ax1.scatter(
        pc["densities"], pc["flows"],
        color=BLUE, s=26, zorder=4, edgecolor=WHITE, linewidth=0.5,
        label=f"Patched CTM measured ($R^2={pc['r_squared']:.4f}$)"
    )
    ax1.plot(
        up["densities"], up["flows"],
        color=RED, linestyle="-", linewidth=1.8, alpha=0.9,
        label="Upstream defaults (trapezoidal plateau)"
    )
    ax1.set_xlabel("Density $k$ (veh/m/lane)")
    ax1.set_ylabel("Measured Flow $q$ (veh/s/lane)")
    ax1.set_title("(a) Dynamic Two-Branch Fundamental Diagram")
    ax1.set_ylim(0, 0.62)
    ax1.legend(loc="upper right", fontsize=8)

    # Panel (b): Grid-4x4 throughput before vs after patching + SUMO reference
    g4_rows = [r for r in audit["side_by_side_default"] if r["scenario"] == "grid-4x4-v0"]
    short_names = {
        "FixedTime-30s": "FixedTime",
        "Webster": "Webster",
        "SOTL": "SOTL",
        "MaxPressure-mg5": "MP-5",
        "MaxPressure-mg10": "MP-10",
        "MaxPressure-mg15": "MP-15",
        "LT-Aware-MP-mg5": "LT-MP-5",
        "LT-Aware-MP-mg10": "LT-MP-10",
    }
    labels = [short_names.get(r["controller"], r["controller"]) for r in g4_rows]
    unp = [r["unpatched_exited"] for r in g4_rows]
    pat = [r["patched_exited"] for r in g4_rows]
    x = np.arange(len(labels))
    w = 0.37

    ax2.bar(x - w / 2, unp, w, label="Unpatched v0.2.0 (24 bypass bugs)", **bar_style(1))
    ax2.bar(x + w / 2, pat, w, label="Patched v0.2.1 (clean topology)", **bar_style(0))

    sumo_g4 = [r for r in audit.get("sumo_reference", []) if r["scenario"] == "grid-4x4-v0"]
    for sr in sumo_g4:
        if "FixedTime" in sr["controller"]:
            ax2.axhline(
                sr["total_exited"], color=SLATE, linestyle="--", linewidth=1.3,
                label=f"Upstream SUMO 2x-bug FT ({sr['total_exited']:.0f})"
            )
        elif "MaxPressure" in sr["controller"]:
            ax2.axhline(
                sr["total_exited"], color=AMBER, linestyle="-.", linewidth=1.3,
                label=f"Upstream SUMO 2x-bug MP ({sr['total_exited']:.0f})"
            )

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=24, ha="right", fontsize=8)
    ax2.set_ylabel("Total Exited Vehicles (veh / 3600 s)")
    ax2.set_title("(b) Grid-4x4 Audit Impact (v0.2.0 vs. v0.2.1 vs. Upstream 2x SUMO)")
    ax2.set_ylim(0, max(max(unp), max(pat)) * 1.28)
    ax2.legend(loc="upper right", fontsize=7.0, ncol=2)

    fig.tight_layout()
    return save_figure_pdf(fig, out_dir / "fig_audit_fd_and_grid4x4.pdf")


def fig_ce_scaling_and_wcet(out_dir: Path) -> Path:
    prof = _load_json(RESULTS_ROOT / "profiling" / "ce_profiling_results.json")
    rows = prof["scaling_and_wcet"]

    apply_thesis_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.1))

    # Panel (a): Latency percentiles (p50, p95, p99) vs network size
    n_int = [r["n_intersections"] for r in rows]
    x_labels = [f"{r['n_intersections']}\n({r['n_cells']}c)" for r in rows]
    x = np.arange(len(rows))
    ax1.plot(x, [r["p50_us"] for r in rows], label="Median latency (p50)", **line_style(0))
    ax1.plot(x, [r["p95_us"] for r in rows], label="Tail latency (p95)", **line_style(3))
    ax1.plot(x, [r["p99_us"] for r in rows], label="WCET tail (p99)", **line_style(1))
    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels)
    ax1.set_xlabel("Signalized Intersections (Compiled CTM Cells)")
    ax1.set_ylabel(r"Step Execution Latency ($\mu$s/step)")
    ax1.set_title("(a) Per-Step Latency Scaling & WCET Tail")
    ax1.legend(loc="upper left", fontsize=8.5)

    # Panel (b): Stacked cProfile subsystem CPU breakdown
    subsystems = [
        ("flow_model", "CTM Flow Model", BLUE),
        ("signal_control", "Signal Control", AMBER),
        ("engine_loop", "Engine Loop", SLATE),
        ("demand_injection", "Demand Manager", RED),
        ("numpy_and_builtins", "NumPy / C-Builtins", "#9AA5B1"),
    ]
    bottom = np.zeros(len(rows))
    for key, label, color in subsystems:
        vals = np.array([r["cpu_breakdown_pct"][key] for r in rows])
        ax2.bar(
            x, vals, width=0.58, bottom=bottom,
            color=color, edgecolor=INK, linewidth=0.5, alpha=0.92, label=label,
        )
        bottom += vals

    ax2.set_xticks(x)
    ax2.set_xticklabels([r["label"] for r in rows], rotation=12, ha="right")
    ax2.set_ylabel("Share of Self CPU Time (%)")
    ax2.set_ylim(0, 118)
    ax2.set_title("(b) cProfile Subsystem CPU Breakdown")
    ax2.legend(loc="upper center", ncol=3, fontsize=7.5)

    fig.tight_layout()
    return save_figure_pdf(fig, out_dir / "fig_ce_scaling_and_wcet.pdf")


def fig_ce_o1_and_ipc(out_dir: Path) -> Path:
    prof = _load_json(RESULTS_ROOT / "profiling" / "ce_profiling_results.json")
    o1 = prof["o1_vehicle_invariance_grid4x4"]
    ipc = prof["ipc_vs_inprocess_600s"]

    apply_thesis_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.1))

    # Panel (a): O(1) execution-time invariance vs active vehicles N_veh
    n_veh = [r["mean_active_vehicles"] for r in o1]
    sps = [r["steps_per_sec"] for r in o1]
    p99 = [r["p99_us"] for r in o1]

    ax1.plot(n_veh, sps, label="Simulation throughput (steps/s)", **line_style(0))
    ax1.set_xlabel("Mean Active Vehicles in Network $N_{\\mathrm{veh}}$ (grid-4x4)")
    ax1.set_ylabel("Throughput (steps/s)", color=BLUE)
    ax1.set_ylim(0, max(sps) * 1.35)
    ax1.set_title(r"(a) $\mathcal{O}(1)$ Runtime Invariance vs. Vehicle Load")

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.plot(n_veh, p99, label=r"p99 latency ($\mu$s/step)", **line_style(1))
    ax1_r.set_ylabel(r"p99 Latency ($\mu$s/step)", color=RED)
    ax1_r.set_ylim(0, max(p99) * 1.65)
    ax1_r.grid(False)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=8)

    # Panel (b): In-process LightSim vs SUMO CLI (no IPC) vs SUMO+TraCI TCP IPC (log scale)
    scenarios = [r["scenario"] for r in ipc]
    x = np.arange(len(scenarios))
    w = 0.19
    series = [
        ("LightSim (in-proc MP)", [r["lightsim_maxpressure_ms"] for r in ipc], 0),
        ("SUMO CLI (no IPC)", [r["sumo_cli_no_ipc_ms"] for r in ipc], 2),
        ("SUMO + TraCI (FT)", [r["sumo_traci_fixedtime_ms"] for r in ipc], 3),
        ("SUMO + TraCI (MP)", [r["sumo_traci_maxpressure_ms"] for r in ipc], 1),
    ]
    offsets = (-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w)
    for (label, vals, idx), off in zip(series, offsets):
        bars = ax2.bar(x + off, vals, w, label=label, **bar_style(idx))
        for b, v in zip(bars, vals):
            ax2.text(
                b.get_x() + b.get_width() / 2,
                v * 1.15,
                f"{v:.0f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                color=INK,
            )

    ax2.set_yscale("log")
    ax2.set_xticks(x)
    ax2.set_xticklabels(scenarios)
    ax2.set_ylabel("Wall-Clock Time for 600 s Episode (ms, log scale)")
    ax2.set_title("(b) In-Process SoA vs. SUMO CLI & TraCI TCP IPC")
    ax2.set_ylim(1, max(r["sumo_traci_maxpressure_ms"] for r in ipc) * 6.0)
    ax2.legend(loc="upper left", fontsize=7.8)

    fig.tight_layout()
    return save_figure_pdf(fig, out_dir / "fig_ce_o1_and_ipc.pdf")


def fig_sumo_validation(out_dir: Path) -> Path:
    cv = _load_json(RESULTS_ROOT / "sumo_cv" / "sumo_validation_results.json")
    s4a = cv["exp4a_single_demand_sweep"]
    s4b = cv["exp4b_arterial_ranking"]

    apply_thesis_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.1))

    # Panel (a): Single-intersection 4-level demand sweep (throughput + GEH annotations)
    lams = [r["demand_rate_per_leg"] for r in s4a]
    x = np.arange(len(lams))
    w = 0.36
    ls_tp = [r["lightsim"]["throughput_mean"] for r in s4a]
    ls_sd = [r["lightsim"]["throughput_std"] for r in s4a]
    su_tp = [r["sumo"]["throughput_mean"] for r in s4a]
    su_sd = [r["sumo"]["throughput_std"] for r in s4a]
    gehs = [r["geh_throughput"] for r in s4a]

    ax1.bar(x - w / 2, ls_tp, w, yerr=ls_sd, capsize=3, label="LightSim (Patched CTM)", **bar_style(0))
    ax1.bar(x + w / 2, su_tp, w, yerr=su_sd, capsize=3, label="SUMO 1.28.0 (Krauss)", **bar_style(2))
    for xi, l_val, s_val, g in zip(x, ls_tp, su_tp, gehs):
        top = max(l_val, s_val)
        ax1.text(xi, top + 160, f"GEH={g:.2f}", ha="center", va="bottom", fontsize=7.8, color=INK)

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{l:.2f}" for l in lams])
    ax1.set_xlabel("Inbound Demand per Leg (veh/s/leg)")
    ax1.set_ylabel("Hourly Throughput (veh / 3600 s)")
    ax1.set_title("(a) Single-Intersection Demand Sweep (5 Seeds)")
    ax1.set_ylim(0, max(max(ls_tp), max(su_tp)) * 1.24)
    ax1.legend(loc="upper left", fontsize=8.2)

    # Panel (b): Arterial-5 controller ranking (throughput comparison + Spearman/Kendall)
    rows4b = s4b["controllers"]
    ctrls = [r["controller"] for r in rows4b]
    x2 = np.arange(len(ctrls))
    ls_a = [r["lightsim"]["throughput_mean"] for r in rows4b]
    su_a = [r["sumo"]["throughput_mean"] for r in rows4b]

    ax2.bar(x2 - w / 2, ls_a, w, label="LightSim (Patched CTM)", **bar_style(0))
    ax2.bar(x2 + w / 2, su_a, w, label="SUMO 1.28.0 (TraCI/CLI)", **bar_style(2))

    rc = s4b["rank_correlation"]
    rho = rc.get("throughput_spearman_rho")
    tau = rc.get("throughput_kendall_tau")
    if rho is not None and tau is not None:
        ax2.text(
            0.98, 0.95,
            f"Spearman $\\rho={rho:.2f}$\nKendall $\\tau={tau:.2f}$",
            transform=ax2.transAxes,
            ha="right", va="top", fontsize=8.2,
            bbox=dict(boxstyle="round,pad=0.3", facecolor=WHITE, edgecolor="#CBD2D9"),
        )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(ctrls, rotation=15, ha="right")
    ax2.set_ylabel("Hourly Throughput (veh / 3600 s)")
    ax2.set_title("(b) Arterial-5 Controller Cross-Validation (5 Seeds)")
    ax2.set_ylim(0, max(max(ls_a), max(su_a)) * 1.28)
    ax2.legend(loc="upper left", fontsize=8.2)

    fig.tight_layout()
    return save_figure_pdf(fig, out_dir / "fig_sumo_validation.pdf")


def fig_mixed_1d_diagnostics(out_dir: Path) -> Path:
    mx = _load_json(RESULTS_ROOT / "mixed" / "mixed_minimal_results.json")

    apply_thesis_style()
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 7.6))
    ax1, ax2, ax3, ax4 = axes.flat

    # (a) TC-Mix-1: single_pcu vs dual_factor wave speed w(alpha)
    alphas = mx["tc_mix1_fd_sweep"]["alphas"]
    w_single = [r["w"] for r in mx["tc_mix1_fd_sweep"]["sweep"]["single_pcu"]]
    w_dual = [r["w"] for r in mx["tc_mix1_fd_sweep"]["sweep"]["dual_factor"]]
    ax1.plot(alphas, w_single, markevery=4, label="Single-PCU (cancellation trap)", **line_style(1))
    ax1.plot(alphas, w_dual, markevery=4, label="Dual-Factor (separate static jam)", **line_style(0))
    ax1.set_xlabel(r"Motorcycle Share $\alpha_{\mathrm{mc}}$")
    ax1.set_ylabel("Backward Wave Speed $w$ (m/s)")
    ax1.set_title(r"(a) TC-Mix-1: Single-PCU Trap vs. Dual-Factor $w(\alpha)$")
    ax1.legend(loc="lower left", fontsize=8.2)

    # (b) TC-Mix-2: Fine (dx=15m) vs Coarse (dx=50m) grid at alpha=0.85
    recs = [
        r for r in mx["tc_mix2_signal_sensitivity"]["records"]
        if abs(r["alpha_mc"] - 0.85) < 1e-6
    ]
    ctrls = ["FixedTime(30,30)", "MaxPressure(mg=5)", "EfficientMP", "SOTL(0.2)", "FixedTime(45,15)"]
    short_c = ["FT(30,30)", "MP(mg=5)", "Eff-MP", "SOTL", "FT(45,15)"]
    fine_v = [next(r["total_exited"] for r in recs if r["grid"] == "fine_dx15m" and r["controller"] == c) for c in ctrls]
    coarse_v = [next(r["total_exited"] for r in recs if r["grid"] == "coarse_dx50m" and r["controller"] == c) for c in ctrls]
    x2 = np.arange(len(ctrls))
    w = 0.36
    ax2.bar(x2 - w / 2, coarse_v, w, label=r"Coarse grid ($\Delta x=50$ m)", **bar_style(2))
    ax2.bar(x2 + w / 2, fine_v, w, label=r"Fine grid ($\Delta x=15$ m)", **bar_style(0))
    ax2.set_xticks(x2)
    ax2.set_xticklabels(short_c, rotation=15, ha="right", fontsize=8.2)
    ax2.set_ylabel("Exited Vehicles (veh / 600 s)")
    ax2.set_title(r"(b) TC-Mix-2: Grid Myopia at $\alpha_{\mathrm{mc}}=0.85$")
    ax2.set_ylim(0, max(max(fine_v), max(coarse_v)) * 1.24)
    ax2.legend(loc="upper left", fontsize=8.2)

    # (c) TC-Mix-3: Blind spot #1 -- zero longitudinal seepage at jam
    occ = mx["tc_mix3_no_seepage"]["occ_grid"]
    curves = mx["tc_mix3_no_seepage"]["curves"]
    for idx, (key, label) in enumerate((
        ("alpha_0.00", r"$\alpha_{\mathrm{mc}}=0.00$ (pure car)"),
        ("alpha_0.60", r"$\alpha_{\mathrm{mc}}=0.60$"),
        ("alpha_0.85", r"$\alpha_{\mathrm{mc}}=0.85$ (no seepage at jam)"),
    )):
        y = [p["boundary_flow_12"] for p in curves[key]]
        ax3.plot(occ, y, markevery=4, label=label, **line_style((2, 3, 0)[idx]))
    ax3.scatter([1.0], [0.0], color=RED, s=55, zorder=5, label="Complete lock ($f=0.0$)")
    ax3.set_xlabel(r"Downstream Cell Occupancy ($k_{\mathrm{down}} / k_j$)")
    ax3.set_ylabel("Inter-Cell Flow $f_{1\\to 2}$ (veh/s)")
    ax3.set_title("(c) TC-Mix-3: Blind Spot #1 (Zero Seepage at Jam)")
    ax3.legend(loc="upper right", fontsize=7.8)

    # (d) TC-Mix-4: Blind spot #2 -- binary FIFO vs non-FIFO diverge
    rows4 = mx["tc_mix4_binary_diverge"]["rows"]
    l_occ = [r["left_branch_occ"] for r in rows4]
    p_fifo = [r["through_pct_fifo"] for r in rows4]
    p_nf = [r["through_pct_nonfifo"] for r in rows4]
    ax4.plot(l_occ, p_fifo, markevery=4, label="FIFO diverge (0% at jam)", **line_style(1))
    ax4.plot(l_occ, p_nf, markevery=4, label="Non-FIFO diverge (100% always)", **line_style(0))
    ax4.axhspan(20, 80, color=AMBER, alpha=0.14, label="Real partial-friction band (Phase 2)")
    ax4.set_xlabel(r"Left-Turn Branch Occupancy ($k_{\mathrm{left}} / k_j$)")
    ax4.set_ylabel("Through-Movement Discharge (%)")
    ax4.set_ylim(-5, 115)
    ax4.set_title(r"(d) TC-Mix-4: Blind Spot #2 (Binary Diverge, $\alpha=0.85$)")
    ax4.legend(loc="lower left", fontsize=7.8)

    fig.tight_layout()
    return save_figure_pdf(fig, out_dir / "fig_mixed_1d_diagnostics.pdf")


def fig_cologne_validation_and_speed(out_dir: Path) -> Path:
    col = _load_json(RESULTS_ROOT / "cologne" / "cologne_benchmark_results.json")
    scens = ("cologne1", "cologne3", "cologne8")
    ctrl_order = ("MaxPressure", "FixedTime", "SOTL")
    ctrl_short = {"MaxPressure": "MP", "FixedTime": "FT", "SOTL": "SOTL"}

    apply_thesis_style()
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.2, 4.2), gridspec_kw={"width_ratios": [1.35, 1.0]}
    )

    # Panel (a): Real-city System TTS & controller ranking (3 cities x 3 controllers)
    positions: list[float] = []
    x_labels: list[str] = []
    ls_tts: list[float] = []
    su_tts: list[float] = []
    city_centers: list[tuple[float, str, str]] = []

    cursor = 0.0
    for s_idx, scen in enumerate(scens):
        sdata = col["scenarios"][scen]
        by_c = {r["controller"]: r for r in sdata["controllers"]}
        gehs = [by_c[c]["geh_throughput"] for c in ctrl_order]
        g_txt = f"GEH: {min(gehs):.2f}\u2013{max(gehs):.2f}"
        n_sig = sdata["adapter_summary"]["n_signalized"]
        city_centers.append((cursor + 1.0, f"{scen} ({n_sig} sig.)", g_txt))

        for c in ctrl_order:
            positions.append(cursor)
            x_labels.append(ctrl_short[c])
            ls_tts.append(by_c[c]["lightsim"]["tts_veh_h_mean"])
            su_tts.append(by_c[c]["sumo"]["tts_veh_h_mean"])
            cursor += 1.0
        if s_idx < len(scens) - 1:
            ax1.axvline(cursor - 0.15, color="#CBD2D9", linestyle="--", linewidth=0.9)
            cursor += 0.7

    x = np.array(positions)
    w = 0.36
    ax1.bar(x - w / 2, ls_tts, w, label="LightSim (Zero-Tuning CTM)", **bar_style(0))
    ax1.bar(x + w / 2, su_tts, w, label="SUMO 1.28.0 (Krauss, 5 seeds)", **bar_style(2))

    ax1.set_yscale("log")
    ax1.set_ylim(8.0, 1200.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels, fontsize=8.5)
    ax1.set_ylabel("System TTS (veh-h, log scale; lower = better)")
    ax1.set_title(r"(a) Cologne TTS Ranking ($\rho=1.00, \tau=1.00$ across all 3 cities)")
    ax1.legend(loc="upper center", ncol=2, fontsize=7.9)

    for cx, title_txt, geh_txt in city_centers:
        ax1.text(
            cx, 540.0, f"{title_txt}\n{geh_txt}",
            ha="center", va="top", fontsize=7.5, color=INK,
            bbox=dict(boxstyle="round,pad=0.22", facecolor=WHITE, edgecolor="#CBD2D9", alpha=0.94),
        )

    # Panel (b): Episode wall-clock runtime (3,600 s) & TraCI speedup
    x2 = np.arange(len(scens))
    w2 = 0.25
    ls_wall_ms = []
    cli_wall_ms = []
    traci_wall_ms = []
    speedups = []
    scen_labels = []
    for scen in scens:
        sdata = col["scenarios"][scen]
        by_c = {r["controller"]: r for r in sdata["controllers"]}
        ls_w = by_c["MaxPressure"]["lightsim"]["wall_s_mean"] * 1000.0
        cli_w = by_c["FixedTime"]["sumo"]["wall_s_mean"] * 1000.0
        traci_w = by_c["MaxPressure"]["sumo"]["wall_s_mean"] * 1000.0
        ls_wall_ms.append(ls_w)
        cli_wall_ms.append(cli_w)
        traci_wall_ms.append(traci_w)
        speedups.append(by_c["MaxPressure"]["speedup_vs_sumo_traci"])
        nc = sdata["adapter_summary"]["n_cells"]
        ns = sdata["adapter_summary"]["n_signalized"]
        scen_labels.append(f"{scen}\n({ns} sig, {nc}c)")

    b_ls = ax2.bar(x2 - w2, ls_wall_ms, w2, label="LightSim (in-proc MP)", **bar_style(0))
    b_cli = ax2.bar(x2, cli_wall_ms, w2, label="SUMO CLI (FT, no IPC)", **bar_style(2))
    b_tr = ax2.bar(x2 + w2, traci_wall_ms, w2, label="SUMO + TraCI (MP)", **bar_style(1))

    for bar, val in zip(b_ls, ls_wall_ms):
        ax2.text(
            bar.get_x() + bar.get_width() / 2, val * 1.14, f"{val:.0f}",
            ha="center", va="bottom", fontsize=7.5, color=INK,
        )
    for bar, val in zip(b_cli, cli_wall_ms):
        ax2.text(
            bar.get_x() + bar.get_width() / 2, val * 1.14, f"{val:.0f}",
            ha="center", va="bottom", fontsize=7.5, color=INK,
        )
    for bar, val, sp in zip(b_tr, traci_wall_ms, speedups):
        ax2.text(
            bar.get_x() + bar.get_width() / 2, val * 1.14, f"{val:.0f}\n({sp:.1f}x)",
            ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=RED,
        )

    ax2.set_yscale("log")
    ax2.set_ylim(50.0, 14000.0)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(scen_labels, fontsize=8.5)
    ax2.set_ylabel("Wall-Clock Time per 3,600 s Episode (ms, log)")
    ax2.set_title("(b) Real-City Episode Latency & TraCI Speedup")
    ax2.legend(loc="upper left", fontsize=7.8)

    fig.tight_layout()
    return save_figure_pdf(fig, out_dir / "fig_cologne_validation_and_speed.pdf")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate all Phase 1 vector PDF figures.")
    parser.add_argument("--out-dir", type=Path, default=FIG_DIR)
    parser.add_argument("--latex-dir", type=Path, default=DEFAULT_LATEX_FIG_DIR)
    parser.add_argument("--no-sync-latex", action="store_true")
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    generated: list[Path] = []
    if (RESULTS_ROOT / "patched" / "audit_comparison.json").exists():
        generated.append(fig_audit_fd_and_grid4x4(out_dir))
    if (RESULTS_ROOT / "profiling" / "ce_profiling_results.json").exists():
        generated.append(fig_ce_scaling_and_wcet(out_dir))
        generated.append(fig_ce_o1_and_ipc(out_dir))
    if (RESULTS_ROOT / "sumo_cv" / "sumo_validation_results.json").exists():
        generated.append(fig_sumo_validation(out_dir))
    if (RESULTS_ROOT / "mixed" / "mixed_minimal_results.json").exists():
        generated.append(fig_mixed_1d_diagnostics(out_dir))
    if (RESULTS_ROOT / "cologne" / "cologne_benchmark_results.json").exists():
        generated.append(fig_cologne_validation_and_speed(out_dir))

    # Also include OSM figures generated by prepare_osm_demo.py when syncing to LaTeX
    for extra in ("fig_osm_etl_topology.pdf", "fig_osm_demo_kpi.pdf"):
        p = out_dir / extra
        if p.exists():
            generated.append(p)

    print(f"Generated/verified {len(generated)} vector PDF figures:")
    for p in generated:
        print(f"  - {p}")

    if not args.no_sync_latex:
        args.latex_dir.mkdir(parents=True, exist_ok=True)
        for p in generated:
            dst = args.latex_dir / p.name
            shutil.copy2(p, dst)
        print(f"Synced {len(generated)} PDFs to {args.latex_dir}")


if __name__ == "__main__":
    main()
