"""Publication-grade Matplotlib style for Phase 1 vector PDF figures.

Enforces:
- Vector PDF output with embedded TrueType fonts (pdf.fonttype = 42).
- Fixed 4-color thesis palette (#00A1D5, #B24745, #374E55, #DF8F44).
- Clean color-first styling without busy hatch patterns.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
from cycler import cycler

# Fixed 4-color palette + neutral ink/background (consistent with Ch. 2 figures)
BLUE = "#00A1D5"     # Primary: Patched LightSim / Max-Pressure / Proposed
RED = "#B24745"      # Alert: Unpatched baseline / Saturated / Error
SLATE = "#374E55"    # Reference: SUMO Ground Truth / Analytical curve
AMBER = "#DF8F44"    # Secondary: Mixed Traffic / SOTL / Webster
INK = "#1F2933"
WHITE = "#FFFFFF"

PALETTE: dict[str, str] = {
    "blue": BLUE,
    "red": RED,
    "slate": SLATE,
    "amber": AMBER,
    "ink": INK,
    "white": WHITE,
}

COLOR_CYCLE: tuple[str, ...] = (BLUE, RED, SLATE, AMBER)

BAR_STYLES: tuple[dict[str, Any], ...] = (
    {"color": BLUE, "edgecolor": INK, "linewidth": 0.6, "alpha": 0.92},
    {"color": RED, "edgecolor": INK, "linewidth": 0.6, "alpha": 0.92},
    {"color": SLATE, "edgecolor": INK, "linewidth": 0.6, "alpha": 0.92},
    {"color": AMBER, "edgecolor": INK, "linewidth": 0.6, "alpha": 0.92},
)

LINE_STYLES: tuple[dict[str, Any], ...] = (
    {
        "color": BLUE,
        "linestyle": "-",
        "marker": "o",
        "markerfacecolor": BLUE,
        "markeredgecolor": WHITE,
        "markeredgewidth": 0.6,
        "markersize": 5.2,
        "linewidth": 1.9,
    },
    {
        "color": RED,
        "linestyle": "-",
        "marker": "s",
        "markerfacecolor": RED,
        "markeredgecolor": WHITE,
        "markeredgewidth": 0.6,
        "markersize": 5.0,
        "linewidth": 1.9,
    },
    {
        "color": SLATE,
        "linestyle": "-",
        "marker": "^",
        "markerfacecolor": SLATE,
        "markeredgecolor": WHITE,
        "markeredgewidth": 0.6,
        "markersize": 5.5,
        "linewidth": 1.9,
    },
    {
        "color": AMBER,
        "linestyle": "-",
        "marker": "D",
        "markerfacecolor": AMBER,
        "markeredgecolor": WHITE,
        "markeredgewidth": 0.6,
        "markersize": 4.8,
        "linewidth": 1.9,
    },
)


def bar_style(index: int, **overrides: Any) -> dict[str, Any]:
    """Return a copy of the clean bar/fill style dict for series ``index``."""
    style = dict(BAR_STYLES[index % len(BAR_STYLES)])
    style.update(overrides)
    return style


def line_style(index: int, **overrides: Any) -> dict[str, Any]:
    """Return a copy of the clean line/marker style dict for series ``index``."""
    style = dict(LINE_STYLES[index % len(LINE_STYLES)])
    style.update(overrides)
    return style


def apply_thesis_style() -> None:
    """Configure Matplotlib rcParams for clean vector PDF figures."""
    mpl.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "mathtext.fontset": "stixsans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.5,
            "axes.edgecolor": INK,
            "axes.linewidth": 0.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.linestyle": ":",
            "grid.linewidth": 0.7,
            "grid.alpha": 0.35,
            "axes.axisbelow": True,
            "axes.prop_cycle": cycler(color=list(COLOR_CYCLE)),
            "xtick.color": INK,
            "ytick.color": INK,
            "text.color": INK,
            "figure.facecolor": WHITE,
            "axes.facecolor": WHITE,
            "legend.frameon": True,
            "legend.facecolor": WHITE,
            "legend.edgecolor": "#CBD2D9",
            "legend.framealpha": 0.95,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.06,
        }
    )


def save_figure_pdf(fig: plt.Figure, output_path: str | Path) -> Path:
    """Save a Matplotlib figure strictly as a vector PDF and close it."""
    path = Path(output_path)
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"Figures must be saved as vector .pdf, got: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="pdf", bbox_inches="tight")
    plt.close(fig)
    return path


def _run_smoke_test() -> Path:
    """Generate a 2-panel smoke-test PDF to verify clean color styling."""
    import numpy as np

    apply_thesis_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.8))

    labels = ["Patched CTM", "Unpatched", "SUMO Ref.", "Mixed (85%)"]
    values = [18.4, 29.7, 19.1, 24.2]
    for i, (label, val) in enumerate(zip(labels, values)):
        ax1.bar(i, val, width=0.62, label=label, **bar_style(i))
    ax1.set_xticks(range(len(labels)))
    ax1.set_xticklabels(labels, rotation=12, ha="right")
    ax1.set_ylabel("Mean Delay (s/veh)")
    ax1.set_title("(a) Clean Color Bar Encoding")
    ax1.set_ylim(0, 35)

    x = np.linspace(0.0, 1.0, 25)
    curves = [
        ("Patched CTM", 0.50 * np.sin(np.pi * x)),
        ("Unpatched", 0.50 * np.minimum(1.0, 1.6 * x)),
        ("SUMO Ref.", 0.48 * np.sin(np.pi * x) + 0.02),
        ("Mixed (85%)", 0.68 * np.sin(np.pi * x)),
    ]
    for i, (label, y) in enumerate(curves):
        ax2.plot(x, y, label=label, markevery=3, **line_style(i))
    ax2.set_xlabel("Normalized Density ($k / k_j$)")
    ax2.set_ylabel("Flow Rate (veh/s/lane)")
    ax2.set_title("(b) Clean Color Line Encoding")
    ax2.legend(loc="upper right")

    fig.tight_layout()
    out = Path(__file__).resolve().parent.parent / "results" / "phase1" / "figures" / "_style_smoke_test.pdf"
    return save_figure_pdf(fig, out)


if __name__ == "__main__":
    saved = _run_smoke_test()
    print(f"Saved style smoke test to: {saved}")
