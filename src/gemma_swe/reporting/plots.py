"""Static figures for the paper (PNG + SVG), generated only from recorded artefacts.

Style follows a validated reference palette: one hue for single-series charts, a single-hue
light→dark ramp for magnitudes, text in ink colours (never the series colour), thin marks,
recessive grid, intervals always drawn. matplotlib is imported lazily.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
SERIES_1 = "#2a78d6"
SEQUENTIAL = ["#eaf2fc", "#bdd5f5", "#8fb8ec", "#5f97df", "#2a78d6", "#1d5aa6", "#123d73"]


def _plt() -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "axes.edgecolor": GRID,
            "axes.labelcolor": INK_2,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "text.color": INK,
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "svg.fonttype": "none",
        }
    )
    return plt


def _save(fig: Any, out: Path) -> list[Path]:
    out.parent.mkdir(parents=True, exist_ok=True)
    paths = [out.with_suffix(".png"), out.with_suffix(".svg")]
    for p in paths:
        fig.savefig(p, dpi=200, bbox_inches="tight")
    return paths


def resolution_chart(
    rows: Sequence[tuple[str, float, float, float]],
    out: Path,
    title: str = "Issue resolution rate (95% Wilson CI)",
) -> list[Path]:
    """rows: (label, rate, ci_low, ci_high), rates in [0, 1]. Dot-and-whisker, one hue."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6, 0.35 * len(rows) + 1.2))
    ys = list(range(len(rows)))[::-1]
    for y, (_label, rate, lo, hi) in zip(ys, rows, strict=True):
        ax.plot([100 * lo, 100 * hi], [y, y], color=SERIES_1, linewidth=2, solid_capstyle="round")
        ax.plot(
            100 * rate,
            y,
            "o",
            color=SERIES_1,
            markersize=7,
            markeredgecolor=SURFACE,
            markeredgewidth=2,
        )
        ax.text(100 * hi + 1.5, y, f"{100 * rate:.1f}%", va="center", color=INK_2, fontsize=8)
    ax.set_yticks(ys, [r[0] for r in rows])
    ax.set_xlim(-3, 105)
    ax.set_xlabel("resolved (%)")
    ax.grid(axis="y", visible=False)
    ax.set_title(title, loc="left", color=INK, fontsize=10)
    paths = _save(fig, out)
    plt.close(fig)
    return paths


def efficiency_chart(rows: Sequence[tuple[str, float, float]], out: Path) -> list[Path]:
    """rows: (label, median tool calls, resolution rate). Labelled single-series scatter."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5, 3.6))
    for label, calls, rate in rows:
        ax.plot(
            calls,
            100 * rate,
            "o",
            color=SERIES_1,
            markersize=8,
            markeredgecolor=SURFACE,
            markeredgewidth=2,
        )
        ax.annotate(
            label,
            (calls, 100 * rate),
            textcoords="offset points",
            xytext=(6, 4),
            color=INK_2,
            fontsize=8,
        )
    ax.set_xlabel("median tool calls per task")
    ax.set_ylabel("resolved (%)")
    ax.set_ylim(-5, 105)
    ax.set_title("Resolution vs. agent effort", loc="left", color=INK, fontsize=10)
    paths = _save(fig, out)
    plt.close(fig)
    return paths


def error_heatmap(
    categories: Sequence[str], columns: Mapping[str, Mapping[str, int]], out: Path
) -> list[Path]:
    """Counts of primary failure categories per experiment; sequential single hue, labelled."""
    plt = _plt()
    from matplotlib.colors import ListedColormap

    names = list(columns)
    data = [[columns[n].get(c, 0) for n in names] for c in categories]
    vmax = max([1, *[v for row in data for v in row]])
    fig, ax = plt.subplots(figsize=(1.0 * len(names) + 2.5, 0.32 * len(categories) + 1.2))
    ax.imshow(data, cmap=ListedColormap(SEQUENTIAL), vmin=0, vmax=vmax, aspect="auto")
    for i, row in enumerate(data):
        for j, v in enumerate(row):
            if v:
                ax.text(
                    j,
                    i,
                    str(v),
                    ha="center",
                    va="center",
                    fontsize=8,
                    color=SURFACE if v > vmax * 0.55 else INK,
                )
    ax.set_xticks(range(len(names)), names, rotation=30, ha="right")
    ax.set_yticks(range(len(categories)), categories)
    ax.grid(False)
    ax.set_title("Primary failure category (count)", loc="left", color=INK, fontsize=10)
    paths = _save(fig, out)
    plt.close(fig)
    return paths
