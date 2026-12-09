"""Plot the agreement of the truncation methods of the DEM fault enumeration with the DEM reference and their speedups, one panel per gadget and metric in each plot.

tradeoff.png:  accuracy vs cost, median |method / reference - 1| vs median speedup (reference time / method time) per method and decoder (interquartile ranges as error bars)
ratios.png:    distribution of method / reference per method and decoder (box plot)
distance.png:  method / reference vs code distance, median and interquartile range per method (all decoders)
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from benchmarks._common_reference.plotting import SURFACE, TEXT, TEXT_SECONDARY, MUTED, GRID, SERIES, REFERENCE
from benchmarks.robustness_comparison._summarizer import load, METRICS
from benchmarks.robustness_comparison._collector import METHODS
from benchmarks._common_reference.decoder_preparation import _PREPARE_DECODER

BASELINE = "#c3c2b7"
METHOD_COLORS = {"tail": SERIES, "lead1": "#13917f", "lead2": "#86a01b", "conv": "#9c2fae"}
DECODER_MARKERS = ["o", "s"]
DECODER_HATCHES = ["", "////"]
# panel position (row, column) per gadget and metric, the legend in the free cell
POSITIONS = {("StatePrep", "logical_error_rate"): (0, 0), ("StatePrep", "rejection_rate"): (1, 0), ("Encoding", "logical_error_rate"): (0, 1),
             ("Syndrome", "logical_error_rate"): (0, 2), ("Syndrome", "syndrome_error_rate"): (1, 2)}
LEGEND = (1, 1)
LABELS = {
    "StatePrep": "State preparation", "Encoding": "Encoding", "Syndrome": "Syndrome extraction",
    "logical_error_rate": "logical error rate", "rejection_rate": "rejection rate", "syndrome_error_rate": "syndrome error rate",
    "BeliefPropOrdStat": "BP-OSD", "Tesseract": "Tesseract",
    "tail": "tail", "lead1": "lead+1", "lead2": "lead+2", "conv": "conv", "ref": "reference",
}


def visualize(results_dir: Path) -> None:
    runs = load(results_dir)

    # one panel per gadget and metric: runs of all decoders with a positive reference (ratio defined) and all methods available
    panels = []
    for gadget, metrics in METRICS.items():
        for metric in metrics:
            rows = [r for r in runs if r["gadget"] == gadget and all(r[f"{method}_{metric}"] != "" for method in ["ref", *METHODS]) and float(r[f"ref_{metric}"]) > 0]
            if rows:
                panels.append((gadget, metric, rows))
    if not panels:
        return

    out_dir = results_dir / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_tradeoff(panels, out_dir / "tradeoff.png")
    plot_ratios(panels, out_dir / "ratios.png")
    plot_distance(panels, out_dir / "distance.png")
    print(f"Saved plots to {out_dir}")


def ratio(rows: list[dict], method: str, metric: str) -> np.ndarray:
    """method / reference per run."""
    return np.array([float(r[f"{method}_{metric}"]) / float(r[f"ref_{metric}"]) for r in rows])


def plot_tradeoff(panels: list, file: Path) -> None:
    """Median deviation from the reference (y) vs median speedup over the reference (x) per method (color) and decoder (marker)."""
    fig, axes = grid(panels)
    for ax, (gadget, metric, rows) in zip(axes, panels):
        for g, decoder in enumerate(_PREPARE_DECODER):
            dec_rows = [r for r in rows if r["decoder"] == decoder]
            if not dec_rows:
                continue
            for method in METHODS:
                deviation = 100 * np.abs(ratio(dec_rows, method, metric) - 1)
                speedup = np.array([float(r["ref_wall_clock_s"]) / float(r[f"{method}_wall_clock_s"]) for r in dec_rows])
                x, y = np.median(speedup), np.median(deviation)
                ax.errorbar(x, y, xerr=[[x - np.percentile(speedup, 25)], [np.percentile(speedup, 75) - x]], yerr=[[y - np.percentile(deviation, 25)], [np.percentile(deviation, 75) - y]],
                            fmt=DECODER_MARKERS[g], color=METHOD_COLORS[method], markersize=7, elinewidth=1, capsize=2, alpha=0.85, zorder=5)
        ax.set_xscale("log")
        ax.set_xlabel("speedup over the reference (reference time / method time)")
        ax.set_ylabel("|method / reference − 1| [%]")
        ax.set_title(f"{LABELS[gadget]}: {LABELS[metric]} ({len(rows)} runs)", color=TEXT, fontsize=10, pad=8)
        style(ax)
    finish(fig, axes, "Accuracy vs speedup of the truncation methods (median, interquartile range)", legend_handles(markers=True), file)


def plot_ratios(panels: list, file: Path) -> None:
    """Box plot of method / reference per method (color) and decoder (hatch), next to each other."""
    fig, axes = grid(panels)
    width = 0.8 / len(_PREPARE_DECODER)
    for ax, (gadget, metric, rows) in zip(axes, panels):
        ax.axhline(1, color=REFERENCE, linewidth=2, zorder=1)
        for i, method in enumerate(METHODS):
            for g, decoder in enumerate(_PREPARE_DECODER):
                values = ratio([r for r in rows if r["decoder"] == decoder], method, metric)
                if not len(values):
                    continue
                box = ax.boxplot(values, positions=[i + (g - (len(_PREPARE_DECODER) - 1) / 2) * width], widths=0.9 * width, patch_artist=True,
                                 medianprops=dict(color=TEXT, linewidth=1.2), whiskerprops=dict(color=MUTED), capprops=dict(color=MUTED),
                                 flierprops=dict(marker=".", markersize=3, markerfacecolor=METHOD_COLORS[method], markeredgecolor="none", alpha=0.6))
                box["boxes"][0].set(facecolor=METHOD_COLORS[method], alpha=0.7, hatch=DECODER_HATCHES[g], edgecolor=SURFACE)
        ax.set_xticks(range(len(METHODS)), [LABELS[m] for m in METHODS])
        ax.set_ylabel("method / reference")
        ax.set_title(f"{LABELS[gadget]}: {LABELS[metric]} ({len(rows)} runs)", color=TEXT, fontsize=10, pad=8)
        style(ax)
    finish(fig, axes, "Deviation of the truncation methods from the reference per run", legend_handles(markers=False), file)


def plot_distance(panels: list, file: Path) -> None:
    """Median method / reference (line) and interquartile range (band) per code distance and method (color), all decoders."""
    fig, axes = grid(panels)
    for ax, (gadget, metric, rows) in zip(axes, panels):
        ax.axhline(1, color=REFERENCE, linewidth=2, zorder=1)
        distance = np.array([int(r["distance"]) for r in rows])
        distances = sorted(set(distance))
        for i, method in enumerate(METHODS):
            values = ratio(rows, method, metric)
            x = np.array(distances) + (i - (len(METHODS) - 1) / 2) * 0.08 # dodged, methods often agree
            ax.plot(x, [np.median(values[distance == d]) for d in distances], marker="o", markersize=4, color=METHOD_COLORS[method], linewidth=1.5, zorder=4)
            ax.fill_between(x, [np.percentile(values[distance == d], 25) for d in distances], [np.percentile(values[distance == d], 75) for d in distances],
                            color=METHOD_COLORS[method], alpha=0.15, linewidth=0, zorder=2)
        ax.set_xticks(distances, [f"{d}\n({(distance == d).sum()})" for d in distances])
        ax.set_xlim(distances[0] - 0.5, distances[-1] + 0.5) # dodge stays small for a single distance
        ax.set_xlabel("code distance (runs)")
        ax.set_ylabel("method / reference")
        ax.set_title(f"{LABELS[gadget]}: {LABELS[metric]}", color=TEXT, fontsize=10, pad=8)
        style(ax)
    finish(fig, axes, "Deviation of the truncation methods from the reference vs code distance (median, interquartile range)", legend_handles(markers=None), file)


def grid(panels: list):
    """2 x 3 panels at their fixed positions (state preparation left, encoding middle, syndrome extraction right), cells without a panel hidden; returns the panels' axes in order."""
    fig, axes = plt.subplots(2, 3, figsize=(16.8, 9.2), facecolor=SURFACE)
    used = [POSITIONS[(gadget, metric)] for gadget, metric, _ in panels]
    for position in [(r, c) for r in range(2) for c in range(3)]:
        if position not in used:
            axes[position].set_visible(False)
    return fig, [axes[position] for position in used]


def legend_handles(markers: bool | None) -> list:
    """Methods (color), decoders (marker / hatch, none for plots pooling the decoders), reference."""
    handles = [Patch(facecolor=METHOD_COLORS[m], label=LABELS[m]) for m in METHODS]
    if markers is True:
        handles += [Line2D([], [], marker=DECODER_MARKERS[g], color=MUTED, linestyle="none", label=LABELS[d]) for g, d in enumerate(_PREPARE_DECODER)]
    elif markers is False:
        handles += [Patch(facecolor=MUTED, alpha=0.7, hatch=DECODER_HATCHES[g], edgecolor=SURFACE, label=LABELS[d]) for g, d in enumerate(_PREPARE_DECODER)]
        handles.append(Line2D([], [], color=REFERENCE, linewidth=2, label="reference (ratio 1)"))
    else:
        handles.append(Line2D([], [], color=REFERENCE, linewidth=2, label="reference (ratio 1)"))
    return handles


def style(ax) -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(color=GRID, linewidth=0.8, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(BASELINE)
    ax.tick_params(colors=MUTED, labelcolor=TEXT_SECONDARY, labelsize=9)
    ax.xaxis.label.set(color=TEXT_SECONDARY, fontsize=9.5)
    ax.yaxis.label.set(color=TEXT_SECONDARY, fontsize=9.5)


def finish(fig, axes: list, title: str, handles: list, file: Path) -> None:
    """Title on top, legend in the free cell (middle bottom), save."""
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.suptitle(title, color=TEXT, fontsize=12, fontweight="bold")
    legend_ax = fig.axes[LEGEND[0] * 3 + LEGEND[1]]
    legend_ax.set_visible(True)
    legend_ax.axis("off")
    legend_ax.legend(handles=handles, loc="center", frameon=False, fontsize=10, labelcolor=TEXT_SECONDARY)
    fig.savefig(file, dpi=300, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
