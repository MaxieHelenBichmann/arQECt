"""Plot the agreement of the truncation methods of the DEM fault enumeration with the DEM reference and their speedups, one panel per gadget and metric in each plot.

tradeoff.png:  accuracy vs cost, median |method / reference - 1| vs median speedup (reference time / method time) per method, every run as a faint point
ratios.png:    distribution of |method / reference - 1| per method (box plot)
distance.png:  |method / reference - 1| vs code distance, median and interquartile range per method
runs of all decoders pooled in every plot, key numbers per method (all panels together) in the free cell below the legend
deviations on a symlog axis (linear below LINTHRESH, log above), the methods never exceed the reference and many runs agree exactly
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnchoredOffsetbox, PaddedBox, TextArea, VPacker
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, NullFormatter

from benchmarks._common_reference.plotting import SURFACE, TEXT, TEXT_SECONDARY, MUTED, GRID, SERIES, REFERENCE
from benchmarks.robustness_comparison._summarizer import load, METRICS
from benchmarks.robustness_comparison._collector import METHODS

BASELINE = "#c3c2b7"
METHOD_COLORS = {"tail": SERIES, "lead1": "#13917f", "lead2": "#86a01b", "conv": "#9c2fae"}
# panel position (row, column) per gadget and metric, the legend in the free cell
POSITIONS = {("StatePrep", "logical_error_rate"): (0, 0), ("StatePrep", "rejection_rate"): (1, 0), ("Encoding", "logical_error_rate"): (0, 1),
             ("Syndrome", "logical_error_rate"): (0, 2), ("Syndrome", "syndrome_error_rate"): (1, 2)}
LEGEND = (1, 1)
LINTHRESH = 1e-4 # [%], deviations below are drawn linearly (exact agreement at 0)
LABELS = {
    "StatePrep": "State preparation", "Encoding": "Encoding", "Syndrome": "Syndrome extraction",
    "logical_error_rate": "logical error rate", "rejection_rate": "rejection rate", "syndrome_error_rate": "syndrome error rate",
    "tail": "tail", "lead1": "lead+1", "lead2": "lead+2", "conv": "conv", "ref": "reference",
}


def visualize(results_dir: Path) -> None:
    runs = load(results_dir)
    # leave out runs whose reference has a measured rate of 0: max_fault_sets stopped it before the leading failure order, nothing meaningful to compare
    runs = [r for r in runs if not any(r[f"ref_{metric}"] != "" and float(r[f"ref_{metric}"]) == 0 for metric in METRICS[r["gadget"]])]

    # one panel per gadget and metric: runs of all decoders (pooled) with a positive reference (ratio defined) and all methods available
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
    info = summary_lines(panels)
    plot_tradeoff(panels, info, out_dir / "tradeoff.png")
    plot_ratios(panels, info, out_dir / "ratios.png")
    plot_distance(panels, info, out_dir / "distance.png")
    print(f"Saved plots to {out_dir}")


def ratio(rows: list[dict], method: str, metric: str) -> np.ndarray:
    """method / reference per run."""
    return np.array([float(r[f"{method}_{metric}"]) / float(r[f"ref_{metric}"]) for r in rows])


def summary_lines(panels: list) -> list[tuple[str, str]]:
    """Key numbers per method over all panels: speedups over the distinct runs, deviations over every run and metric of the panels; header rows, then one row per method (in its color)."""
    runs = list({id(r): r for _, _, rows in panels for r in rows}.values()) # a run appears in one panel per metric
    lines = [(f"{len(runs)} runs", TEXT),
             (f"{'':<7}{'speedup':^15}{'|method / reference − 1|':^28}", TEXT_SECONDARY),
             (f"{'':<7}{'median':>7}{'total':>8}{'exact':>7}{'≤1 %':>7}{'95 %':>7}{'max':>7}", TEXT_SECONDARY)]
    for method in METHODS:
        speedup = np.array([float(r["ref_wall_clock_s"]) / float(r[f"{method}_wall_clock_s"]) for r in runs])
        total = sum(float(r["ref_wall_clock_s"]) for r in runs) / sum(float(r[f"{method}_wall_clock_s"]) for r in runs)
        deviation = np.concatenate([np.abs(ratio(rows, method, metric) - 1) for _, metric, rows in panels])
        lines.append((f"{LABELS[method]:<7}{np.median(speedup):>6.3g}×{total:>7.2g}×{np.mean(deviation == 0):>7.0%}{np.mean(deviation <= 0.01):>7.0%}"
                      f"{np.percentile(deviation, 95):>7.1%}{deviation.max():>7.1%}", METHOD_COLORS[method]))
    return lines


def plot_tradeoff(panels: list, info: list, file: Path) -> None:
    """Median deviation from the reference (y) vs median speedup over the reference (x) per method (color)."""
    fig, axes = grid(panels)
    for ax, (gadget, metric, rows) in zip(axes, panels):
        for i, method in enumerate(METHODS):
            deviation = 100 * np.abs(ratio(rows, method, metric) - 1)
            speedup = np.array([float(r["ref_wall_clock_s"]) / float(r[f"{method}_wall_clock_s"]) for r in rows])
            ax.scatter(speedup, deviation, color=METHOD_COLORS[method], s=6, alpha=0.3, linewidth=0, zorder=2) # every run, faint behind the median
            x, y = np.median(speedup), np.median(deviation)
            ax.plot(x, y, "o", color=METHOD_COLORS[method], markersize=13 - 2.5 * i, alpha=0.9, markeredgecolor=SURFACE, markeredgewidth=0.8, zorder=5 + i) # shrinking and stacked, coinciding medians stay visible
        best = max(float(r["ref_wall_clock_s"]) / float(r[f"{method}_wall_clock_s"]) for r in rows for method in METHODS)
        ax.plot(best, 0, "s", color=REFERENCE, markersize=9, clip_on=False, zorder=10) # target corner: zero deviation at the largest speedup of the panel
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}×")) # plain speedups instead of 2×10⁰ etc. on short log ranges
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("speedup over the reference (reference time / method time)")
        ax.set_yscale("symlog", linthresh=LINTHRESH)
        ax.set_ylim(bottom=-LINTHRESH / 2) # deviations are never negative, keep 0 just above the axis
        ax.set_ylabel("|method / reference − 1| [%]")
        ax.set_title(f"{LABELS[gadget]}: {LABELS[metric]} ({len(rows)} runs)", color=TEXT, fontsize=10, pad=8)
        style(ax)
    finish(fig, axes, "Accuracy vs speedup of the truncation methods (median, every run faint)", legend_handles(target=True), info, file)


def plot_ratios(panels: list, info: list, file: Path) -> None:
    """Box plot of |method / reference - 1| per method (color)."""
    fig, axes = grid(panels)
    for ax, (gadget, metric, rows) in zip(axes, panels):
        ax.axhline(0, color=REFERENCE, linewidth=2, zorder=1)
        for i, method in enumerate(METHODS):
            values = 100 * np.abs(ratio(rows, method, metric) - 1)
            box = ax.boxplot(values, positions=[i], widths=0.6, patch_artist=True,
                             medianprops=dict(color=TEXT, linewidth=1.2), whiskerprops=dict(color=MUTED), capprops=dict(color=MUTED),
                             flierprops=dict(marker=".", markersize=3, markerfacecolor=METHOD_COLORS[method], markeredgecolor="none", alpha=0.6))
            box["boxes"][0].set(facecolor=METHOD_COLORS[method], alpha=0.7, edgecolor=SURFACE)
        ax.set_xticks(range(len(METHODS)), [LABELS[m] for m in METHODS])
        ax.set_yscale("symlog", linthresh=LINTHRESH)
        ax.set_ylim(bottom=-LINTHRESH / 2) # deviations are never negative, keep 0 just above the axis
        ax.set_ylabel("|method / reference − 1| [%]")
        ax.set_title(f"{LABELS[gadget]}: {LABELS[metric]} ({len(rows)} runs)", color=TEXT, fontsize=10, pad=8)
        style(ax)
    finish(fig, axes, "Deviation of the truncation methods from the reference per run", legend_handles(reference=True), info, file)


def plot_distance(panels: list, info: list, file: Path) -> None:
    """Median |method / reference - 1| (line) and interquartile range (band) per code distance and method (color)."""
    fig, axes = grid(panels)
    for ax, (gadget, metric, rows) in zip(axes, panels):
        ax.axhline(0, color=REFERENCE, linewidth=2, zorder=1)
        distance = np.array([int(r["distance"]) for r in rows])
        distances = sorted(set(distance))
        for i, method in enumerate(METHODS):
            values = 100 * np.abs(ratio(rows, method, metric) - 1)
            x = np.array(distances) + (i - (len(METHODS) - 1) / 2) * 0.08 # dodged, methods often agree
            ax.plot(x, [np.median(values[distance == d]) for d in distances], marker="o", markersize=4, color=METHOD_COLORS[method], linewidth=1.5, zorder=4)
            ax.fill_between(x, [np.percentile(values[distance == d], 25) for d in distances], [np.percentile(values[distance == d], 75) for d in distances],
                            color=METHOD_COLORS[method], alpha=0.15, linewidth=0, zorder=2)
        ax.set_xticks(distances, [f"{d}\n({(distance == d).sum()})" for d in distances])
        ax.set_xlim(distances[0] - 0.5, distances[-1] + 0.5) # dodge stays small for a single distance
        ax.set_xlabel("code distance (runs)")
        ax.set_yscale("symlog", linthresh=LINTHRESH)
        ax.set_ylim(bottom=-LINTHRESH / 2) # deviations are never negative, keep 0 just above the axis
        ax.set_ylabel("|method / reference − 1| [%]")
        ax.set_title(f"{LABELS[gadget]}: {LABELS[metric]}", color=TEXT, fontsize=10, pad=8)
        style(ax)
    finish(fig, axes, "Deviation of the truncation methods from the reference vs code distance (median, interquartile range)", legend_handles(reference=True, band=True), info, file)


def grid(panels: list):
    """2 x 3 panels at their fixed positions (state preparation left, encoding middle, syndrome extraction right), cells without a panel hidden; returns the panels' axes in order."""
    fig, axes = plt.subplots(2, 3, figsize=(16.8, 9.2), facecolor=SURFACE)
    used = [POSITIONS[(gadget, metric)] for gadget, metric, _ in panels]
    for position in [(r, c) for r in range(2) for c in range(3)]:
        if position not in used:
            axes[position].set_visible(False)
    return fig, [axes[position] for position in used]


def legend_handles(reference: bool = False, band: bool = False, target: bool = False) -> list:
    """Methods (color), interquartile range band, reference line."""
    handles = [Patch(facecolor=METHOD_COLORS[m], label=LABELS[m]) for m in METHODS]
    if band:
        handles.append(Patch(facecolor=MUTED, alpha=0.3, linewidth=0, label="interquartile range (25–75 %)"))
    if reference:
        handles.append(Line2D([], [], color=REFERENCE, linewidth=2, label="zero deviation"))
    if target:
        handles.append(Line2D([], [], marker="s", color=REFERENCE, markersize=9, linestyle="none", label="zero deviation, maximum speedup"))
    return handles


def style(ax) -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(color=GRID, linewidth=0.8, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(BASELINE)
    ax.tick_params(colors=MUTED, labelcolor=TEXT_SECONDARY, labelsize=9)
    ax.xaxis.label.set(color=TEXT_SECONDARY, fontsize=9.5)
    ax.yaxis.label.set(color=TEXT_SECONDARY, fontsize=9.5)


def finish(fig, axes: list, title: str, handles: list, info: list[tuple[str, str]], file: Path) -> None:
    """Title on top, legend and the key numbers below it in the free cell (middle bottom), save."""
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.suptitle(title, color=TEXT, fontsize=12, fontweight="bold")
    legend_ax = fig.axes[LEGEND[0] * 3 + LEGEND[1]]
    legend_ax.set_visible(True)
    legend_ax.axis("off")
    legend_ax.legend(handles=handles, loc="upper center", ncol=2, frameon=False, fontsize=10, labelcolor=TEXT_SECONDARY)
    table = VPacker(children=[TextArea(line, textprops=dict(color=color, fontsize=8, family="monospace", fontweight="bold" if color == TEXT else "normal"))
                              for line, color in info], sep=3, pad=0, align="left")
    notes = TextArea("speedup: reference time / method time, total = summed over all runs\n"
                     "exact: share identical to the reference, ≤1 %: share within 1 %\n"
                     "95 %, max: percentile of the deviation (every run and metric)", textprops=dict(color=MUTED, fontsize=7.5))
    box = PaddedBox(table, pad=6, draw_frame=True, patch_attrs=dict(facecolor=SURFACE, edgecolor=BASELINE, linewidth=1))
    legend_ax.add_artist(AnchoredOffsetbox("lower center", child=VPacker(children=[box, notes], sep=6, pad=0, align="left"), frameon=False, pad=0, borderpad=0))
    fig.savefig(file, dpi=300, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
