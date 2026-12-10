"""Plot the agreement of the truncation methods of the DEM fault enumeration with the DEM reference and their speedups and accuracy.

Ratios -> accuracy of truncations: distribution of |method / reference - 1| in box plots
Distance -> scaling of truncation accuracy with code distance:  |method / reference - 1| vs code distance
Tradeoff -> speedup vs accuracy:  accuracy vs cost in scatter plots, median |method / reference - 1| vs median speedup
"""

import csv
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
from benchmarks.truncation_comparison._summarizer import METRICS
from benchmarks.truncation_comparison._collector import METHODS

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
    runs = []
    for file in sorted((results_dir / "raw").glob("*/*.csv")):
        with file.open(newline="") as f:
            runs += list(csv.DictReader(f))
    runs = [r for r in runs if not any(r[f"ref_{metric}"] != "" and float(r[f"ref_{metric}"]) == 0 for metric in METRICS[r["gadget"]])]

    # one panel per gadget and metric: runs with a positive reference (ratio defined) and all methods available
    panels = []
    for gadget, metrics in METRICS.items():
        for metric in metrics:
            rows = [r for r in runs if r["gadget"] == gadget and all(r[f"{method}_{metric}"] != "" for method in ["ref", *METHODS]) and float(r[f"ref_{metric}"]) > 0]
            if rows:
                deviation = {m: np.array([abs(float(r[f"{m}_{metric}"]) / float(r[f"ref_{metric}"]) - 1) for r in rows]) for m in METHODS} # |method / reference - 1|
                speedup = {m: np.array([float(r["ref_wall_clock_s"]) / float(r[f"{m}_wall_clock_s"]) for r in rows]) for m in METHODS} # reference time / method time
                panels.append((gadget, metric, rows, deviation, speedup))
    if not panels:
        return

    # key numbers per method over all panels: speedups over the distinct runs, deviations over every run and metric
    used = list({id(r): r for _, _, rows, _, _ in panels for r in rows}.values()) # a run appears in one panel per metric
    speed = lambda v: f"{v:,.0f}×" if v >= 100 else f"{v:.3g}×" # plain numbers, no scientific notation
    info = [(f"{len(used)} runs", TEXT),
            (f"{'':<7}{'speedup':^18}{'|method / reference − 1|':^28}", TEXT_SECONDARY),
            (f"{'':<7}{'median':>9}{'total':>9}{'exact':>7}{'≤1 %':>7}{'95 %':>7}{'max':>7}", TEXT_SECONDARY)]
    for method in METHODS:
        speedup = np.array([float(r["ref_wall_clock_s"]) / float(r[f"{method}_wall_clock_s"]) for r in used])
        total = sum(float(r["ref_wall_clock_s"]) for r in used) / sum(float(r[f"{method}_wall_clock_s"]) for r in used)
        deviation = np.concatenate([d[method] for _, _, _, d, _ in panels])
        info.append((f"{LABELS[method]:<7}{speed(np.median(speedup)):>9}{speed(total):>9}{np.mean(deviation == 0):>7.0%}{np.mean(deviation <= 0.01):>7.0%}"
                     f"{np.percentile(deviation, 95):>7.1%}{deviation.max():>7.1%}", METHOD_COLORS[method]))

    out_dir = results_dir / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    zero = Line2D([], [], color=REFERENCE, linewidth=2, label="zero deviation")
    plots = { # file name: title, legend entries besides the methods
        "tradeoff": ("Accuracy vs speedup of the truncation methods (median, every run faint)",
                     [Line2D([], [], marker="s", color=REFERENCE, markersize=9, linestyle="none", label="zero deviation, maximum speedup")]),
        "ratios": ("Deviation of the truncation methods from the reference per run", [zero]),
        "distance": ("Deviation of the truncation methods from the reference vs code distance (median, interquartile range)",
                     [Patch(facecolor=MUTED, alpha=0.3, linewidth=0, label="interquartile range (25–75 %)"), zero]),
    }
    for name, (title, extra_handles) in plots.items():
        fig, axes = plt.subplots(2, 3, figsize=(16.8, 9.2), facecolor=SURFACE)
        for ax in axes.flat:
            ax.set_visible(False)
        for gadget, metric, rows, deviation, speedup in panels:
            ax = axes[POSITIONS[(gadget, metric)]]
            ax.set_visible(True)

            if name == "tradeoff":
                for i, method in enumerate(METHODS):
                    ax.scatter(speedup[method], 100 * deviation[method], color=METHOD_COLORS[method], s=6, alpha=0.3, linewidth=0, zorder=2) # every run, faint behind the median
                    ax.plot(np.median(speedup[method]), 100 * np.median(deviation[method]), "o", color=METHOD_COLORS[method], markersize=13 - 2.5 * i, alpha=0.9,
                            markeredgecolor=SURFACE, markeredgewidth=0.8, zorder=5 + i) # shrinking and stacked, coinciding medians stay visible
                ax.plot(max(s.max() for s in speedup.values()), 0, "s", color=REFERENCE, markersize=9, clip_on=False, zorder=10) # target corner: zero deviation at the largest speedup of the panel
                ax.set_xscale("log")
                ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}×")) # plain speedups instead of 2×10⁰ etc. on short log ranges
                ax.xaxis.set_minor_formatter(NullFormatter())
                ax.set_xlabel("speedup over the reference (reference time / method time)")
            elif name == "ratios":
                ax.axhline(0, color=REFERENCE, linewidth=2, zorder=1)
                for i, method in enumerate(METHODS):
                    box = ax.boxplot(100 * deviation[method], positions=[i], widths=0.6, patch_artist=True,
                                     medianprops=dict(color=TEXT, linewidth=1.2), whiskerprops=dict(color=MUTED), capprops=dict(color=MUTED),
                                     flierprops=dict(marker=".", markersize=3, markerfacecolor=METHOD_COLORS[method], markeredgecolor="none", alpha=0.6))
                    box["boxes"][0].set(facecolor=METHOD_COLORS[method], alpha=0.7, edgecolor=SURFACE)
                ax.set_xticks(range(len(METHODS)), [LABELS[m] for m in METHODS])
            else:
                ax.axhline(0, color=REFERENCE, linewidth=2, zorder=1)
                distance = np.array([int(r["distance"]) for r in rows])
                distances = sorted(set(distance))
                for i, method in enumerate(METHODS):
                    values = 100 * deviation[method]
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
            ax.set_title(f"{LABELS[gadget]}: {LABELS[metric]} ({len(rows)} runs)", color=TEXT, fontsize=10, pad=8)
            ax.set_facecolor(SURFACE)
            ax.grid(color=GRID, linewidth=0.8, zorder=0)
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_color(BASELINE)
            ax.tick_params(colors=MUTED, labelcolor=TEXT_SECONDARY, labelsize=9)
            ax.xaxis.label.set(color=TEXT_SECONDARY, fontsize=9.5)
            ax.yaxis.label.set(color=TEXT_SECONDARY, fontsize=9.5)

        # title on top, legend and the key numbers below it in the free cell
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        fig.suptitle(title, color=TEXT, fontsize=12, fontweight="bold")
        legend_ax = axes[LEGEND]
        legend_ax.set_visible(True)
        legend_ax.axis("off")
        legend_ax.legend(handles=[Patch(facecolor=METHOD_COLORS[m], label=LABELS[m]) for m in METHODS] + extra_handles,
                         loc="upper center", ncol=2, frameon=False, fontsize=10, labelcolor=TEXT_SECONDARY)
        table = VPacker(children=[TextArea(line, textprops=dict(color=color, fontsize=8, family="monospace", fontweight="bold" if color == TEXT else "normal"))
                                  for line, color in info], sep=3, pad=0, align="left")
        notes = TextArea("speedup: reference time / method time, total = summed over all runs\n"
                         "exact: share identical to the reference, ≤1 %: share within 1 %\n"
                         "95 %, max: percentile of the deviation (every run and metric)", textprops=dict(color=MUTED, fontsize=7.5))
        box = PaddedBox(table, pad=6, draw_frame=True, patch_attrs=dict(facecolor=SURFACE, edgecolor=BASELINE, linewidth=1))
        legend_ax.add_artist(AnchoredOffsetbox("lower center", child=VPacker(children=[box, notes], sep=6, pad=0, align="left"), frameon=False, pad=0, borderpad=0))
        fig.savefig(out_dir / f"{name}.png", dpi=300, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.25)
        plt.close(fig)
    print(f"Saved plots to {out_dir}")
