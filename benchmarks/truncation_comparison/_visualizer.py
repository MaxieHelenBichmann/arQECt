"""Plot the accuracy, speedup and scaling of the truncation methods of the DEM fault enumeration.

Two accuracies (see _summarizer): the actual deviation from the reference (runs with a resolved reference only) and the guaranteed uncertainty
the method certifies itself (every run, a method stopped by the budget shows up as a large uncertainty instead of a fake agreement with an equally truncated reference).

Ratios -> accuracy of truncations: actual deviation and guaranteed uncertainty in box plots
Distance -> scaling with code distance: median actual deviation and guaranteed uncertainty vs code distance, runs mostly stopped by the budget marked
Tradeoff -> speedup vs accuracy: actual deviation vs speedup over the reference in scatter plots (runs with a resolved reference only)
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
from benchmarks.truncation_comparison._summarizer import METRICS, RESOLVED
from benchmarks.truncation_comparison._collector import METHODS

BASELINE = "#c3c2b7"
METHOD_COLORS = {"tail": SERIES, "lead1": "#13917f", "lead2": "#86a01b", "conv": "#9c2fae"}
# panel position (row, column) per gadget and metric, the legend in the free cell
POSITIONS = {
    ("StatePrep", "logical_error_rate"): (0, 0),
    ("StatePrep", "rejection_rate"): (1, 0),
    ("Encoding", "logical_error_rate"): (0, 1),
    ("Syndrome", "logical_error_rate"): (0, 2),
    ("Syndrome", "syndrome_error_rate"): (1, 2),
}
LEGEND = (1, 1)
LINTHRESH = 1e-4  # [%], values below are drawn linearly (exact agreement at 0)
LABELS = {
    "StatePrep": "State preparation",
    "Encoding": "Encoding",
    "Syndrome": "Syndrome extraction",
    "logical_error_rate": "logical error rate",
    "rejection_rate": "rejection rate",
    "syndrome_error_rate": "syndrome error rate",
}


def visualize(results_dir: Path) -> None:
    runs = []
    for file in sorted((results_dir / "raw").glob("*/*.csv")):
        with file.open(newline="") as f:
            runs += list(csv.DictReader(f))

    # one panel per gadget and metric: every run with all methods available, the deviation and speedup only of the runs with a resolved reference
    panels = []
    for gadget, metrics in METRICS.items():
        for metric in metrics:
            rows = [
                r
                for r in runs
                if r["gadget"] == gadget and all(r[f"{method}_{metric}"] != "" for method in ["ref", *METHODS])
            ]
            if rows:
                width = {
                    m: np.array(
                        [
                            (float(r[f"{m}_{metric}_upper"]) - float(r[f"{m}_{metric}_lower"]))
                            / float(r[f"{m}_{metric}_upper"])
                            if float(r[f"{m}_{metric}_upper"]) > 0
                            else 0.0
                            for r in rows
                        ]
                    )
                    for m in ["ref", *METHODS]
                }  # guaranteed uncertainty (upper - lower) / upper
                resolved = (width["ref"] <= RESOLVED) & np.array([float(r[f"ref_{metric}"]) > 0 for r in rows])
                deviation = {
                    m: np.array(
                        [
                            abs(float(r[f"{m}_{metric}"]) / float(r[f"ref_{metric}"]) - 1)
                            for r, ok in zip(rows, resolved)
                            if ok
                        ]
                    )
                    for m in METHODS
                }  # |method / reference - 1|
                speedup = {
                    m: np.array(
                        [
                            float(r["ref_wall_clock_s"]) / float(r[f"{m}_wall_clock_s"])
                            for r, ok in zip(rows, resolved)
                            if ok
                        ]
                    )
                    for m in METHODS
                }  # reference time / method time
                budget = {
                    m: np.array([r[f"{m}_stop"] == "budget" for r in rows]) for m in METHODS
                }  # stopped by the budget instead of the truncation rule
                panels.append((gadget, metric, rows, resolved, deviation, speedup, width, budget))
    if not panels:
        return

    # key numbers per method over all panels, one info box per plot: speedups and budget shares over the distinct runs, deviations and uncertainties over every run and metric
    used = list(
        {id(r): r for _, _, rows, _, _, _, _, _ in panels for r in rows}.values()
    )  # a run appears in one panel per metric
    used_resolved = list(
        {id(r): r for _, _, rows, resolved, _, _, _, _ in panels for r, ok in zip(rows, resolved) if ok}.values()
    )
    speed = lambda v: f"{v:,.0f}×" if v >= 100 else f"{v:.3g}×"  # plain numbers, no scientific notation
    pct = lambda v: (
        np.format_float_positional(100 * v, precision=2, unique=False, fractional=False, trim="-") + "%"
    )  # 2 significant digits, no scientific notation
    head = (f"{len(used)} runs, {len(used_resolved)} with resolved reference", TEXT)
    infos = {  # file name: header lines, line per method, notes
        "ratios": [
            head,
            (f"{'':<7}{'deviation (resolved reference)':^42}{'guaranteed (all runs)':^21}", TEXT_SECONDARY),
            (
                f"{'':<7}{'median':>9}{'exact':>6}{'≤1 %':>6}{'95 %':>8}{'max':>7}{'cover':>6}{'median':>7}{'≤1 %':>6}{'budget':>8}",
                TEXT_SECONDARY,
            ),
        ],
        "tradeoff": [
            head,
            (f"{'':<7}{'speedup':^16}{'deviation':^23}", TEXT_SECONDARY),
            (f"{'':<7}{'median':>8}{'total':>8}{'median':>9}{'≤1 %':>7}{'max':>7}", TEXT_SECONDARY),
        ],
        "distance": [
            head,
            (f"{'':<7}{'deviation':^16}{'guaranteed (all runs)':^21}", TEXT_SECONDARY),
            (f"{'':<7}{'median':>9}{'max':>7}{'median':>7}{'≤1 %':>6}{'budget':>8}", TEXT_SECONDARY),
        ],
    }
    for method in METHODS:
        deviation = np.concatenate([d[method] for _, _, _, _, d, _, _, _ in panels])
        width = np.concatenate([w[method] for _, _, _, _, _, _, w, _ in panels])
        covered = np.concatenate(
            [
                [
                    float(r[f"{method}_{metric}_lower"]) - 1e-12
                    <= float(r[f"ref_{metric}"])
                    <= float(r[f"{method}_{metric}_upper"]) + 1e-12
                    for r, ok in zip(rows, resolved)
                    if ok
                ]
                for _, metric, rows, resolved, _, _, _, _ in panels
            ]
        )  # reference within the bounds of the method
        budget = np.mean([r[f"{method}_stop"] == "budget" for r in used])
        guaranteed = f"{pct(np.median(width)):>7}{np.mean(width <= 0.01):>6.0%}{budget:>8.0%}"
        if used_resolved:
            speedup = np.array(
                [float(r["ref_wall_clock_s"]) / float(r[f"{method}_wall_clock_s"]) for r in used_resolved]
            )
            total = sum(float(r["ref_wall_clock_s"]) for r in used_resolved) / sum(
                float(r[f"{method}_wall_clock_s"]) for r in used_resolved
            )
            lines = {
                "ratios": f"{pct(np.median(deviation)):>9}{np.mean(deviation == 0):>6.0%}{np.mean(deviation <= 0.01):>6.0%}{pct(np.percentile(deviation, 95)):>8}"
                f"{pct(deviation.max()):>7}{np.mean(covered):>6.0%}{guaranteed}",
                "tradeoff": f"{speed(np.median(speedup)):>8}{speed(total):>8}{pct(np.median(deviation)):>9}{np.mean(deviation <= 0.01):>7.0%}{pct(deviation.max()):>7}",
                "distance": f"{pct(np.median(deviation)):>9}{pct(deviation.max()):>7}{guaranteed}",
            }
        else:
            lines = {
                "ratios": f"{'—':>9}{'—':>6}{'—':>6}{'—':>8}{'—':>7}{'—':>6}" + guaranteed,
                "tradeoff": f"{'—':>8}{'—':>8}{'—':>9}{'—':>7}{'—':>7}",
                "distance": f"{'—':>9}{'—':>7}" + guaranteed,
            }
        for name, line in lines.items():
            infos[name].append((f"{METHODS[method]:<7}" + line, METHOD_COLORS[method]))
    resolved_note = f"resolved reference: its bounds narrower than {RESOLVED:.1%} of its value (deviations accurate to about that)\n"
    notes = {
        "ratios": resolved_note
        + "deviation |r_trunc / r_ref − 1| (every resolved run and metric): median, exact: share = 0,\n"
        "  ≤1 %: share within 1 %, 95 %, max: percentiles, cover: share with the reference\n"
        "  within the method's bounds\n"
        "guaranteed uncertainty (upper − lower) / upper (every run and metric): median,\n"
        "  ≤1 %: share certified within 1 %, budget: share stopped by max_fault_sets",
        "tradeoff": resolved_note + "speedup: reference time / method time, median per run and total = summed times\n"
        "deviation |r_trunc / r_ref − 1|: median, ≤1 %: share within 1 %, max (every resolved run and metric)",
        "distance": resolved_note + "deviation |r_trunc / r_ref − 1|: median, max (every resolved run and metric)\n"
        "guaranteed uncertainty (upper − lower) / upper (every run and metric): median,\n"
        "  ≤1 %: share certified within 1 %, budget: share stopped by max_fault_sets",
    }

    out_dir = results_dir / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    zero = Line2D([], [], color=REFERENCE, linewidth=2, label="zero")
    plots = {  # file name: title, legend entries besides the methods
        "tradeoff": (
            "Accuracy vs speedup of the truncation methods (runs with a resolved reference, median, every run faint)",
            [
                Line2D(
                    [],
                    [],
                    marker="s",
                    color=REFERENCE,
                    markersize=9,
                    linestyle="none",
                    label="zero deviation, maximum speedup",
                )
            ],
        ),
        "ratios": (
            "Actual deviation from the reference and guaranteed uncertainty of the truncation methods per run",
            [
                Patch(facecolor=MUTED, alpha=0.7, label="actual deviation (resolved ref.)"),
                Patch(
                    facecolor=MUTED,
                    alpha=0.25,
                    hatch="////",
                    edgecolor=SURFACE,
                    label="guaranteed uncertainty (every run)",
                ),
                zero,
            ],
        ),
        "distance": (
            "Actual deviation and guaranteed uncertainty of the truncation methods vs code distance (median)",
            [
                Line2D(
                    [],
                    [],
                    color=MUTED,
                    linewidth=1.5,
                    marker="o",
                    markersize=4,
                    label="actual deviation (resolved ref., IQR)",
                ),
                Line2D(
                    [],
                    [],
                    color=MUTED,
                    linewidth=1.2,
                    linestyle="--",
                    marker="o",
                    markersize=4,
                    label="guaranteed uncertainty (every run)",
                ),
                Line2D(
                    [],
                    [],
                    color=MUTED,
                    linestyle="none",
                    marker="o",
                    markersize=5,
                    markerfacecolor=SURFACE,
                    label="mostly stopped by the budget",
                ),
                zero,
            ],
        ),
    }
    for name, (title, extra_handles) in plots.items():
        fig, axes = plt.subplots(2, 3, figsize=(16.8, 9.2), facecolor=SURFACE)
        for ax in axes.flat:
            ax.set_visible(False)
        for gadget, metric, rows, resolved, deviation, speedup, width, budget in panels:
            ax = axes[POSITIONS[(gadget, metric)]]
            ax.set_visible(True)

            if name == "tradeoff":
                if resolved.any():
                    for i, method in enumerate(METHODS):
                        ax.scatter(
                            speedup[method],
                            100 * deviation[method],
                            color=METHOD_COLORS[method],
                            s=6,
                            alpha=0.3,
                            linewidth=0,
                            zorder=2,
                        )  # every run, faint behind the median
                        ax.plot(
                            np.median(speedup[method]),
                            100 * np.median(deviation[method]),
                            "o",
                            color=METHOD_COLORS[method],
                            markersize=13 - 2.5 * i,
                            alpha=0.9,
                            markeredgecolor=SURFACE,
                            markeredgewidth=0.8,
                            zorder=5 + i,
                        )  # shrinking and stacked, coinciding medians stay visible
                    ax.plot(
                        max(s.max() for s in speedup.values()),
                        0,
                        "s",
                        color=REFERENCE,
                        markersize=9,
                        clip_on=False,
                        zorder=10,
                    )  # target corner: zero deviation at the largest speedup of the panel
                    ax.set_xscale("log")
                    ax.xaxis.set_major_formatter(
                        FuncFormatter(lambda v, _: f"{v:g}×")
                    )  # plain speedups instead of 2×10⁰ etc. on short log ranges
                    ax.xaxis.set_minor_formatter(NullFormatter())
                else:
                    ax.text(
                        0.5,
                        0.5,
                        "no run with a resolved reference",
                        transform=ax.transAxes,
                        ha="center",
                        va="center",
                        color=MUTED,
                    )
                ax.set_xlabel("speedup over the reference (reference time / method time)")
                ax.set_ylabel(r"deviation $\left| \frac{r_{\text{trunc}}}{r_{\text{ref}}} - 1\right|$ [%]")
            elif name == "ratios":
                ax.axhline(0, color=REFERENCE, linewidth=2, zorder=1)
                for i, method in enumerate(METHODS):
                    for offset, values, alpha, hatch in [
                        (-0.19, deviation[method], 0.7, None),
                        (0.19, width[method], 0.25, "////"),
                    ]:
                        if not len(values):
                            continue
                        box = ax.boxplot(
                            100 * values,
                            positions=[i + offset],
                            widths=0.32,
                            patch_artist=True,
                            medianprops=dict(color=TEXT, linewidth=1.2),
                            whiskerprops=dict(color=MUTED),
                            capprops=dict(color=MUTED),
                            flierprops=dict(
                                marker=".",
                                markersize=3,
                                markerfacecolor=METHOD_COLORS[method],
                                markeredgecolor="none",
                                alpha=0.6,
                            ),
                        )
                        box["boxes"][0].set(
                            facecolor=METHOD_COLORS[method], alpha=alpha, edgecolor=SURFACE, hatch=hatch
                        )
                ax.set_xticks(range(len(METHODS)), [METHODS[m] for m in METHODS])
                ax.set_ylabel("accuracy: deviation / guaranteed uncertainty [%]")
            else:
                ax.axhline(0, color=REFERENCE, linewidth=2, zorder=1)
                distance = np.array([int(r["distance"]) for r in rows])
                distances = sorted(set(distance))
                for i, method in enumerate(METHODS):
                    x = np.array(distances) + (i - (len(METHODS) - 1) / 2) * 0.08  # dodged, methods often agree
                    # actual deviation: only distances with a resolved reference, gaps elsewhere
                    values = 100 * deviation[method]
                    at = [values[distance[resolved] == d] for d in distances]
                    ax.plot(
                        x,
                        [np.median(v) if len(v) else np.nan for v in at],
                        marker="o",
                        markersize=4,
                        color=METHOD_COLORS[method],
                        linewidth=1.5,
                        zorder=4,
                    )
                    ax.fill_between(
                        x,
                        [np.percentile(v, 25) if len(v) else np.nan for v in at],
                        [np.percentile(v, 75) if len(v) else np.nan for v in at],
                        color=METHOD_COLORS[method],
                        alpha=0.15,
                        linewidth=0,
                        zorder=2,
                    )
                    # guaranteed uncertainty: every distance, hollow where most runs stopped by the budget
                    ax.plot(
                        x,
                        [100 * np.median(width[method][distance == d]) for d in distances],
                        linestyle="--",
                        color=METHOD_COLORS[method],
                        linewidth=1.2,
                        alpha=0.8,
                        zorder=3,
                    )
                    mostly_budget = np.array([budget[method][distance == d].mean() > 0.5 for d in distances])
                    medians = np.array([100 * np.median(width[method][distance == d]) for d in distances])
                    ax.plot(
                        x[~mostly_budget],
                        medians[~mostly_budget],
                        "o",
                        markersize=4,
                        color=METHOD_COLORS[method],
                        linestyle="none",
                        zorder=5,
                    )
                    ax.plot(
                        x[mostly_budget],
                        medians[mostly_budget],
                        "o",
                        markersize=5,
                        color=METHOD_COLORS[method],
                        markerfacecolor=SURFACE,
                        linestyle="none",
                        zorder=5,
                    )
                ax.set_xticks(
                    distances,
                    [f"{d}\n{resolved[distance == d].sum()}/{(distance == d).sum()}" for d in distances],
                    fontsize=8,
                )
                ax.set_xlim(distances[0] - 0.5, distances[-1] + 0.5)  # dodge stays small for a single distance
                ax.set_xlabel("code distance (runs with resolved reference / runs)")
                ax.set_ylabel("accuracy: deviation / guaranteed uncertainty [%]")

            ax.set_yscale("symlog", linthresh=LINTHRESH)
            ax.set_ylim(bottom=-LINTHRESH / 2)  # errors are never negative, keep 0 just above the axis
            ax.yaxis.set_major_formatter(
                FuncFormatter(lambda v, _: np.format_float_positional(v, trim="-"))
            )  # plain percentages (0.001, 1, 100) instead of 10⁻³ etc.
            ax.set_title(
                f"{LABELS[gadget]}: {LABELS[metric]} ({resolved.sum()}/{len(rows)} runs resolved)",
                color=TEXT,
                fontsize=10,
                pad=8,
            )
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
        legend_ax.legend(
            handles=[Patch(facecolor=METHOD_COLORS[m], label=METHODS[m]) for m in METHODS] + extra_handles,
            loc="upper center",
            ncol=2,
            frameon=False,
            fontsize=9,
            labelcolor=TEXT_SECONDARY,
        )
        table = VPacker(
            children=[
                TextArea(
                    line,
                    textprops=dict(
                        color=color, fontsize=7.5, family="monospace", fontweight="bold" if color == TEXT else "normal"
                    ),
                )
                for line, color in infos[name]
            ],
            sep=3,
            pad=0,
            align="left",
        )
        note = TextArea(notes[name], textprops=dict(color=MUTED, fontsize=7))
        box = PaddedBox(
            table, pad=6, draw_frame=True, patch_attrs=dict(facecolor=SURFACE, edgecolor=BASELINE, linewidth=1)
        )
        legend_ax.add_artist(
            AnchoredOffsetbox(
                "lower center",
                child=VPacker(children=[box, note], sep=6, pad=0, align="left"),
                frameon=False,
                pad=0,
                borderpad=0,
            )
        )
        fig.savefig(out_dir / f"{name}.png", dpi=300, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.25)
        plt.close(fig)
    print(f"Saved plots to {out_dir}")
