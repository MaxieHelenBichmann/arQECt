"""Plot the summaries of the concordance (scorecard) and proportionality of the proxy score per platform / compiler / decoder, and the
two-axis comparison (concordance on the robustness axis vs. on the time axis)."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle

from benchmarks._common_reference.plotting import SURFACE, TEXT, TEXT_SECONDARY, MUTED, GRID, SERIES, REFERENCE, save
from benchmarks.end_to_end._summarizer import PREDICTORS, TARGETS

COLUMNS = [("TI", "IonShuttler"), ("NA", "QMAP"), ("NA", "Bloqade"), ("SC", "QMAP"), ("SC", "SABRE")]
DECODERS = {"BeliefPropOrdStat": "BP-OSD", "Tesseract": "Tesseract"}
DESIGNS = {"comparable_task": "comparable-task pairs (same QEC code and task)",
           "matched_workload": "matched-workload pairs (equal qubits, 2q gates within 1.25x)"}
DIVERGING = LinearSegmentedColormap.from_list("diverging", [REFERENCE, "#f6d3cf", "#f7f6f2", "#cfe0f5", SERIES])
UNAVAILABLE = "#efeeea"

# short display names and colors of the predictors in the plots
LABELS = {
    "score": "proxy score",
    "robustness_cost": "robustness cost",
    "structure_cost": "structure cost",
    "N_2q": "nr. 2q gates",
    "critical_path_depth": "critical path depth",
    "num_qubits": "nr. qubits",
}
COLORS = {"score": SERIES, "robustness_cost": "#7fb0ea", "structure_cost": "#1c4f8f", "N_2q": REFERENCE, "critical_path_depth": "#f0a29b", "num_qubits": "#a8341f"}

# ------------------------------------------------------------------------------------------------------------------------------------------------

def visualize(results_dir: Path) -> None:
    with (results_dir / "summary.csv").open(newline="") as f:
        summary = [row for row in csv.DictReader(f) if row["scope"] == "platform"]
    out_dir = results_dir / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    columns = [(platform, compiler, decoder) for platform, compiler in COLUMNS for decoder in DECODERS]

    costs = ["Real costs (per compiled circuit, monte carlo simulation of the compiled noisy circuit):",
             "   - robustness = failure probability (LER, Syndrome: 1 - (1-LER)(1-SER)), ties: 95% CIs overlap",
             "   - time       = compiled schedule length (StatePrep: / acceptance rate)",
             "   - combined   = robustness * time^alpha (proxy score: alpha = 1)",
             "   - pareto     = only pairs where one circuit is at least as good on both axes"]
    # per plot: value, its neutral value and color range, file name, subtitle, color bar label, notes
    plots = [("C", 0.5, Normalize(0.25, 0.75), "scorecard",
              "Concordance: Comparing two circuits, does the predictor give the right order of their real costs?",
              "weighted share of circuit pairs whose predicted-worse circuit actually costs more (ties count as 0.5 = random)",
              [costs, ["bold: 95% CI excludes 0.5", "hatched: fewer than 3 code families to compare"]]),
             ("P", 0.0, Normalize(-1, 1), "proportionality",
              "Proportionality: Comparing two circuits, does a larger predictor difference correspond to a larger real cost difference?",
              "weighted Spearman correlation between the predictor difference of a pair and its signed cost difference " r"$\dfrac{y_{\mathrm{worse}} - y_{\mathrm{better}}}{y_{\mathrm{worse}} + y_{\mathrm{better}}}$" " (0 = no relation)",
              [costs, ["predictor difference = distance of the two circuits in the predictor's ranking",
                       "signed cost difference > 0 if the predicted-worse circuit costs more",
                       "hatched: fewer than 3 code families to compare"]])]

    for design, title in DESIGNS.items():
        cells = {(r["target"], r["predictor"], r["platform"], r["compiler"], r["decoder"]): r for r in summary if r["design"] == design}
        for value, neutral, norm, name, subtitle, label, notes in plots:
            fig, ax = draw_rows(len(columns))
            for x, (platform, compiler, decoder) in enumerate(columns):
                ax.text(x + 0.5, -0.3, f"{platform}\n{compiler}\n{DECODERS[decoder]}", ha="center", va="bottom", color=TEXT, fontsize=8, fontweight="bold")
                for y, (target, predictor) in rows():
                    row = cells.get((target, predictor, platform, compiler, decoder))
                    if row is None or row["status"] != "defined":
                        cell(ax, x, y, 1, UNAVAILABLE, row["status"] if row else "no runs", MUTED, 6.5)
                        continue
                    estimate, low, high, sparse = float(row[value]), float(row[f"{value}_lo"]), float(row[f"{value}_hi"]), row["sparse"] == "True"
                    if np.isnan(estimate):
                        cell(ax, x, y, 1, UNAVAILABLE, "–", MUTED, 6.5)
                        continue
                    significant = low > neutral or high < neutral
                    cell(ax, x, y, 1, DIVERGING(norm(estimate)), f"{estimate:.2f}", "black", 7.5, bold=significant, hatch=sparse)
                    if not sparse:
                        ax.text(x + 0.95, y + 0.85, row["n_families"], ha="right", va="bottom", color=TEXT_SECONDARY, fontsize=5)
            caption(fig, ax, norm, label, notes, f"End-to-end validation of the proxy score: {name}, {title}", subtitle)
            save(fig, str(out_dir / f"{name}_{design}.png"))

        two_axes(cells, columns, out_dir / f"two_axes_{design}.png", title)
    print(f"Saved plots to {out_dir}")


def two_axes(cells: dict, columns: list[tuple[str, str, str]], file: Path, title: str) -> None:
    """Per platform / compiler: concordance of each predictor on the time axis (x) vs. on the robustness axis (y), one marker per decoder,
    with its 95% CI. Top right = right order on both axes."""
    fig, axes = plt.subplots(1, len(COLUMNS), figsize=(3.2 * len(COLUMNS), 3.8), facecolor=SURFACE, sharex=True, sharey=True)
    for ax, (platform, compiler) in zip(axes, COLUMNS):
        ax.set_facecolor(SURFACE)
        ax.axhline(0.5, color=GRID, linewidth=0.8, zorder=0)
        ax.axvline(0.5, color=GRID, linewidth=0.8, zorder=0)
        for decoder, marker in zip(DECODERS, ("o", "s")):
            for predictors in PREDICTORS.values():
                for predictor in predictors:
                    x, y = (cells.get((target, predictor, platform, compiler, decoder)) for target in ("time", "robustness"))
                    if x is None or y is None or x["status"] != "defined" or y["status"] != "defined":
                        continue
                    cx, cy = float(x["C"]), float(y["C"])
                    ax.errorbar(cx, cy, xerr=[[cx - float(x["C_lo"])], [float(x["C_hi"]) - cx]], yerr=[[cy - float(y["C_lo"])], [float(y["C_hi"]) - cy]],
                                fmt=marker, color=COLORS[predictor], markersize=6, elinewidth=0.6, alpha=0.9,
                                markerfacecolor=COLORS[predictor] if decoder == "BeliefPropOrdStat" else SURFACE)
        ax.set_title(f"{platform} / {compiler}", color=TEXT, fontsize=9, fontweight="bold")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("C on time axis", color=TEXT_SECONDARY, fontsize=8)
        ax.tick_params(colors=MUTED, labelcolor=TEXT_SECONDARY, labelsize=7)
        for spine in ax.spines.values():
            spine.set_color(GRID)
    axes[0].set_ylabel("C on robustness axis", color=TEXT_SECONDARY, fontsize=8)
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=COLORS[p], label=LABELS[p]) for predictors in PREDICTORS.values() for p in predictors]
    handles += [plt.Line2D([], [], marker=m, linestyle="", color=MUTED, markerfacecolor=f, label=DECODERS[d])
                for d, m, f in zip(DECODERS, ("o", "s"), (MUTED, SURFACE))]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=7.5, labelcolor=TEXT_SECONDARY, bbox_to_anchor=(0.5, -0.08))
    fig.suptitle(f"Two-axis comparison: concordance on robustness vs. time, {title}", color=TEXT, fontsize=11, fontweight="bold", y=1.04)
    save(fig, str(file))


def rows() -> list[tuple[int, tuple[str, str]]]:
    """(row position, (target, predictor)) in the fixed order, leaving one row per target header."""
    predictors = [p for group in PREDICTORS.values() for p in group]
    result, y = [], 0
    for target in TARGETS:
        y += 1
        result += [(y + i, (target, predictor)) for i, predictor in enumerate(predictors)]
        y += len(predictors)
    return result


def draw_rows(width: float):
    """Figure with the target headers and predictor labels (with preferred direction) left of the cells."""
    predictors = {p: d for group in PREDICTORS.values() for p, d in group.items()}
    fig, ax = plt.subplots(figsize=(3 + 1.1 * width, 0.27 * len(rows()) + 3), facecolor=SURFACE)
    y = 0
    for target, target_label in TARGETS.items():
        ax.text(-0.08, y + 0.6, target_label, ha="right", va="center", color=TEXT, fontsize=8, fontweight="bold")
        ax.axhline(y + 0.98, color=GRID, linewidth=0.8)
        for i, (predictor, direction) in enumerate(predictors.items()):
            ax.text(-0.08, y + i + 1.5, f"{LABELS.get(predictor, predictor)}  {'↓' if direction == 1 else '↑'}", ha="right", va="center",
                    color=TEXT_SECONDARY, fontsize=7.5)
        y += len(predictors) + 1
    ax.set_xlim(0, width)
    ax.set_ylim(y, 0)
    ax.axis("off")
    return fig, ax


def cell(ax, x: float, y: int, w: float, color, text: str, text_color: str, size: float, bold: bool = False, hatch: bool = False) -> None:
    ax.add_patch(Rectangle((x + 0.03, y + 0.06), w - 0.06, 0.88, facecolor=color, edgecolor="white" if hatch else "none", hatch="////" if hatch else None,
                           linewidth=0))
    ax.text(x + w / 2, y + 0.53, text, ha="center", va="center", color=text_color, fontsize=size, fontweight="bold" if bold else "normal")


def caption(fig, ax, norm, label: str, notes: list[list[str]], title: str, subtitle: str) -> None:
    colorbar = fig.colorbar(ScalarMappable(norm, DIVERGING), ax=ax, orientation="horizontal", fraction=0.012, pad=0.01, aspect=50)
    colorbar.outline.set_visible(False)
    colorbar.ax.tick_params(colors=MUTED, labelcolor=TEXT_SECONDARY, labelsize=7)
    colorbar.set_label(label, color=TEXT_SECONDARY, fontsize=7.5)
    # two note blocks side by side below the color bar and its label, centered around it with a gap of 30 points (offsets in points)
    for block, dx, ha in zip(notes, (-15, 15), ("right", "left")):
        colorbar.ax.annotate("\n".join(block), xy=(0.5, 0), xycoords="axes fraction", xytext=(dx, -42), textcoords="offset points",
                             ha=ha, va="top", multialignment="left", color=MUTED, fontsize=7, family="monospace")
    # title and subtitle centered on the saved (cropped) png, i.e. on everything drawn so far (offsets in points above the column headers)
    bbox = fig.get_tightbbox(fig.canvas.get_renderer())
    axes = ax.get_position()  # in figure fraction (not affected by the tight cropping when saving)
    x = ((bbox.x0 + bbox.x1) / 2 / fig.get_figwidth() - axes.x0) / axes.width
    ax.annotate(title, xy=(x, 1), xycoords="axes fraction", xytext=(0, 72), textcoords="offset points", ha="center",
                va="bottom", color=TEXT, fontsize=12, fontweight="bold")
    ax.annotate(subtitle, xy=(x, 1), xycoords="axes fraction", xytext=(0, 50), textcoords="offset points", ha="center",
                va="bottom", color=TEXT, fontsize=9, fontweight="bold")
