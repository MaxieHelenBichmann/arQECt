"""Plot the summaries of the concordance (scorecard) and proportionality of the proxy score per platform / compiler / decoder, and the
two-axis comparison (concordance on the robustness axis vs. on the efficiency axis)."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.offsetbox import AnchoredOffsetbox, PaddedBox, TextArea, VPacker
from matplotlib.patches import Rectangle

from benchmarks._common_reference.plotting import SURFACE, TEXT, TEXT_SECONDARY, MUTED, GRID, SERIES, REFERENCE, save
from benchmarks.end_to_end._summarizer import ALPHAS, PREDICTORS, SCORE_ALPHAS, TARGETS

COLUMNS = [("TI", "IonShuttler"), ("NA", "QMAP"), ("NA", "Bloqade"), ("SC", "QMAP"), ("SC", "SABRE")]
DECODERS = {"BeliefPropOrdStat": "BP-OSD", "Tesseract": "Tesseract"}
DESIGNS = {
    "comparable_task": "comparable-task pairs (same QEC code and task)",
    "matched_workload": "matched-workload pairs (equal qubits, 2q gates within 1.25x)",
}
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
    **{f"score_{a}": f"proxy score, α = {a}" for a in ALPHAS},
}
# two-axis comparison: one distinct hue per predictor (faint points stay apart), proxy scores circles, baselines squares
COLORS = {
    "score_0.5": "#13917f",
    "score_1": SERIES,
    "score_2": "#9c2fae",
    "N_2q": "#9a6324",
    "critical_path_depth": "#86a01b",
    "num_qubits": "#e08a00",
}

# ------------------------------------------------------------------------------------------------------------------------------------------------


def visualize(results_dir: Path) -> None:
    with (results_dir / "summary.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    summary = [row for row in rows if row["scope"] == "platform"]
    setups = {
        design: {
            (r["target"], r["predictor"], r["platform"], r["config"], r["compiler"], r["decoder"]): r
            for r in rows
            if r["scope"] == "config"
            and r["design"] == design
            and r["target"] in ("efficiency", "robustness")
            and r["status"] == "defined"
        }
        for design in DESIGNS
    }
    out_dir = results_dir / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    columns = [(platform, compiler, decoder) for platform, compiler in COLUMNS for decoder in DECODERS]

    costs = [
        "Real costs (per compiled circuit, monte carlo simulation of the compiled noisy circuit):",
        "   - robustness = failure probability (LER, Syndrome: 1 - (1-LER)(1-SER)), ties: 95% CIs overlap",
        "   - efficiency = compiled schedule length (StatePrep: / acceptance rate)",
        "   - combined   = robustness * efficiency^alpha (proxy score: alpha = 1)",
        "   - pareto     = only pairs where one circuit is at least as good on both axes",
    ]
    # per plot: value, its neutral value and color range, file name, subtitle, color bar label, notes
    plots = [
        (
            "C",
            0.5,
            Normalize(0.25, 0.75),
            "scorecard",
            "Concordance: Comparing two circuits, does the predictor give the right order of their real costs?",
            "weighted share of circuit pairs whose predicted-worse circuit actually costs more (ties count as 0.5 = random)",
            [costs, ["bold: 95% CI excludes 0.5", "hatched: fewer than 3 code families to compare"]],
        ),
        (
            "P",
            0.0,
            Normalize(-1, 1),
            "proportionality",
            "Proportionality: Comparing two circuits, does a larger predictor difference correspond to a larger real cost difference?",
            "weighted Spearman correlation between the predictor difference of a pair and its signed cost difference "
            r"$\dfrac{y_{\mathrm{worse}} - y_{\mathrm{better}}}{y_{\mathrm{worse}} + y_{\mathrm{better}}}$"
            " (0 = no relation)",
            [
                costs,
                [
                    "predictor difference = distance of the two circuits in the predictor's ranking",
                    "signed cost difference > 0 if the predicted-worse circuit costs more",
                    "hatched: fewer than 3 code families to compare",
                ],
            ],
        ),
    ]

    predictors = {p: d for group in PREDICTORS.values() for p, d in group.items()}
    positions = {
        (target, predictor): k * (len(predictors) + 1)
        + 1
        + i  # row per target and predictor, one header row per target
        for k, target in enumerate(TARGETS)
        for i, predictor in enumerate(predictors)
    }

    for design, title in DESIGNS.items():
        cells = {
            (r["target"], r["predictor"], r["platform"], r["compiler"], r["decoder"]): r
            for r in summary
            if r["design"] == design
        }
        for value, neutral, norm, name, subtitle, label, notes in plots:
            # target headers and predictor labels (with preferred direction) left of the cells
            fig, ax = plt.subplots(figsize=(3 + 1.1 * len(columns), 0.27 * len(positions) + 3), facecolor=SURFACE)
            for k, target_label in enumerate(TARGETS.values()):
                ax.text(
                    -0.08,
                    k * (len(predictors) + 1) + 0.6,
                    target_label,
                    ha="right",
                    va="center",
                    color=TEXT,
                    fontsize=8,
                    fontweight="bold",
                )
                ax.axhline(k * (len(predictors) + 1) + 0.98, color=GRID, linewidth=0.8)
            for (_, predictor), y in positions.items():
                ax.text(
                    -0.08,
                    y + 0.5,
                    f"{LABELS[predictor]}  {'↓' if predictors[predictor] == 1 else '↑'}",
                    ha="right",
                    va="center",
                    color=TEXT_SECONDARY,
                    fontsize=7.5,
                )
            ax.set_xlim(0, len(columns))
            ax.set_ylim(len(TARGETS) * (len(predictors) + 1), 0)
            ax.axis("off")

            for x, (platform, compiler, decoder) in enumerate(columns):
                ax.text(
                    x + 0.5,
                    -0.3,
                    f"{platform}\n{compiler}\n{DECODERS[decoder]}",
                    ha="center",
                    va="bottom",
                    color=TEXT,
                    fontsize=8,
                    fontweight="bold",
                )
                for (target, predictor), y in positions.items():
                    row = cells.get((target, predictor, platform, compiler, decoder))
                    if row is None or row["status"] != "defined":
                        cell(ax, x, y, UNAVAILABLE, row["status"] if row else "no runs", MUTED, 6.5)
                        continue
                    estimate, low, high, sparse = (
                        float(row[value]),
                        float(row[f"{value}_lo"]),
                        float(row[f"{value}_hi"]),
                        row["sparse"] == "True",
                    )
                    if np.isnan(estimate):
                        cell(ax, x, y, UNAVAILABLE, "–", MUTED, 6.5)
                        continue
                    significant = low > neutral or high < neutral
                    cell(
                        ax,
                        x,
                        y,
                        DIVERGING(norm(estimate)),
                        f"{estimate:.2f}",
                        "black",
                        7.5,
                        bold=significant,
                        hatch=sparse,
                    )
                    if not sparse:
                        ax.text(
                            x + 0.95,
                            y + 0.85,
                            row["n_families"],
                            ha="right",
                            va="bottom",
                            color=TEXT_SECONDARY,
                            fontsize=5,
                        )

            colorbar = fig.colorbar(
                ScalarMappable(norm, DIVERGING), ax=ax, orientation="horizontal", fraction=0.012, pad=0.01, aspect=50
            )
            colorbar.outline.set_visible(False)
            colorbar.ax.tick_params(colors=MUTED, labelcolor=TEXT_SECONDARY, labelsize=7)
            colorbar.set_label(label, color=TEXT_SECONDARY, fontsize=7.5)
            # two note blocks side by side below the color bar and its label, centered around it with a gap of 30 points (offsets in points)
            for block, dx, ha in zip(notes, (-15, 15), ("right", "left")):
                colorbar.ax.annotate(
                    "\n".join(block),
                    xy=(0.5, 0),
                    xycoords="axes fraction",
                    xytext=(dx, -42),
                    textcoords="offset points",
                    ha=ha,
                    va="top",
                    multialignment="left",
                    color=MUTED,
                    fontsize=7,
                    family="monospace",
                )
            # title and subtitle centered on the saved (cropped) png, i.e. on everything drawn so far (offsets in points above the column headers)
            bbox = fig.get_tightbbox(fig.canvas.get_renderer())
            position = ax.get_position()  # in figure fraction (not affected by the tight cropping when saving)
            center = ((bbox.x0 + bbox.x1) / 2 / fig.get_figwidth() - position.x0) / position.width
            ax.annotate(
                f"End-to-end validation of the proxy score: {name}, {title}",
                xy=(center, 1),
                xycoords="axes fraction",
                xytext=(0, 72),
                textcoords="offset points",
                ha="center",
                va="bottom",
                color=TEXT,
                fontsize=12,
                fontweight="bold",
            )
            ax.annotate(
                subtitle,
                xy=(center, 1),
                xycoords="axes fraction",
                xytext=(0, 50),
                textcoords="offset points",
                ha="center",
                va="bottom",
                color=TEXT,
                fontsize=9,
                fontweight="bold",
            )
            save(fig, str(out_dir / f"{name}_{design}.png"))

        # two-axis comparison per platform (its compilers and decoders together): concordance of each predictor on the efficiency axis (x) vs. on the
        # robustness axis (y), every setup (hardware config, compiler, decoder) faint, the median large. Top right = right order on both axes
        platforms = list(dict.fromkeys(platform for platform, _ in COLUMNS))
        fig, axes = plt.subplots(
            1, len(platforms), figsize=(5.2 * len(platforms), 5.6), facecolor=SURFACE, sharex=True, sharey=True
        )
        boxes = []
        for ax, platform in zip(axes, platforms):
            # key numbers per platform: medians (large markers) and share of setups better than random on both axes, one row per predictor in its color
            n_setups = sum(
                1
                for (target, p, pl, *_) in setups[design]
                if target == "efficiency" and p == "score" and pl == platform
            )
            n_pairs = sum(
                int(r["n_pairs"])
                for (target, p, pl, *_), r in setups[design].items()
                if target == "efficiency" and p == "score" and pl == platform
            )
            info = [
                (f"{n_setups} setups, {n_pairs:,} circuit pairs", TEXT),
                (f"{'':<22}{'median C':^16}{'C > 0.5 on':>12}", TEXT_SECONDARY),
                (f"{'':<22}{'effic.':>7}{'robust.':>9}{'both axes':>12}", TEXT_SECONDARY),
            ]
            ax.axhline(0.5, color=MUTED, linewidth=0.8, linestyle="--", zorder=1)
            ax.axvline(0.5, color=MUTED, linewidth=0.8, linestyle="--", zorder=1)
            for i, predictor in enumerate(COLORS):
                marker = "o" if predictor in SCORE_ALPHAS else "s"
                points = np.array(
                    [
                        (float(x["C"]), float(y["C"]))
                        for (target, p, pl, config, compiler, decoder), x in setups[design].items()
                        if target == "efficiency" and p == predictor and pl == platform
                        for y in [setups[design].get(("robustness", p, pl, config, compiler, decoder))]
                        if y is not None
                    ]
                )
                if len(points) == 0:
                    continue
                ax.scatter(
                    points[:, 0],
                    points[:, 1],
                    marker=marker,
                    color=COLORS[predictor],
                    s=14,
                    alpha=0.3,
                    linewidth=0,
                    zorder=2,
                    clip_on=False,
                )
                ax.plot(
                    *np.median(points, axis=0),
                    marker,
                    color=COLORS[predictor],
                    markersize=13 - 1.5 * i,
                    alpha=0.9,
                    clip_on=False,
                    markeredgecolor=SURFACE,
                    markeredgewidth=0.8,
                    zorder=5 + i,
                )  # shrinking and stacked, coinciding medians stay visible
                both = np.mean((points[:, 0] > 0.5) & (points[:, 1] > 0.5))
                info.append(
                    (
                        f"{LABELS[predictor]:<22}{np.median(points[:, 0]):>7.2f}{np.median(points[:, 1]):>9.2f}{both:>12.0%}",
                        COLORS[predictor],
                    )
                )
            boxes.append((ax, info))
            ax.set_title(
                {"TI": "Trapped ions", "NA": "Neutral atoms", "SC": "Superconducting qubits"}[platform],
                color=TEXT,
                fontsize=10,
                fontweight="bold",
                pad=8,
            )
            ax.plot(
                1, 1, "s", color=REFERENCE, markersize=9, clip_on=False, zorder=20
            )  # target corner: right order on both axes
            ax.set_facecolor(SURFACE)
            ax.grid(color=GRID, linewidth=0.8, zorder=0)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_xlabel("concordance C on the efficiency axis", color=TEXT_SECONDARY, fontsize=9)
            ax.tick_params(colors=MUTED, labelcolor=TEXT_SECONDARY, labelsize=8)
            for spine in ax.spines.values():
                spine.set_color(GRID)
        axes[0].set_ylabel("concordance C on the robustness axis", color=TEXT_SECONDARY, fontsize=9)
        fig.suptitle(
            f"Concordance of real costs and predictions on robustness vs. efficiency, {title}",
            color=TEXT,
            fontsize=12,
            fontweight="bold",
        )
        fig.tight_layout()

        # key number boxes below the panels, legend and notes below the lowest box (placed from its measured bottom, saved with bbox_inches="tight")
        for ax, info in boxes:
            table = VPacker(
                children=[
                    TextArea(
                        line,
                        textprops=dict(
                            color=color,
                            fontsize=7.5,
                            family="monospace",
                            fontweight="bold" if color == TEXT else "normal",
                        ),
                    )
                    for line, color in info
                ],
                sep=3,
                pad=0,
                align="left",
            )
            ax.add_artist(
                AnchoredOffsetbox(
                    "upper center",
                    child=PaddedBox(
                        table, pad=6, draw_frame=True, patch_attrs=dict(facecolor=SURFACE, edgecolor=GRID, linewidth=1)
                    ),
                    bbox_to_anchor=(0.5, -0.16),
                    bbox_transform=ax.transAxes,
                    frameon=False,
                    pad=0,
                    borderpad=0,
                )
            )
        fig.canvas.draw()
        bottom = (
            min(
                fig.transFigure.inverted().transform(artist.get_window_extent().p0)[1]
                for ax in axes
                for artist in ax.artists
            )
            - 0.02
        )
        handles = [
            plt.Line2D(
                [],
                [],
                marker="o" if p in SCORE_ALPHAS else "s",
                linestyle="",
                color=COLORS[p],
                markersize=7,
                label=LABELS[p],
            )
            for p in COLORS
        ]
        legend = fig.legend(
            handles=handles,
            title="predictions:",
            alignment="left",
            loc="upper right",
            bbox_to_anchor=(0.8, bottom),
            ncol=len(handles),
            frameon=False,
            fontsize=8.5,
            labelcolor=TEXT_SECONDARY,
        )
        legend.get_title().set(color=TEXT, fontsize=8.5, fontweight="bold")
        fig.legend(
            handles=[
                plt.Line2D(
                    [], [], marker="s", linestyle="", color=REFERENCE, markersize=9, label="right order on both axes"
                )
            ],
            title=" ",
            loc="upper left",
            bbox_to_anchor=(0.82, bottom),
            frameon=False,
            fontsize=8.5,
            labelcolor=TEXT_SECONDARY,
        )
        fig.text(
            0.5,
            bottom - 0.09,
            "large: median over the setups of the platform, faint: every setup (hardware config, compiler, decoder), "
            "dashed: C = 0.5 (random order), C > 0.5 on both axes: share of setups in the upper right quadrant",
            ha="center",
            va="top",
            color=MUTED,
            fontsize=7.5,
        )
        save(fig, str(out_dir / f"two_axes_{design}.png"))
    print(f"Saved plots to {out_dir}")


def cell(
    ax, x: float, y: int, color, text: str, text_color: str, size: float, bold: bool = False, hatch: bool = False
) -> None:
    ax.add_patch(
        Rectangle(
            (x + 0.03, y + 0.06),
            0.94,
            0.88,
            facecolor=color,
            edgecolor="white" if hatch else "none",
            hatch="////" if hatch else None,
            linewidth=0,
        )
    )
    ax.text(
        x + 0.5,
        y + 0.53,
        text,
        ha="center",
        va="center",
        color=text_color,
        fontsize=size,
        fontweight="bold" if bold else "normal",
    )
