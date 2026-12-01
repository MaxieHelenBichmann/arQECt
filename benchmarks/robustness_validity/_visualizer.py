"""Plot the agreement of the cheap proxy quality metrics with the Monte-Carlo-Sampling-based (MC) ground truth and the Detector-Error-Model-based (DEM) reference, one directory per circuit function.

Per circuit function and metric: scatter of the proxy vs MC (with its 95% CI) and vs DEM (with its truncation bounds) per run (circuit on one hardware configuration), side by side, and the speedups.
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnchoredOffsetbox, PaddedBox, TextArea, VPacker

from benchmarks._common_reference.plotting import SURFACE, TEXT, TEXT_SECONDARY, MUTED, GRID, SERIES, REFERENCE
from benchmarks.robustness_validity._summarizer import load

BASELINE, CI_BAR = "#c3c2b7", "#8fb6e3"
FT, FT_BAR = "#2e9e5b", "#8cc29f" # fault-tolerant circuits
LABELS = {
    "StatePrep": "State preparation", "Encoding": "Encoding (noisy input)", "EncodingCleanInput": "Encoding (clean input)", "Syndrome": "Syndrome extraction",
    "logical_error_rate": "logical error rate", "rejection_rate": "rejection rate", "syndrome_error_rate": "syndrome error rate",
}


def visualize(results_dir: Path) -> None:
    if not (results_dir / "summary.csv").exists(): # no runs with proxy results yet
        return
    runs = load(results_dir)
    with (results_dir / "summary.csv").open(newline="") as f:
        summary = list(csv.DictReader(f))

    for s in summary:
        function, metric = s["function"], s["metric"]
        rows = [r for r in runs if r["function"] == function and all(r.get(f"{method}_{metric}", "") != "" for method in ["proxy", "mc", "dem"])] # LER undefined if no shot accepted, older raw results have no proxy
        column = lambda key: np.array([float(r[key]) for r in rows])
        proxy = column(f"proxy_{metric}")
        mc, mc_lo, mc_hi = column(f"mc_{metric}"), column(f"mc_{metric}_ci_lower"), column(f"mc_{metric}_ci_upper")
        dem, dem_lo, dem_hi = column(f"dem_{metric}"), column(f"dem_{metric}_lower"), column(f"dem_{metric}_upper")
        weight = column("max_weight").astype(int)
        ft = np.array([r["ft"] == "True" for r in rows])
        shots = column("mc_shots")

        out_dir = results_dir / "plots" / function.lower()
        out_dir.mkdir(parents=True, exist_ok=True)
        title = f"{LABELS[function]}: {LABELS[metric]}, proxy vs Monte Carlo (MC) and detector error model (DEM)"
        subtitle = (f"{len(rows)} runs (circuits × hardware configurations),  MC: {shots.min():,.0f}–{shots.max():,.0f} shots,  "
                    f"DEM: fault sets with up to {weight.min()}–{weight.max()} faults")
        plot_scatter(s, proxy, mc, mc_lo, mc_hi, dem, dem_lo, dem_hi, ft, metric, title, subtitle, out_dir / f"{metric}__scatter.png")
    print(f"Saved plots to {results_dir / 'plots'}")


def plot_scatter(s: dict, proxy, mc, mc_lo, mc_hi, dem, dem_lo, dem_hi, ft, metric: str, title: str, subtitle: str, file: Path) -> None:
    """Proxy (y) vs MC (ground truth, left) and vs DEM (precise reference, right) per run: on the diagonal if both agree, reference interval horizontal (MC 95% CI, DEM bounds).
    Fault-tolerant circuits green, others blue."""
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 6.6), facecolor=SURFACE, sharey=True)
    shown = proxy > 0 # proxy 0 not drawable on a log axis
    values = np.concatenate([proxy[shown], mc_hi, mc[mc > 0], dem_lo, dem_hi])
    limits = (values[values > 0].min() / 2, values.max() * 2)

    # reference 0 (MC: no sampled failure, DEM: no failing fault set enumerated) not drawable on a log axis --> drawn at the upper end of its interval
    panels = [(axes[0], mc, mc_lo, mc_hi, f"MC {LABELS[metric]} (+ 95% confidence interval)", "vs Monte Carlo (MC, ground truth)"),
              (axes[1], dem, dem_lo, dem_hi, f"DEM {LABELS[metric]} (+ bounds due to truncated fault sets)", "vs detector error model (DEM, precise reference)")]
    for ax, reference, lo, hi, x_label, panel_title in panels:
        positive = reference > 0
        x = np.where(positive, reference, hi)
        ax.plot(limits, limits, color=REFERENCE, linewidth=3, zorder=2)
        for group, color, bar_color in [(~ft & shown, SERIES, CI_BAR), (ft & shown, FT, FT_BAR)]:
            ax.errorbar(x[group], proxy[group], xerr=np.clip([np.where(positive, x - lo, 0)[group], (hi - x)[group]], 0, None), fmt="none", ecolor=bar_color, alpha=0.5, # clip float rounding
                        linewidth=1, capsize=1.5, capthick=0.8, zorder=1)
            ax.scatter(x[group & positive], proxy[group & positive], color=color, s=30, alpha=0.6, edgecolors="none", zorder=5)
            ax.scatter(x[group & ~positive], proxy[group & ~positive], facecolors="none", edgecolors=color, s=30, linewidths=1.2, alpha=0.7, zorder=5)
        ax.set_title(panel_title, color=TEXT, fontsize=10, pad=8)
        ax.set_xlabel(x_label)
        ax.set_xlim(limits)
        ax.set_ylim(limits)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_box_aspect(1)
        ax.minorticks_off()

    # legend is filled column by column: circuit groups first (below each other in the first column)
    handles = [Line2D([], [], marker="o", color=SERIES, linestyle="none")]
    labels = ["run of a non-fault-tolerant circuit" if ft.any() else "run of a circuit"]
    if ft.any():
        handles.append(Line2D([], [], marker="o", color=FT, linestyle="none"))
        labels.append("run of a fault-tolerant circuit")
    handles.append(Line2D([], [], color=REFERENCE, linewidth=3))
    labels.append("exact agreement (proxy = reference)" + (f"  ({(~shown).sum()} runs with proxy 0 not drawn)" if not shown.all() else ""))
    if (mc == 0).any() or (dem == 0).any():
        handles.append(Line2D([], [], marker="o", markerfacecolor="none", markeredgecolor=MUTED, linestyle="none"))
        labels.append("run: reference 0 --> drawn at the upper end of its interval")

    value = lambda key, fmt: format(float(s[key]), fmt) if s[key] != "" else "–"
    lines = [f"{'':<32}{'vs MC':>12}{'vs DEM':>12}"]
    for label, key, fmt, unit in [("median |proxy − ref| / ref", "rel_deviation", ".2%", ""),
                                  ("proxy within ×2 of ref", "within_factor_2", ".1%", ""),
                                  ("proxy inside MC CI / DEM bounds", "inside", ".1%", ""),
                                  ("rank correlation (Spearman)", "rank_correlation", ".3f", ""),
                                  ("speedup (median, ref / proxy time)", "speedup", ",.1f", "×")]:
        lines.append(f"{label:<32}" + "".join(f"{value(f'{key}_{method}', fmt) + unit:>12}" for method in ["mc", "dem"]))
    style(fig, axes, title, subtitle, f"proxy {LABELS[metric]}", handles, labels, "Agreement: how close is the proxy to y = x?", lines)
    fig.savefig(file, dpi=400, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.25) # higher dpi than the shared save()
    plt.close(fig)


def style(fig, axes, title: str, subtitle: str, y_label: str, handles, labels, header: str, lines: list[str]) -> None:
    """Style the axes (side by side, x labels set per axis), then put the legend and the score box (bold header) below them (like the model accuracy plots)."""
    for ax in axes:
        ax.set_facecolor(SURFACE)
        ax.grid(color=GRID, linewidth=0.8, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(BASELINE)
        ax.tick_params(colors=MUTED, labelcolor=TEXT_SECONDARY, labelsize=9)
        ax.xaxis.label.set(color=TEXT_SECONDARY, fontsize=10)
    axes[0].set_ylabel(y_label, color=TEXT_SECONDARY, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.text(0.5, 0.97, title, ha="center", va="top", color=TEXT, fontsize=12, fontweight="bold")
    fig.text(0.5, 0.93, subtitle, ha="center", va="top", color=TEXT_SECONDARY, fontsize=9)

    # everything below the axes is placed from the measured bottom of the previous block (saved with bbox_inches="tight")
    renderer = fig.canvas.get_renderer()
    to_figure = fig.transFigure.inverted()
    left = min(to_figure.transform(ax.get_tightbbox(renderer).p0)[0] for ax in axes)
    bottom = min(to_figure.transform(ax.get_tightbbox(renderer).p0)[1] for ax in axes)
    legend = fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(left, bottom - 0.01), frameon=False, fontsize=8.5, labelcolor=TEXT_SECONDARY,
                        handlelength=2.0, ncol=2, columnspacing=1.8, borderaxespad=0)
    bottom = to_figure.transform(legend.get_window_extent(renderer).p0)[1] - 0.025
    box = PaddedBox(TextArea("\n".join(lines), textprops=dict(color=TEXT_SECONDARY, fontsize=7.5, family="monospace")), pad=6, draw_frame=True,
                    patch_attrs=dict(facecolor=SURFACE, edgecolor=SERIES, linewidth=1))
    blocks = [TextArea(header, textprops=dict(color=TEXT, fontsize=9, fontweight="bold")), box]
    fig.add_artist(AnchoredOffsetbox("upper left", child=VPacker(children=blocks, sep=8, pad=0, align="left"), bbox_to_anchor=(left, bottom),
                                     bbox_transform=fig.transFigure, frameon=False, pad=0, borderpad=0))
