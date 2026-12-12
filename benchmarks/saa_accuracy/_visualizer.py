"""Plot the agreement of the cheap proxy quality metrics with the Monte-Carlo-Sampling-based (MC) ground truth, one directory per gadget.

Per gadget and metric: scatter of the proxy vs MC (with its 95% CI) per run (circuit on one hardware configuration) and decoder (of MC), and the speedups.
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, PaddedBox, TextArea, VPacker

from benchmarks._common_reference.plotting import SURFACE, TEXT, TEXT_SECONDARY, MUTED, GRID, SERIES, REFERENCE
from benchmarks.saa_accuracy._summarizer import load
from benchmarks._common_reference.decoder_preparation import _PREPARE_DECODER

BASELINE = "#c3c2b7"
# per decoder (of MC, like the compilers in the model accuracy plots): color of runs of non-fault-tolerant and fault-tolerant circuits, marker
DECODER_COLORS = [
    (SERIES, "#13917f"),
    ("#9c2fae", "#86a01b"),
]  # BP-OSD: blue, cool teal-green / Tesseract: lilac, warm olive-green
DECODER_MARKERS = ["o", "s"]
DECODER_GLYPHS = ["●", "■"]
LABELS = {
    "StatePrep": "State preparation",
    "Encoding": "Encoding (noisy input)",
    "EncodingCleanInput": "Encoding (clean input)",
    "Syndrome": "Syndrome extraction",
    "logical_error_rate": "logical error rate",
    "rejection_rate": "rejection rate",
    "syndrome_error_rate": "syndrome error rate",
    "BeliefPropOrdStat": "BP-OSD",
    "Tesseract": "Tesseract",
}


def visualize(results_dir: Path) -> None:
    if not (results_dir / "summary.csv").exists():  # no runs with proxy results yet
        return
    runs = load(results_dir)
    with (results_dir / "summary.csv").open(newline="") as f:
        summary = list(csv.DictReader(f))

    for gadget, metric in dict.fromkeys(
        (s["gadget"], s["metric"]) for s in summary
    ):  # one plot per gadget and metric, all decoders in it
        decoders = []
        for g, decoder in enumerate(_PREPARE_DECODER):
            scores = [s for s in summary if s["gadget"] == gadget and s["metric"] == metric and s["decoder"] == decoder]
            rows = [
                r
                for r in runs
                if r["gadget"] == gadget
                and r.get("decoder", "") == decoder
                and all(r.get(f"{method}_{metric}", "") != "" for method in ["proxy", "mc"])
            ]  # LER undefined if no shot accepted, older raw results have no proxy / decoder
            if not scores or not rows:
                continue
            column = lambda key: np.array([float(r[key]) for r in rows])
            decoders.append(
                (
                    decoder,
                    g,
                    scores[0],
                    {
                        "proxy": column(f"proxy_{metric}"),
                        "mc": column(f"mc_{metric}"),
                        "mc_lo": column(f"mc_{metric}_ci_lower"),
                        "mc_hi": column(f"mc_{metric}_ci_upper"),
                        "shots": column("mc_shots"),
                        "ft": np.array([r["ft"] == "True" for r in rows]),
                    },
                )
            )

        out_dir = results_dir / "plots" / gadget.lower()
        out_dir.mkdir(parents=True, exist_ok=True)
        title = f"{LABELS[gadget]}: {LABELS[metric]}, proxy vs Monte Carlo (MC)"
        subtitle = (
            " / ".join(dict.fromkeys(str(len(d["proxy"])) for *_, d in decoders))
            + " runs (circuits × hardware configurations),  proxy: first-order truncated syndrome ambiguity"
        )
        plot_scatter(decoders, metric, title, subtitle, out_dir / f"{metric}__scatter.png")
    print(f"Saved plots to {results_dir / 'plots'}")


def plot_scatter(decoders: list, metric: str, title: str, subtitle: str, file: Path) -> None:
    """Proxy (y) vs MC (ground truth, x) per run and decoder: on the diagonal if both agree, MC 95% CI horizontal.
    Color and marker per decoder (like the compilers in the model accuracy plots), lighter / greener shade for fault-tolerant circuits."""
    fig, ax = plt.subplots(figsize=(7.6, 6.6), facecolor=SURFACE)
    axes = [ax]
    values = np.concatenate(
        [np.concatenate([d["proxy"][d["proxy"] > 0], d["mc_hi"], d["mc"][d["mc"] > 0]]) for *_, d in decoders]
    )
    limits = (values[values > 0].min() / 2, values.max() * 2)

    # MC 0 (no sampled failure) not drawable on a log axis --> drawn at the upper end of its CI
    panels = [(ax, "mc", f"MC {LABELS[metric]} (+ 95% confidence interval)", "vs Monte Carlo (MC)")]
    for ax, method, x_label, panel_title in panels:
        ax.plot(limits, limits, color=REFERENCE, linewidth=3, zorder=2)
        for _, g, _, d in decoders:
            proxy, reference, lo, hi = d["proxy"], d[method], d[f"{method}_lo"], d[f"{method}_hi"]
            shown = proxy > 0  # proxy 0 not drawable on a log axis
            positive = reference > 0
            x = np.where(positive, reference, hi)
            for group, color in [(~d["ft"] & shown, DECODER_COLORS[g][0]), (d["ft"] & shown, DECODER_COLORS[g][1])]:
                ax.errorbar(
                    x[group],
                    proxy[group],
                    xerr=np.clip([np.where(positive, x - lo, 0)[group], (hi - x)[group]], 0, None),
                    fmt="none",
                    ecolor=color,
                    alpha=0.3,  # clip float rounding
                    linewidth=1,
                    capsize=1.5,
                    capthick=0.8,
                    zorder=1,
                )
                ax.scatter(
                    x[group & positive],
                    proxy[group & positive],
                    color=color,
                    marker=DECODER_MARKERS[g],
                    s=30,
                    alpha=0.6,
                    edgecolors="none",
                    zorder=5 - g,
                )
                ax.scatter(
                    x[group & ~positive],
                    proxy[group & ~positive],
                    facecolors="none",
                    edgecolors=color,
                    marker=DECODER_MARKERS[g],
                    s=30,
                    linewidths=1.2,
                    alpha=0.7,
                    zorder=5 - g,
                )
        ax.set_title(panel_title, color=TEXT, fontsize=10, pad=8)
        ax.set_xlabel(x_label)
        ax.set_xlim(limits)
        ax.set_ylim(limits)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_box_aspect(1)
        ax.minorticks_off()

    # legend: shared entries pairwise on top, then one column per decoder (filled column by column)
    not_shown = sum(int((d["proxy"] <= 0).sum()) for *_, d in decoders)
    shared = [
        (
            Line2D([], [], color=REFERENCE, linewidth=3),
            "exact agreement (proxy = reference)"
            + (f"  ({not_shown} runs with proxy 0 not drawn)" if not_shown else ""),
        )
    ]
    columns = []
    for decoder, g, _, d in decoders:
        column = [
            (
                Line2D([], [], marker=DECODER_MARKERS[g], color=DECODER_COLORS[g][0], linestyle="none"),
                f"{LABELS[decoder]}: run of a {'non-fault-tolerant ' if d['ft'].any() else ''}circuit",
            )
        ]
        if d["ft"].any():
            column.append(
                (
                    Line2D([], [], marker=DECODER_MARKERS[g], color=DECODER_COLORS[g][1], linestyle="none"),
                    f"{LABELS[decoder]}: run of a fault-tolerant circuit",
                )
            )
        columns.append(column)
    if len(columns) == 2:
        if len(shared) % 2:  # an invisible blank entry next to an odd shared entry keeps the decoder rows aligned
            shared.append((Line2D([], [], linestyle="none"), ""))
        if len(columns[0]) != len(columns[1]):  # same for decoder columns of different length
            short = min(columns, key=len)
            short.append((Line2D([], [], linestyle="none"), ""))
        entries = shared[0::2] + columns[0] + shared[1::2] + columns[1]
    else:
        entries = shared + [entry for column in columns for entry in column]

    # one score box per decoder: its MC shots and the agreement of the proxy with MC
    boxes = []
    for decoder, g, s, d in decoders:
        value = lambda key, fmt: format(float(s[key]), fmt) if s[key] != "" else "–"
        lines = [
            f"MC:  {d['shots'].min():,.0f}"
            + (f"–{d['shots'].max():,.0f}" if d["shots"].max() > d["shots"].min() else "")
            + " shots",
            "",
            f"{'':<32}{'vs MC':>12}",
        ]
        for label, key, fmt, unit in [
            ("median |proxy − ref| / ref", "rel_deviation", ".2%", ""),
            ("proxy within ×2 of ref", "within_factor_2", ".1%", ""),
            ("proxy inside MC CI", "inside", ".1%", ""),
            ("rank correlation (Spearman)", "rank_correlation", ".3f", ""),
            ("speedup (median, ref / proxy time)", "speedup", ",.1f", "×"),
        ]:
            lines.append(f"{label:<32}" + "".join(f"{value(f'{key}_{method}', fmt) + unit:>12}" for method in ["mc"]))
        boxes.append(decoder_box(decoder, g, lines))

    style(
        fig,
        axes,
        title,
        subtitle,
        f"proxy {LABELS[metric]}",
        [h for h, _ in entries],
        [label for _, label in entries],
        "Agreement: how close is the proxy to y = x?",
        boxes,
    )
    fig.savefig(
        file, dpi=400, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.25
    )  # higher dpi than the shared save()
    plt.close(fig)


def decoder_box(decoder: str, g: int, lines: list[str]) -> PaddedBox:
    """A framed score box of one decoder: its marker and name, then monospaced lines (like the compiler boxes of the model accuracy plots)."""
    title = TextArea(
        f"{DECODER_GLYPHS[g]} {LABELS[decoder]}",
        textprops=dict(color=DECODER_COLORS[g][0], fontsize=9.5, fontweight="bold"),
    )
    body = TextArea("\n".join(lines), textprops=dict(color=TEXT_SECONDARY, fontsize=7.5, family="monospace"))
    return PaddedBox(
        VPacker(children=[title, body], sep=4, pad=0, align="left"),
        pad=6,
        draw_frame=True,
        patch_attrs=dict(facecolor=SURFACE, edgecolor=DECODER_COLORS[g][0], linewidth=1),
    )


def style(fig, axes, title: str, subtitle: str, y_label: str, handles, labels, header: str, boxes: list) -> None:
    """Style the axes (side by side, x labels set per axis), then put the legend and the score boxes (bold header, boxes side by side) below them (like the model accuracy plots)."""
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
    legend = fig.legend(
        handles,
        labels,
        loc="upper left",
        bbox_to_anchor=(left, bottom - 0.01),
        frameon=False,
        fontsize=8.5,
        labelcolor=TEXT_SECONDARY,
        handlelength=2.0,
        ncol=2,
        columnspacing=1.8,
        borderaxespad=0,
    )
    bottom = to_figure.transform(legend.get_window_extent(renderer).p0)[1] - 0.025
    blocks = [
        TextArea(header, textprops=dict(color=TEXT, fontsize=9, fontweight="bold")),
        HPacker(children=boxes, sep=10, pad=0, align="top"),
    ]
    fig.add_artist(
        AnchoredOffsetbox(
            "upper left",
            child=VPacker(children=blocks, sep=8, pad=0, align="left"),
            bbox_to_anchor=(left, bottom),
            bbox_transform=fig.transFigure,
            frameon=False,
            pad=0,
            borderpad=0,
        )
    )
