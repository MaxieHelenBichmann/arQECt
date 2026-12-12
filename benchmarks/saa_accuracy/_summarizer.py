"""Summarize the agreement of the cheap proxy quality metrics with the Monte-Carlo-Sampling-based (MC) ground truth per gadget and decoder (of MC).

proxy: computationally cheap point estimate
MC (ground truth): point estimate with a statistical 95% Wilson score confidence interval
"""

import csv
from pathlib import Path

import numpy as np

from benchmarks._common_reference.decoder_preparation import _PREPARE_DECODER

# compared metrics per gadget
METRICS = {
    "StatePrep": ["logical_error_rate", "rejection_rate"],
    "Encoding": ["logical_error_rate"],
    "EncodingCleanInput": ["logical_error_rate"],
    "Syndrome": ["logical_error_rate", "syndrome_error_rate"],
}

# reference methods the proxy is compared against: (column prefix, suffixes of its interval)
REFERENCES = [("mc", "ci_lower", "ci_upper")]


def summarize(results_dir: Path) -> None:
    """Per gadget, metric, decoder (of MC) and reference (MC): deviation of the proxy, share of runs inside the reference interval, ranking and speedup, read from the raw results."""
    runs = load(results_dir)

    summary = []
    for gadget, metrics in METRICS.items():
        for metric in metrics:
            for decoder in _PREPARE_DECODER:
                rows = [
                    r
                    for r in runs
                    if r["gadget"] == gadget
                    and r.get("decoder", "") == decoder
                    and all(r.get(f"{method}_{metric}", "") != "" for method in ["proxy", "mc"])
                ]  # LER undefined if no shot accepted, older raw results have no proxy / decoder
                if not rows:
                    continue
                column = lambda key: np.array([float(r[key]) for r in rows])
                proxy = column(f"proxy_{metric}")
                rank = lambda a: np.argsort(np.argsort(a))

                row = {
                    "gadget": gadget,
                    "metric": metric,
                    "decoder": decoder,  # decoder of MC (the proxy assumes an ideal decoder)
                    "n_runs": len(rows),
                    "n_mc_zero": int(
                        (column(f"mc_{metric}") == 0).sum()
                    ),  # no failure sampled --> MC only gives an upper bound
                }
                for method, lower, upper in REFERENCES:
                    reference, lo, hi = (
                        column(f"{method}_{metric}"),
                        column(f"{method}_{metric}_{lower}"),
                        column(f"{method}_{metric}_{upper}"),
                    )
                    ratio = proxy[reference > 0] / reference[reference > 0]  # proxy / reference
                    timed = [
                        r
                        for r in rows
                        if r.get(f"{method}_wall_clock_s", "") != "" and r.get("proxy_wall_clock_s", "") != ""
                    ]  # older raw results have no times
                    speedup = np.array(
                        [float(r[f"{method}_wall_clock_s"]) / float(r["proxy_wall_clock_s"]) for r in timed]
                    )
                    row |= {
                        f"rel_deviation_{method}": np.median(np.abs(ratio - 1))
                        if len(ratio)
                        else "",  # median |proxy - reference| / reference
                        f"within_factor_2_{method}": np.mean((ratio >= 0.5) & (ratio <= 2)) if len(ratio) else "",
                        f"inside_{method}": np.mean(
                            (proxy >= lo - 1e-12) & (proxy <= hi + 1e-12)
                        ),  # proxy within MC CI, tolerance: float rounding
                        f"rank_correlation_{method}": np.corrcoef(rank(proxy), rank(reference))[0, 1]
                        if len(rows) > 1
                        else "",  # Spearman: same ranking of the runs?
                        f"speedup_{method}": np.median(speedup)
                        if len(speedup)
                        else "",  # reference time / proxy time per run
                    }
                summary.append(row)
                print(
                    f"[{gadget}] {metric} ({decoder}): proxy inside MC CI for {row['inside_mc']:.0%} of {len(rows)} runs"
                )

    if not summary:
        print("No runs with proxy results (older raw results), nothing to summarize")
        (results_dir / "summary.csv").unlink(missing_ok=True)  # stale summary of older raw results would be plotted
        return
    with (results_dir / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


def load(results_dir: Path) -> list[dict]:
    """All raw results (one row per circuit, hardware configuration and decoder), values as strings ("" if not available)."""
    runs = []
    for file in sorted((results_dir / "raw").glob("*/*.csv")):
        with file.open(newline="") as f:
            runs += list(csv.DictReader(f))
    return runs
