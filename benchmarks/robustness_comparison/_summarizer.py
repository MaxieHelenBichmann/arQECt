"""Summarize the agreement of the truncation methods of the DEM fault enumeration with the DEM reference per gadget, metric and decoder, and their speedups.

methods: point estimate (renormalized over the enumerated fault sets) with hard bounds (unknown outcome of the truncated fault sets), truncated after
    tail (not enumerated mass small relative to the rates), lead+1 / lead+2 (one / two weights beyond the leading failure order), conv (last weight added little to the rates)
reference: the same enumeration, only stopped by max_fault_sets (as precise as the budget allows, at least as deep as every method)
"""

import csv
from pathlib import Path

import numpy as np

from benchmarks._common_reference.decoder_preparation import _PREPARE_DECODER
from benchmarks.robustness_comparison._collector import METHODS

# compared metrics per gadget
METRICS = {
    "StatePrep": ["logical_error_rate", "rejection_rate"],
    "Encoding": ["logical_error_rate"],
    "Syndrome": ["logical_error_rate", "syndrome_error_rate"],
}


def summarize(results_dir: Path) -> None:
    """Per gadget, metric, decoder and method: deviation from the reference, share of runs inside the reference bounds, ranking, reached weight and speedup, read from the raw results."""
    runs = load(results_dir)

    summary = []
    for gadget, metrics in METRICS.items():
        for metric in metrics:
            for decoder in _PREPARE_DECODER:
                rows = [r for r in runs if r["gadget"] == gadget and r["decoder"] == decoder and all(r[f"{method}_{metric}"] != "" for method in ["ref", *METHODS])] # LER undefined if no fault set accepted
                if not rows:
                    continue
                column = lambda key: np.array([float(r[key]) for r in rows])
                reference, lo, hi = column(f"ref_{metric}"), column(f"ref_{metric}_lower"), column(f"ref_{metric}_upper")
                rank = lambda a: np.argsort(np.argsort(a))

                row = {
                    "gadget": gadget,
                    "metric": metric,
                    "decoder": decoder,
                    "n_runs": len(rows),
                    "ref_rel_bounds": np.median((hi - lo)[reference > 0] / reference[reference > 0]) if (reference > 0).any() else "", # precision of the reference: median (upper - lower bound) / reference
                }
                for method in METHODS:
                    estimate = column(f"{method}_{metric}")
                    ratio = estimate[reference > 0] / reference[reference > 0] # method / reference
                    row |= {
                        f"rel_deviation_{method}": np.median(np.abs(ratio - 1)) if len(ratio) else "", # median |method - reference| / reference
                        f"within_factor_2_{method}": np.mean((ratio >= 0.5) & (ratio <= 2)) if len(ratio) else "",
                        f"inside_{method}": np.mean((estimate >= lo - 1e-12) & (estimate <= hi + 1e-12)), # method within the reference bounds, tolerance: float rounding
                        f"rank_correlation_{method}": np.corrcoef(rank(estimate), rank(reference))[0, 1] if len(rows) > 1 else "", # Spearman: same ranking of the runs?
                        f"max_weight_{method}": np.median(column(f"{method}_max_weight")),
                        f"speedup_{method}": np.median(column("ref_wall_clock_s") / column(f"{method}_wall_clock_s")), # reference time / method time per run
                    }
                summary.append(row)
                print(f"[{gadget}] {metric} ({decoder}): median deviation from reference " + ", ".join(f"{METHODS[m]} {row[f'rel_deviation_{m}']:.1%}" for m in METHODS if row[f"rel_deviation_{m}"] != "") + f" ({len(rows)} runs)")

    if not summary:
        print("No runs, nothing to summarize")
        (results_dir / "summary.csv").unlink(missing_ok=True) # stale summary would be plotted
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
