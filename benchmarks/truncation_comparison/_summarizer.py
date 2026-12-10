"""Summarize the agreement of the truncation methods of the DEM fault enumeration with the DEM reference per gadget and metric, and their speedups."""

import csv
from pathlib import Path

import numpy as np

from benchmarks.truncation_comparison._collector import METHODS

METRICS = {
    "StatePrep": ["logical_error_rate", "rejection_rate"],
    "Encoding": ["logical_error_rate"],
    "Syndrome": ["logical_error_rate", "syndrome_error_rate"],
}


def summarize(results_dir: Path) -> None:
    runs = []
    for file in sorted((results_dir / "raw").glob("*/*.csv")):
        with file.open(newline="") as f:
            runs += list(csv.DictReader(f))
    runs = [r for r in runs if not any(r[f"ref_{metric}"] != "" and float(r[f"ref_{metric}"]) == 0 for metric in METRICS[r["gadget"]])]

    summary = []
    for gadget, metrics in METRICS.items():
        for metric in metrics:
            rows = [r for r in runs if r["gadget"] == gadget and all(r[f"{method}_{metric}"] != "" for method in ["ref", *METHODS])] # LER undefined if no fault set accepted
            if not rows:
                continue
            column = lambda key: np.array([float(r[key]) for r in rows])
            reference, lo, hi = column(f"ref_{metric}"), column(f"ref_{metric}_lower"), column(f"ref_{metric}_upper")
            rank = lambda a: np.argsort(np.argsort(a))

            row = {
                "gadget": gadget,
                "metric": metric,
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
            print(f"[{gadget}] {metric}: median deviation from reference " + ", ".join(f"{METHODS[m]} {row[f'rel_deviation_{m}']:.1%}" for m in METHODS if row[f"rel_deviation_{m}"] != "") + f" ({len(rows)} runs)")

    if not summary:
        print("No runs, nothing to summarize")
        (results_dir / "summary.csv").unlink(missing_ok=True)
        return
    with (results_dir / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)