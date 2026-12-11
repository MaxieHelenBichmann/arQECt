"""Summarize the truncation methods of the DEM fault enumeration per gadget and metric.

Every enumeration (reference included) returns an estimate and certified bounds [lower, upper] around the true (fully enumerated) value.
   - actual deviation |method / reference - 1|: only meaningful if the reference is resolved (its bounds narrower than RESOLVED of its value),
     its precision limits the measured deviation --> runs with a resolved reference only (accuracy and speedup)
   - guaranteed uncertainty (upper - lower) / upper: what the method itself certifies, 100 % = nothing certified --> every run, no reference needed
   - budget share: runs in which the method stopped at the budget (max_fault_sets) instead of its own truncation rule --> every run
"""

import csv
from pathlib import Path

import numpy as np

from benchmarks.truncation_comparison._collector import METHODS

METRICS = {
    "StatePrep": ["logical_error_rate", "rejection_rate"],
    "Encoding": ["logical_error_rate"],
    "Syndrome": ["logical_error_rate", "syndrome_error_rate"],
}
RESOLVED = 1e-3 # reference resolved: (upper - lower) / upper at most this --> measured deviations accurate to about this


def summarize(results_dir: Path) -> None:
    runs = []
    for file in sorted((results_dir / "raw").glob("*/*.csv")):
        with file.open(newline="") as f:
            runs += list(csv.DictReader(f))

    summary = []
    for gadget, metrics in METRICS.items():
        for metric in metrics:
            rows = [r for r in runs if r["gadget"] == gadget and all(r[f"{method}_{metric}"] != "" for method in ["ref", *METHODS])] # LER undefined if no fault set accepted
            if not rows:
                continue
            column = lambda key, rs: np.array([float(r[key]) for r in rs])
            width = lambda method, rs: np.array([(float(r[f"{method}_{metric}_upper"]) - float(r[f"{method}_{metric}_lower"])) / float(r[f"{method}_{metric}_upper"])
                                                 if float(r[f"{method}_{metric}_upper"]) > 0 else 0.0 for r in rs]) # guaranteed uncertainty, upper = 0: exactly 0
            resolved = [r for r, w in zip(rows, width("ref", rows)) if w <= RESOLVED and float(r[f"ref_{metric}"]) > 0]
            reference = column(f"ref_{metric}", resolved)
            rank = lambda a: np.argsort(np.argsort(a))

            row = {
                "gadget": gadget,
                "metric": metric,
                "n_runs": len(rows),
                "n_resolved": len(resolved),
            }
            for method in METHODS:
                estimate = column(f"{method}_{metric}", resolved)
                ratio = estimate / reference # method / reference
                row |= {
                    f"rel_deviation_{method}": np.median(np.abs(ratio - 1)) if len(resolved) else "", # median |method - reference| / reference
                    f"within_factor_2_{method}": np.mean((ratio >= 0.5) & (ratio <= 2)) if len(resolved) else "",
                    f"covered_{method}": np.mean((reference >= column(f"{method}_{metric}_lower", resolved) - 1e-12) & (reference <= column(f"{method}_{metric}_upper", resolved) + 1e-12))
                                         if len(resolved) else "", # reference within the bounds of the method: its guarantee holds, tolerance: float rounding
                    f"rank_correlation_{method}": np.corrcoef(rank(estimate), rank(reference))[0, 1] if len(resolved) > 1 else "", # Spearman: same ranking of the runs?
                    f"speedup_{method}": np.median(column("ref_wall_clock_s", resolved) / column(f"{method}_wall_clock_s", resolved)) if len(resolved) else "", # reference time / method time per run
                    f"guaranteed_uncertainty_{method}": np.median(width(method, rows)),
                    f"budget_share_{method}": np.mean([r[f"{method}_stop"] == "budget" for r in rows]),
                    f"max_weight_{method}": np.median(column(f"{method}_max_weight", rows)),
                }
            summary.append(row)
            print(f"[{gadget}] {metric}: {len(resolved)} of {len(rows)} runs with resolved reference, median deviation "
                  + ", ".join(f"{METHODS[m]} {row[f'rel_deviation_{m}']:.1%}" for m in METHODS if row[f"rel_deviation_{m}"] != "")
                  + "; budget share " + ", ".join(f"{METHODS[m]} {row[f'budget_share_{m}']:.0%}" for m in METHODS))

    if not summary:
        print("No runs, nothing to summarize")
        (results_dir / "summary.csv").unlink(missing_ok=True)
        return
    with (results_dir / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
