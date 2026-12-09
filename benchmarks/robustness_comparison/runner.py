"""Compare the truncation methods of the fault enumeration of the Detector-Error-Model-based analysis (accuracy and run time) against a reference that enumerates as many weights as max_fault_sets allows.

Truncation methods: stop enumerating fault sets of increasing weight if the next weight extends more than max_fault_sets fault sets (last resort), or after the current weight if...
   - "tail":   ...the not enumerated probability mass (tail) is at most (rel * the smallest measured rate) (*scaling* uncertainty of the rates)
   - "lead+1": ...one weight beyond the leading failure order (first weight with all measured rates > 0)
   - "lead+2": ...two weights beyond the leading failure order
   - "conv":   ...beyond the leading failure order, and the current weight added less than (rel * each measured rate)
   - "full":   ...never (reference: as precise as the budget allows, at least as deep as every other method)
"""

import shutil
import sys
from pathlib import Path

from src.circuits.circuit import GadgetType

from benchmarks.robustness_comparison._visualizer import visualize
from benchmarks.robustness_comparison._collector import collect
from benchmarks.robustness_comparison._summarizer import summarize

_CONFIG_DIR = Path(__file__).resolve().parents[2] / "data" / "configs"
_CIRCUIT_DIR = Path(__file__).resolve().parents[2] / "data" / "circuits"
_RESULTS_DIR = Path(__file__).resolve().parents[2] / "results" / "robustness_comparison"


def run(gadgets: list[GadgetType], max_qubits: int, rel_tail: float, rel_conv: float, max_fault_sets: int, clean: bool) -> None:

    if clean:
        for path in [*(_RESULTS_DIR / "raw" / gadget.lower() for gadget in gadgets), _RESULTS_DIR / "plots", _RESULTS_DIR / "summary.csv"]:
            if path.is_dir():
                shutil.rmtree(path)
            elif path.exists():
                path.unlink()
            else:
                continue
            print(f"Deleted {path}...")

    collect(gadgets, _CIRCUIT_DIR, _CONFIG_DIR, _RESULTS_DIR, max_qubits, rel_tail, rel_conv, max_fault_sets)
    summarize(_RESULTS_DIR)
    visualize(_RESULTS_DIR)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Compare the truncation methods of the DEM fault enumeration.")
    parser.add_argument("--gadget", nargs="+", choices=["StatePrep", "Encoding", "Syndrome"], default=["StatePrep", "Encoding", "Syndrome"],
                        help="only run analyses of these gadgets (default: all)")
    parser.add_argument("--max-qubits", type=int, default=sys.maxsize, help="skip circuits with more qubits (default: no limit)")
    parser.add_argument("--rel-tail", type=float, default=1.0, help="tail method: stop once the not enumerated probability mass is at most this fraction of the smallest measured rate")
    parser.add_argument("--rel-conv", type=float, default=0.25, help="conv method: stop beyond the leading failure order once a weight adds less than this fraction to each measured rate")
    parser.add_argument("--max-fault-sets", type=int, default=50_000_000, help="stop increasing the weight (all methods, the reference only stops here) if the next weight extends more fault sets than this")
    parser.add_argument("--clean", action="store_true", help="delete all results (raw, intermediate csvs, plots) before running")
    args = parser.parse_args()

    run(gadgets=args.gadget, max_qubits=args.max_qubits, rel_tail=args.rel_tail, rel_conv=args.rel_conv, max_fault_sets=args.max_fault_sets, clean=args.clean)
