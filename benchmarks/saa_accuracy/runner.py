"""Validate the quality metrics of QEC circuits extracted via the syndrome ambiguity analysis against Monte-Carlo-Sampling (ground truth)."""

import shutil
import sys
from pathlib import Path


from src.circuits.circuit import GadgetType

from benchmarks.saa_accuracy._visualizer import visualize
from benchmarks.saa_accuracy._collector import collect
from benchmarks.saa_accuracy._summarizer import summarize

_CONFIG_DIR = Path(__file__).resolve().parents[2] / "data" / "configs"
_CIRCUIT_DIR = Path(__file__).resolve().parents[2] / "data" / "circuits"
_RESULTS_DIR = Path(__file__).resolve().parents[2] / "results" / "saa_accuracy"


def run(
    gadgets: list[GadgetType],
    max_qubits: int,
    max_shots: int,
    batch_size: int,
    max_rel_ci: float,
    max_fault_sets: int,
    clean: bool,
) -> None:

    if clean:
        for path in [
            *(_RESULTS_DIR / "raw" / gadget.lower() for gadget in gadgets),
            *([_RESULTS_DIR / "raw" / "encodingcleaninput"] if "Encoding" in gadgets else []),
            _RESULTS_DIR / "plots",
            _RESULTS_DIR / "summary.csv",
        ]:
            if path.is_dir():
                shutil.rmtree(path)
            elif path.exists():
                path.unlink()
            else:
                continue
            print(f"Deleted {path}...")

    collect(
        gadgets, _CIRCUIT_DIR, _CONFIG_DIR, _RESULTS_DIR, max_qubits, max_shots, batch_size, max_rel_ci, max_fault_sets
    )
    summarize(_RESULTS_DIR)
    visualize(_RESULTS_DIR)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Validate the quality metrics of QEC circuits.")
    parser.add_argument(
        "--gadget",
        nargs="+",
        choices=["StatePrep", "Encoding", "Syndrome"],
        default=["StatePrep", "Encoding", "Syndrome"],
        help="only run analyses of these gadgets (default: all)",
    )
    parser.add_argument(
        "--max-qubits", type=int, default=sys.maxsize, help="skip circuits with more qubits (default: no limit)"
    )
    parser.add_argument("--max-shots", type=int, default=500_000_000, help="maximum number of shots used for sampling")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1_000_000,
        help="sample in batches of this many shots until the stopping criterion (--max-rel-ci) or --max-shots is reached",
    )
    parser.add_argument(
        "--max-rel-ci",
        type=float,
        default=0.003,
        help="stop sampling once the half-width of the 95%% CI of the logical error rate is at most this fraction of the estimate",
    )
    parser.add_argument(
        "--max-fault-sets",
        type=int,
        default=50_000_000,
        help="stop increasing the weight (proxy) if the next weight extends more fault sets than this",
    )
    parser.add_argument(
        "--clean", action="store_true", help="delete all results (raw, intermediate csvs, plots) before running"
    )
    args = parser.parse_args()

    run(
        gadgets=args.gadget,
        max_qubits=args.max_qubits,
        max_shots=args.max_shots,
        batch_size=args.batch_size,
        max_rel_ci=args.max_rel_ci,
        max_fault_sets=args.max_fault_sets,
        clean=args.clean,
    )
