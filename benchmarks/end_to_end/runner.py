"""Validate the proxy score end-to-end against the real costs (robustness and efficiency) of compiled, noisy and simulated circuits."""

import shutil
import sys
from pathlib import Path


from src.models.hardware import PlatformTag
from src.circuits.circuit import GadgetType

from benchmarks.end_to_end._visualizer import visualize
from benchmarks.end_to_end._collector import collect
from benchmarks.end_to_end._summarizer import summarize

_CONFIG_DIR = Path(__file__).resolve().parents[2] / "data" / "configs"
_CIRCUIT_DIR = Path(__file__).resolve().parents[2] / "data" / "circuits"
_RESULTS_DIR = Path(__file__).resolve().parents[2] / "results" / "end_to_end"


def run(
    platforms: list[PlatformTag],
    gadgets: list[GadgetType],
    max_qubits: int,
    max_compile_time: float,
    max_shots: int,
    batch_size: int,
    max_rel_ci: float,
    clean: bool,
) -> None:

    if clean:
        for path in [
            *(_RESULTS_DIR / "raw" / platform.lower() for platform in platforms),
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
        platforms,
        gadgets,
        _CIRCUIT_DIR,
        _CONFIG_DIR,
        _RESULTS_DIR,
        max_qubits,
        max_compile_time,
        max_shots,
        batch_size,
        max_rel_ci,
    )
    summarize(_RESULTS_DIR)
    visualize(_RESULTS_DIR)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Validate the proxy score end-to-end against the real costs of compiled circuits."
    )
    parser.add_argument(
        "--platform",
        nargs="+",
        choices=["TI", "NA", "SC"],
        default=["TI", "NA", "SC"],
        help="only run configs of these platforms (default: all)",
    )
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
    parser.add_argument(
        "--max-compile-time", type=float, default=600.0, help="time limit per compilation in seconds (default: 600)"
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
        "--clean",
        action="store_true",
        help="delete all results (raw results of the run platforms, summary, plots) before running",
    )
    args = parser.parse_args()

    run(
        platforms=args.platform,
        gadgets=args.gadget,
        max_qubits=args.max_qubits,
        max_compile_time=args.max_compile_time,
        max_shots=args.max_shots,
        batch_size=args.batch_size,
        max_rel_ci=args.max_rel_ci,
        clean=args.clean,
    )
