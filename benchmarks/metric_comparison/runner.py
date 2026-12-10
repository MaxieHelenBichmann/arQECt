"""Validate the static efficiency metrics against the runtime resource costs (not compilation costs) of actual compilations."""

import csv
import shutil
import sys
from pathlib import Path

import stim
import yaml

from src.models.hardware import PlatformTag

from benchmarks._common_reference.compilation import _RUN_COMPILER
from benchmarks._common_reference.structural_analysis import _RUN_STRUCTURAL_ANALYSIS
from benchmarks._common_reference.architecture_preparation import _PREPARE_HARDWARE
from benchmarks.metric_comparison._visualizer import visualize
from benchmarks.metric_comparison._collector import collect
from benchmarks.metric_comparison._summarizer import summarize

_CONFIG_DIR = Path(__file__).resolve().parents[2] / "data" / "configs"
_CIRCUIT_DIR = Path(__file__).resolve().parents[2] / "data" / "circuits"
_RESULTS_DIR = Path(__file__).resolve().parents[2] / "results" / "metric_comparison"


def run(platforms: list[PlatformTag], max_qubits: int, max_compile_time: float, clean: bool, reuse: bool) -> None:

    if clean:
        for path in [*(_RESULTS_DIR / "raw" / platform.lower() for platform in platforms), _RESULTS_DIR / "plots", _RESULTS_DIR / "summary.csv"]:
            if path.is_dir():
                shutil.rmtree(path)
            elif path.exists():
                path.unlink()
            else:
                continue
            print(f"Deleted {path}...")

    collect(platforms, _CIRCUIT_DIR, _CONFIG_DIR, _RESULTS_DIR, max_qubits, max_compile_time, reuse)
    summarize(_RESULTS_DIR)
    visualize(_RESULTS_DIR)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Validate the static efficiency metrics against compiled resource costs.")
    parser.add_argument("--platform", nargs="+", choices=["TI", "NA", "SC"], default=["TI", "NA", "SC"],
                        help="only run configs of these platforms (default: all)")
    parser.add_argument("--max-qubits", type=int, default=sys.maxsize, help="skip circuits with more qubits (default: no limit)")
    parser.add_argument("--max-compile-time", type=float, default=600.0, help="time limit per compilation in seconds (default: 600)")
    parser.add_argument("--clean", action="store_true",
                        help="delete all results (raw results of the run platforms, summary, plots) before running")
    parser.add_argument("--reuse", action="store_true",
                        help="only reuse compilations already measured by the model accuracy benchmark (skip all others) instead of compiling")
    args = parser.parse_args()

    run(platforms=args.platform, max_qubits=args.max_qubits, max_compile_time=args.max_compile_time, clean=args.clean, reuse=args.reuse)
