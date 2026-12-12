"""Collect analysis results (and run times) from different truncation methods and the precise reference."""

import csv
from pathlib import Path

import stim
import yaml

from src.circuits.circuit import QECCircuit, GadgetType

from benchmarks._common_reference.ft_dem_analysis import _PREPARE_DEM, _RUN_DETECTOR_ERROR_MODEL
from benchmarks._common_reference.circuit_preparation import _PREPARE_CIRCUIT
from benchmarks._common_reference.architecture_preparation import _PREPARE_HARDWARE
from benchmarks._common_reference.abstract_execution import _RUN_ABSTRACTION

METHODS = {"tail": "tail", "lead1": "lead+1", "lead2": "lead+2", "conv": "conv"}


def collect(
    gadgets: list[GadgetType],
    circuit_dir: Path,
    config_dir: Path,
    results_dir: Path,
    max_qubits: int,
    rel_ref: float,
    rel_tail: float,
    rel_conv: float,
    max_fault_sets: int,
) -> None:
    # collect different circuits (with their task group folder)
    circuits: dict[GadgetType, dict[str, tuple[Path, stim.Circuit]]] = {"StatePrep": {}, "Encoding": {}, "Syndrome": {}}
    for circuit_file in sorted(circuit_dir.glob("*/*/*.stim")):
        circuit = stim.Circuit.from_file(circuit_file)

        if circuit.num_qubits <= max_qubits:
            task = circuit_file.parent.name
            if task == "syndrome_extraction":
                gadget: GadgetType = "Syndrome"
            elif task == "encoding":
                gadget = "Encoding"
                if circuit_file.parent.parent.name in ["9-1-3", "16-1-4-bacon-shor", "49-9-4"]:  # subsystem codes
                    continue
            elif task.endswith("preparation"):
                gadget = "StatePrep"
            else:
                continue
            circuits[gadget][circuit_file.stem] = (circuit_file, circuit)
    print(f"Collected {sum(len(c) for c in circuits.values())} circuits...")

    # collect different hardware configs
    configs = []
    for config_file in sorted(config_dir.glob("*.yaml")):
        with open(config_file) as f:
            config = yaml.safe_load(f)
        configs.append(config)
    print(f"Collected {len(configs)} hardware configurations...")

    # run the analyses for each circuit
    for gadget in gadgets:
        for circuit_name, (circuit_file, circuit) in circuits[gadget].items():
            qec_circuit = _PREPARE_CIRCUIT[gadget](circuit_file, circuit)

            for config in configs:
                raw_file = results_dir / "raw" / gadget.lower() / f"{config['name']}__{circuit_name}.csv"
                if raw_file.exists():
                    print(f"[{gadget}] Skipping {circuit_name} on {config['name']}: raw result already exists")
                    continue

                abstract_hardware, _ = _PREPARE_HARDWARE[config["platform"]](
                    parameters=config["architecture"], num_qubits=circuit.num_qubits
                )
                _, _, noisy_circuit = _RUN_ABSTRACTION[config["platform"]](hardware=abstract_hardware, circuit=circuit)

                # the detector error model only depends on the noisy circuit: built once, enumerated by all truncation methods
                print(f"[{gadget}] Building detector error model of noisy {circuit_name} on {config['name']}...")
                dem = _PREPARE_DEM[gadget](circuit_data=qec_circuit, noisy_circuit=noisy_circuit)

                print(
                    f"[{gadget}] Running reference detector error model analysis of noisy {circuit_name} on {config['name']}..."
                )
                metrics = {
                    "ref": _RUN_DETECTOR_ERROR_MODEL[gadget](dem, "tail", rel_ref, max_fault_sets)
                }  # stops once certified precise (tail rule with a tiny threshold), else at the budget
                for method, truncation in METHODS.items():
                    print(
                        f"[{gadget}] Running {truncation}-truncated detector error model analysis of noisy {circuit_name} on {config['name']}..."
                    )
                    rel = {"tail": rel_tail, "conv": rel_conv}.get(
                        truncation, 0.0
                    )  # lead+1 / lead+2 no relative threshold
                    metrics[method] = _RUN_DETECTOR_ERROR_MODEL[gadget](dem, truncation, rel, max_fault_sets)

                expected_faults = sum(
                    p for p, _ in dem[0]
                )  # mean number of firing mechanisms: how fast the probability mass falls off with the weight
                save_raw_results(
                    raw_file,
                    circuit_file,
                    qec_circuit,
                    gadget,
                    config,
                    rel_ref,
                    rel_tail,
                    rel_conv,
                    max_fault_sets,
                    expected_faults,
                    metrics,
                )


def save_raw_results(
    file: Path,
    circuit_file: Path,
    circuit: QECCircuit,
    gadget: str,
    hw_config: dict,
    rel_ref: float,
    rel_tail: float,
    rel_conv: float,
    max_fault_sets: int,
    expected_faults: float,
    metrics: dict[str, dict],
) -> None:
    if not circuit.verification:  # nothing to reject: rejection rate trivially 0 for all methods, not saved
        metrics = {
            method: {k: v for k, v in m.items() if not k.startswith("rejection_rate")} for method, m in metrics.items()
        }

    row = {
        # circuit
        "circuit": circuit_file.stem,
        "code": circuit_file.parent.parent.name,
        "distance": circuit.code_distance,
        "gadget": gadget,
        "state": circuit.quantum_state,
        "ft": "_ft_preparation" in circuit_file.parent.name
        and "non_ft" not in circuit_file.parent.name,  # fault-tolerant state preparation (task folder)
        "num_qubits": circuit.circuit.num_qubits,
        "num_logical_qubits": len(circuit.logical_operators),
        "num_stabilizers": len(circuit.stabilizers),
        "num_gates": sum(
            len(op.targets_copy()) // (2 if stim.gate_data(op.name).is_two_qubit_gate else 1) for op in circuit.circuit
        ),  # 2-qubit gates count once per pair
        # hardware config
        "config": hw_config["name"],
        "platform": hw_config["platform"],
        # analyses
        "rel_ref": rel_ref,
        "rel_tail": rel_tail,
        "rel_conv": rel_conv,
        "max_fault_sets": max_fault_sets,
        "n_mechanisms": metrics["ref"]["n_mechanisms"],
        "expected_faults": expected_faults,
        **{
            f"{method}_{metric}": m.get(metric)
            for method, m in metrics.items()
            for metric in [
                "logical_error_rate",
                "logical_error_rate_lower",
                "logical_error_rate_upper",
                "rejection_rate",
                "rejection_rate_lower",
                "rejection_rate_upper",
                "syndrome_error_rate",
                "syndrome_error_rate_lower",
                "syndrome_error_rate_upper",
                "max_weight",
                "truncation_tail",
                "stop",
                "wall_clock_s",
            ]
        },
    }

    file.parent.mkdir(parents=True, exist_ok=True)
    with open(file, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
