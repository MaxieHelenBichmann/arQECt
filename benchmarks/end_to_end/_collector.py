"""Collect the proxy score (abstract analysis and evaluation) and the real costs (compilation, compiled noise, monte carlo simulation with a decoder) of different circuits."""

import csv
from pathlib import Path

import stim
import yaml

from src.circuits.circuit import GadgetType
from src.models.hardware import PlatformTag

from benchmarks._common_reference.compilation import _RUN_COMPILER
from benchmarks._common_reference.circuit_preparation import _PREPARE_CIRCUIT
from benchmarks._common_reference.architecture_preparation import _PREPARE_HARDWARE
from benchmarks._common_reference.decoder_preparation import _PREPARE_DECODER
from benchmarks._common_reference.ft_mc_analysis import _RUN_MONTE_CARLO
from benchmarks._common_reference.noise_injection import build_compiled_noisy_circuit

from src.analysis.analyzer import CircuitAnalyzer, CircuitAnalysisResult
from src.evaluation.evaluator import CircuitEvaluator, ALPHA
from src.evaluation.costs import _ROBUSTNESS_EVALUATION, _cost_efficiency


def collect(
    platforms: list[PlatformTag],
    gadgets: list[GadgetType],
    circuit_dir: Path,
    config_dir: Path,
    results_dir: Path,
    max_qubits: int,
    max_compile_time: float,
    max_shots: int,
    batch_size: int,
    max_rel_ci: float,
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
        if platforms is None or config["platform"] in platforms:
            configs.append(config)
    print(f"Collected {len(configs)} hardware configurations...")

    for config in configs:
        platform = config["platform"]
        for gadget in gadgets:
            for circuit_name, (circuit_file, circuit) in circuits[gadget].items():
                # one raw result per compiler and decoder
                runs = {}
                for compiler in _RUN_COMPILER[platform]:
                    for decoder_name in _PREPARE_DECODER:
                        raw_file = (
                            results_dir
                            / "raw"
                            / platform.lower()
                            / gadget.lower()
                            / f"{config['name']}__{circuit_name}__{compiler}__{decoder_name}.csv"
                        )
                        if raw_file.exists():
                            print(
                                f"[{platform}|{gadget}] Skipping {circuit_name} on {config['name']} with {compiler} and {decoder_name}: raw result already exists"
                            )
                        else:
                            runs[(compiler, decoder_name)] = raw_file
                if not runs:
                    continue

                qec_circuit = _PREPARE_CIRCUIT[gadget](circuit_file, circuit)
                abstract_hardware, concrete_hardwares = _PREPARE_HARDWARE[platform](
                    parameters=config["architecture"], num_qubits=circuit.num_qubits
                )

                # proxy: abstract analysis and evaluation
                print(
                    f"[{platform}|{gadget}] Running abstract analysis and evaluation of {circuit_name} on {config['name']}..."
                )
                analysis: CircuitAnalysisResult = CircuitAnalyzer(abstract_hardware).analyze(qec_circuit)
                abstract = {**analysis.structural_metrics, **analysis.execution_metrics, **analysis.robustness_metrics}
                abstract["structure_cost"] = _cost_efficiency(
                    analysis.structural_metrics | analysis.execution_metrics, circuit.num_qubits
                )
                abstract["robustness_cost"] = _ROBUSTNESS_EVALUATION[gadget](analysis.robustness_metrics)
                abstract["score"] = CircuitEvaluator(abstract_hardware).evaluate(analysis)
                abstract["alpha"] = ALPHA

                # real costs:
                for compiler in _RUN_COMPILER[platform]:
                    pending = {decoder_name: raw_file for (c, decoder_name), raw_file in runs.items() if c == compiler}
                    if not pending:
                        continue
                    if compiler not in concrete_hardwares:
                        print(
                            f"Skipped {config['name']} / {circuit_name} / {compiler}: architecture not supported by {compiler}"
                        )
                        continue

                    # compilation and compiled noisy circuit (shared by all decoders)
                    print(
                        f"[{platform}|{gadget}] Running compilation of {circuit_name} on {config['name']} with {compiler}..."
                    )
                    try:
                        events, details = _RUN_COMPILER[platform][compiler](
                            hardware=concrete_hardwares[compiler], circuit=circuit, max_compile_time=max_compile_time
                        )
                        concrete_noisy_circuit, compiled_qec_circuit, in_order = build_compiled_noisy_circuit(
                            qec_circuit, abstract_hardware.noise_model, details
                        )
                    except (RuntimeError, TimeoutError) as error:
                        print(f"Skipped {config['name']} / {circuit_name} / {compiler}: {error}")
                        continue

                    compiled = {name: len(locations) for name, locations in vars(events).items()}
                    compiled.update(
                        {
                            name: sum(value.values()) if isinstance(value, dict) else value
                            for name, value in details.items()
                            if name != "trace"
                        }
                    )
                    compiled["compiled_order"] = int(in_order)
                    for tag in ["1q", "2q", "meas", "reset", "hw", "idle"]:
                        compiled[f"noise_{tag}"] = sum(
                            len(op.targets_copy()) for op in concrete_noisy_circuit if op.tag == tag
                        )

                    # monte carlo simulation of the compiled noisy circuit per decoder
                    for decoder_name, raw_file in pending.items():
                        decoder = _PREPARE_DECODER[decoder_name](
                            hardware=abstract_hardware,
                            circuit_data=compiled_qec_circuit,
                            noisy_circuit=concrete_noisy_circuit,
                        )

                        print(
                            f"[{platform}|{gadget}] Running monte carlo analysis of {circuit_name} on {config['name']} with {compiler} and {decoder_name}..."
                        )
                        mc = _RUN_MONTE_CARLO[gadget](
                            circuit_data=compiled_qec_circuit,
                            noisy_circuit=concrete_noisy_circuit,
                            decoder=decoder,
                            max_shots=max_shots,
                            batch_size=batch_size,
                            max_rel_ci=max_rel_ci,
                        )

                        metadata = {
                            "config": config["name"],
                            "platform": platform,
                            "compiler": compiler,
                            "decoder": decoder_name,
                            "gadget": gadget,
                            "circuit": circuit_name,
                            "group": circuit_file.parent.relative_to(circuit_dir).as_posix(),
                            "num_qubits": circuit.num_qubits,
                            "code_distance": qec_circuit.code_distance,
                            "N_2q": sum(
                                len(op.target_groups()) for op in circuit if stim.gate_data(op.name).is_two_qubit_gate
                            ),
                        }
                        save_raw_results(raw_file, metadata, {"abstract": abstract, "compiled": compiled, "mc": mc})


def save_raw_results(file: Path, metadata: dict, sources: dict[str, dict]) -> None:
    file.parent.mkdir(parents=True, exist_ok=True)
    with open(file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([*metadata, "source", "metric", "value"])
        for source, values in sources.items():
            for metric, value in values.items():
                writer.writerow([*metadata.values(), source, metric, "" if value is None else value])
