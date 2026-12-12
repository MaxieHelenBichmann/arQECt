from src.circuits.circuit import GadgetType, QECCircuit
from collections.abc import Callable
import stim
import numpy as np
import time

from benchmarks._common_reference.decoder_preparation import Decoder


def _confidence_interval(successes: int, trials: int) -> tuple[float | None, float | None]:  # 95% Wilson score CI
    z = 1.96
    if trials:
        center = (successes / trials + z**2 / (2 * trials)) / (1 + z**2 / trials)
        half = (
            z
            / (1 + z**2 / trials)
            * (successes / trials * (1 - successes / trials) / trials + z**2 / (4 * trials**2)) ** 0.5
        )
        return center - half, center + half
    return None, None


def run_mc_analysis_sp(
    circuit_data: QECCircuit,
    noisy_circuit: stim.Circuit,
    decoder: Decoder,
    max_shots: int,
    batch_size: int,
    max_rel_ci: float,
) -> dict:
    result: dict[str, object] = {}

    match circuit_data.quantum_state:
        case "0":
            target_logicals = [z for (_, z) in circuit_data.logical_operators]
        case "+":
            target_logicals = [x for (x, _) in circuit_data.logical_operators]
        case "1":
            target_logicals = [-z for (_, z) in circuit_data.logical_operators]
        case "-":
            target_logicals = [-x for (x, _) in circuit_data.logical_operators]

    start = time.perf_counter()

    # run experiment with multiple shots
    experiment = noisy_circuit.copy()
    existent_measurements = experiment.num_measurements

    for observable in [*circuit_data.stabilizers, *target_logicals]:
        experiment.append("MPP", list(stim.target_combined_paulis(observable)))

    sampler = experiment.compile_sampler()
    g = len(circuit_data.stabilizers)

    # sample in batches until the CI of the logical error rate (on accepted shots) is narrow enough relative to the estimate, or max_shots is reached
    shots, num_accepted, failures = 0, 0, 0
    while shots < max_shots:
        batch = min(batch_size, max_shots - shots)
        samples = sampler.sample(batch)
        shots += batch

        # discard results that verification does not accept (Protocol B)
        accepted_mask = np.ones(batch, dtype=bool)

        assert circuit_data.verification is not None
        for index, expected in circuit_data.verification.items():
            accepted_mask &= samples[:, index] == expected

        accepted = samples[accepted_mask]
        num_accepted += len(accepted)

        # decode and count logical failures
        syndromes = accepted[:, existent_measurements : existent_measurements + g]
        logicals = accepted[:, existent_measurements + g :]

        for syndrome, measurements in zip(syndromes, logicals, strict=True):
            correction = decoder.decode(syndrome)

            # recovery action -> logical error?
            corrected = [
                bool(m) ^ (not correction.commutes(op)) for m, op in zip(measurements, target_logicals, strict=True)
            ]
            failures += int(any(corrected))

        lower, upper = _confidence_interval(failures, num_accepted)
        if failures and lower is not None and upper is not None and (upper - lower) / 2 <= max_rel_ci * failures / num_accepted:
            break

    result["shots"] = shots

    rejected = shots - num_accepted
    result["rejection_rate"] = rejected / shots
    result["rejection_rate_ci_lower"], result["rejection_rate_ci_upper"] = _confidence_interval(rejected, shots)

    result["logical_error_rate"] = failures / num_accepted if num_accepted else None
    result["logical_error_rate_ci_lower"], result["logical_error_rate_ci_upper"] = _confidence_interval(
        failures, num_accepted
    )

    t = time.perf_counter() - start
    result["wall_clock_s"] = t

    return result


def run_mc_analysis_en(
    circuit_data: QECCircuit,
    noisy_circuit: stim.Circuit,
    decoder: Decoder,
    max_shots: int,
    batch_size: int,
    max_rel_ci: float,
) -> dict:
    result: dict[str, object] = {}

    start = time.perf_counter()

    # entangle each input qubit with a noiseless reference qubit (Bell pair)
    reference = max(
        len(circuit_data.stabilizers[0]), noisy_circuit.num_qubits
    )  # first reference qubit index, after all circuit qubits

    experiment = stim.Circuit()
    assert circuit_data.logical_qubits is not None
    for i, q in enumerate(circuit_data.logical_qubits):
        experiment.append("H", [reference + i])
        experiment.append("CX", [reference + i, q])

    # run experiment with multiple shots
    experiment += noisy_circuit
    existent_measurements = experiment.num_measurements

    targets = []
    correlators = []
    for i, (x, z) in enumerate(circuit_data.logical_operators):
        targets += [x, z]
        correlators += [
            x * stim.PauliString("_" * (reference + i) + "X"),
            z * stim.PauliString("_" * (reference + i) + "Z"),
        ]

    for observable in [*circuit_data.stabilizers, *correlators]:
        experiment.append("MPP", list(stim.target_combined_paulis(observable)))

    sampler = experiment.compile_sampler()
    g = len(circuit_data.stabilizers)

    # sample in batches until the CI of the logical error rate is narrow enough relative to the estimate, or max_shots is reached
    shots, failures = 0, 0
    while shots < max_shots:
        batch = min(batch_size, max_shots - shots)
        samples = sampler.sample(batch)
        shots += batch

        # decode and count logical failures
        syndromes = samples[:, existent_measurements : existent_measurements + g]
        logicals = samples[:, existent_measurements + g :]

        for syndrome, measurements in zip(syndromes, logicals, strict=True):
            correction = decoder.decode(syndrome)

            # recovery action -> logical error?
            corrected = [bool(m) ^ (not correction.commutes(op)) for m, op in zip(measurements, targets, strict=True)]
            failures += int(any(corrected))

        lower, upper = _confidence_interval(failures, shots)
        if failures and lower is not None and upper is not None and (upper - lower) / 2 <= max_rel_ci * failures / shots:
            break

    result["shots"] = shots
    result["logical_error_rate"] = failures / shots
    result["logical_error_rate_ci_lower"], result["logical_error_rate_ci_upper"] = _confidence_interval(failures, shots)

    t = time.perf_counter() - start
    result["wall_clock_s"] = t

    return result


def run_mc_analysis_se(
    circuit_data: QECCircuit,
    noisy_circuit: stim.Circuit,
    decoder: Decoder,
    max_shots: int,
    batch_size: int,
    max_rel_ci: float,
) -> dict:
    result: dict[str, object] = {}

    start = time.perf_counter()

    reference = max(
        len(circuit_data.stabilizers[0]), noisy_circuit.num_qubits
    )  # first reference qubit index, after all circuit qubits

    targets = []
    correlators = []
    for i, (x, z) in enumerate(circuit_data.logical_operators):
        targets += [x, z]
        correlators += [
            x * stim.PauliString("_" * (reference + i) + "X"),
            z * stim.PauliString("_" * (reference + i) + "Z"),
        ]

    observables = [*circuit_data.stabilizers, *correlators]

    # ideal input state: noiseless projection onto stabilizers + logical Bell pairs with reference qubits
    experiment = stim.Circuit()
    for observable in observables:
        experiment.append("MPP", list(stim.target_combined_paulis(observable)))
    existent_measurements = experiment.num_measurements

    # run experiment with multiple shots
    experiment += noisy_circuit
    final_measurements = experiment.num_measurements

    for observable in observables:
        experiment.append("MPP", list(stim.target_combined_paulis(observable)))

    sampler = experiment.compile_sampler()
    g = len(circuit_data.stabilizers)

    # sample in batches until the CI of the logical error rate is narrow enough relative to the estimate, or max_shots is reached
    shots, wrong, failures = 0, 0, 0
    while shots < max_shots:
        batch = min(batch_size, max_shots - shots)
        samples = sampler.sample(batch)
        shots += batch

        # compare syndrome extracted by the circuit with the initial perfect syndrome
        initial = samples[:, :existent_measurements]
        assert circuit_data.syndrome_measurements is not None
        extracted = samples[:, [existent_measurements + i for i in circuit_data.syndrome_measurements]]
        wrong += int((extracted != initial[:, :g]).any(axis=1).sum())

        # decode and count logical failures (differences between initial and final perfect measurements)
        difference = initial ^ samples[:, final_measurements:]
        syndromes = difference[:, :g]
        logicals = difference[:, g:]

        for syndrome, measurements in zip(syndromes, logicals, strict=True):
            correction = decoder.decode(syndrome)

            # recovery action -> logical error?
            corrected = [bool(m) ^ (not correction.commutes(op)) for m, op in zip(measurements, targets, strict=True)]
            failures += int(any(corrected))

        lower, upper = _confidence_interval(failures, shots)
        if failures and lower is not None and upper is not None and (upper - lower) / 2 <= max_rel_ci * failures / shots:
            break

    result["shots"] = shots
    result["syndrome_error_rate"] = wrong / shots
    result["syndrome_error_rate_ci_lower"], result["syndrome_error_rate_ci_upper"] = _confidence_interval(wrong, shots)

    result["logical_error_rate"] = failures / shots
    result["logical_error_rate_ci_lower"], result["logical_error_rate_ci_upper"] = _confidence_interval(failures, shots)

    t = time.perf_counter() - start
    result["wall_clock_s"] = t

    return result


# -------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# -------------------------------------------------------------------------------------------------------------------------------------------------------------------------

_RUN_MONTE_CARLO: dict[GadgetType, Callable[..., dict]] = {
    "StatePrep": run_mc_analysis_sp,
    "Encoding": run_mc_analysis_en,
    "Syndrome": run_mc_analysis_se,
}
