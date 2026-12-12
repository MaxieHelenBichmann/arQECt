from src.circuits.circuit import GadgetType, QECCircuit
from collections.abc import Callable
from collections import defaultdict
import stim

import time

import numpy as np


# -------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# prepare DEM: (probability of mechanism, flip mask of mechanism) per error mechanism + additional info
# -------------------------------------------------------------------------------------------------------------------------------------------------------------------------


def prepare_dem_sp(circuit_data: QECCircuit, noisy_circuit: stim.Circuit) -> tuple:
    match circuit_data.quantum_state:
        case "0":
            target_logicals = [z for (_, z) in circuit_data.logical_operators]
        case "+":
            target_logicals = [x for (x, _) in circuit_data.logical_operators]
        case "1":
            target_logicals = [-z for (_, z) in circuit_data.logical_operators]
        case "-":
            target_logicals = [-x for (x, _) in circuit_data.logical_operators]

    experiment = noisy_circuit.copy()
    m0 = experiment.num_measurements

    # add necessary measurements to verify prepared state
    for observable in [*circuit_data.stabilizers, *target_logicals]:
        experiment.append("MPP", list(stim.target_combined_paulis(observable)))

    # add detectors / observables
    n_meas = experiment.num_measurements
    g = len(circuit_data.stabilizers)
    assert circuit_data.verification is not None
    v = len(circuit_data.verification)

    for j in range(g):  # D_0..D_(g-1) syndrome
        experiment.append("DETECTOR", [stim.target_rec(m0 + j - n_meas)])
    for idx in circuit_data.verification:  # D_g..D_(g+v-1) post-selection
        experiment.append("DETECTOR", [stim.target_rec(idx - n_meas)])
    for k in range(len(target_logicals)):  # L_0..L_k target logical operations
        experiment.append("OBSERVABLE_INCLUDE", [stim.target_rec(m0 + g + k - n_meas)], k)

    # correct noiseless original circuit: trivial syndrome & +1 target logical operations & accepting verification
    # --> detector/observable flips <--> wrong syndrome bits | wrong logical measurement outcomes | verification rejections
    dem = experiment.detector_error_model(approximate_disjoint_errors=True)

    error_mechanisms = []  # (probability of mechanism, flip mask of mechanism): bit i = detector D_i, bit g + v + i = observable L_i
    for inst in dem.flattened():
        if inst.type == "error":
            mask = 0
            for t in inst.targets_copy():
                if t.is_relative_detector_id():
                    mask ^= 1 << t.val
                elif t.is_logical_observable_id():
                    mask ^= 1 << (g + v + t.val)
            error_mechanisms.append((inst.args_copy()[0], mask))

    return error_mechanisms, g, v, target_logicals


def prepare_dem_en(circuit_data: QECCircuit, noisy_circuit: stim.Circuit) -> tuple:
    reference = max(len(circuit_data.stabilizers[0]), noisy_circuit.num_qubits)

    experiment = stim.Circuit()
    assert circuit_data.logical_qubits is not None
    for i, q in enumerate(circuit_data.logical_qubits):
        experiment.append("H", [reference + i])
        experiment.append("CX", [reference + i, q])

    experiment += noisy_circuit
    m0 = experiment.num_measurements

    targets = []
    correlators = []
    for i, (x, z) in enumerate(circuit_data.logical_operators):
        targets += [x, z]
        correlators += [
            x * stim.PauliString("_" * (reference + i) + "X"),
            z * stim.PauliString("_" * (reference + i) + "Z"),
        ]

    # add necessary measurements to verify prepared Bell state between reference and logical input qubits
    for obs in [*circuit_data.stabilizers, *correlators]:
        experiment.append("MPP", list(stim.target_combined_paulis(obs)))

    # add detectors / observables
    n_meas = experiment.num_measurements
    g = len(circuit_data.stabilizers)

    for j in range(g):  # D_0..D_(g-1) syndrome
        experiment.append("DETECTOR", [stim.target_rec(m0 + j - n_meas)])
    for k in range(len(correlators)):  # L_0..L_(2k-1) correlator operations
        experiment.append("OBSERVABLE_INCLUDE", [stim.target_rec(m0 + g + k - n_meas)], k)

    # correct noiseless original circuit: trivial syndrome & +1 correlators
    # --> detector/observable flips <--> wrong syndrome bits | wrong correlator measurement outcomes
    dem = experiment.detector_error_model(approximate_disjoint_errors=True)

    error_mechanisms = []  # (probability of mechanism, flip mask of mechanism): bit i = detector D_i, bit g + i = observable L_i
    for inst in dem.flattened():
        if inst.type == "error":
            mask = 0
            for t in inst.targets_copy():
                if t.is_relative_detector_id():
                    mask ^= 1 << t.val
                elif t.is_logical_observable_id():
                    mask ^= 1 << (g + t.val)
            error_mechanisms.append((inst.args_copy()[0], mask))

    return error_mechanisms, g, targets


def prepare_dem_se(circuit_data: QECCircuit, noisy_circuit: stim.Circuit) -> tuple:
    reference = max(len(circuit_data.stabilizers[0]), noisy_circuit.num_qubits)

    targets = []
    correlators = []
    for i, (x, z) in enumerate(circuit_data.logical_operators):
        targets += [x, z]
        correlators += [
            x * stim.PauliString("_" * (reference + i) + "X"),
            z * stim.PauliString("_" * (reference + i) + "Z"),
        ]

    # add necessary measurements to force / prepare one arbitrary Bell state between reference and logical qubits
    observables = [*circuit_data.stabilizers, *correlators]
    experiment = stim.Circuit()
    for obs in observables:
        experiment.append("MPP", list(stim.target_combined_paulis(obs)))

    m0 = experiment.num_measurements
    experiment += noisy_circuit
    m1 = experiment.num_measurements

    # add necessary measurements to verify the preservation of the Bell state
    for observable in observables:
        experiment.append("MPP", list(stim.target_combined_paulis(observable)))

    # add detectors / observables
    n_meas = experiment.num_measurements
    g = len(circuit_data.stabilizers)

    for j in range(g):  # D_0..D_(g-1) syndrome (state preservation)
        experiment.append("DETECTOR", [stim.target_rec(j - n_meas), stim.target_rec(m1 + j - n_meas)])
    assert circuit_data.syndrome_measurements is not None
    for j, idx in enumerate(
        circuit_data.syndrome_measurements
    ):  # D_g..D_(2g-1) syndrome extraction: initial perfect vs noisily extracted stabilizer measurement
        experiment.append("DETECTOR", [stim.target_rec(j - n_meas), stim.target_rec(m0 + idx - n_meas)])
    for k in range(len(correlators)):  # L_0..L_(2k-1) correlator operations (state preservation)
        experiment.append(
            "OBSERVABLE_INCLUDE", [stim.target_rec(g + k - n_meas), stim.target_rec(m1 + g + k - n_meas)], k
        )

    # correct noiseless original circuit: unchanged stabilizers & correlators, extracted syndrome = initial syndrome
    # --> detector/observable flips <--> changed syndrome bits | wrongly extracted syndrome bits | changed correlator measurement outcomes
    dem = experiment.detector_error_model(approximate_disjoint_errors=True)

    error_mechanisms = []  # (probability of mechanism, flip mask of mechanism): bit i = detector D_i, bit 2g + i = observable L_i
    for inst in dem.flattened():
        if inst.type == "error":
            mask = 0
            for t in inst.targets_copy():
                if t.is_relative_detector_id():
                    mask ^= 1 << t.val
                elif t.is_logical_observable_id():
                    mask ^= 1 << (2 * g + t.val)
            error_mechanisms.append((inst.args_copy()[0], mask))

    return error_mechanisms, g, targets


# -------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# analyze DEM: fault enumeration + truncation
# -------------------------------------------------------------------------------------------------------------------------------------------------------------------------

# enumerate fault sets S of increasing weight (number of fired error mechanisms), each weight built from the previous one:
#   fault sets of one weight merged by (flip mask, index of last fired mechanism), the next weight only adds mechanisms with a larger index --> each fault set exactly once
#   probability of that exact fault set: P(S) = prod_{i not in S} (1 - p_i) * prod_{i in S} (p_i) = P(no fault at all, aka no mechanism fires) * prod_{i in S} p_i / (1 - p_i)
# logical failure: syndrome ambiguity analysis (as the DEM proxy in src/analysis/robustness), on the basis of maximum-likelihood logical decoding:
#   enumerated fault sets grouped by syndrome and logical class (logical observable flip pattern), an optimal decoder picks the most probable class per syndrome
#   --> failure mass = probability of all other classes: sum over the syndromes of (mass of the syndrome - mass of its most probable class)


def _truncate(truncation: str, rel: float, history: list[list[float]], tail: float) -> bool:
    lead = next((w for w, rates in enumerate(history) if min(rates) > 0), None)
    weight, rates = len(history) - 1, history[-1]
    match truncation:
        case "tail":
            return tail <= rel * min(rates)
        case "lead+1":
            return lead is not None and weight >= lead + 1
        case "lead+2":
            return lead is not None and weight >= lead + 2
        case "conv":
            return lead is not None and weight > lead and all(r - q < rel * r for r, q in zip(rates, history[-2]))
        case "full":
            return False
        case _:
            raise ValueError(f"unknown truncation {truncation}")


def run_dem_analysis_sp(dem: tuple, truncation: str, rel: float, max_fault_sets: int) -> dict:
    result: dict[str, object] = {}
    error_mechanisms, g, v, target_logicals = dem

    start = time.perf_counter()

    e = len(error_mechanisms)
    no_fault = np.prod([1 - p for p, _ in error_mechanisms])
    error_mechanisms = [(p / (1 - p), mask) for p, mask in error_mechanisms]
    outcomes: defaultdict[int, defaultdict[int, float]] = defaultdict(
        lambda: defaultdict(float)
    )  # syndrome -> logical class -> accumulated probability (accepted fault sets)
    total, accepted, failed = 0.0, 0.0, 0.0
    history = []  # measured rates (failed, rejected) per enumerated weight

    layer = {(0, -1): no_fault}
    for weight in range(e + 1):
        max_weight = weight
        for (mask, _), prob in layer.items():
            total += prob
            if (mask >> g) % (1 << v):  # rejected by the verification
                continue
            accepted += prob
            outcomes[mask % (1 << g)][mask >> (g + v)] += prob
        failed = sum(sum(classes.values()) - max(classes.values()) for classes in outcomes.values())

        history.append([failed, total - accepted] if v else [failed])
        work = sum(e - 1 - last for _, last in layer)  # fault sets extended by the next weight
        stop = (
            "rule"
            if _truncate(truncation, rel, history, 1 - total)
            else "exhausted"
            if work == 0
            else "budget"
            if work > max_fault_sets
            else None
        )
        if stop:
            break

        next_layer: defaultdict[tuple[int, int], float] = defaultdict(float)
        for (mask, last), prob in layer.items():
            for j in range(last + 1, e):
                odds, m = error_mechanisms[j]
                next_layer[(mask ^ m, j)] += prob * odds
        layer = next_layer

    # not enumerated probability mass (fault sets with > max_weight faults) --> can be accepted / rejected , failed / successful (unknown) --> worst/best case bounds
    tail = 1 - total

    result["n_mechanisms"] = e
    result["max_weight"] = max_weight
    result["truncation_tail"] = tail
    result["stop"] = (
        stop  # why the enumeration stopped: truncation rule, all fault sets enumerated, or budget (max_fault_sets)
    )
    result["rejection_rate"] = (total - accepted) / total
    result["rejection_rate_lower"] = total - accepted
    result["rejection_rate_upper"] = total - accepted + tail
    result["logical_error_rate"] = failed / accepted if accepted else None
    result["logical_error_rate_lower"] = failed / (accepted + tail) if accepted + tail else None
    result["logical_error_rate_upper"] = (failed + tail) / (accepted + tail) if accepted + tail else None

    t = time.perf_counter() - start
    result["wall_clock_s"] = t

    return result


def run_dem_analysis_en(dem: tuple, truncation: str, rel: float, max_fault_sets: int) -> dict:
    result: dict[str, object] = {}
    error_mechanisms, g, targets = dem

    start = time.perf_counter()

    e = len(error_mechanisms)
    no_fault = np.prod([1 - p for p, _ in error_mechanisms])
    error_mechanisms = [(p / (1 - p), mask) for p, mask in error_mechanisms]
    outcomes: defaultdict[int, defaultdict[int, float]] = defaultdict(lambda: defaultdict(float))  # syndrome -> logical class -> accumulated probability
    total, failed = 0.0, 0.0
    history = []  # measured rate (failed) per enumerated weight

    layer = {(0, -1): no_fault}
    for weight in range(e + 1):
        max_weight = weight
        for (mask, _), prob in layer.items():
            total += prob
            outcomes[mask % (1 << g)][mask >> g] += prob
        failed = sum(sum(classes.values()) - max(classes.values()) for classes in outcomes.values())

        history.append([failed])
        work = sum(e - 1 - last for _, last in layer)  # fault sets extended by the next weight
        stop = (
            "rule"
            if _truncate(truncation, rel, history, 1 - total)
            else "exhausted"
            if work == 0
            else "budget"
            if work > max_fault_sets
            else None
        )
        if stop:
            break

        next_layer: defaultdict[tuple[int, int], float] = defaultdict(float)
        for (mask, last), prob in layer.items():
            for j in range(last + 1, e):
                odds, m = error_mechanisms[j]
                next_layer[(mask ^ m, j)] += prob * odds
        layer = next_layer

    # not enumerated probability mass (fault sets with > max_weight faults) --> failed / successful (unknown) --> worst/best case bounds
    tail = 1 - total

    result["n_mechanisms"] = e
    result["max_weight"] = max_weight
    result["truncation_tail"] = tail
    result["stop"] = (
        stop  # why the enumeration stopped: truncation rule, all fault sets enumerated, or budget (max_fault_sets)
    )
    result["logical_error_rate"] = failed / total
    result["logical_error_rate_lower"] = failed
    result["logical_error_rate_upper"] = failed + tail

    t = time.perf_counter() - start
    result["wall_clock_s"] = t

    return result


def run_dem_analysis_se(dem: tuple, truncation: str, rel: float, max_fault_sets: int) -> dict:
    result: dict[str, object] = {}
    error_mechanisms, g, targets = dem

    start = time.perf_counter()

    e = len(error_mechanisms)
    no_fault = np.prod([1 - p for p, _ in error_mechanisms])
    error_mechanisms = [(p / (1 - p), mask) for p, mask in error_mechanisms]
    outcomes: defaultdict[int, defaultdict[int, float]] = defaultdict(lambda: defaultdict(float))  # syndrome -> logical class -> accumulated probability
    total, wrong, failed = 0.0, 0.0, 0.0
    history = []  # measured rates (failed, wrong) per enumerated weight

    layer = {(0, -1): no_fault}
    for weight in range(e + 1):
        max_weight = weight
        for (mask, _), prob in layer.items():
            total += prob
            if (mask >> g) % (1 << g):  # wrongly extracted syndrome
                wrong += prob
            outcomes[mask % (1 << g)][mask >> (2 * g)] += prob
        failed = sum(sum(classes.values()) - max(classes.values()) for classes in outcomes.values())

        history.append([failed, wrong])
        work = sum(e - 1 - last for _, last in layer)  # fault sets extended by the next weight
        stop = (
            "rule"
            if _truncate(truncation, rel, history, 1 - total)
            else "exhausted"
            if work == 0
            else "budget"
            if work > max_fault_sets
            else None
        )
        if stop:
            break

        next_layer: defaultdict[tuple[int, int], float] = defaultdict(float)
        for (mask, last), prob in layer.items():
            for j in range(last + 1, e):
                odds, m = error_mechanisms[j]
                next_layer[(mask ^ m, j)] += prob * odds
        layer = next_layer

    # not enumerated probability mass (fault sets with > max_weight faults) --> can be wrong / right , failed / successful (unknown) --> worst/best case bounds
    tail = 1 - total

    result["n_mechanisms"] = e
    result["max_weight"] = max_weight
    result["truncation_tail"] = tail
    result["stop"] = (
        stop  # why the enumeration stopped: truncation rule, all fault sets enumerated, or budget (max_fault_sets)
    )
    result["syndrome_error_rate"] = wrong / total
    result["syndrome_error_rate_lower"] = wrong
    result["syndrome_error_rate_upper"] = wrong + tail
    result["logical_error_rate"] = failed / total
    result["logical_error_rate_lower"] = failed
    result["logical_error_rate_upper"] = failed + tail

    t = time.perf_counter() - start
    result["wall_clock_s"] = t

    return result


# -------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# -------------------------------------------------------------------------------------------------------------------------------------------------------------------------

_PREPARE_DEM: dict[GadgetType, Callable[..., tuple]] = {
    "StatePrep": prepare_dem_sp,
    "Encoding": prepare_dem_en,
    "Syndrome": prepare_dem_se,
}

_RUN_DETECTOR_ERROR_MODEL: dict[GadgetType, Callable[..., dict]] = {
    "StatePrep": run_dem_analysis_sp,
    "Encoding": run_dem_analysis_en,
    "Syndrome": run_dem_analysis_se,
}
