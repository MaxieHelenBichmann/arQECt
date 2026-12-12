"""Encoder circuits.

This analysis considers noise robustness, and assumes correctness of the original circuit.
It supports encoder circuits of non-subsystem quantum error-correction codes, which map an arbitrary given logical state to the corresponding physical state.

We do not want to choose an arbitrary subset of logical states to verify whether the noisy circuit preserves its functionality, but capture
information about the whole code space. Thus, the logical qubits qL_1, ... , qL_k corresponding to the logical operators (XL_1, ZL_1), ... , (XL_k, ZL_k)
are entangled with noiseless reference qubits qR_1, ... , qR_k, constructing the fully entangled state.

The ideal observables of this state are the stabilizers on the physical-state subsystem (and identity on the reference subsystem)
and the 2k correlators with a single X (or Z) on qR_i in the reference subsystem and the corresponding logical operator XL_i (or ZL_i) on the physical qubits.
The stabilizer syndrome is decoded and the recovery operation virtually applied to the physical qubits and evaluated to find out whether
the half-noisily prepared and error-corrected state actually corresponds to the logical Bell state between the logical and reference qubits.
"""

from __future__ import annotations


import stim
import numpy as np


from collections import defaultdict

from src.analysis import MetricExtractor


class EncoderCircuitAnalyzer(MetricExtractor):
    def __init__(
        self,
        noisy_circuit: stim.Circuit,
        stabilizers: list[stim.PauliString],
        logical_operators: list[tuple[stim.PauliString, stim.PauliString]],
        max_fault_sets: int,
        logical_qubits: list[int] | None = None,
    ):
        self.noisy_circuit = noisy_circuit
        self.stabilizers = stabilizers
        self.logical_operators = logical_operators
        if logical_qubits is None or len(logical_qubits) != len(logical_operators):
            raise ValueError("An encoder circuit needs to specify one input qubit per logical qubit.")
        self.logical_qubits = logical_qubits
        self.max_fault_sets = max_fault_sets

    def analyze(self) -> dict[str, object]:
        result: dict[str, object] = {}

        reference = max(len(self.stabilizers[0]), self.noisy_circuit.num_qubits)

        experiment = stim.Circuit()
        for i, q in enumerate(self.logical_qubits):
            experiment.append("H", [reference + i])
            experiment.append("CX", [reference + i, q])

        experiment += self.noisy_circuit
        m0 = experiment.num_measurements

        targets = []
        correlators = []
        for i, (x, z) in enumerate(self.logical_operators):
            targets += [x, z]
            correlators += [
                x * stim.PauliString("_" * (reference + i) + "X"),
                z * stim.PauliString("_" * (reference + i) + "Z"),
            ]

        # add necessary measurements to verify prepared Bell state between reference and logical input qubits
        for obs in [*self.stabilizers, *correlators]:
            experiment.append("MPP", list(stim.target_combined_paulis(obs)))

        # add detectors / observables
        n_meas = experiment.num_measurements
        g = len(self.stabilizers)

        for j in range(g):  # D_0..D_(g-1) syndrome
            experiment.append("DETECTOR", [stim.target_rec(m0 + j - n_meas)])
        for k in range(len(correlators)):  # L_0..L_(2k-1) correlator operations
            experiment.append("OBSERVABLE_INCLUDE", [stim.target_rec(m0 + g + k - n_meas)], k)

        # correct noiseless original circuit: trivial syndrome & +1 correlators
        # --> detector/observable flips <--> wrong syndrome bits | wrong correlator measurement outcomes
        dem = experiment.detector_error_model(approximate_disjoint_errors=True)

        error_mechanisms = []  # (probability of mechanism, flip mask of mechanism): bit i = detector D_i, bit g + i = observable L_i --> [ correlators | syndrome ] : int
        for inst in dem.flattened():
            if inst.type == "error":
                mask = 0
                for t in inst.targets_copy():
                    if t.is_relative_detector_id():
                        mask ^= 1 << t.val
                    elif t.is_logical_observable_id():
                        mask ^= 1 << (g + t.val)
                error_mechanisms.append((inst.args_copy()[0], mask))

        # LER proxy: syndrome ambiguity analysis + lead+1 truncation of enumerated faults
        # ---> analysis on the basis of maximum-likelihood logical decoding :
        #       - group fault configs by syndrome and logical observable flip pattern (logical error class)
        #       - aggregate probability mass of each logical error class for each syndrome
        #       - assume optimal decoder, picking most probable logical error class for syndrome (-> probability of all other logicals = unavoidable logical failure mass)
        # ---> truncation: only consider fault sets S with at most max_weight fired error mechanisms
        #            ! dynamic max_weight: used to capture first-order (+1) logical errors (important if a circuit ft)
        #             probability of that exact fault set: P(S) = prod_{i not in S} (1 - p_i) * prod_{i in S} (p_i) = P(no fault at all, aka no mechanism fires) * prod_{i in S} p_i / (1 - p_i)
        no_fault = np.prod([1 - p for p, _ in error_mechanisms])
        error_mechanisms = [(p / (1 - p), mask) for p, mask in error_mechanisms]
        outcomes: defaultdict[int, defaultdict[int, float]] = defaultdict(lambda: defaultdict(float))  # syndrome -> logical class -> accumulated probability

        total, failed = 0.0, 0.0

        syndrome_mask = (1 << g) - 1

        max_weight = -1
        lead = None  # leading failure order: first weight with a logical failure

        e = len(error_mechanisms)

        # fault sets of one weight with same flip mask: (mask, index of last fired mechanism) -> accumulated probability (optim)
        layer = {(0, -1): no_fault}

        for weight in range(e + 1):
            max_weight = weight

            for (mask, _), prob in layer.items():
                total += prob

                syndrome = mask & syndrome_mask
                logical = mask >> g

                # aggregate the logical class probability
                outcomes[syndrome][logical] += prob

            # optimal logical failure mass
            failed = sum(sum(classes.values()) - max(classes.values()) for classes in outcomes.values())

            if lead is None and failed > 0:  # leading failure order
                lead = weight
            if (
                lead is not None and weight >= lead + 1
            ):  # lead+1 truncation: one weight beyond the leading failure order
                break

            # next weight: add one more fired mechanism to each fault set (last index needed to add each fault set exactly once, aka disregarding order)
            if sum(e - 1 - last for _, last in layer) > self.max_fault_sets:
                break

            next_layer: defaultdict[tuple[int, int], float] = defaultdict(float)
            for (mask, last), prob in layer.items():
                for j in range(last + 1, e):
                    odds, m = error_mechanisms[j]
                    next_layer[(mask ^ m, j)] += prob * odds
            layer = next_layer

        # not enumerated probability mass (fault sets with > max_weight faults) --> failed / successful (unknown) --> worst/best case bounds
        tail = max(0.0, 1 - total)

        result["n_mechanisms"] = len(error_mechanisms)
        result["max_weight"] = max_weight
        result["fault_distance"] = lead if lead is not None else max_weight + 1  # no failure found: at least one beyond max_weight
        result["truncation_tail"] = tail
        result["logical_error_rate"] = failed / total
        result["logical_error_rate_lower"] = failed
        result["logical_error_rate_upper"] = failed + tail  # only under assumption of ideal decoder

        return result
