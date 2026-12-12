"""Syndrome extraction circuits.

This analysis considers noise robustness, and assumes correctness of the original circuit.
The syndrome extraction circuits need to extract the right syndrome of the physical state by measuring the stabilizers (in an order specified by `syndrome_measurements`)
while preserving the encoded logical information.

Similar to the encoding circuit analysis, we do not want to choose an arbitrary subset of states to analyze the circuit's quality, but capture information about
all possibilities. By noiselessly measuring the required stabilizers and correlators, we project the state onto the single, fully entangled logical Bell pair
before running the noisy syndrome extraction circuit on it.

Even though this only directly tests whether a physical state belonging to the code space results in the right syndrome under this noise, it also verifies
the other direction (does a physical state not belonging to the code space result in the right syndrome?) utilizing the fact that we only introduce Pauli noise,
thus errors flip the measurements linearly.

Only code-space inputs are simulated directly, but since this analysis only supports Clifford circuits with Pauli noise, input errors and circuit faults flip the
measurement record independently (mod 2). Thus, the probability of extracting a wrong syndrome is therefore independent of the input, so the results are applicable
to input physical states outside the code space.

The noisily extracted syndrome and logical state are compared to the the results of the preceding and the subsequent round of noiseless measurements to find out
whether the noisily measured syndrome is indeed the initial perfect syndrome and whether the logical state is preserved after the syndrome extraction circuit.
"""

from __future__ import annotations


import stim
import numpy as np


from collections import defaultdict

from src.analysis import MetricExtractor


class SyndromeExtractionAnalyzer(MetricExtractor):
    def __init__(
        self,
        noisy_circuit: stim.Circuit,
        stabilizers: list[stim.PauliString],
        logical_operators: list[tuple[stim.PauliString, stim.PauliString]],
        max_fault_sets: int,
        syndrome_measurements: list[int] | None = None,
    ):
        self.noisy_circuit = noisy_circuit
        self.stabilizers = stabilizers
        self.logical_operators = logical_operators
        if syndrome_measurements is None or len(syndrome_measurements) != len(stabilizers):
            raise ValueError("A syndrome extraction circuit needs to specify one measurement per stabilizer.")
        self.syndrome_measurements = syndrome_measurements
        self.max_fault_sets = max_fault_sets

    def analyze(self) -> dict[str, object]:
        result: dict[str, object] = {}

        reference = max(len(self.stabilizers[0]), self.noisy_circuit.num_qubits)

        targets = []
        correlators = []
        for i, (x, z) in enumerate(self.logical_operators):
            targets += [x, z]
            correlators += [
                x * stim.PauliString("_" * (reference + i) + "X"),
                z * stim.PauliString("_" * (reference + i) + "Z"),
            ]

        # add necessary measurements to force / prepare one arbitrary Bell state between reference and logical qubits
        observables = [*self.stabilizers, *correlators]
        experiment = stim.Circuit()
        for obs in observables:
            experiment.append("MPP", list(stim.target_combined_paulis(obs)))

        m0 = experiment.num_measurements
        experiment += self.noisy_circuit
        m1 = experiment.num_measurements

        # add necessary measurements to verify the preservation of the Bell state
        for observable in observables:
            experiment.append("MPP", list(stim.target_combined_paulis(observable)))

        # add detectors / observables
        n_meas = experiment.num_measurements
        g = len(self.stabilizers)

        for j in range(g):  # D_0..D_(g-1) syndrome (state preservation)
            experiment.append("DETECTOR", [stim.target_rec(j - n_meas), stim.target_rec(m1 + j - n_meas)])
        for j, idx in enumerate(
            self.syndrome_measurements
        ):  # D_g..D_(2g-1) syndrome extraction: initial perfect vs noisily extracted stabilizer measurement
            experiment.append("DETECTOR", [stim.target_rec(j - n_meas), stim.target_rec(m0 + idx - n_meas)])
        for k in range(len(correlators)):  # L_0..L_(2k-1) correlator operations (state preservation)
            experiment.append(
                "OBSERVABLE_INCLUDE", [stim.target_rec(g + k - n_meas), stim.target_rec(m1 + g + k - n_meas)], k
            )

        # correct noiseless original circuit: unchanged stabilizers & correlators, extracted syndrome = initial syndrome
        # --> detector/observable flips <--> changed syndrome bits | wrongly extracted syndrome bits | changed correlator measurement outcomes
        dem = experiment.detector_error_model(approximate_disjoint_errors=True)

        error_mechanisms = []  # (probability of mechanism, flip mask of mechanism): bit i = detector D_i, bit 2g + i = observable L_i --> [ correlators | extraction | syndrome ] : int
        for inst in dem.flattened():
            if inst.type == "error":
                mask = 0
                for t in inst.targets_copy():
                    if t.is_relative_detector_id():
                        mask ^= 1 << t.val
                    elif t.is_logical_observable_id():
                        mask ^= 1 << (2 * g + t.val)
                error_mechanisms.append((inst.args_copy()[0], mask))

        # LER proxy: syndrome ambiguity analysis + lead+1 truncation of enumerated faults
        # ---> analysis on the basis of maximum-likelihood logical decoding :
        #       - group fault configs by syndrome and logical observable flip pattern (logical error class)
        #       - aggregate probability mass of each logical error class for each syndrome
        #       - assume optimal decoder, picking most probable logical error class for syndrome (-> probability of all other logicals = unavoidable logical failure mass)
        #     ( - syndrome error rate: probability mass of fault sets that flip any extracted syndrome bit (independent of a decoder) )
        # ---> truncation: only consider fault sets S with at most max_weight fired error mechanisms
        #            ! dynamic max_weight: used to capture first-order (+1) logical errors and wrongly extracted syndromes (important if a circuit ft)
        #             probability of that exact fault set: P(S) = prod_{i not in S} (1 - p_i) * prod_{i in S} (p_i) = P(no fault at all, aka no mechanism fires) * prod_{i in S} p_i / (1 - p_i)
        no_fault = np.prod([1 - p for p, _ in error_mechanisms])
        error_mechanisms = [(p / (1 - p), mask) for p, mask in error_mechanisms]
        outcomes: defaultdict[int, defaultdict[int, float]] = defaultdict(lambda: defaultdict(float))  # syndrome -> logical class -> accumulated probability

        total, wrong, failed = 0.0, 0.0, 0.0

        syndrome_mask = (1 << g) - 1
        extraction_mask = (1 << g) - 1

        max_weight = -1
        lead = None  # leading failure order: first weight with a logical failure and a wrong syndrome

        e = len(error_mechanisms)

        # fault sets of one weight, merged by their flip mask: (mask, index of last fired mechanism) -> accumulated probability
        # (the last index lets the next weight add only mechanisms with a larger index --> each fault set exactly once)
        layer = {(0, -1): no_fault}

        for weight in range(e + 1):
            max_weight = weight

            for (mask, _), prob in layer.items():
                total += prob

                # wrongly extracted syndrome
                if (mask >> g) & extraction_mask:
                    wrong += prob

                syndrome = mask & syndrome_mask
                logical = mask >> (2 * g)

                # aggregate the logical class probability
                outcomes[syndrome][logical] += prob

            # optimal logical failure mass
            failed = sum(sum(classes.values()) - max(classes.values()) for classes in outcomes.values())

            if lead is None and failed > 0 and wrong > 0:  # leading failure order (logical error and wrong syndrome)
                lead = weight
            if (
                lead is not None and weight >= lead + 1
            ):  # lead+1 truncation: one weight beyond the leading failure order
                break

            # next weight: add one more fired mechanism to each fault set (number of extended fault sets bounded by max_fault_sets)
            if sum(e - 1 - last for _, last in layer) > self.max_fault_sets:
                break

            next_layer: defaultdict[tuple[int, int], float] = defaultdict(float)
            for (mask, last), prob in layer.items():
                for j in range(last + 1, e):
                    odds, m = error_mechanisms[j]
                    next_layer[(mask ^ m, j)] += prob * odds
            layer = next_layer

        # not enumerated probability mass (fault sets with > max_weight faults) --> can be wrong / right , failed / successful (unknown) --> worst/best case bounds
        tail = max(0.0, 1 - total)

        result["n_mechanisms"] = len(error_mechanisms)
        result["max_weight"] = max_weight
        result["fault_distance"] = lead if lead is not None else max_weight + 1  # no failure found: at least one beyond max_weight
        result["truncation_tail"] = tail
        result["syndrome_error_rate"] = wrong / total
        result["syndrome_error_rate_lower"] = wrong
        result["syndrome_error_rate_upper"] = wrong + tail
        result["logical_error_rate"] = failed / total
        result["logical_error_rate_lower"] = failed
        result["logical_error_rate_upper"] = failed + tail  # only under assumption of ideal decoder

        return result
