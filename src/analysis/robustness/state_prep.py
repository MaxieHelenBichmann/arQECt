"""State preparation circuits.

This analysis considers noise robustness, and assumes correctness of the original circuit.
The supported state preparation circuits prepare a concretely fixed logical state and can be structured after the following protocols:

A) Normal state preparation (probably "non-fault tolerant state preparation")
    - simple state preparation circuit without any additional verification or correction circuits
    - resulting output state is intended to be the targeted state (no rejection of shots)

B) Verification-based state preparation ("Non-deterministic fault-tolerant state preparation")
    - simple state preparation + subsequent verification circuit
    - verification circuit can either accept (no detected error) or reject (detected error) the prepared state
    - if state rejected, start all over
    - resulting output state is not necessarily intended to be the targeted state (rejection of shots)

C) Correction-based state preparation ("Deterministic fault-tolerant state preparation")
    - simple state preparation + subsequent verification circuit + subsequent correction circuit(s)
    - verification circuit can either accept (no detected error) or reject (detected error) the prepared state
    - if state rejected, correction circuit applies recovery operation based on the verification result
    - resulting output state is intended to be the targeted state (no rejection of shots)

For a non-deterministic state preparation, certain shots (the ones which the verifier rejects, as specified via `accept_if`) are discarded.

After running the state preparation circuit and obtaining a targeted state, the code's stabilizers and targeted logical operators
are measured as observables, the stabilizer syndrome is decoded and the recovery operation virtually applied and evaluated to find out whether
the noisily prepared and error-corrected state actually corresponds to the right logical state.
"""

# ATTENTION: QECirc circuits dont have correction part of their downloadable det-ft-state-prep circuits
# (it requires "classical" branches that, when implemented as a larger circuits with more controlled operations, arent really realistic and add more gates and noise than they really would - so they might be slightly pessimistic...
# also, those classically controlled operations rely on classical AND logic, which stim doesnt support)
# so for now I decided to interpret those circuits as their verification-variant, aka as adapting protocol B as well (not perfect but it is how it is)

from __future__ import annotations



import stim
import numpy as np


from collections import defaultdict

from src.analysis import MetricExtractor
from src.circuits.circuit import QuantumState


class StatePreparationCircuitAnalyzer(MetricExtractor):
    def __init__(
        self,
        noisy_circuit: stim.Circuit,
        stabilizers: list[stim.PauliString],
        logical_operators: list[tuple[stim.PauliString, stim.PauliString]],
        max_fault_sets: int,
        accept_if: dict[int, int] | None = None,
        state: QuantumState | None = None,
    ):
        self.noisy_circuit = noisy_circuit
        self.stabilizers = stabilizers
        match state:
            case "0":
                self.target_logicals = [z for (_, z) in logical_operators]
            case "+":
                self.target_logicals = [x for (x, _) in logical_operators]
            case "1":
                self.target_logicals = [-z for (_, z) in logical_operators]
            case "-":
                self.target_logicals = [-x for (x, _) in logical_operators]
            case _:
                raise ValueError("A state preparation circuit needs to specify which logical state it prepares.")
        self.max_fault_sets = max_fault_sets
        self.accept_if = {} if accept_if is None else accept_if

    def analyze(self) -> dict[str, object]:
        result: dict[str, object] = {}

        experiment = self.noisy_circuit.copy()
        m0 = experiment.num_measurements

        # add necessary measurements to verify prepared state
        for observable in [*self.stabilizers, *self.target_logicals]:
            experiment.append("MPP", list(stim.target_combined_paulis(observable)))

        # add detectors / observables
        n_meas = experiment.num_measurements
        g = len(self.stabilizers)
        v = len(self.accept_if)

        for j in range(g):  # D_0..D_(g-1) syndrome
            experiment.append("DETECTOR", [stim.target_rec(m0 + j - n_meas)])
        for idx in self.accept_if:  # D_g..D_(g+v-1) post-selection
            experiment.append("DETECTOR", [stim.target_rec(idx - n_meas)])
        for k in range(len(self.target_logicals)):  # L_0..L_k target logical operations
            experiment.append("OBSERVABLE_INCLUDE", [stim.target_rec(m0 + g + k - n_meas)], k)

        # correct noiseless original circuit: trivial syndrome & +1 target logical operations & accepting verification
        # --> detector/observable flips <--> wrong syndrome bits | wrong logical measurement outcomes | verification rejections
        dem = experiment.detector_error_model(approximate_disjoint_errors=True)

        error_mechanisms = []  # (probability of mechanism, flip mask of mechanism): bit i = detector D_i, bit g + v + i = observable L_i --> [ logicals | verification | syndrome ] : int
        for inst in dem.flattened():
            if inst.type == "error":
                mask = 0
                for t in inst.targets_copy():
                    if t.is_relative_detector_id():
                        mask ^= 1 << t.val
                    elif t.is_logical_observable_id():
                        mask ^= 1 << (g + v + t.val)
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

        total, accepted, failed = 0.0, 0.0, 0.0

        syndrome_mask = (1 << g) - 1
        verification_mask = (1 << v) - 1

        max_weight = -1
        lead = None  # leading failure order: first weight with a logical failure (and a rejection, if verified)

        e = len(error_mechanisms)

        # fault sets of one weight, merged by their flip mask: (mask, index of last fired mechanism) -> accumulated probability
        # (the last index lets the next weight add only mechanisms with a larger index --> each fault set exactly once)
        layer = {(0, -1): no_fault}

        for weight in range(e + 1):
            max_weight = weight

            for (mask, _), prob in layer.items():
                total += prob

                # discard rejected configurations
                if (mask >> g) & verification_mask:
                    continue

                accepted += prob

                syndrome = mask & syndrome_mask
                logical = mask >> (g + v)

                # aggregate the logical class probability
                outcomes[syndrome][logical] += prob

            # optimal logical failure mass
            failed = sum(sum(classes.values()) - max(classes.values()) for classes in outcomes.values())

            if (
                lead is None and failed > 0 and (total > accepted or not v)
            ):  # leading failure order (logical error and rejection, if verified)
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

        # not enumerated probability mass (fault sets with > max_weight faults) --> can be accepted / rejected , failed / successful (unknown) --> worst/best case bounds
        tail = max(0.0, 1 - total)

        result["n_mechanisms"] = len(error_mechanisms)
        result["max_weight"] = max_weight
        result["fault_distance"] = lead if lead is not None else max_weight + 1  # no failure found: at least one beyond max_weight
        result["truncation_tail"] = tail
        result["rejection_rate"] = (total - accepted) / total
        result["rejection_rate_lower"] = total - accepted
        result["rejection_rate_upper"] = total - accepted + tail
        result["logical_error_rate"] = failed / accepted if accepted else None
        result["logical_error_rate_lower"] = failed / (accepted + tail) if accepted + tail else None
        result["logical_error_rate_upper"] = (
            (failed + tail) / (accepted + tail) if accepted + tail else None
        )  # only under assumption of ideal decoder

        return result
