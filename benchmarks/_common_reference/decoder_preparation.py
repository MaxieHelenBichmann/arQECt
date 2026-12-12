"""Decoder helpers that are needed for the quality analysis of the QEC circuit."""

from itertools import combinations, product

import numpy as np

from ldpc import BpOsdDecoder
from tesseract_decoder import tesseract
import stim
from typing import Protocol

from collections.abc import Callable

from src.models.hardware import HardwareModel
from src.circuits.circuit import QECCircuit


class Decoder(Protocol):
    def decode(self, syndrome: np.ndarray) -> stim.PauliString: ...


class BeliefPropOrdStat(Decoder):  # minimum-weight lookup for low-weight syndromes, BP-OSD otherwise
    def __init__(
        self,
        hardware: HardwareModel,
        stabilizers: list[stim.PauliString],
        css_max_weight: int = 3,
        joint_max_weight: int = 2,
    ) -> None:
        n = len(stabilizers[0])

        x = np.array([[s[q] in (1, 2) for q in range(n)] for s in stabilizers], dtype=np.uint8)
        z = np.array([[s[q] in (2, 3) for q in range(n)] for s in stabilizers], dtype=np.uint8)

        px, pz = hardware.noise_model.get_aggregated_probabilities()
        px, pz = max(px, 1e-6), max(pz, 1e-6)

        self.n = n
        self.is_x, self.is_z = ~z.any(axis=1), ~x.any(axis=1)  # X-type / Z-type stabilizer rows
        self.css = bool(np.all(self.is_x | self.is_z))

        if self.css:
            hz, hx = z[self.is_z], x[self.is_x]
            self.lookup_x = self._min_weight_lookup(x[self.is_z], z[self.is_z], "X", css_max_weight)
            self.lookup_z = self._min_weight_lookup(x[self.is_x], z[self.is_x], "Z", css_max_weight)
            self.decoder_x = BpOsdDecoder(
                hz,
                error_channel=[px] * n,
                bp_method="product_sum",
                max_iter=30,
                osd_method="osd_cs",
                osd_order=2,
                input_vector_type="syndrome",
            )
            self.decoder_z = BpOsdDecoder(
                hx,
                error_channel=[pz] * n,
                bp_method="product_sum",
                max_iter=30,
                osd_method="osd_cs",
                osd_order=2,
                input_vector_type="syndrome",
            )
        else:
            s = np.hstack([x, z])
            self.lookup = self._min_weight_lookup(x, z, "XYZ", joint_max_weight)
            self.decoder = BpOsdDecoder(
                s,
                error_channel=[pz] * n + [px] * n,
                bp_method="product_sum",
                max_iter=30,
                osd_method="osd_cs",
                osd_order=2,
                input_vector_type="syndrome",
            )

    def decode(self, syndrome: np.ndarray) -> stim.PauliString:  # return recovery operation
        syndrome = np.asarray(syndrome, dtype=np.uint8)

        if self.css:
            sx, sz = syndrome[self.is_z], syndrome[self.is_x]
            ex = (
                self.lookup_x[sx.tobytes()][0]
                if sx.tobytes() in self.lookup_x
                else np.asarray(self.decoder_x.decode(sx), dtype=np.uint8)
            )
            ez = (
                self.lookup_z[sz.tobytes()][1]
                if sz.tobytes() in self.lookup_z
                else np.asarray(self.decoder_z.decode(sz), dtype=np.uint8)
            )
        elif syndrome.tobytes() in self.lookup:
            ex, ez = self.lookup[syndrome.tobytes()]
        else:
            error = np.asarray(self.decoder.decode(syndrome), dtype=np.uint8)
            ez, ex = error[: self.n], error[self.n :]

        return stim.PauliString("".join("IZXY"[2 * int(x) + int(z)] for x, z in zip(ex, ez, strict=True)))

    def _min_weight_lookup(
        self, x: np.ndarray, z: np.ndarray, paulis: str, max_weight: int
    ) -> dict[bytes, tuple[np.ndarray, np.ndarray]]:
        """syndrome -> minimum-weight error (ex, ez)"""
        lookup: dict[bytes, tuple[np.ndarray, np.ndarray]] = {}
        for weight in range(max_weight + 1):
            for qubits in combinations(range(self.n), weight):  # erroneous qubits
                for errors in product(paulis, repeat=weight):  # error type per erroneous qubit
                    ex, ez = np.zeros(self.n, dtype=np.uint8), np.zeros(self.n, dtype=np.uint8)
                    for qubit, pauli in zip(qubits, errors):
                        match pauli:
                            case "X":
                                ex[qubit] = 1
                            case "Z":
                                ez[qubit] = 1
                            case "Y":
                                ex[qubit], ez[qubit] = 1, 1
                    syndrome = (z @ ex + x @ ez) % 2
                    lookup.setdefault(syndrome.astype(np.uint8).tobytes(), (ex, ez))
        return lookup


class TesseractDecoder(
    Decoder
):  # search-based decoder on the circuit-level detector error model (knows the circuit, not only the code)
    def __init__(self, dem: stim.DetectorErrorModel, partners: list[stim.PauliString]) -> None:
        self.decoder = tesseract.TesseractConfig(dem=dem).compile_decoder()
        self.num_detectors = dem.num_detectors
        self.partners = (
            partners  # partners[k]: conjugate logical operator of target logical k (anticommutes with target k only)
        )

    def decode(self, syndrome: np.ndarray) -> stim.PauliString:  # return recovery operation
        # syndrome = first detectors of the dem, all further detectors are 0 (e.g. verification detectors of accepted shots)
        detections = np.zeros(self.num_detectors, dtype=bool)
        detections[: len(syndrome)] = np.asarray(syndrome, dtype=bool)
        flips = self.decoder.decode(detections)  # predicted flip of each target logical

        # tesseract only predicts logical flips, no physical error --> logical recovery operation: anticommutes exactly with the predicted flipped target logicals
        correction = stim.PauliString(len(self.partners[0]))
        for flipped, partner in zip(flips, self.partners, strict=True):
            if flipped:
                correction *= partner
        return correction


# -------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# -------------------------------------------------------------------------------------------------------------------------------------------------------------------------


def prepare_bp_osd_decoder(hardware: HardwareModel, circuit_data: QECCircuit, noisy_circuit: stim.Circuit) -> Decoder:
    return BeliefPropOrdStat(hardware, circuit_data.stabilizers)


def prepare_tesseract_decoder(
    hardware: HardwareModel, circuit_data: QECCircuit, noisy_circuit: stim.Circuit
) -> Decoder:
    # a bit doppeltgemoppelt: same experiment as in the analysis to initialize the decoder, without this init being counted into the timer (as decoder init isnt counted in the bpodsd decoder)
    g = len(circuit_data.stabilizers)

    match circuit_data.gadget:
        case "StatePrep":
            match circuit_data.quantum_state:
                case "0":
                    targets, partners = (
                        [z for (_, z) in circuit_data.logical_operators],
                        [x for (x, _) in circuit_data.logical_operators],
                    )
                case "+":
                    targets, partners = (
                        [x for (x, _) in circuit_data.logical_operators],
                        [z for (_, z) in circuit_data.logical_operators],
                    )
                case "1":
                    targets, partners = (
                        [-z for (_, z) in circuit_data.logical_operators],
                        [x for (x, _) in circuit_data.logical_operators],
                    )
                case "-":
                    targets, partners = (
                        [-x for (x, _) in circuit_data.logical_operators],
                        [z for (_, z) in circuit_data.logical_operators],
                    )

            experiment = noisy_circuit.copy()
            m0 = experiment.num_measurements

            for observable in [*circuit_data.stabilizers, *targets]:
                experiment.append("MPP", list(stim.target_combined_paulis(observable)))

            n_meas = experiment.num_measurements
            for j in range(g):  # D_0..D_(g-1) syndrome
                experiment.append("DETECTOR", [stim.target_rec(m0 + j - n_meas)])
            assert circuit_data.verification is not None
            for idx in (
                circuit_data.verification
            ):  # D_g..D_(g+v-1) post-selection (0 for all decoded shots, they are accepted)
                experiment.append("DETECTOR", [stim.target_rec(idx - n_meas)])
            for k in range(len(targets)):  # L_0..L_k target logical operations
                experiment.append("OBSERVABLE_INCLUDE", [stim.target_rec(m0 + g + k - n_meas)], k)

        case "Encoding":
            reference = max(len(circuit_data.stabilizers[0]), noisy_circuit.num_qubits)

            experiment = stim.Circuit()
            assert circuit_data.logical_qubits is not None
            for i, q in enumerate(circuit_data.logical_qubits):
                experiment.append("H", [reference + i])
                experiment.append("CX", [reference + i, q])

            experiment += noisy_circuit
            m0 = experiment.num_measurements

            partners = []
            correlators = []
            for i, (x, z) in enumerate(circuit_data.logical_operators):
                partners += [z, x]  # targets [x, z]
                correlators += [
                    x * stim.PauliString("_" * (reference + i) + "X"),
                    z * stim.PauliString("_" * (reference + i) + "Z"),
                ]

            for observable in [*circuit_data.stabilizers, *correlators]:
                experiment.append("MPP", list(stim.target_combined_paulis(observable)))

            n_meas = experiment.num_measurements
            for j in range(g):  # D_0..D_(g-1) syndrome
                experiment.append("DETECTOR", [stim.target_rec(m0 + j - n_meas)])
            for k in range(len(correlators)):  # L_0..L_(2k-1) correlator operations
                experiment.append("OBSERVABLE_INCLUDE", [stim.target_rec(m0 + g + k - n_meas)], k)

        case "Syndrome":
            reference = max(len(circuit_data.stabilizers[0]), noisy_circuit.num_qubits)

            partners = []
            correlators = []
            for i, (x, z) in enumerate(circuit_data.logical_operators):
                partners += [z, x]  # targets [x, z]
                correlators += [
                    x * stim.PauliString("_" * (reference + i) + "X"),
                    z * stim.PauliString("_" * (reference + i) + "Z"),
                ]

            observables = [*circuit_data.stabilizers, *correlators]
            experiment = stim.Circuit()
            for observable in observables:
                experiment.append("MPP", list(stim.target_combined_paulis(observable)))

            experiment += noisy_circuit
            m1 = experiment.num_measurements

            for observable in observables:
                experiment.append("MPP", list(stim.target_combined_paulis(observable)))

            n_meas = experiment.num_measurements
            for j in range(
                g
            ):  # D_0..D_(g-1) syndrome (state preservation), the extracted syndrome is not given to the decoder (as for BP-OSD)
                experiment.append("DETECTOR", [stim.target_rec(j - n_meas), stim.target_rec(m1 + j - n_meas)])
            for k in range(len(correlators)):  # L_0..L_(2k-1) correlator operations (state preservation)
                experiment.append(
                    "OBSERVABLE_INCLUDE", [stim.target_rec(g + k - n_meas), stim.target_rec(m1 + g + k - n_meas)], k
                )

    return TesseractDecoder(experiment.detector_error_model(approximate_disjoint_errors=True), partners)


# -------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# -------------------------------------------------------------------------------------------------------------------------------------------------------------------------

_PREPARE_DECODER: dict[str, Callable[..., Decoder]] = {
    "BeliefPropOrdStat": prepare_bp_osd_decoder,
    "Tesseract": prepare_tesseract_decoder,
}
