"""Construct the noisy circuit of a compiled circuit (reference for the abstract execution) from the compiled schedule.

The compilers schedule placeholder gates (1-to-1 with the original stim operations), so the noisy circuit replays the compiler's trace
(details["trace"]) and maps each scheduled placeholder back to its original stim operation (the next pending operation of its qubits):
- the operations appear in compiled order (measurement indices of the QEC circuit are remapped accordingly),
- waiting noise is applied right before each operation, for the time the qubit waited for it in the compiled schedule,
- movement noise is applied at the exact position of each concrete move in the qubit's timeline,
- SC routing swaps are explicit: SWAP = 3 noisy CX, followed by a noiseless SWAP that restores the qubit labels (exact propagation and correlation
  of the swap noise, while the circuit keeps acting on the original (logical) qubit labels).
If the compiler reordered placeholders that commute, but whose original operations do not (TI multi_shuttler: rzz placeholders), the compiled
order is not valid for the original circuit: then the original order is kept and each qubit's noise is placed before its k-th operation,
as in the compiled schedule (no swaps supported in this case).

Noise (stochastic Pauli channels from the hardware config, non-Pauli channels Pauli-twirled):
- gates, measurements, resets: same channels as in the abstract models
- movement: hardware event channel per concrete move (TI: single-site shuttles and both ions of a physical swap, NA: atom transports)
- waiting: idle channel (e.g. thermal relaxation) for the compiler timesteps the qubit waits (idle parameters given in compiler timesteps)
"""

import dataclasses
from collections import defaultdict, deque

import stim

from src.circuits.circuit import QECCircuit
from src.models.noise.noise import NoiseModel, ErrorChannel


def build_compiled_noisy_circuit(
    qec_circuit: QECCircuit, noise_model: NoiseModel, details: dict
) -> tuple[
    stim.Circuit, QECCircuit, bool
]:  # assume circuit only has 1q / 2q gates, measurements and resets on plain qubits
    """Noisy circuit (in compiled order if valid), the QEC circuit with its measurement indices remapped to that order, and whether the compiled order is used."""
    noisy_circuit = stim.Circuit()

    def add_noise(channel: ErrorChannel, qubits: list[int], tag: str) -> None:
        if channel.gate_name not in ("I", None):
            noisy_circuit.append(stim.CircuitInstruction(channel.gate_name, qubits, channel.gate_arguments, tag=tag))

    # original operations (one per target group) and the pending operations of each qubit
    operations: list[stim.CircuitInstruction] = []
    measurement: dict[int, int] = {}  # operation -> its original measurement index
    for op in qec_circuit.circuit:
        if op.name == "QUBIT_COORDS":
            continue
        for group in op.target_groups():
            if stim.gate_data(op.name).produces_measurements:
                measurement[len(operations)] = len(measurement)
            operations.append(stim.CircuitInstruction(op.name, group, op.gate_args_copy()))
    pending: dict[int, deque[int]] = {q: deque() for q in range(qec_circuit.circuit.num_qubits)}
    for index, gate in enumerate(operations):
        for t in gate.targets_copy():
            pending[t.value].append(index)

    # map each scheduled operation to its original operation (the next pending one of its qubits), check whether the compiled order is valid
    order, in_order = [], True  # trace entries with the original operation of each "op" entry
    for kind, qubits, waits in details["trace"]:
        i = None
        if kind == "op":
            if not pending[qubits[0]]:
                raise RuntimeError(
                    f"Compiled schedule has more operations than the original circuit on qubit {qubits[0]}."
                )
            i = pending[qubits[0]][0]
            if any(not pending[q] or pending[q][0] != i for q in qubits) or len(qubits) != len(
                operations[i].targets_copy()
            ):
                in_order = False
            for q in qubits:
                pending[q].popleft()
        order.append((kind, qubits, waits, i))
    if any(pending.values()):
        raise RuntimeError("Compiled schedule misses original operations.")

    def add_operation(i: int, waits: list[int]) -> None:
        gate = operations[i]
        qubits = [t.value for t in gate.targets_copy()]
        for q, wait in zip(qubits, waits):
            if wait > 0:
                add_noise(noise_model.idle_noise(wait), [q], "idle")
        data = stim.gate_data(gate.name)
        if data.produces_measurements and noise_model.measurement_noise.gate_arguments:
            noisy_circuit.append(
                stim.CircuitInstruction(
                    gate.name, gate.targets_copy(), noise_model.measurement_noise.gate_arguments, tag="meas"
                )
            )
        else:
            noisy_circuit.append(gate)
        if data.is_two_qubit_gate:
            add_noise(noise_model.two_qubit_gate_noise, qubits, "2q")
        elif data.is_reset and not data.produces_measurements:
            add_noise(noise_model.reset_noise, qubits, "reset")
        elif not data.produces_measurements:
            add_noise(noise_model.single_qubit_gate_noise, qubits, "1q")

    remap: dict[int, int] = {}  # original measurement index -> new measurement index
    if in_order:  # replay the compiled schedule
        for kind, qubits, waits, i in order:
            if kind == "move":
                add_noise(noise_model.hardware_event_noise, qubits, "hw")
            elif kind == "swap":
                a, b = qubits
                for control, target in [(a, b), (b, a), (a, b)]:
                    noisy_circuit.append("CX", [control, target], tag="swap")
                    add_noise(noise_model.two_qubit_gate_noise, [a, b], "hw")
                noisy_circuit.append("SWAP", [a, b], tag="swap")
            else:
                assert i is not None  # set for "op" entries
                if i in measurement:
                    remap[measurement[i]] = len(remap)
                add_operation(i, [dict(zip(qubits, waits))[t.value] for t in operations[i].targets_copy()])

    else:  # original order, each qubit's moves and waits before its k-th operation (as in the compiled schedule)
        moves: defaultdict[tuple[int, int], int] = defaultdict(int)  # (qubit, k) -> moves before its k-th operation
        waited: dict[tuple[int, int], int] = {}  # (qubit, k) -> wait before its k-th operation
        done: defaultdict[int, int] = defaultdict(int)  # qubit -> scheduled operations so far
        for kind, qubits, waits, _ in order:
            if kind == "swap":
                raise RuntimeError("Compiled schedule reorders operations and has routing swaps.")
            if kind == "move":
                moves[(qubits[0], done[qubits[0]])] += 1
                continue
            for q, wait in zip(qubits, waits):
                waited[(q, done[q])] = wait
                done[q] += 1
        k: defaultdict[int, int] = defaultdict(int)  # qubit -> operations so far in the original order
        for i, gate in enumerate(operations):
            qubits = [t.value for t in gate.targets_copy()]
            for q in qubits:
                for _ in range(moves[(q, k[q])]):
                    add_noise(noise_model.hardware_event_noise, [q], "hw")
            add_operation(i, [waited[(q, k[q])] for q in qubits])
            for q in qubits:
                k[q] += 1
        for q in range(qec_circuit.circuit.num_qubits):  # moves after the last operation
            for _ in range(moves[(q, k[q])]):
                add_noise(noise_model.hardware_event_noise, [q], "hw")
        remap = {m: m for m in measurement.values()}

    compiled_qec_circuit = dataclasses.replace(
        qec_circuit,
        verification={remap[i]: v for i, v in qec_circuit.verification.items()}
        if qec_circuit.verification is not None
        else None,
        syndrome_measurements=[remap[i] for i in qec_circuit.syndrome_measurements]
        if qec_circuit.syndrome_measurements is not None
        else None,
    )
    return noisy_circuit, compiled_qec_circuit, in_order
