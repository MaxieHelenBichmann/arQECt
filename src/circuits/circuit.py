"""Class grouping together relevant aspects of a quantum error-correction circuit."""

import stim
from typing import Literal
from dataclasses import dataclass

GadgetType = Literal["StatePrep", "Encoding", "Syndrome"]
QuantumState = Literal["0", "+", "1", "-"]


@dataclass
class QECCircuit:
    circuit: stim.Circuit
    gadget: GadgetType
    stabilizers: list[stim.PauliString]
    logical_operators: list[tuple[stim.PauliString, stim.PauliString]]  # (XL_i, ZL_i)
    quantum_state: QuantumState | None = None
    verification: dict[int, int] | None = None  # measurement[i] --> expected outcome (0/1)
    logical_qubits: list[int] | None = None  # logical_qubits[i] <--> logical_operators[i]
    syndrome_measurements: list[int] | None = None  # syndrome_measurements[i] <--> stabilizers[i]
    code_distance: int | None = None
