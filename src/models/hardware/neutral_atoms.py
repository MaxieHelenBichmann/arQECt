"""Class for modeling neutral atom quantum computers, namely a zoned architecture.

The focus of this model lies on the zones - namely the storage, entanglement, and readout zone - instead of the fine-grained details and spacial rearrangement restrictions of the individual atoms moved with optical tweezers. This is to allow for a more abstract representation of the hardware, avoiding compiler-specific details to qubit routing and scheduling.
We abstract away the details of the concrete movements, and instead focus on the zones, each with a specific function, as a shared and limited resource. As a consequence, during the abstract execution, the zones become a cache which follows a Last-Recently-Used (LRU) policy, preferring to move the target qubit in an asymmetric entangling gate.
The storage zones is used to store qubits and perform single-qubit gates, the entanglement zone is used to perform two-qubit gates, and the readout zone is used to perform measurements.

It uses zone entry, eviction and certain movements within a zone of the atoms as a approximation for general movement operations, thus establishing our execution proxy. Thus, these are the relevant hardware events for the noisy circuit.

All atoms are assumed to start in the storage zone.

Idle noise is accumulated on a serial clock (summed duration of all gates and hardware events), so hardware events interrupt the idling of the moved atoms.

Different hardware-architectures can be modeled by varying the capacity of the zones, and it is planned to support disallowing single-qubit gates in the storage zone. Concrete topology constrains are however not modelled, as an average movement cost is used.
"""

import random
from collections import defaultdict
from src.analysis.processor import GateProcessor
from src.models.noise.noise import ErrorChannel, NoiseModel
import stim
from src.models.common import GateKind, HardwareEventLocation, NoiseTag

from dataclasses import dataclass, field


@dataclass
class NeutralAtomsHardwareEvents:  # no order
    storage_entanglement: list[HardwareEventLocation] = field(default_factory=list)
    storage_readout: list[HardwareEventLocation] = field(default_factory=list)
    entanglement_readout: list[HardwareEventLocation] = field(default_factory=list)
    inter_entanglement: list[HardwareEventLocation] = field(default_factory=list)


class NeutralAtomsModel(GateProcessor):
    def __init__(
        self,
        entanglement_zone_capacity: int,
        readout_zone_capacity: int,
        native_gates: set[str],
        noise_model: NoiseModel | None = None,
        seed: int = 42,
        gate_durations: dict[GateKind, float] | None = None,
    ):
        # entanglement_zone_capacity in qubit PAIRS
        # assume that storage_zone_capacity >= qubits in the circuit
        if entanglement_zone_capacity < 1:
            raise ValueError("Entanglement zone capacity must be at least 1.")
        if readout_zone_capacity < 1:
            raise ValueError("Readout zone capacity must be at least 1.")
        if gate_durations is not None and not all(duration >= 0 for duration in gate_durations.values()):
            raise ValueError("All gate durations must be positive.")

        self.entanglement_zone_capacity: int = entanglement_zone_capacity
        self.readout_zone_capacity: int = readout_zone_capacity
        self.noise_model: NoiseModel = noise_model if noise_model is not None else NoiseModel.empty()
        self.native_gates: set[str] = native_gates
        self.gate_durations: dict[GateKind, float] = (
            gate_durations if gate_durations is not None else {"SN": 0, "MS": 0, "EN": 0, "HW": 0}
        )  # needed for idle noise
        self._rng: random.Random = random.Random(seed)
        self.hardware_events: NeutralAtomsHardwareEvents = NeutralAtomsHardwareEvents()

        self.noisy_circuit: stim.Circuit = stim.Circuit()

        self._qubit_steps: defaultdict[int, int] = defaultdict(int)  # qubit -> number of completed anchor operations

        # storage zone is implicit: every qubit that is neither in the readout nor in the entanglement zone
        self._readout_zone: dict[int, int] = {}  # (qubit -> lru_time_step), kept in lru order (oldest first)
        self._entanglement_zone: tuple[dict[int, int], ...] = tuple(
            dict() for _ in range(self.entanglement_zone_capacity)
        )  # tuple of pairs (qubit1 -> lru_time_step), (qubit2 -> lru_time_step)
        self._pair_of: dict[int, int] = {}  # qubit -> pair_id, for every qubit inside the entanglement zone (optim)
        self._empty_pairs: set[int] = set(
            range(self.entanglement_zone_capacity)
        )  # pair_ids of pairs without qubits (optim)
        self._lru_time_step: int = 0

        self._clock: float = 0  # summed duration of all gates and hardware events so far
        self._last_busy: defaultdict[int, float] = defaultdict(
            float
        )  # qubit -> clock at the end of its last gate or hardware event

    def process(self, gate: stim.CircuitInstruction) -> None:
        """Executes a gate on the neutral atoms model, extracting the execution proxy (zone entries and evictions) and constructing a noisy circuit on its basis."""
        name = gate.name
        targets = gate.targets_copy()
        data = stim.gate_data(name)

        if data.is_single_qubit_gate:
            qubit = targets[0].value

            if data.produces_measurements:
                self._add_to_readout_zone(qubit)
                self._update_idle_noise(self.gate_durations["MS"], qubit)

                if self.noise_model.measurement_noise.gate_arguments:
                    self.noisy_circuit.append(
                        stim.CircuitInstruction(
                            name, targets, self.noise_model.measurement_noise.gate_arguments, tag="meas"
                        )
                    )
                else:
                    self.noisy_circuit.append(gate)
            else:
                self._add_to_storage_zone(qubit)
                self._update_idle_noise(self.gate_durations["SN"], qubit)

                self.noisy_circuit.append(gate)
                if data.is_reset:
                    self._add_noise(self.noise_model.reset_noise, [qubit], "reset")
                else:
                    self._add_noise(self.noise_model.single_qubit_gate_noise, [qubit], "1q")

            if data.produces_measurements or data.is_reset:
                self._qubit_steps[qubit] += 1

        elif data.is_two_qubit_gate:
            src_qubit = targets[0].value
            tgt_qubit = targets[1].value

            pair_id_src = self._pair_of.get(src_qubit)
            pair_id_tgt = self._pair_of.get(tgt_qubit)

            if pair_id_src is not None and pair_id_tgt is not None:  # Cache Hit
                if pair_id_src == pair_id_tgt:  # both in same pair
                    self._entanglement_zone[pair_id_src][src_qubit] = self._lru_time_step
                    self._lru_time_step += 1
                    self._entanglement_zone[pair_id_tgt][tgt_qubit] = self._lru_time_step
                    self._lru_time_step += 1
                else:  # both in different pairs: Target -> Source
                    self._entanglement_zone[pair_id_src][src_qubit] = self._lru_time_step
                    self._lru_time_step += 1
                    self._add_qubit_to_entanglement_pair(tgt_qubit, pair_id_src)

            elif (pair_id_src is None) != (pair_id_tgt is None):  # Partial Cache Hit
                if pair_id_src is not None:
                    cached_zone, not_cached_qubit, cached_qubit = pair_id_src, tgt_qubit, src_qubit
                else:
                    assert pair_id_tgt is not None  # guaranteed and necessary for mypy
                    cached_zone, not_cached_qubit, cached_qubit = pair_id_tgt, src_qubit, tgt_qubit

                self._entanglement_zone[cached_zone][cached_qubit] = self._lru_time_step
                self._lru_time_step += 1
                self._add_qubit_to_entanglement_pair(not_cached_qubit, cached_zone)

            else:  # Cache Miss
                pair_id = self._choose_pair()

                self._add_qubit_to_entanglement_pair(src_qubit, pair_id)
                self._add_qubit_to_entanglement_pair(tgt_qubit, pair_id)

            self._update_idle_noise(self.gate_durations["EN"], src_qubit, tgt_qubit)
            self.noisy_circuit.append(gate)
            self._add_noise(self.noise_model.two_qubit_gate_noise, [src_qubit, tgt_qubit], "2q")

            self._qubit_steps[src_qubit] += 1
            self._qubit_steps[tgt_qubit] += 1

    def finalize(self) -> None:
        pass

    def _add_qubit_to_entanglement_pair(self, qubit: int, pair_id: int) -> None:
        if len(self._entanglement_zone[pair_id]) >= 2:
            lru_qubit = min(self._entanglement_zone[pair_id], key=self._entanglement_zone[pair_id].__getitem__)
            del self._entanglement_zone[pair_id][lru_qubit]
            del self._pair_of[lru_qubit]
            self._update_idle_noise(self.gate_durations["HW"], lru_qubit)
            self._add_noise(self.noise_model.hardware_event_noise, [lru_qubit], "hw")
            self.hardware_events.storage_entanglement.append((lru_qubit, self._qubit_steps[lru_qubit]))

        other_pair_id = self._pair_of.get(qubit)
        if other_pair_id is not None:  # from another pair in the entanglement zone
            del self._entanglement_zone[other_pair_id][qubit]
            if not self._entanglement_zone[other_pair_id]:
                self._empty_pairs.add(other_pair_id)
            self.hardware_events.inter_entanglement.append((qubit, self._qubit_steps[qubit]))
        elif qubit in self._readout_zone:
            del self._readout_zone[qubit]
            self.hardware_events.entanglement_readout.append((qubit, self._qubit_steps[qubit]))
        else:
            self.hardware_events.storage_entanglement.append((qubit, self._qubit_steps[qubit]))

        self._entanglement_zone[pair_id][qubit] = self._lru_time_step
        self._pair_of[qubit] = pair_id
        self._empty_pairs.discard(pair_id)
        self._lru_time_step += 1

        self._update_idle_noise(self.gate_durations["HW"], qubit)
        self._add_noise(self.noise_model.hardware_event_noise, [qubit], "hw")

    def _add_to_readout_zone(self, qubit: int) -> None:
        if qubit in self._readout_zone:
            del self._readout_zone[qubit]  # preserve keep lru order
            self._readout_zone[qubit] = self._lru_time_step
            self._lru_time_step += 1
            return

        if len(self._readout_zone) >= self.readout_zone_capacity:
            lru_qubit = next(iter(self._readout_zone))  # exploit lru order
            del self._readout_zone[lru_qubit]
            self._update_idle_noise(self.gate_durations["HW"], lru_qubit)
            self._add_noise(self.noise_model.hardware_event_noise, [lru_qubit], "hw")
            self.hardware_events.storage_readout.append((lru_qubit, self._qubit_steps[lru_qubit]))

        pair_id = self._pair_of.pop(qubit, None)
        if pair_id is not None:
            del self._entanglement_zone[pair_id][qubit]
            if not self._entanglement_zone[pair_id]:
                self._empty_pairs.add(pair_id)
            self.hardware_events.entanglement_readout.append((qubit, self._qubit_steps[qubit]))
        else:
            self.hardware_events.storage_readout.append((qubit, self._qubit_steps[qubit]))

        self._readout_zone[qubit] = self._lru_time_step
        self._lru_time_step += 1
        self._update_idle_noise(self.gate_durations["HW"], qubit)
        self._add_noise(self.noise_model.hardware_event_noise, [qubit], "hw")

    def _add_to_storage_zone(self, qubit: int) -> None:
        pair_id = self._pair_of.pop(qubit, None)
        if pair_id is not None:
            del self._entanglement_zone[pair_id][qubit]
            if not self._entanglement_zone[pair_id]:
                self._empty_pairs.add(pair_id)
            self.hardware_events.storage_entanglement.append((qubit, self._qubit_steps[qubit]))
        elif qubit in self._readout_zone:
            del self._readout_zone[qubit]
            self.hardware_events.storage_readout.append((qubit, self._qubit_steps[qubit]))
        else:
            return

        self._update_idle_noise(self.gate_durations["HW"], qubit)
        self._add_noise(self.noise_model.hardware_event_noise, [qubit], "hw")

    def _update_idle_noise(self, duration: float, *qubits: int) -> None:
        for q in qubits:
            idle_time = self._clock - self._last_busy[q]
            if idle_time > 0:
                self._add_noise(self.noise_model.idle_noise(idle_time), [q], "idle")

        self._clock += duration
        for q in qubits:
            self._last_busy[q] = self._clock

    def _choose_pair(self) -> int:
        if self._empty_pairs:
            return self._rng.choice(tuple(self._empty_pairs))

        def eviction_cost(pair: dict[int, int]) -> tuple[int, int]:
            nr_evictions = len(pair)
            return nr_evictions, sum(pair.values())

        costs = [eviction_cost(pair) for pair in self._entanglement_zone]
        minimal_cost = min(costs)
        minimal_pairs = [i for i, cost in enumerate(costs) if cost == minimal_cost]

        return self._rng.choice(minimal_pairs)

    def _add_noise(self, channel: ErrorChannel, qubits: list[int], tag: NoiseTag) -> None:
        if channel.gate_name != "I":
            self.noisy_circuit.append(
                stim.CircuitInstruction(channel.gate_name, qubits, channel.gate_arguments, tag=tag)
            )

    def __repr__(self) -> str:
        return (
            f"NeutralAtomsModel(entanglement_zone_capacity={self.entanglement_zone_capacity}, "
            f"readout_zone_capacity={self.readout_zone_capacity}, gate_durations={self.gate_durations})"
        )

    def __str__(self) -> str:
        lines = [
            f"NeutralAtomsModel with {self.entanglement_zone_capacity} entanglement pairs and a readout zone of capacity {self.readout_zone_capacity}:",
            f"  gate durations: {self.gate_durations}",
            f"  hardware events: {self.hardware_events}",
            "  entanglement zone (qubit: lru time):",
            *(f"    pair {i:>3}: {dict(sorted(pair.items()))}" for i, pair in enumerate(self._entanglement_zone)),
            f"  readout zone (qubit: lru time): {dict(sorted(self._readout_zone.items()))}",
            "  storage zone: all other qubits",
            f"  idle times: { {q: self._clock - t for q, t in self._last_busy.items()} }",
            "  noisy circuit:",
            "  ------- start -------",
            f"{self.noisy_circuit}",
            "  -------- end --------",
        ]
        return "\n".join(lines)
