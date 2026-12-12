"""Class for modeling trapped ion quantum computers, namely quantum charge-coupled devices.

The focus of this model lies on the interaction zones, instead of the fine-grained details of the individual ions shuttled between different traps. This is to allow for a more abstract representation of the hardware, avoiding compiler-specific details to qubit routing and scheduling.
We abstract away the details of the individual traps, and instead focus on the interaction zones, which are the (only) regions where ions can be manipulated and entangled, as a shared and limited resource. As a consequence, during the abstract execution, the zones become a cache which follows a Last-Recently-Used (LRU) policy, preferring to move the target qubit in an asymmetric entangling gate.

It uses interaction-zone entry and eviction of the ions as a approximation for general shuttling operations, thus establishing our execution proxy. Thus, these are the relevant hardware events for the noisy circuit.

All ions are assumed to start outside of an interaction zone.

Idle noise is accumulated on a serial clock (summed duration of all gates and hardware events), so hardware events interrupt the idling of the moved ions.

Different hardware-architectures can be modeled by varying the number of interaction zones, and the capacity of the zones. Concrete topology constrains are however not modelled, as an average shuttling cost is used.
"""

import stim
import random
from collections import defaultdict
from itertools import islice

from src.models.noise.noise import ErrorChannel, NoiseModel
from src.analysis.processor import GateProcessor
from src.models.common import GateKind, HardwareEventLocation, NoiseTag

from dataclasses import dataclass, field


@dataclass
class TrappedIonsHardwareEvents:
    interaction_zone_entry: list[HardwareEventLocation] = field(default_factory=list)
    interaction_zone_eviction: list[HardwareEventLocation] = field(default_factory=list)


class TrappedIonsModel(GateProcessor):
    def __init__(
        self,
        interaction_zone_capacity: int,
        nr_interaction_sites: int,
        native_gates: set[str],
        noise_model: NoiseModel | None = None,
        seed: int = 42,
        gate_durations: dict[GateKind, float] | None = None,
    ):
        if interaction_zone_capacity < 2:
            raise ValueError("Interaction zone capacity must be at least 2.")
        if nr_interaction_sites < 1:
            raise ValueError("Number of interaction sites must be at least 1.")
        if gate_durations is not None and not all(duration >= 0 for duration in gate_durations.values()):
            raise ValueError("All gate durations must be positive.")

        self.interaction_zone_capacity: int = interaction_zone_capacity
        self.nr_interaction_sites: int = nr_interaction_sites
        self.noise_model: NoiseModel = noise_model if noise_model is not None else NoiseModel.empty()
        self.native_gates: set[str] = native_gates
        self.gate_durations: dict[GateKind, float] = (
            gate_durations if gate_durations is not None else {"SN": 0, "MS": 0, "EN": 0, "HW": 0}
        )  # needed for idle noise
        self._rng: random.Random = random.Random(seed)

        self.hardware_events: TrappedIonsHardwareEvents = TrappedIonsHardwareEvents()
        self.noisy_circuit: stim.Circuit = stim.Circuit()

        self._qubit_steps: defaultdict[int, int] = defaultdict(int)  # qubit -> number of completed anchor operations

        self._zones: tuple[dict[int, int], ...] = tuple(
            dict() for _ in range(self.nr_interaction_sites)
        )  # tuple of (qubit -> lru_time_step), kept in lru order (oldest first)
        self._zone_of: dict[int, int] = {}  # qubit -> zone_id, for every qubit inside an interaction zone (optim)
        self._lru_time_step: int = 0

        self._clock: float = 0  # summed duration of all gates and hardware events so far
        self._last_busy: defaultdict[int, float] = defaultdict(
            float
        )  # qubit -> clock at the end of its last gate or hardware event

    def process(self, gate: stim.CircuitInstruction) -> None:
        """Executes a gate on the trapped ion model, extracting the execution proxy (interaction zone entries and evictions) and constructing a noisy circuit on its basis."""
        name = gate.name
        targets = gate.targets_copy()
        data = stim.gate_data(name)

        if data.is_single_qubit_gate:
            qubit = targets[0].value
            zone_id = self._zone_of.get(qubit)

            if zone_id is not None:  # Cache Hit
                del self._zones[zone_id][qubit]  # preserve lru order
                self._zones[zone_id][qubit] = self._lru_time_step
                self._lru_time_step += 1
            else:  # Cache Miss
                zone_id = self._choose_zone(1)
                self._add_qubit_to_zone(qubit, zone_id)

            if data.produces_measurements:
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

            zone_id_src = self._zone_of.get(src_qubit)
            zone_id_tgt = self._zone_of.get(tgt_qubit)

            if zone_id_src is not None and zone_id_tgt is not None:  # Cache Hit
                if zone_id_src == zone_id_tgt:  # both in same zone
                    del self._zones[zone_id_src][src_qubit]  # preserve lru order
                    self._zones[zone_id_src][src_qubit] = self._lru_time_step
                    self._lru_time_step += 1
                    del self._zones[zone_id_tgt][tgt_qubit]  # preserve lru order
                    self._zones[zone_id_tgt][tgt_qubit] = self._lru_time_step
                    self._lru_time_step += 1
                else:  # both in different zones: Target -> Source
                    del self._zones[zone_id_tgt][tgt_qubit]
                    del self._zone_of[tgt_qubit]
                    self._update_idle_noise(self.gate_durations["HW"], tgt_qubit)
                    self._add_noise(self.noise_model.hardware_event_noise, [tgt_qubit], "hw")
                    self.hardware_events.interaction_zone_eviction.append((tgt_qubit, self._qubit_steps[tgt_qubit]))

                    del self._zones[zone_id_src][src_qubit]  # preserve lru order
                    self._zones[zone_id_src][src_qubit] = self._lru_time_step
                    self._lru_time_step += 1
                    self._add_qubit_to_zone(tgt_qubit, zone_id_src)

            elif (zone_id_src is None) != (zone_id_tgt is None):  # Partial Cache Hit
                if zone_id_src is not None:
                    cached_zone, not_cached_qubit, cached_qubit = zone_id_src, tgt_qubit, src_qubit
                else:
                    assert zone_id_tgt is not None  # guaranteed and necessary for mypy
                    cached_zone, not_cached_qubit, cached_qubit = zone_id_tgt, src_qubit, tgt_qubit

                del self._zones[cached_zone][cached_qubit]
                self._zones[cached_zone][cached_qubit] = self._lru_time_step
                self._lru_time_step += 1
                self._add_qubit_to_zone(not_cached_qubit, cached_zone)

            else:  # Cache Miss
                zone_id = self._choose_zone(2)

                self._add_qubit_to_zone(src_qubit, zone_id)
                self._add_qubit_to_zone(tgt_qubit, zone_id)

            self._update_idle_noise(self.gate_durations["EN"], src_qubit, tgt_qubit)
            self.noisy_circuit.append(gate)
            self._add_noise(self.noise_model.two_qubit_gate_noise, [src_qubit, tgt_qubit], "2q")

            self._qubit_steps[src_qubit] += 1
            self._qubit_steps[tgt_qubit] += 1

    def finalize(self) -> None:
        pass

    def _choose_zone(self, qubit_count: int) -> int:
        def eviction_cost(zone: dict[int, int]) -> tuple[int, int]:
            nr_evictions = max(0, len(zone) + qubit_count - self.interaction_zone_capacity)
            return nr_evictions, sum(islice(zone.values(), nr_evictions))  # exploit lru order

        costs = [eviction_cost(zone) for zone in self._zones]
        minimal_cost = min(costs)
        minimal_zones = [i for i, cost in enumerate(costs) if cost == minimal_cost]

        return self._rng.choice(minimal_zones)

    def _add_qubit_to_zone(self, qubit: int, zone_id: int) -> None:
        if len(self._zones[zone_id]) < self.interaction_zone_capacity:
            self._zones[zone_id][qubit] = self._lru_time_step
            self._zone_of[qubit] = zone_id
            self._lru_time_step += 1
            self._update_idle_noise(self.gate_durations["HW"], qubit)
            self._add_noise(self.noise_model.hardware_event_noise, [qubit], "hw")
            self.hardware_events.interaction_zone_entry.append((qubit, self._qubit_steps[qubit]))
        else:  # evict (will never evict the cached partner qubit of a two-qubit gate, as it is most recently used and there exists at least one more stale qubit in the zone as it is full and at least of size 2)
            lru_qubit = next(iter(self._zones[zone_id]))  # exploit lru order
            del self._zones[zone_id][lru_qubit]
            del self._zone_of[lru_qubit]
            self._update_idle_noise(self.gate_durations["HW"], lru_qubit)
            self._add_noise(self.noise_model.hardware_event_noise, [lru_qubit], "hw")
            self.hardware_events.interaction_zone_eviction.append((lru_qubit, self._qubit_steps[lru_qubit]))

            self._zones[zone_id][qubit] = self._lru_time_step
            self._zone_of[qubit] = zone_id
            self._lru_time_step += 1
            self._update_idle_noise(self.gate_durations["HW"], qubit)
            self._add_noise(self.noise_model.hardware_event_noise, [qubit], "hw")
            self.hardware_events.interaction_zone_entry.append((qubit, self._qubit_steps[qubit]))

    def _update_idle_noise(self, duration: float, *qubits: int) -> None:
        for q in qubits:
            idle_time = self._clock - self._last_busy[q]
            if idle_time > 0:
                self._add_noise(self.noise_model.idle_noise(idle_time), [q], "idle")

        self._clock += duration
        for q in qubits:
            self._last_busy[q] = self._clock

    def _add_noise(self, channel: ErrorChannel, qubits: list[int], tag: NoiseTag) -> None:
        if channel.gate_name != "I":
            self.noisy_circuit.append(
                stim.CircuitInstruction(channel.gate_name, qubits, channel.gate_arguments, tag=tag)
            )

    def __repr__(self) -> str:
        return (
            f"TrappedIonsModel(interaction_zone_capacity={self.interaction_zone_capacity}, "
            f"nr_interaction_sites={self.nr_interaction_sites}, gate_durations={self.gate_durations})"
        )

    def __str__(self) -> str:
        lines = [
            f"TrappedIonsModel with {self.nr_interaction_sites} interaction zones of capacity {self.interaction_zone_capacity}:",
            f"  gate durations: {self.gate_durations}",
            f"  hardware events: {self.hardware_events}",
            f"  idle times: { {q: self._clock - t for q, t in self._last_busy.items()} }",
            "  noisy circuit:",
            "  ------- start -------",
            f"{self.noisy_circuit}",
            "  -------- end --------",
        ]
        return "\n".join(lines)
