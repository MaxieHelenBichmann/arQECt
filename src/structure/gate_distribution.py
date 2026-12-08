"""Representation of a quantum circuit as the distribution of its gate types.

It is a gate-centered representation, useful as a fast lookup for the utilized gates and their concrete types, excluding any temporal gate-dependencies or targets.
"""

from src.analysis.processor import GateProcessor
import stim

from collections import Counter

class GateDistribution(GateProcessor):
    """A small lookup data structure about the distribution of gate types in a circuit."""

    def __init__(self) -> None:
        self.gd :  Counter[str] = Counter()

    def process(self, gate: stim.CircuitInstruction) -> None:
        self.gd[gate.name] += 1 

    def finalize(self) -> None:
        pass

    def __repr__(self) -> str:
        return f"GateDistribution()"

    def __str__(self) -> str:
        lines = [f"GateDistribution with {self.gd.total()} gates ({len(self.gd)} types):"]
        lines += [f"  {name}: {count}x" for name, count in self.gd.most_common()]
        return "\n".join(lines)
    