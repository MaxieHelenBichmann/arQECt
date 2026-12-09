"""Evaluate the suitability of a given circuit on a specific hardware platform and configuration."""

from __future__ import annotations

from src.analysis.analyzer import CircuitAnalysisResult
from src.models.hardware import HardwareModel

from src.evaluation.costs import _ROBUSTNESS_EVALUATION, _cost_structure

ALPHA: float = 1.0 # exchange rate between robustness and structure: score = log10( p_fail * structure^ALPHA ), raise to weigh execution cost more


class CircuitEvaluator:
        def __init__(self, hardware: HardwareModel):
            self.hardware = hardware

        def evaluate(self, analysis: CircuitAnalysisResult) -> float:
            """Evaluate the extracted circuit properties. Lower is better, unbounded."""
            structure_score = _cost_structure(analysis.structural_metrics | analysis.execution_metrics, analysis.circuit.circuit.num_qubits)
            robustness_score = _ROBUSTNESS_EVALUATION[analysis.circuit.gadget](analysis.robustness_metrics)
            return robustness_score + ALPHA * structure_score
