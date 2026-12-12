"""Analyze a given circuit on a specific hardware platform and configuration."""

from __future__ import annotations


from typing import TYPE_CHECKING
from src.analysis import MetricExtractor
from src.structure import GateDistribution, InteractionGraph, DependencyDAG, QubitTimelines
from src.analysis.processor import CircuitProcessor
from src.analysis.efficiency.dag import DependencyDAGAnalyzer
from src.analysis.efficiency.wig import InteractionGraphAnalyzer
from src.analysis.efficiency.qtl import QubitTimelinesAnalyzer
from src.analysis.efficiency.gd import GateDistributionAnalyzer
from src.analysis.robustness.encoder import EncoderCircuitAnalyzer
from src.analysis.robustness.state_prep import StatePreparationCircuitAnalyzer
from src.analysis.robustness.syndrome_extract import SyndromeExtractionAnalyzer
from dataclasses import dataclass
from src.circuits.circuit import QECCircuit

if TYPE_CHECKING:
    from src.models.hardware import HardwareModel

MAX_FAULT_SETS = 50_000_000


@dataclass
class CircuitAnalysisResult:
    """Interface between Circuit Analysis and Circuit Evaluation."""

    circuit: QECCircuit
    structural_metrics: dict  # compilation cost
    execution_metrics: dict  # runtime cost
    robustness_metrics: dict  # noise cost


class CircuitAnalyzer:
    def __init__(self, hardware: HardwareModel):
        self.hardware = hardware

    def analyze(self, circuit: QECCircuit) -> CircuitAnalysisResult:
        """Analyze static and dynamic circuit properties dependent on the hardware."""
        dag = DependencyDAG()
        gd = GateDistribution()
        wig = InteractionGraph()
        qtl = QubitTimelines()

        # 1.) Process the circuit (execute it abstractly or build a relevant representation)
        processor = CircuitProcessor(dag, gd, wig, qtl, self.hardware)
        processor.run(circuit=circuit.circuit)

        # 2.) Extract the metrics
        efficiency_analyzer: list[MetricExtractor] = [
            DependencyDAGAnalyzer(dag, self.hardware),
            GateDistributionAnalyzer(gd, self.hardware),
            InteractionGraphAnalyzer(wig, self.hardware),
            QubitTimelinesAnalyzer(qtl, self.hardware),
        ]

        structural_metrics: dict = {}
        execution_metrics: dict = {}
        for analyzer in efficiency_analyzer:
            result = analyzer.analyze()
            structural_metrics.update(result["compilation"])
            execution_metrics.update(result["runtime"])

        match circuit.gadget:
            case "StatePrep":
                quality_analyzer: list[MetricExtractor] = [
                    StatePreparationCircuitAnalyzer(
                        self.hardware.noisy_circuit,
                        circuit.stabilizers,
                        circuit.logical_operators,
                        max_fault_sets=MAX_FAULT_SETS,
                        accept_if=circuit.verification,
                        state=circuit.quantum_state,
                    )
                ]
            case "Encoding":
                quality_analyzer = [
                    EncoderCircuitAnalyzer(
                        self.hardware.noisy_circuit,
                        circuit.stabilizers,
                        circuit.logical_operators,
                        max_fault_sets=MAX_FAULT_SETS,
                        logical_qubits=circuit.logical_qubits,
                    )
                ]
            case "Syndrome":
                quality_analyzer = [
                    SyndromeExtractionAnalyzer(
                        self.hardware.noisy_circuit,
                        circuit.stabilizers,
                        circuit.logical_operators,
                        max_fault_sets=MAX_FAULT_SETS,
                        syndrome_measurements=circuit.syndrome_measurements,
                    )
                ]
            case _:
                quality_analyzer = []

        robustness_metrics = {}
        for analyzer in quality_analyzer:
            robustness_metrics.update(analyzer.analyze())

        return CircuitAnalysisResult(
            circuit=circuit,
            structural_metrics=structural_metrics,
            execution_metrics=execution_metrics,
            robustness_metrics=robustness_metrics,
        )
