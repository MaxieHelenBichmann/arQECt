"""Costs"""

from __future__ import annotations

import math
from src.circuits.circuit import GadgetType

from collections.abc import Callable
from typing import Any

MIN_RATE = 1e-15  # floor for probabilities that are 0
K_FAULT_DISTANCE = 1.0  # no failure found: orders of magnitude credited on the upper bound per fault needed for a failure (fault distance)


def _cost_efficiency(metrics: dict[str, Any], nr_qubits: int) -> float:  # assume all qubits interact, >0 2q-gates
    depth = metrics["capacity_constrained_depth_bound"]  # executable depth (layers)
    o_native = metrics["estimated_nr_gates_post_transpilation"] / metrics["nr_gates"]  # transpilation overhead, >= 1
    nr_2q_gates = metrics["nr_gates"] * metrics["share_2q_gates"]
    o_route = (
        1 + metrics["partner_switches_per_qubit"] * nr_qubits / nr_2q_gates
    )  # routing overhead (partner switches per 2q gate), >= 1
    return math.log10(depth) + math.log10(o_native) + math.log10(o_route)


def _cost_sp(metrics: dict[str, Any]) -> float:
    ler = (
        metrics["logical_error_rate"]
        if metrics["logical_error_rate"] > 0
        else metrics["logical_error_rate_upper"] * 10 ** (-K_FAULT_DISTANCE * metrics["fault_distance"])
    )
    rr = metrics["rejection_rate"]
    return math.log10(max(ler, MIN_RATE)) - math.log10(max(1 - rr, MIN_RATE))


def _cost_en(metrics: dict[str, Any]) -> float:
    ler = (
        metrics["logical_error_rate"]
        if metrics["logical_error_rate"] > 0
        else metrics["logical_error_rate_upper"] * 10 ** (-K_FAULT_DISTANCE * metrics["fault_distance"])
    )
    return math.log10(max(ler, MIN_RATE))


def _cost_se(metrics: dict[str, Any]) -> float:
    ler = (
        metrics["logical_error_rate"]
        if metrics["logical_error_rate"] > 0
        else metrics["logical_error_rate_upper"] * 10 ** (-K_FAULT_DISTANCE * metrics["fault_distance"])
    )
    ser = (
        metrics["syndrome_error_rate"]
        if metrics["syndrome_error_rate"] > 0
        else metrics["syndrome_error_rate_upper"] * 10 ** (-K_FAULT_DISTANCE * metrics["fault_distance"])
    )
    return math.log10(max(1 - (1 - ler) * (1 - ser), MIN_RATE))


_ROBUSTNESS_EVALUATION: dict[GadgetType, Callable[[dict], float]] = {
    "StatePrep": _cost_sp,
    "Encoding": _cost_en,
    "Syndrome": _cost_se,
}
