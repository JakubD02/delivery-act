"""Comparison metrics for evaluating ACO heuristic solutions against exact optima."""

from __future__ import annotations

import math
from dataclasses import dataclass

from delivery_act.core.contracts import SolverResult


@dataclass
class ComparisonMetrics:
    """Error and runtime comparison between an ACO result and an exact optimum."""

    exact_cost: float
    aco_cost: float
    absolute_error: float
    relative_error: float
    gap_percent: float
    exact_time_ms: float
    aco_time_ms: float


def calculate_metrics(
    aco_result: SolverResult,
    exact_result: SolverResult,
) -> ComparisonMetrics:
    """Compute optimality gap and timing metrics for ACO vs ExactSolver results."""
    if not exact_result.feasible:
        raise ValueError("exact_result must be feasible")
    if not aco_result.feasible:
        raise ValueError("aco_result must be feasible")
    if not math.isfinite(exact_result.cost) or exact_result.cost <= 0.0:
        raise ValueError("exact_result.cost must be finite and > 0")
    if not math.isfinite(aco_result.cost):
        raise ValueError("aco_result.cost must be finite")

    absolute_error = aco_result.cost - exact_result.cost
    relative_error = absolute_error / exact_result.cost
    gap_percent = relative_error * 100.0

    return ComparisonMetrics(
        exact_cost=exact_result.cost,
        aco_cost=aco_result.cost,
        absolute_error=absolute_error,
        relative_error=relative_error,
        gap_percent=gap_percent,
        exact_time_ms=exact_result.execution_time_ms,
        aco_time_ms=aco_result.execution_time_ms,
    )
