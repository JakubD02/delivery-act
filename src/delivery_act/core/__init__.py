"""Core package for the CVRP route planning system."""

from delivery_act.core.contracts import BaseSolver, Point, SolverResult
from delivery_act.core.exact_solver import ExactSolver
from delivery_act.core.graph import ProblemInstance
from delivery_act.core.metrics import ComparisonMetrics, calculate_metrics

__all__ = [
    "BaseSolver",
    "ComparisonMetrics",
    "ExactSolver",
    "Point",
    "ProblemInstance",
    "SolverResult",
    "calculate_metrics",
]
