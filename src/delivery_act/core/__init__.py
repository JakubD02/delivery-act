"""Core package for the CVRP route planning system."""

from delivery_act.core.contracts import BaseSolver, Point, SolverResult
from delivery_act.core.graph import ProblemInstance

__all__ = [
    "BaseSolver",
    "Point",
    "ProblemInstance",
    "SolverResult",
]
