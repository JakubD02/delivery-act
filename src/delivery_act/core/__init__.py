"""Core package for the CVRP route planning system."""

from delivery_act.core.contracts import BaseSolver, Point, SolverResult

__all__ = [
    "BaseSolver",
    "Point",
    "SolverResult",
]
