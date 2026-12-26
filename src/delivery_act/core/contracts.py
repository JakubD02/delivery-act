"""Shared data contracts and solver interface for CVRP."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from delivery_act.core.graph import ProblemInstance


@dataclass(frozen=True)
class Point:
    """Immutable node representation (depot or client) in 2D space."""

    id: int
    x: float
    y: float
    demand: float = 0.0
    name: str | None = None


@dataclass
class SolverResult:
    """Unified output returned by any CVRP solver strategy."""

    routes: list[list[int]]
    cost: float
    feasible: bool
    execution_time_ms: float
    convergence_history: list[float] = field(default_factory=list)


class BaseSolver(ABC):
    """Abstract Strategy interface for CVRP solvers."""

    @abstractmethod
    def solve(self, instance: ProblemInstance) -> SolverResult:
        """Solve the given CVRP instance and return a SolverResult."""
