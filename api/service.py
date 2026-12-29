import math
from typing import Protocol

from api.schemas import (
    ACOSolveRequest,
    ACOSolveResponse,
    CompareRequest,
    CompareResponse,
    ExactRequest,
    ExactResponse,
    ProblemInput,
)
from delivery_act.core.aco_solver import ACOConfig, ACOSolver
from delivery_act.core.contracts import Point, SolverResult
from delivery_act.core.exact_solver import ExactSolver
from delivery_act.core.graph import ProblemInstance


class HistoryStore(Protocol):
    """Minimal contract for a run history store (easy to mock in tests)."""

    def save_run(self, payload: dict[str, object]) -> str:
        """Persist a run record and return its identifier."""


def build_instance(problem: ProblemInput) -> ProblemInstance:
    if problem.points is not None:
        points = [
            Point(id=p.id, x=p.x, y=p.y, demand=p.demand, name=p.name)
            for p in problem.points
        ]
        return ProblemInstance.from_points(
            points, problem.vehicles, problem.capacity, problem.metric
        )
    if problem.distance_matrix is None or problem.demands is None:
        raise ValueError(
            "Provide either 'points' or both 'distance_matrix' and 'demands'."
        )
    return ProblemInstance.from_matrix(
        cost_matrix=problem.distance_matrix,
        demands=problem.demands,
        vehicles=problem.vehicles,
        capacity=problem.capacity,
    )


def _normalize_cost(result: SolverResult) -> float | None:
    return (
        None if (not result.feasible or not math.isfinite(result.cost)) else result.cost
    )


class _BaseService:
    def __init__(self, history_store: HistoryStore | None = None) -> None:
        self._history_store = history_store

    def _save_history(
        self,
        enabled: bool,
        solver: str,
        instance: ProblemInstance,
        result: SolverResult,
        cost: float | None,
    ) -> str | None:
        if not enabled or self._history_store is None:
            return None
        return self._history_store.save_run(
            {
                "solver": solver,
                "feasible": result.feasible,
                "cost": cost,
                "execution_time_ms": result.execution_time_ms,
                "n_nodes": instance.n_nodes,
                "vehicles": instance.vehicles,
            }
        )


class ACOService(_BaseService):
    def __init__(self, history_store: HistoryStore | None = None) -> None:
        # Store shared dependencies only; keep per-request state out of the service.
        self._history_store = history_store

    def solve(self, request: ACOSolveRequest) -> ACOSolveResponse:
        instance = build_instance(request.problem)
        config = ACOConfig(**request.params.model_dump())
        result = ACOSolver(config=config).solve(instance)
        cost = _normalize_cost(result)
        history_id = self._save_history(
            request.save_to_history, "aco", instance, result, cost
        )
        return ACOSolveResponse(
            routes=result.routes,
            cost=cost,
            feasible=result.feasible,
            execution_time_ms=result.execution_time_ms,
            convergence_history=result.convergence_history,
            history_id=history_id,
        )


class ExactService:
    def __init__(self, history_store: HistoryStore | None = None) -> None:
        # Store shared dependencies only; keep per-request state out of the service.
        self._history_store = history_store

    def solve(self, request: ExactRequest) -> ExactResponse:
        instance = build_instance(request.problem)
        result = ExactSolver(method=request.method, max_nodes=request.max_nodes).solve(
            instance
        )
        cost = _normalize_cost(result)
        history_id = self._save_history(
            request.save_to_history, "exact", instance, result, cost
        )
        return ACOSolveResponse(
            routes=result.routes,
            cost=cost,
            feasible=result.feasible,
            execution_time_ms=result.execution_time_ms,
            convergence_history=result.convergence_history,
            history_id=history_id,
        )


class OptimizationService:
    def __init__(self, history_store: HistoryStore | None = None) -> None:
        self._history_store = history_store
        self._aco = ACOService(history_store=None)
        self._exact = ExactService(history_store=None)

    def compare(self, request: CompareRequest) -> CompareResponse:
        aco_resp = self._aco.solve(
            ACOSolveRequest(
                problem=request.problem,
                params=request.aco_params,
                save_to_history=False,
            )
        )

        exact_resp: ExactResponse | None = None
        exact_error: str | None = None
        try:
            exact_resp = self._exact.solve(
                ExactRequest(
                    problem=request.problem,
                    method=request.method,
                    max_nodes=request.max_nodes,
                    save_to_history=False,
                )
            )
        except ValueError as exc:
            exact_error = str(exc)

        cost_diff: float | None = None
        gap_pct: float | None = None
        if (
            aco_resp.cost is not None
            and exact_resp is not None
            and exact_resp.cost is not None
        ):
            cost_diff = aco_resp.cost - exact_resp.cost
            if exact_resp.cost > 0:
                gap_pct = (cost_diff / exact_resp.cost) * 100.0

        history_id: str | None = None
        if request.save_to_history and self._history_store is not None:
            instance = build_instance(request.problem)
            history_id = self._history_store.save_run(
                {
                    "solver": "compare",
                    "n_nodes": instance.n_nodes,
                    "vehicles": instance.vehicles,
                    "aco_cost": aco_resp.cost,
                    "exact_cost": exact_resp.cost if exact_resp else None,
                    "exact_error": exact_error,
                    "optimality_gap_pct": gap_pct,
                }
            )

        return CompareResponse(
            aco=aco_resp,
            exact=exact_resp,
            exact_error=exact_error,
            cost_diff=cost_diff,
            optimality_gap_pct=gap_pct,
            history_id=history_id,
        )
