"""Unit tests for Pydantic request/response schemas in api.schemas."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from api.schemas import (
    ACOParams,
    ACOSolveRequest,
    ACOSolveResponse,
    CompareRequest,
    CompareResponse,
    ExactRequest,
    ExactResponse,
    HistoryEntry,
    HistoryResponse,
    PointInput,
    ProblemInput,
)


def _sample_points() -> list[PointInput]:
    return [
        PointInput(id=0, x=0.0, y=0.0, demand=0.0, name="Depot"),
        PointInput(id=1, x=10.0, y=0.0, demand=4.0),
        PointInput(id=2, x=0.0, y=10.0, demand=6.0),
    ]


class TestPointInput:
    def test_valid_point_defaults(self) -> None:
        point = PointInput(id=0, x=1.5, y=-2.5)
        assert point.id == 0
        assert point.demand == 0.0
        assert point.name is None

    @pytest.mark.parametrize(
        ("kwargs",),
        [
            ({"id": -1, "x": 0.0, "y": 0.0},),
            ({"id": 0, "x": 0.0, "y": 0.0, "demand": -0.1},),
        ],
    )
    def test_invalid_point_rejects_negative_values(
        self, kwargs: dict[str, object]
    ) -> None:
        with pytest.raises(ValidationError):
            PointInput(**kwargs)  # type: ignore[arg-type]


class TestProblemInput:
    def test_valid_points_source(self) -> None:
        problem = ProblemInput(
            vehicles=2,
            capacity=15.0,
            points=_sample_points(),
            metric="manhattan",
        )
        assert problem.metric == "manhattan"
        assert problem.distance_matrix is None
        assert problem.demands is None

    def test_valid_matrix_source(self) -> None:
        problem = ProblemInput(
            vehicles=1,
            capacity=20.0,
            distance_matrix=[[0.0, 5.0], [5.0, 0.0]],
            demands=[0.0, 8.0],
        )
        assert problem.points is None
        assert problem.metric == "euclidean"

    def test_rejects_both_points_and_matrix(self) -> None:
        with pytest.raises(ValidationError, match="not both"):
            ProblemInput(
                vehicles=1,
                capacity=20.0,
                points=_sample_points(),
                distance_matrix=[[0.0, 5.0], [5.0, 0.0]],
            )

    def test_rejects_missing_source_or_incomplete_matrix(self) -> None:
        with pytest.raises(ValidationError, match="Provide either 'points'"):
            ProblemInput(vehicles=1, capacity=20.0)

        with pytest.raises(ValidationError, match="Provide either 'points'"):
            ProblemInput(
                vehicles=1,
                capacity=20.0,
                distance_matrix=[[0.0, 5.0], [5.0, 0.0]],
            )

        with pytest.raises(ValidationError, match="Provide either 'points'"):
            ProblemInput(
                vehicles=1,
                capacity=20.0,
                demands=[0.0, 8.0],
            )

    @pytest.mark.parametrize(
        ("vehicles", "capacity", "metric"),
        [
            (0, 10.0, "euclidean"),
            (1, 0.0, "euclidean"),
            (1, -5.0, "euclidean"),
            (1, 10.0, "chebyshev"),
        ],
    )
    def test_invalid_fleet_capacity_or_metric(
        self, vehicles: int, capacity: float, metric: str
    ) -> None:
        with pytest.raises(ValidationError):
            ProblemInput(
                vehicles=vehicles,
                capacity=capacity,
                points=_sample_points(),
                metric=metric,  # type: ignore[arg-type]
            )


class TestACOParamsAndRequests:
    def test_aco_params_defaults_and_bounds(self) -> None:
        params = ACOParams()
        assert params.ants == 20
        assert params.iterations == 100
        assert params.evaporation_rate == 0.5
        assert params.seed is None

        for invalid in (
            {"ants": 0},
            {"iterations": 0},
            {"alpha": -0.1},
            {"beta": -0.1},
            {"evaporation_rate": 0.0},
            {"evaporation_rate": 1.0},
            {"pheromone_deposit": 0.0},
        ):
            with pytest.raises(ValidationError):
                ACOParams(**invalid)  # type: ignore[arg-type]

    def test_aco_solve_request_defaults(self) -> None:
        req = ACOSolveRequest(
            problem=ProblemInput(vehicles=1, capacity=20.0, points=_sample_points())
        )
        assert req.params.ants == 20
        assert req.save_to_history is True

    def test_exact_request_validation(self) -> None:
        problem = ProblemInput(vehicles=1, capacity=20.0, points=_sample_points())
        req = ExactRequest(problem=problem, method="held_karp", max_nodes=6)
        assert req.method == "held_karp"
        assert req.max_nodes == 6

        with pytest.raises(ValidationError):
            ExactRequest(problem=problem, max_nodes=1)

        with pytest.raises(ValidationError):
            ExactRequest(problem=problem, method="branch_and_bound")  # type: ignore[arg-type]

    def test_compare_request_defaults(self) -> None:
        problem = ProblemInput(vehicles=1, capacity=20.0, points=_sample_points())
        req = CompareRequest(problem=problem)
        assert req.aco_params.iterations == 100
        assert req.method == "brute_force"
        assert req.max_nodes == 12
        assert req.save_to_history is True


class TestResponsesAndHistory:
    def test_responses_accept_none_cost_for_infeasible_runs(self) -> None:
        aco_resp = ACOSolveResponse(
            routes=[],
            cost=None,
            feasible=False,
            execution_time_ms=12.3,
        )
        exact_resp = ExactResponse(
            routes=[[0, 1, 2, 0]],
            cost=25.0,
            feasible=True,
            execution_time_ms=4.1,
        )
        cmp_resp = CompareResponse(
            aco=aco_resp,
            exact=exact_resp,
            exact_error=None,
            cost_diff=None,
            optimality_gap_pct=None,
            history_id="run-1",
        )
        assert cmp_resp.aco.cost is None
        assert cmp_resp.exact is not None
        assert cmp_resp.exact.cost == 25.0
        assert cmp_resp.history_id == "run-1"

    def test_history_response_and_solver_literal(self) -> None:
        entries = [
            HistoryEntry(id="1", solver="aco", feasible=True, cost=18.5),
            HistoryEntry(id="2", solver="compare", optimality_gap_pct=3.2),
        ]
        response = HistoryResponse(items=entries, total=2)
        assert response.total == 2
        assert len(response.items) == 2

        with pytest.raises(ValidationError):
            HistoryEntry(id="3", solver="tabu")  # type: ignore[arg-type]
