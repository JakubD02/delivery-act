"""Unit and mutation-oriented tests for delivery_act.core.aco_solver."""

from __future__ import annotations

import itertools
import math

import pytest

from delivery_act.core.aco_solver import ACOConfig, ACOSolver
from delivery_act.core.contracts import Point
from delivery_act.core.graph import ProblemInstance


class TestACOConfig:
    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"ants": 0}, "ants"),
            ({"ants": -3}, "ants"),
            ({"iterations": 0}, "iterations"),
            ({"alpha": -0.1}, "alpha and beta"),
            ({"beta": -1.0}, "alpha and beta"),
            ({"evaporation_rate": 0.0}, "evaporation_rate"),
            ({"evaporation_rate": 1.0}, "evaporation_rate"),
            ({"evaporation_rate": -0.2}, "evaporation_rate"),
            ({"pheromone_deposit": 0.0}, "pheromone_deposit"),
            ({"pheromone_deposit": -10.0}, "pheromone_deposit"),
        ],
    )
    def test_invalid_config_raises(self, kwargs: dict[str, object], match: str) -> None:
        with pytest.raises(ValueError, match=match):
            ACOConfig(**kwargs)  # type: ignore[arg-type]

    def test_default_config_is_valid(self) -> None:
        cfg = ACOConfig()
        assert cfg.ants == 20
        assert cfg.iterations == 100
        assert cfg.seed is None


class TestACOSolverBehavior:
    def test_deterministic_with_same_seed(self) -> None:
        inst = ProblemInstance.generate_random(
            n_nodes=8, vehicles=3, capacity=35.0, seed=123
        )
        cfg = ACOConfig(ants=15, iterations=30, seed=77)

        res_a = ACOSolver(cfg).solve(inst)
        res_b = ACOSolver(cfg).solve(inst)

        assert res_a.feasible == res_b.feasible
        assert res_a.routes == res_b.routes
        assert res_a.cost == pytest.approx(res_b.cost)
        assert res_a.convergence_history == res_b.convergence_history

    def test_different_seeds_can_explore_differently(self) -> None:
        inst = ProblemInstance.generate_random(
            n_nodes=10, vehicles=3, capacity=40.0, seed=11
        )
        res_1 = ACOSolver(ACOConfig(ants=10, iterations=15, seed=1)).solve(inst)
        res_2 = ACOSolver(ACOConfig(ants=10, iterations=15, seed=2)).solve(inst)

        assert res_1.feasible is True
        assert res_2.feasible is True
        assert inst.validate_solution(res_1.routes) is True
        assert inst.validate_solution(res_2.routes) is True

    @pytest.mark.parametrize("metric", ["euclidean", "manhattan"])
    def test_feasible_solution_and_convergence_history(self, metric: str) -> None:
        points = [
            Point(id=0, x=0.0, y=0.0, demand=0.0, name="Depot"),
            Point(id=1, x=10.0, y=0.0, demand=4.0),
            Point(id=2, x=10.0, y=10.0, demand=3.0),
            Point(id=3, x=0.0, y=10.0, demand=4.0),
            Point(id=4, x=-10.0, y=5.0, demand=3.0),
        ]
        inst = ProblemInstance.from_points(
            points=points, vehicles=2, capacity=10.0, metric=metric
        )
        cfg = ACOConfig(ants=20, iterations=35, alpha=1.0, beta=2.0, seed=42)

        res = ACOSolver(cfg).solve(inst)

        assert res.feasible is True
        assert math.isfinite(res.cost)
        assert res.execution_time_ms >= 0.0
        assert len(res.convergence_history) == cfg.iterations
        assert inst.validate_solution(res.routes) is True
        assert inst.calculate_route_cost(res.routes) == pytest.approx(res.cost)

        # Once a feasible solution exists, best_cost in history must not increase.
        finite_hist = [c for c in res.convergence_history if math.isfinite(c)]
        assert finite_hist
        for prev, curr in itertools.pairwise(finite_hist):
            assert curr <= prev + 1e-9

    def test_matrix_instance_asymmetric_routes_are_valid(self) -> None:
        big = 50.0
        matrix = [
            [0.0, big, 1.0, big],
            [big, 0.0, big, 3.0],
            [big, 2.0, 0.0, big],
            [4.0, big, big, 0.0],
        ]
        inst = ProblemInstance.from_matrix(
            cost_matrix=matrix,
            demands=[0.0, 1.0, 1.0, 1.0],
            vehicles=1,
            capacity=5.0,
        )
        res = ACOSolver(ACOConfig(ants=25, iterations=40, seed=5)).solve(inst)

        assert res.feasible is True
        assert inst.validate_solution(res.routes) is True
        assert inst.calculate_route_cost(res.routes) == pytest.approx(res.cost)

    def test_zero_cost_graph_is_feasible(self) -> None:
        matrix = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
        inst = ProblemInstance.from_matrix(
            matrix, [0.0, 1.0, 1.0], vehicles=1, capacity=2.0
        )
        res = ACOSolver(ACOConfig(ants=10, iterations=10, seed=9)).solve(inst)

        assert res.feasible is True
        assert res.cost == pytest.approx(0.0)
        assert inst.validate_solution(res.routes) is True

    def test_problem_instance_rejects_insufficient_fleet_capacity(self) -> None:
        points = [
            Point(id=0, x=0.0, y=0.0, demand=0.0, name="Depot"),
            Point(id=1, x=1.0, y=0.0, demand=10.0),
            Point(id=2, x=2.0, y=0.0, demand=10.0),
            Point(id=3, x=3.0, y=0.0, demand=10.0),
        ]

        with pytest.raises(
            ValueError, match="Total demand exceeds total fleet capacity"
        ):
            ProblemInstance.from_points(
                points=points, vehicles=1, capacity=15.0, metric="euclidean"
            )

    def test_aco_infeasible_bin_packing_returns_empty_routes_and_inf_cost(self) -> None:
        matrix = [
            [0.0, 1.0, 2.0, 3.0],
            [1.0, 0.0, 1.0, 2.0],
            [2.0, 1.0, 0.0, 1.0],
            [3.0, 2.0, 1.0, 0.0],
        ]
        inst = ProblemInstance.from_matrix(
            cost_matrix=matrix,
            demands=[0.0, 6.0, 6.0, 6.0],
            vehicles=2,
            capacity=10.0,
        )

        res = ACOSolver(ACOConfig(ants=10, iterations=10, seed=3)).solve(inst)

        assert res.feasible is False
        assert res.routes == []
        assert math.isinf(res.cost)
