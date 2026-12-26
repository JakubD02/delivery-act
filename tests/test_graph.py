"""Unit and mutation-oriented tests for delivery_act.core.contracts and graph."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

from delivery_act.core.contracts import BaseSolver, Point, SolverResult
from delivery_act.core.exact_solver import ExactSolver
from delivery_act.core.graph import ProblemInstance


def _triangle_points() -> list[Point]:
    return [
        Point(id=0, x=0.0, y=0.0, demand=0.0, name="Depot"),
        Point(id=1, x=3.0, y=0.0, demand=4.0, name="A"),
        Point(id=2, x=3.0, y=4.0, demand=6.0, name="B"),
    ]


class TestContracts:
    def test_point_defaults_and_immutability(self) -> None:
        p = Point(id=0, x=1.5, y=2.5)
        assert p.id == 0
        assert p.x == 1.5
        assert p.y == 2.5
        assert p.demand == 0.0
        assert p.name is None

        with pytest.raises(dataclasses.FrozenInstanceError):
            p.x = 9.0  # type: ignore[misc]

    def test_solver_result_default_convergence_history_is_isolated(self) -> None:
        r1 = SolverResult(
            routes=[[0, 1, 0]], cost=10.0, feasible=True, execution_time_ms=1.0
        )
        r2 = SolverResult(
            routes=[[0, 1, 0]], cost=10.0, feasible=True, execution_time_ms=2.0
        )
        assert r1.convergence_history == []
        r1.convergence_history.append(10.0)
        assert r2.convergence_history == []

    def test_base_solver_is_abstract(self) -> None:
        with pytest.raises(TypeError):
            BaseSolver()  # type: ignore[abstract]


class TestProblemInstanceValidation:
    def test_minimal_valid_instance_and_exact_capacity_boundaries(self) -> None:
        # Boundary: n_nodes == 2, vehicles == 1, demand == capacity, sum == vehicles * capacity.
        inst = ProblemInstance.from_matrix(
            cost_matrix=[[0, 5], [5, 0]],
            demands=[0, 10],
            vehicles=1,
            capacity=10.0,
        )
        assert inst.n_nodes == 2
        assert inst.depot == 0
        assert inst.points is None
        assert inst.distance_matrix.dtype == np.float64
        assert inst.demands.dtype == np.float64
        assert inst.is_symmetric is True

    def test_zero_client_demand_and_zero_weights_are_valid(self) -> None:
        inst = ProblemInstance.from_matrix(
            cost_matrix=[[0.0, 0.0], [0.0, 0.0]],
            demands=[0.0, 0.0],
            vehicles=1,
            capacity=1.0,
        )
        assert inst.n_nodes == 2

    def test_non_2d_or_non_square_matrix_raises(self) -> None:
        with pytest.raises(ValueError, match="square 2D"):
            ProblemInstance(
                distance_matrix=np.array([0.0, 1.0]),
                demands=np.array([0.0, 1.0]),
                vehicles=1,
                capacity=5.0,
            )
        with pytest.raises(ValueError, match="square 2D"):
            ProblemInstance(
                distance_matrix=np.zeros((2, 3)),
                demands=np.array([0.0, 1.0]),
                vehicles=1,
                capacity=5.0,
            )

    def test_demands_dimension_or_length_mismatch_raises(self) -> None:
        with pytest.raises(ValueError, match="1D array"):
            ProblemInstance(
                distance_matrix=np.zeros((2, 2)),
                demands=np.zeros((2, 1)),
                vehicles=1,
                capacity=5.0,
            )
        with pytest.raises(ValueError, match="matching"):
            ProblemInstance.from_matrix(
                cost_matrix=[[0, 1], [1, 0]],
                demands=[0, 1, 2],
                vehicles=1,
                capacity=5.0,
            )

    def test_fewer_than_two_nodes_raises(self) -> None:
        with pytest.raises(ValueError, match="at least 2"):
            ProblemInstance.from_matrix(
                cost_matrix=[[0.0]],
                demands=[0.0],
                vehicles=1,
                capacity=5.0,
            )

    def test_non_zero_depot_raises(self) -> None:
        with pytest.raises(ValueError, match="depot"):
            ProblemInstance(
                distance_matrix=np.array([[0.0, 1.0], [1.0, 0.0]]),
                demands=np.array([0.0, 1.0]),
                vehicles=1,
                capacity=5.0,
                depot=1,
            )

    @pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf")])
    def test_non_finite_matrix_or_demands_raises(self, bad_val: float) -> None:
        with pytest.raises(ValueError, match="finite"):
            ProblemInstance.from_matrix(
                cost_matrix=[[0.0, bad_val], [1.0, 0.0]],
                demands=[0.0, 1.0],
                vehicles=1,
                capacity=5.0,
            )
        with pytest.raises(ValueError, match="finite"):
            ProblemInstance.from_matrix(
                cost_matrix=[[0.0, 1.0], [1.0, 0.0]],
                demands=[0.0, bad_val],
                vehicles=1,
                capacity=5.0,
            )

    def test_negative_weight_or_demand_raises(self) -> None:
        with pytest.raises(ValueError, match="negative weights"):
            ProblemInstance.from_matrix(
                cost_matrix=[[0.0, -0.1], [1.0, 0.0]],
                demands=[0.0, 1.0],
                vehicles=1,
                capacity=5.0,
            )
        with pytest.raises(ValueError, match="negative values"):
            ProblemInstance.from_matrix(
                cost_matrix=[[0.0, 1.0], [1.0, 0.0]],
                demands=[0.0, -0.5],
                vehicles=1,
                capacity=5.0,
            )

    def test_nonzero_depot_demand_raises(self) -> None:
        with pytest.raises(ValueError, match="demands\\[0\\]"):
            ProblemInstance.from_matrix(
                cost_matrix=[[0.0, 1.0], [1.0, 0.0]],
                demands=[0.5, 1.0],
                vehicles=1,
                capacity=5.0,
            )

    @pytest.mark.parametrize("bad_vehicles", [0, -2])
    def test_invalid_vehicles_raises(self, bad_vehicles: int) -> None:
        with pytest.raises(ValueError, match="vehicles"):
            ProblemInstance.from_matrix(
                cost_matrix=[[0.0, 1.0], [1.0, 0.0]],
                demands=[0.0, 1.0],
                vehicles=bad_vehicles,
                capacity=5.0,
            )

    @pytest.mark.parametrize("bad_capacity", [0.0, -3.0, float("inf"), float("nan")])
    def test_invalid_capacity_raises(self, bad_capacity: float) -> None:
        with pytest.raises(ValueError, match="capacity"):
            ProblemInstance.from_matrix(
                cost_matrix=[[0.0, 1.0], [1.0, 0.0]],
                demands=[0.0, 0.0],
                vehicles=1,
                capacity=bad_capacity,
            )

    def test_single_demand_exceeding_capacity_raises(self) -> None:
        # Total demand 11 <= 2 * 10, but client 1 demand 11 > 10.
        with pytest.raises(ValueError, match="Single node demand"):
            ProblemInstance.from_matrix(
                cost_matrix=[[0, 1, 1], [1, 0, 1], [1, 1, 0]],
                demands=[0.0, 11.0, 0.0],
                vehicles=2,
                capacity=10.0,
            )

    def test_total_demand_exceeding_fleet_capacity_raises(self) -> None:
        # Each demand <= 10, but 6 + 5 = 11 > 1 * 10.
        with pytest.raises(ValueError, match="Total demand"):
            ProblemInstance.from_matrix(
                cost_matrix=[[0, 1, 1], [1, 0, 1], [1, 1, 0]],
                demands=[0.0, 6.0, 5.0],
                vehicles=1,
                capacity=10.0,
            )

    def test_points_length_mismatch_raises(self) -> None:
        with pytest.raises(ValueError, match="points length"):
            ProblemInstance(
                distance_matrix=np.array([[0.0, 1.0], [1.0, 0.0]]),
                demands=np.array([0.0, 1.0]),
                vehicles=1,
                capacity=5.0,
                points=[Point(id=0, x=0.0, y=0.0)],
            )

    def test_is_symmetric_property(self) -> None:
        sym = ProblemInstance.from_matrix(
            cost_matrix=[[0.0, 2.0, 5.0], [2.0, 0.0, 3.0], [5.0, 3.0, 0.0]],
            demands=[0.0, 1.0, 1.0],
            vehicles=1,
            capacity=5.0,
        )
        asym = ProblemInstance.from_matrix(
            cost_matrix=[[0.0, 2.0, 5.0], [7.0, 0.0, 3.0], [5.0, 3.0, 0.0]],
            demands=[0.0, 1.0, 1.0],
            vehicles=1,
            capacity=5.0,
        )
        assert sym.is_symmetric is True
        assert asym.is_symmetric is False


class TestProblemInstanceFactoriesAndIO:
    def test_from_points_euclidean_and_manhattan_precision(self) -> None:
        pts = _triangle_points()
        euclid = ProblemInstance.from_points(
            pts, vehicles=1, capacity=10.0, metric="euclidean"
        )
        manhattan = ProblemInstance.from_points(
            pts, vehicles=1, capacity=10.0, metric="manhattan"
        )

        # 0=(0,0), 1=(3,0), 2=(3,4) -> d(0,1)=3, d(1,2)=4, d(0,2)=5 (Euclid) vs 7 (Manhattan)
        assert euclid.distance_matrix[0, 0] == pytest.approx(0.0)
        assert euclid.distance_matrix[0, 1] == pytest.approx(3.0)
        assert euclid.distance_matrix[1, 2] == pytest.approx(4.0)
        assert euclid.distance_matrix[0, 2] == pytest.approx(5.0)
        assert euclid.distance_matrix[2, 0] == pytest.approx(5.0)
        assert euclid.is_symmetric is True
        assert euclid.demands.tolist() == [0.0, 4.0, 6.0]
        assert euclid.points == pts

        assert manhattan.distance_matrix[0, 1] == pytest.approx(3.0)
        assert manhattan.distance_matrix[1, 2] == pytest.approx(4.0)
        assert manhattan.distance_matrix[0, 2] == pytest.approx(7.0)
        assert manhattan.distance_matrix[2, 0] == pytest.approx(7.0)

        # Ensure internal points list is decoupled from caller mutations.
        pts.append(Point(id=3, x=1.0, y=1.0))
        assert euclid.points is not None
        assert len(euclid.points) == 3

    def test_from_points_validation_errors(self) -> None:
        with pytest.raises(ValueError, match="At least 2"):
            ProblemInstance.from_points([Point(0, 0.0, 0.0)], vehicles=1, capacity=10.0)

        with pytest.raises(ValueError, match="0..n-1"):
            ProblemInstance.from_points(
                [Point(1, 0.0, 0.0), Point(2, 1.0, 1.0, demand=1.0)],
                vehicles=1,
                capacity=10.0,
            )

        with pytest.raises(ValueError, match="0..n-1"):
            ProblemInstance.from_points(
                [Point(1, 1.0, 1.0, demand=1.0), Point(0, 0.0, 0.0)],
                vehicles=1,
                capacity=10.0,
            )

        with pytest.raises(ValueError, match="Unsupported metric"):
            ProblemInstance.from_points(
                _triangle_points(), vehicles=1, capacity=10.0, metric="l2"
            )

    def test_json_round_trip_with_and_without_points(self, tmp_path: Path) -> None:
        with_pts = ProblemInstance.from_points(
            _triangle_points(), vehicles=2, capacity=6.0
        )
        p1 = tmp_path / "with_points.json"
        with_pts.to_json(p1)
        loaded1 = ProblemInstance.from_json(p1)
        assert np.allclose(loaded1.distance_matrix, with_pts.distance_matrix)
        assert np.allclose(loaded1.demands, with_pts.demands)
        assert loaded1.vehicles == 2
        assert loaded1.capacity == 6.0
        assert loaded1.depot == 0
        assert loaded1.points == with_pts.points

        matrix_only = ProblemInstance.from_matrix(
            cost_matrix=[[0.0, 4.0], [9.0, 0.0]],
            demands=[0.0, 3.0],
            vehicles=1,
            capacity=5.0,
        )
        p2 = tmp_path / "matrix_only.json"
        matrix_only.to_json(p2)
        loaded2 = ProblemInstance.from_json(p2)
        assert np.allclose(loaded2.distance_matrix, matrix_only.distance_matrix)
        assert np.allclose(loaded2.demands, matrix_only.demands)
        assert loaded2.points is None

    def test_from_json_points_only_and_invalid_payload(self, tmp_path: Path) -> None:
        pts_json = tmp_path / "points_only.json"
        pts_json.write_text(
            json.dumps(
                {
                    "points": [
                        {"id": 0, "x": 0.0, "y": 0.0, "demand": 0.0},
                        {"id": 1, "x": 3.0, "y": 4.0, "demand": 2.0, "name": "C1"},
                    ],
                    "vehicles": 1,
                    "capacity": 5.0,
                    "metric": "manhattan",
                }
            ),
            encoding="utf-8",
        )
        inst = ProblemInstance.from_json(pts_json)
        assert inst.distance_matrix[0, 1] == pytest.approx(7.0)
        assert inst.points is not None
        assert inst.points[1].name == "C1"

        bad_json = tmp_path / "bad.json"
        bad_json.write_text(
            json.dumps({"vehicles": 1, "capacity": 5.0}), encoding="utf-8"
        )
        with pytest.raises(ValueError, match="distance_matrix"):
            ProblemInstance.from_json(bad_json)

    def test_from_csv_valid_and_invalid(self, tmp_path: Path) -> None:
        csv_file = tmp_path / "nodes.csv"
        csv_file.write_text(
            "id,x,y,demand,name\n0,0,0,0,Depot\n1,3,4,5,\n",
            encoding="utf-8",
        )
        inst = ProblemInstance.from_csv(
            csv_file, vehicles=1, capacity=5.0, metric="euclidean"
        )
        assert inst.n_nodes == 2
        assert inst.distance_matrix[0, 1] == pytest.approx(5.0)
        assert inst.points is not None
        assert inst.points[0].name == "Depot"
        assert inst.points[1].name is None

        csv_no_name = tmp_path / "no_name.csv"
        csv_no_name.write_text("id,x,y,demand\n0,0,0,0\n1,1,2,3\n", encoding="utf-8")
        inst2 = ProblemInstance.from_csv(
            csv_no_name, vehicles=1, capacity=5.0, metric="manhattan"
        )
        assert inst2.distance_matrix[0, 1] == pytest.approx(3.0)
        assert inst2.points is not None
        assert inst2.points[0].name is None

        bad_csv = tmp_path / "bad.csv"
        bad_csv.write_text("id,x,y\n0,0,0\n1,1,1\n", encoding="utf-8")
        with pytest.raises(ValueError, match="required columns"):
            ProblemInstance.from_csv(bad_csv, vehicles=1, capacity=5.0)

    def test_generate_random_deterministic_and_feasible(self) -> None:
        inst1 = ProblemInstance.generate_random(
            n_nodes=5,
            vehicles=2,
            capacity=20.0,
            seed=123,
            coord_range=(10.0, 50.0),
        )
        inst2 = ProblemInstance.generate_random(
            n_nodes=5,
            vehicles=2,
            capacity=20.0,
            seed=123,
            coord_range=(10.0, 50.0),
        )
        inst3 = ProblemInstance.generate_random(
            n_nodes=5,
            vehicles=2,
            capacity=20.0,
            seed=999,
            coord_range=(10.0, 50.0),
        )

        assert np.array_equal(inst1.distance_matrix, inst2.distance_matrix)
        assert np.array_equal(inst1.demands, inst2.demands)
        assert not np.array_equal(inst1.distance_matrix, inst3.distance_matrix)

        assert inst1.n_nodes == 5
        assert inst1.demands[0] == 0.0
        assert np.all(inst1.demands[1:] > 0.0)
        assert np.max(inst1.demands) <= 20.0
        assert np.sum(inst1.demands) <= 40.0
        assert inst1.points is not None
        assert inst1.points[0].name == "Depot"
        assert inst1.points[1].name == "Client 1"
        for pt in inst1.points:
            assert 10.0 <= pt.x <= 50.0
            assert 10.0 <= pt.y <= 50.0

        # Generated instance must actually be CVRP-feasible (bin-packing solvable).
        result = ExactSolver(method="brute_force").solve(inst1)
        assert result.feasible is True

        # More vehicles than clients must also work cleanly.
        many_v = ProblemInstance.generate_random(
            n_nodes=3, vehicles=5, capacity=10.0, seed=7
        )
        assert many_v.n_nodes == 3
        assert many_v.vehicles == 5

    @pytest.mark.parametrize(
        ("n_nodes", "vehicles", "capacity", "coord_range"),
        [
            (1, 1, 10.0, (0.0, 10.0)),
            (3, 0, 10.0, (0.0, 10.0)),
            (3, 1, 0.0, (0.0, 10.0)),
            (3, 1, float("inf"), (0.0, 10.0)),
            (3, 1, 10.0, (10.0, 10.0)),
            (3, 1, 10.0, (20.0, 10.0)),
            (3, 1, 10.0, (float("-inf"), 10.0)),
        ],
    )
    def test_generate_random_invalid_args_raise(
        self,
        n_nodes: int,
        vehicles: int,
        capacity: float,
        coord_range: tuple[float, float],
    ) -> None:
        with pytest.raises(ValueError):
            ProblemInstance.generate_random(
                n_nodes=n_nodes,
                vehicles=vehicles,
                capacity=capacity,
                coord_range=coord_range,
            )


class TestRouteCostAndValidation:
    def test_calculate_route_cost_asymmetric_and_empty(self) -> None:
        inst = ProblemInstance.from_matrix(
            cost_matrix=[
                [0.0, 2.0, 10.0],
                [5.0, 0.0, 3.0],
                [4.0, 8.0, 0.0],
            ],
            demands=[0.0, 2.0, 3.0],
            vehicles=2,
            capacity=5.0,
        )
        assert inst.calculate_route_cost([]) == 0.0
        # 0->1 (2) + 1->2 (3) + 2->0 (4) = 9
        assert inst.calculate_route_cost([[0, 1, 2, 0]]) == pytest.approx(9.0)
        # 0->2 (10) + 2->1 (8) + 1->0 (5) = 23 (proves directionality)
        assert inst.calculate_route_cost([[0, 2, 1, 0]]) == pytest.approx(23.0)
        # Two routes: (2 + 5) + (10 + 4) = 21
        assert inst.calculate_route_cost([[0, 1, 0], [0, 2, 0]]) == pytest.approx(21.0)

    def test_validate_solution_valid_and_invalid_cases(self) -> None:
        inst = ProblemInstance.from_matrix(
            cost_matrix=[
                [0, 1, 1, 1],
                [1, 0, 1, 1],
                [1, 1, 0, 1],
                [1, 1, 1, 0],
            ],
            demands=[0.0, 4.0, 6.0, 5.0],
            vehicles=2,
            capacity=10.0,
        )

        # Valid: exact capacity boundary (4 + 6 == 10) and exact fleet size (2 == 2).
        assert inst.validate_solution([[0, 1, 2, 0], [0, 3, 0]]) is True

        # Valid: fewer routes than vehicles when total fits.
        small = ProblemInstance.from_matrix(
            cost_matrix=[[0, 1, 1], [1, 0, 1], [1, 1, 0]],
            demands=[0.0, 4.0, 6.0],
            vehicles=2,
            capacity=10.0,
        )
        assert small.validate_solution([[0, 1, 2, 0]]) is True

        # Invalid cases:
        assert inst.validate_solution([]) is False
        assert (
            inst.validate_solution([[0, 1, 0], [0, 2, 0], [0, 3, 0]]) is False
        )  # > vehicles
        assert (
            inst.validate_solution([[0, 0], [0, 1, 2, 3, 0]]) is False
        )  # degenerate route
        assert inst.validate_solution([[1, 2, 0], [0, 3, 0]]) is False  # bad start
        assert inst.validate_solution([[0, 1, 2], [0, 3, 0]]) is False  # bad end
        assert (
            inst.validate_solution([[0, 1, 0, 2, 0], [0, 3, 0]]) is False
        )  # inner depot
        assert (
            inst.validate_solution([[0, -1, 2, 0], [0, 3, 0]]) is False
        )  # negative client
        assert (
            inst.validate_solution([[0, 1, 4, 0], [0, 2, 3, 0]]) is False
        )  # out-of-range
        assert (
            inst.validate_solution([[0, 1, 1, 0], [0, 2, 3, 0]]) is False
        )  # duplicate in route
        assert (
            inst.validate_solution([[0, 1, 2, 0], [0, 2, 3, 0]]) is False
        )  # duplicate across
        assert inst.validate_solution([[0, 1, 2, 0]]) is False  # missing client 3
        assert (
            inst.validate_solution([[0, 2, 3, 0], [0, 1, 0]]) is False
        )  # load 11 > capacity 10
