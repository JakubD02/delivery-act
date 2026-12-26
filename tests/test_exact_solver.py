"""Unit and mutation-oriented tests for delivery_act.core.exact_solver."""

from __future__ import annotations

import numpy as np
import pytest

from delivery_act.core.exact_solver import ExactSolver
from delivery_act.core.graph import ProblemInstance


class TestExactSolverConfiguration:
    def test_invalid_method_and_max_nodes_raise(self) -> None:
        with pytest.raises(ValueError, match="Unsupported method"):
            ExactSolver(method="greedy")  # type: ignore[arg-type]

        with pytest.raises(ValueError, match="max_nodes"):
            ExactSolver(max_nodes=1)

        with pytest.raises(ValueError, match="max_nodes"):
            ExactSolver(max_nodes=0)

        # Boundary: max_nodes == 2 must be allowed.
        solver = ExactSolver(max_nodes=2)
        inst = ProblemInstance.from_matrix(
            [[0, 3], [4, 0]], [0.0, 1.0], vehicles=1, capacity=1.0
        )
        res = solver.solve(inst)
        assert res.feasible is True
        assert res.routes == [[0, 1, 0]]
        assert res.cost == pytest.approx(7.0)
        assert res.convergence_history == []
        assert res.execution_time_ms >= 0.0

    def test_exceeding_max_nodes_raises(self) -> None:
        inst = ProblemInstance.generate_random(
            n_nodes=5, vehicles=1, capacity=50.0, seed=1
        )
        solver = ExactSolver(method="brute_force", max_nodes=4)
        with pytest.raises(ValueError, match="exceeding max_nodes"):
            solver.solve(inst)

    def test_held_karp_rejects_multiple_vehicles(self) -> None:
        inst = ProblemInstance.generate_random(
            n_nodes=4, vehicles=2, capacity=20.0, seed=2
        )
        solver = ExactSolver(method="held_karp")
        with pytest.raises(ValueError, match="vehicles == 1"):
            solver.solve(inst)


class TestExactSolverOptima:
    @pytest.mark.parametrize("method", ["brute_force", "held_karp"])
    def test_single_vehicle_symmetric_hand_calculated(self, method: str) -> None:
        # 4-node square of side 10: 0=(0,0), 1=(10,0), 2=(10,10), 3=(0,10).
        # Perimeter tour 0->1->2->3->0 (or reverse) costs 40; diagonals cost >40.
        matrix = [
            [0.0, 10.0, 15.0, 10.0],
            [10.0, 0.0, 10.0, 15.0],
            [15.0, 10.0, 0.0, 10.0],
            [10.0, 15.0, 10.0, 0.0],
        ]
        inst = ProblemInstance.from_matrix(
            matrix, [0.0, 2.0, 3.0, 5.0], vehicles=1, capacity=10.0
        )
        result = ExactSolver(method=method).solve(inst)  # type: ignore[arg-type]

        assert result.feasible is True
        assert result.cost == pytest.approx(40.0)
        assert result.convergence_history == []
        assert result.execution_time_ms >= 0.0
        assert inst.validate_solution(result.routes) is True
        assert inst.calculate_route_cost(result.routes) == pytest.approx(40.0)
        assert result.routes in ([[0, 1, 2, 3, 0]], [[0, 3, 2, 1, 0]])

    @pytest.mark.parametrize("method", ["brute_force", "held_karp"])
    def test_single_vehicle_asymmetric_hand_calculated(self, method: str) -> None:
        # Unique optimal directed tour: 0 -> 2 -> 1 -> 3 -> 0 = 1 + 2 + 3 + 4 = 10.
        # All other edges cost 50.
        big = 50.0
        matrix = [
            [0.0, big, 1.0, big],
            [big, 0.0, big, 3.0],
            [big, 2.0, 0.0, big],
            [4.0, big, big, 0.0],
        ]
        inst = ProblemInstance.from_matrix(
            matrix, [0.0, 1.0, 1.0, 1.0], vehicles=1, capacity=5.0
        )
        result = ExactSolver(method=method).solve(inst)  # type: ignore[arg-type]

        assert result.feasible is True
        assert result.routes == [[0, 2, 1, 3, 0]]
        assert result.cost == pytest.approx(10.0)
        assert inst.validate_solution(result.routes) is True

    def test_two_vehicles_tight_capacity_exact_boundary(self) -> None:
        # Clients 1, 2 are close together (east); clients 3, 4 are close together (west).
        # Demands [0, 4, 3, 4, 3], capacity = 7 (exact boundary 4 + 3 == 7), vehicles = 2.
        # Optimal: [0, 1, 2, 0] (cost 2 + 1 + 2 = 5) and [0, 3, 4, 0] (cost 2 + 1 + 2 = 5) => 10.
        matrix = [
            [0.0, 2.0, 2.0, 2.0, 2.0],
            [2.0, 0.0, 1.0, 10.0, 10.0],
            [2.0, 1.0, 0.0, 10.0, 10.0],
            [2.0, 10.0, 10.0, 0.0, 1.0],
            [2.0, 10.0, 10.0, 1.0, 0.0],
        ]
        inst = ProblemInstance.from_matrix(
            cost_matrix=matrix,
            demands=[0.0, 4.0, 3.0, 4.0, 3.0],
            vehicles=2,
            capacity=7.0,
        )
        result = ExactSolver(method="brute_force").solve(inst)

        assert result.feasible is True
        assert result.cost == pytest.approx(10.0)
        assert len(result.routes) == 2
        assert inst.validate_solution(result.routes) is True
        assert inst.calculate_route_cost(result.routes) == pytest.approx(10.0)

    def test_two_vehicles_asymmetric_descending_client_ids_in_route(self) -> None:
        # Unique optimal pair of directed routes:
        #   [0, 2, 4, 0] (cost 1+1+1 = 3) and [0, 3, 1, 0] (cost 1+1+1 = 3) -> total = 6.
        # Verifies symmetry breaking never misses routes where subsequent client < first client.
        big = 40.0
        matrix = np.full((5, 5), big, dtype=np.float64)
        np.fill_diagonal(matrix, 0.0)
        for u, v in [(0, 2), (2, 4), (4, 0), (0, 3), (3, 1), (1, 0)]:
            matrix[u, v] = 1.0

        inst = ProblemInstance.from_matrix(
            cost_matrix=matrix,
            demands=[0.0, 5.0, 5.0, 5.0, 5.0],
            vehicles=2,
            capacity=10.0,
        )
        result = ExactSolver(method="brute_force").solve(inst)

        assert result.feasible is True
        assert result.cost == pytest.approx(6.0)
        assert result.routes == [[0, 2, 4, 0], [0, 3, 1, 0]]
        assert inst.validate_solution(result.routes) is True

    def test_uses_fewer_vehicles_when_cheaper(self) -> None:
        # 3 vehicles available, but 1 single tour 0->1->2->0 costs 3 vs two trips costing 4.
        matrix = [
            [0.0, 1.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
        ]
        inst = ProblemInstance.from_matrix(
            matrix, [0.0, 2.0, 2.0], vehicles=3, capacity=10.0
        )
        result = ExactSolver(method="brute_force").solve(inst)

        assert result.feasible is True
        assert result.cost == pytest.approx(3.0)
        assert len(result.routes) == 1
        assert inst.validate_solution(result.routes) is True

    def test_zero_cost_graph_is_still_feasible(self) -> None:
        matrix = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
        inst = ProblemInstance.from_matrix(
            matrix, [0.0, 1.0, 1.0], vehicles=1, capacity=2.0
        )

        for method in ("brute_force", "held_karp"):
            res = ExactSolver(method=method).solve(inst)  # type: ignore[arg-type]
            assert res.feasible is True
            assert res.cost == pytest.approx(0.0)
            assert inst.validate_solution(res.routes) is True

    def test_infeasible_bin_packing_returns_infeasible_result(self) -> None:
        # Aggregate check passes (sum=18 <= 2*10, max=6 <= 10),
        # yet 3 items of demand 6 cannot fit into 2 vehicles of capacity 10.
        matrix = [
            [0, 1, 2, 3],
            [1, 0, 1, 2],
            [2, 1, 0, 1],
            [3, 2, 1, 0],
        ]
        inst = ProblemInstance.from_matrix(
            cost_matrix=matrix,
            demands=[0.0, 6.0, 6.0, 6.0],
            vehicles=2,
            capacity=10.0,
        )
        result = ExactSolver(method="brute_force").solve(inst)

        assert result.feasible is False
        assert result.routes == []
        assert result.cost == float("inf")
        assert result.convergence_history == []
        assert result.execution_time_ms >= 0.0

    @pytest.mark.parametrize("n_nodes", [5, 6])
    def test_brute_force_and_held_karp_match_on_euclidean_and_asymmetric_graphs(
        self, n_nodes: int
    ) -> None:
        euclid_inst = ProblemInstance.generate_random(
            n_nodes=n_nodes,
            vehicles=1,
            capacity=100.0,
            seed=42 + n_nodes,
        )
        bf_res = ExactSolver(method="brute_force").solve(euclid_inst)
        hk_res = ExactSolver(method="held_karp").solve(euclid_inst)

        assert bf_res.feasible is True
        assert hk_res.feasible is True
        assert bf_res.cost == pytest.approx(hk_res.cost)
        assert euclid_inst.validate_solution(bf_res.routes) is True
        assert euclid_inst.validate_solution(hk_res.routes) is True
        assert euclid_inst.calculate_route_cost(hk_res.routes) == pytest.approx(
            hk_res.cost
        )

        # Also cross-check on an asymmetric random cost matrix.
        rng = np.random.default_rng(100 + n_nodes)
        asym_matrix = rng.uniform(1.0, 20.0, size=(n_nodes, n_nodes))
        np.fill_diagonal(asym_matrix, 0.0)
        asym_inst = ProblemInstance.from_matrix(
            cost_matrix=asym_matrix,
            demands=[0.0] + [1.0] * (n_nodes - 1),
            vehicles=1,
            capacity=float(n_nodes),
        )
        bf_asym = ExactSolver(method="brute_force").solve(asym_inst)
        hk_asym = ExactSolver(method="held_karp").solve(asym_inst)
        assert bf_asym.cost == pytest.approx(hk_asym.cost)
        assert asym_inst.calculate_route_cost(hk_asym.routes) == pytest.approx(
            hk_asym.cost
        )
