"""Exact CVRP/TSP solver implementing brute-force backtracking and Held-Karp DP."""

from __future__ import annotations

import time
from typing import Literal

import numpy as np

from delivery_act.core.contracts import BaseSolver, SolverResult
from delivery_act.core.graph import ProblemInstance


class ExactSolver(BaseSolver):
    """Exact solver supporting CVRP brute-force search and TSP Held-Karp DP."""

    def __init__(
        self,
        method: Literal["brute_force", "held_karp"] = "brute_force",
        max_nodes: int = 12,
    ) -> None:
        if method not in ("brute_force", "held_karp"):
            raise ValueError(
                f"Unsupported method: {method!r}. Expected 'brute_force' or 'held_karp'."
            )
        if max_nodes < 2:
            raise ValueError("max_nodes must be >= 2")

        self.method = method
        self.max_nodes = max_nodes

    def solve(self, instance: ProblemInstance) -> SolverResult:
        """Compute the exact global optimum for the given ProblemInstance."""
        if instance.n_nodes > self.max_nodes:
            raise ValueError(
                f"Instance has {instance.n_nodes} nodes, exceeding max_nodes={self.max_nodes}"
            )

        if self.method == "held_karp" and instance.vehicles != 1:
            raise ValueError(
                "held_karp supports only single-vehicle TSP (vehicles == 1)"
            )

        start_time = time.perf_counter()
        if self.method == "brute_force":
            routes, cost = self._solve_brute_force(instance)
        else:
            routes, cost = self._solve_held_karp(instance)
        execution_time_ms = (time.perf_counter() - start_time) * 1000.0

        feasible = len(routes) > 0 and instance.validate_solution(routes)
        return SolverResult(
            routes=routes if feasible else [],
            cost=cost if feasible else float("inf"),
            feasible=feasible,
            execution_time_ms=execution_time_ms,
            convergence_history=[],
        )

    def _solve_brute_force(
        self, instance: ProblemInstance
    ) -> tuple[list[list[int]], float]:
        """Find exact CVRP optimum via recursive search with capacity and symmetry pruning."""
        n = instance.n_nodes
        dist = instance.distance_matrix
        demands = instance.demands
        capacity = instance.capacity
        max_vehicles = instance.vehicles
        all_visited = (1 << (n - 1)) - 1

        best_cost = float("inf")
        best_routes: list[list[int]] = []

        def dfs(
            visited_mask: int,
            curr_node: int,
            curr_load: float,
            curr_cost: float,
            used_vehicles: int,
            min_next_first: int,
            curr_route: list[int],
            completed_routes: list[list[int]],
        ) -> None:
            nonlocal best_cost, best_routes

            if curr_cost >= best_cost:
                return

            if curr_node != 0:
                close_cost = curr_cost + float(dist[curr_node, 0])
                closed_route = [*curr_route, 0]
                if visited_mask == all_visited:
                    if close_cost < best_cost:
                        best_cost = close_cost
                        best_routes = [*completed_routes, closed_route]
                    return
                if used_vehicles < max_vehicles:
                    completed_routes.append(closed_route)
                    dfs(
                        visited_mask=visited_mask,
                        curr_node=0,
                        curr_load=0.0,
                        curr_cost=close_cost,
                        used_vehicles=used_vehicles,
                        min_next_first=min_next_first,
                        curr_route=[0],
                        completed_routes=completed_routes,
                    )
                    completed_routes.pop()

                for client in range(1, n):
                    bit = 1 << (client - 1)
                    if visited_mask & bit:
                        continue
                    new_load = curr_load + float(demands[client])
                    if new_load <= capacity:
                        curr_route.append(client)
                        dfs(
                            visited_mask=visited_mask | bit,
                            curr_node=client,
                            curr_load=new_load,
                            curr_cost=curr_cost + float(dist[curr_node, client]),
                            used_vehicles=used_vehicles,
                            min_next_first=min_next_first,
                            curr_route=curr_route,
                            completed_routes=completed_routes,
                        )
                        curr_route.pop()
            else:
                # Enforce strictly increasing first client per route to break k! vehicle symmetry.
                for client in range(min_next_first, n):
                    bit = 1 << (client - 1)
                    if visited_mask & bit:
                        continue
                    curr_route.append(client)
                    dfs(
                        visited_mask=visited_mask | bit,
                        curr_node=client,
                        curr_load=float(demands[client]),
                        curr_cost=curr_cost + float(dist[0, client]),
                        used_vehicles=used_vehicles + 1,
                        min_next_first=client + 1,
                        curr_route=curr_route,
                        completed_routes=completed_routes,
                    )
                    curr_route.pop()

        dfs(
            visited_mask=0,
            curr_node=0,
            curr_load=0.0,
            curr_cost=0.0,
            used_vehicles=0,
            min_next_first=1,
            curr_route=[0],
            completed_routes=[],
        )
        return best_routes, best_cost

    def _solve_held_karp(
        self, instance: ProblemInstance
    ) -> tuple[list[list[int]], float]:
        """Solve single-vehicle TSP exactly using O(n^2 * 2^n) Held-Karp bitmask DP."""
        n = instance.n_nodes
        m = n - 1
        dist = instance.distance_matrix
        size = 1 << m

        dp = np.full((size, m), np.inf, dtype=np.float64)
        parent = np.full((size, m), -1, dtype=np.int32)

        for i in range(m):
            dp[1 << i, i] = dist[0, i + 1]

        for mask in range(1, size):
            for last in range(m):
                if not (mask & (1 << last)):
                    continue
                curr_val = float(dp[mask, last])
                if curr_val == float("inf"):
                    continue
                for nxt in range(m):
                    if mask & (1 << nxt):
                        continue
                    new_mask = mask | (1 << nxt)
                    cand = curr_val + float(dist[last + 1, nxt + 1])
                    if cand < dp[new_mask, nxt]:
                        dp[new_mask, nxt] = cand
                        parent[new_mask, nxt] = last

        full_mask = size - 1
        best_cost = float("inf")
        best_last = -1
        for last in range(m):
            cand = float(dp[full_mask, last] + dist[last + 1, 0])
            if cand < best_cost:
                best_cost = cand
                best_last = last

        order: list[int] = []
        mask = full_mask
        curr = best_last
        while curr != -1:
            order.append(curr + 1)
            prev = int(parent[mask, curr])
            mask ^= 1 << curr
            curr = prev
        order.reverse()

        return [[0, *order, 0]], best_cost
