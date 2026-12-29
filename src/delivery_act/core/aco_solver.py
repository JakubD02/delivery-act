import time
from dataclasses import dataclass

import numpy as np

from delivery_act.core.contracts import BaseSolver, SolverResult
from delivery_act.core.graph import ProblemInstance


@dataclass
class ACOConfig:
    ants: int = 20
    iterations: int = 100
    alpha: float = 1.0
    beta: float = 2.0
    evaporation_rate: float = 0.5
    pheromone_deposit: float = 100.0
    seed: int | None = None

    def __post_init__(self) -> None:
        if self.ants < 1:
            raise ValueError("ants must be >= 1")
        if self.iterations < 1:
            raise ValueError("iterations must be >= 1")
        if self.alpha < 0.0 or self.beta < 0.0:
            raise ValueError("alpha and beta must be >= 0")
        if not (0.0 < self.evaporation_rate < 1.0):
            raise ValueError("evaporation_rate must be in (0, 1)")
        if self.pheromone_deposit <= 0.0:
            raise ValueError("pheromone_deposit must be > 0")


class ACOSolver(BaseSolver):
    """Metaheuristic solver constructing capacitated depot-based routes with ants."""

    def __init__(self, config: ACOConfig | None = None):
        self.config = config if config is not None else ACOConfig()

    def solve(self, instance: ProblemInstance) -> SolverResult:
        """Run ACO iterations and return the best routes along with convergence history."""
        n = instance.n_nodes
        dist = instance.distance_matrix
        demands = instance.demands
        capacity = instance.capacity
        max_vehicles = instance.vehicles

        rng = np.random.default_rng(self.config.seed)
        pheromone = np.ones((n, n), dtype=np.float64)

        with np.errstate(divide="ignore", invalid="ignore"):
            heuristic = np.where(dist > 0.0, 1.0 / dist, 0.0)
        np.fill_diagonal(heuristic, 0.0)

        best_routes: list[list[int]] = []
        best_cost = float("inf")
        best_feasible = False
        convergence_history: list[float] = []

        start_time = time.perf_counter()

        for _ in range(self.config.iterations):
            iteration_solutions: list[tuple[list[list[int]], float, bool]] = []

            for _ in range(self.config.ants):
                routes, unvisited_count = self._construct_solution(
                    n=n,
                    dist=dist,
                    demands=demands,
                    capacity=capacity,
                    max_vehicles=max_vehicles,
                    pheromone=pheromone,
                    heuristic=heuristic,
                    rng=rng,
                )
                cost = self._evaluate_cost(
                    routes=routes,
                    dist=dist,
                    unvisited_count=unvisited_count,
                )
                feasible = (
                    unvisited_count == 0
                    and len(routes) > 0
                    and instance.validate_solution(routes)
                )
                iteration_solutions.append((routes, cost, feasible))

                if feasible and cost < best_cost:
                    best_cost = cost
                    best_routes = routes
                    best_feasible = True
                elif not best_feasible and cost < best_cost:
                    best_cost = cost
                    best_routes = routes

            self._update_pheromones(
                pheromone=pheromone,
                solutions=iteration_solutions,
            )
            convergence_history.append(best_cost)

        execution_time_ms = (time.perf_counter() - start_time) * 1000.0

        return SolverResult(
            routes=best_routes if best_feasible else [],
            cost=best_cost if best_feasible else float("inf"),
            feasible=best_feasible,
            execution_time_ms=execution_time_ms,
            convergence_history=convergence_history,
        )

    def _construct_solution(
        self,
        n: int,
        dist: np.ndarray,
        demands: np.ndarray,
        capacity: float,
        max_vehicles: int,
        pheromone: np.ndarray,
        heuristic: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[list[list[int]], int]:
        """Build a set of depot-based routes for a single ant."""
        visited = np.zeros(n, dtype=bool)
        visited[0] = True
        remaining = n - 1

        routes: list[list[int]] = []

        for _ in range(max_vehicles):
            if remaining == 0:
                break

            curr_node = 0
            curr_load = 0.0
            route = [0]

            while remaining > 0:
                candidates: list[int] = []
                weights: list[float] = []

                for nxt in range(1, n):
                    if visited[nxt]:
                        continue
                    demand = float(demands[nxt])
                    if curr_load + demand > capacity:
                        continue
                    if not np.isfinite(dist[curr_node, nxt]):
                        continue

                    tau = (
                        max(float(pheromone[curr_node, nxt]), 1e-12)
                        ** self.config.alpha
                    )
                    eta = (
                        max(float(heuristic[curr_node, nxt]), 1e-12) ** self.config.beta
                    )
                    candidates.append(nxt)
                    weights.append(tau * eta)

                if not candidates:
                    break

                total_weight = sum(weights)
                if total_weight <= 0.0:
                    chosen = int(rng.choice(candidates))
                else:
                    probs = np.asarray(weights, dtype=np.float64) / total_weight
                    chosen = int(rng.choice(candidates, p=probs))

                route.append(chosen)
                visited[chosen] = True
                curr_load += float(demands[chosen])
                curr_node = chosen
                remaining -= 1

            route.append(0)
            routes.append(route)

        return routes, remaining

    @staticmethod
    def _evaluate_cost(
        routes: list[list[int]],
        dist: np.ndarray,
        unvisited_count: int,
        penalty_per_unvisited: float = 1e6,
    ) -> float:
        """Compute total tour cost with a heavy penalty for unvisited clients."""
        total = 0.0
        for route in routes:
            for i in range(len(route) - 1):
                total += float(dist[route[i], route[i + 1]])
        total += unvisited_count * penalty_per_unvisited
        return total

    def _update_pheromones(
        self,
        pheromone: np.ndarray,
        solutions: list[tuple[list[list[int]], float, bool]],
    ) -> None:
        """Evaporate existing pheromones and deposit reinforcement from feasible ants."""
        pheromone *= 1.0 - self.config.evaporation_rate
        np.clip(pheromone, 1e-6, 1e6, out=pheromone)

        feasible_solutions = [
            (routes, cost)
            for routes, cost, feasible in solutions
            if feasible and cost > 0.0
        ]
        if not feasible_solutions:
            return

        best_routes, best_cost = min(feasible_solutions, key=lambda item: item[1])
        deposit = self.config.pheromone_deposit / best_cost

        for route in best_routes:
            for i in range(len(route) - 1):
                u, v = route[i], route[i + 1]
                pheromone[u, v] += deposit
                pheromone[v, u] += deposit
