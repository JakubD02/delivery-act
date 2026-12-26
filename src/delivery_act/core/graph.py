"""CVRP problem instance model, validation, I/O loaders, and generator."""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from delivery_act.core.contracts import Point


@dataclass
class ProblemInstance:
    """Validated CVRP instance with depot at index 0 and clients at 1..n-1."""

    distance_matrix: NDArray[np.float64]
    demands: NDArray[np.float64]
    vehicles: int
    capacity: float
    depot: int = 0
    points: list[Point] | None = None

    def __post_init__(self) -> None:
        """Normalize arrays to float64 and enforce all CVRP domain invariants."""
        self.distance_matrix = np.asarray(self.distance_matrix, dtype=np.float64)
        self.demands = np.asarray(self.demands, dtype=np.float64)

        if (
            self.distance_matrix.ndim != 2
            or self.distance_matrix.shape[0] != self.distance_matrix.shape[1]
        ):
            raise ValueError("distance_matrix must be a square 2D array")

        if (
            self.demands.ndim != 1
            or self.demands.shape[0] != self.distance_matrix.shape[0]
        ):
            raise ValueError("demands must be a 1D array matching distance_matrix size")

        if self.n_nodes < 2:
            raise ValueError(
                "ProblemInstance must have at least 2 nodes (depot and 1 client)"
            )

        if self.depot != 0:
            raise ValueError("depot must always be 0")

        if not np.all(np.isfinite(self.distance_matrix)):
            raise ValueError("distance_matrix must contain only finite values")

        if not np.all(np.isfinite(self.demands)):
            raise ValueError("demands must contain only finite values")

        if np.any(self.distance_matrix < 0.0):
            raise ValueError("distance_matrix must not contain negative weights")

        if np.any(self.demands < 0.0):
            raise ValueError("demands must not contain negative values")

        if self.demands[0] != 0.0:
            raise ValueError("Depot demand (demands[0]) must be 0.0")

        if self.vehicles < 1:
            raise ValueError("vehicles must be >= 1")

        if not math.isfinite(self.capacity) or self.capacity <= 0.0:
            raise ValueError("capacity must be a finite number > 0")

        if np.any(self.demands > self.capacity):
            raise ValueError("Single node demand exceeds vehicle capacity")

        if float(np.sum(self.demands)) > self.vehicles * self.capacity:
            raise ValueError(
                "Total demand exceeds total fleet capacity (vehicles * capacity)"
            )

        if self.points is not None and len(self.points) != self.n_nodes:
            raise ValueError("points length must match n_nodes")

    @property
    def n_nodes(self) -> int:
        """Total number of nodes including the depot."""
        return int(self.distance_matrix.shape[0])

    @property
    def is_symmetric(self) -> bool:
        """Return True if the distance matrix is symmetric within float tolerance."""
        return bool(np.allclose(self.distance_matrix, self.distance_matrix.T))

    @classmethod
    def from_points(
        cls,
        points: list[Point],
        vehicles: int,
        capacity: float,
        metric: str = "euclidean",
    ) -> ProblemInstance:
        """Construct a ProblemInstance from 2D points with IDs strictly 0..n-1."""
        if len(points) < 2:
            raise ValueError("At least 2 points are required")

        if [p.id for p in points] != list(range(len(points))):
            raise ValueError("Point IDs must be strictly sequential 0..n-1")

        coords = np.array([[p.x, p.y] for p in points], dtype=np.float64)
        diff = coords[:, None, :] - coords[None, :, :]

        if metric == "euclidean":
            dist_matrix = np.hypot(diff[:, :, 0], diff[:, :, 1])
        elif metric == "manhattan":
            dist_matrix = np.abs(diff[:, :, 0]) + np.abs(diff[:, :, 1])
        else:
            raise ValueError(
                f"Unsupported metric: {metric!r}. Expected 'euclidean' or 'manhattan'."
            )

        demands = np.array([p.demand for p in points], dtype=np.float64)
        return cls(
            distance_matrix=dist_matrix,
            demands=demands,
            vehicles=vehicles,
            capacity=capacity,
            depot=0,
            points=list(points),
        )

    @classmethod
    def from_matrix(
        cls,
        cost_matrix: ArrayLike,
        demands: Sequence[float] | NDArray[np.float64],
        vehicles: int,
        capacity: float,
    ) -> ProblemInstance:
        """Construct a ProblemInstance directly from a cost matrix and demands."""
        return cls(
            distance_matrix=np.asarray(cost_matrix, dtype=np.float64),
            demands=np.asarray(demands, dtype=np.float64),
            vehicles=vehicles,
            capacity=capacity,
            depot=0,
            points=None,
        )

    def to_json(self, filepath: str | Path) -> None:
        """Serialize the ProblemInstance to a UTF-8 JSON file."""
        payload: dict[str, Any] = {
            "distance_matrix": self.distance_matrix.tolist(),
            "demands": self.demands.tolist(),
            "vehicles": self.vehicles,
            "capacity": self.capacity,
            "depot": self.depot,
            "points": [asdict(p) for p in self.points]
            if self.points is not None
            else None,
        }
        Path(filepath).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def from_json(cls, filepath: str | Path) -> ProblemInstance:
        """Load a ProblemInstance from a JSON file created by to_json or a points spec."""
        data = json.loads(Path(filepath).read_text(encoding="utf-8"))

        if "distance_matrix" in data:
            raw_points = data.get("points")
            points = (
                [Point(**p) for p in raw_points] if raw_points is not None else None
            )
            return cls(
                distance_matrix=np.asarray(data["distance_matrix"], dtype=np.float64),
                demands=np.asarray(data["demands"], dtype=np.float64),
                vehicles=int(data["vehicles"]),
                capacity=float(data["capacity"]),
                depot=int(data.get("depot", 0)),
                points=points,
            )

        if "points" in data and data["points"] is not None:
            points = [Point(**p) for p in data["points"]]
            return cls.from_points(
                points=points,
                vehicles=int(data["vehicles"]),
                capacity=float(data["capacity"]),
                metric=str(data.get("metric", "euclidean")),
            )

        raise ValueError("JSON must contain either 'distance_matrix' or 'points'")

    @classmethod
    def from_csv(
        cls,
        filepath: str | Path,
        vehicles: int,
        capacity: float,
        metric: str = "euclidean",
    ) -> ProblemInstance:
        """Load a ProblemInstance from a CSV file with columns id,x,y,demand[,name]."""
        required_columns = {"id", "x", "y", "demand"}
        with Path(filepath).open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None or not required_columns.issubset(
                reader.fieldnames
            ):
                raise ValueError("CSV must contain required columns: id, x, y, demand")

            points: list[Point] = []
            for row in reader:
                raw_name = row.get("name")
                name = raw_name if raw_name else None
                points.append(
                    Point(
                        id=int(row["id"]),
                        x=float(row["x"]),
                        y=float(row["y"]),
                        demand=float(row["demand"]),
                        name=name,
                    )
                )

        return cls.from_points(
            points=points,
            vehicles=vehicles,
            capacity=capacity,
            metric=metric,
        )

    @classmethod
    def generate_random(
        cls,
        n_nodes: int,
        vehicles: int,
        capacity: float,
        seed: int = 42,
        coord_range: tuple[float, float] = (0.0, 100.0),
    ) -> ProblemInstance:
        """Generate a deterministic, guaranteed-feasible synthetic CVRP instance."""
        if n_nodes < 2:
            raise ValueError("n_nodes must be >= 2")
        if vehicles < 1:
            raise ValueError("vehicles must be >= 1")
        if not math.isfinite(capacity) or capacity <= 0.0:
            raise ValueError("capacity must be a finite number > 0")
        low, high = coord_range
        if not (math.isfinite(low) and math.isfinite(high)) or low >= high:
            raise ValueError("coord_range must be finite with low < high")

        rng = np.random.default_rng(seed)
        coords = rng.uniform(low, high, size=(n_nodes, 2))

        # Partition clients into at most `vehicles` buckets, each <= 0.9 * capacity,
        # so both aggregate bounds and exact bin-packing feasibility hold.
        demands = np.zeros(n_nodes, dtype=np.float64)
        active_vehicles = min(vehicles, n_nodes - 1)
        for bucket in range(active_vehicles):
            client_indices = list(range(1 + bucket, n_nodes, active_vehicles))
            weights = rng.uniform(0.2, 1.0, size=len(client_indices))
            target_load = float(rng.uniform(0.3, 0.9)) * capacity
            scaled = (weights / float(np.sum(weights))) * target_load
            for idx, value in zip(client_indices, scaled, strict=True):
                demands[idx] = float(value)

        points = [
            Point(
                id=i,
                x=float(coords[i, 0]),
                y=float(coords[i, 1]),
                demand=float(demands[i]),
                name="Depot" if i == 0 else f"Client {i}",
            )
            for i in range(n_nodes)
        ]
        return cls.from_points(
            points=points,
            vehicles=vehicles,
            capacity=capacity,
            metric="euclidean",
        )

    def calculate_route_cost(self, routes: list[list[int]]) -> float:
        """Compute total travel cost across all given routes."""
        total_cost = 0.0
        for route in routes:
            for i in range(len(route) - 1):
                total_cost += float(self.distance_matrix[route[i], route[i + 1]])
        return total_cost

    def validate_solution(self, routes: list[list[int]]) -> bool:
        """Verify closure on depot 0, exact single visit of clients 1..n-1, fleet and capacity."""
        if len(routes) > self.vehicles:
            return False

        visited: set[int] = set()
        for route in routes:
            if len(route) < 3:
                return False
            if route[0] != self.depot or route[-1] != self.depot:
                return False

            route_load = 0.0
            for node in route[1:-1]:
                if node < 1 or node >= self.n_nodes or node in visited:
                    return False
                visited.add(node)
                route_load += float(self.demands[node])

            if route_load > self.capacity:
                return False

        return len(visited) == self.n_nodes - 1
