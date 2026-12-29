from typing import Literal

from pydantic import BaseModel, Field, model_validator


class PointInput(BaseModel):
    id: int = Field(ge=0)
    x: float
    y: float
    demand: float = Field(default=0.0, ge=0.0)
    name: str | None = None


class ProblemInput(BaseModel):
    vehicles: int = Field(ge=1)
    capacity: float = Field(gt=0.0)
    points: list[PointInput] | None = None
    metric: Literal["euclidean", "manhattan"] = "euclidean"
    distance_matrix: list[list[float]] | None = None
    demands: list[float] | None = None

    @model_validator(mode="after")
    def validate_instance_source(self) -> ProblemInput:
        has_points = self.points is not None
        has_matrix = self.distance_matrix is not None or self.demands is not None

        if has_points and has_matrix:
            raise ValueError(
                "Provide either 'points' or both 'distance_matrix' and 'demands', not both."
            )
        if not has_points and not (
            self.distance_matrix is not None and self.demands is not None
        ):
            raise ValueError(
                "Provide either 'points' or both 'distance_matrix' and 'demands'."
            )
        return self


class ACOParams(BaseModel):
    ants: int = Field(gt=0, default=20)
    iterations: int = Field(gt=0, default=100)
    alpha: float = Field(ge=0, default=1.0)
    beta: float = Field(ge=0, default=2.0)
    evaporation_rate: float = Field(gt=0, lt=1, default=0.5)
    pheromone_deposit: float = Field(gt=0, default=100)
    seed: int | None = Field(default=None)


class ACOSolveRequest(ACOParams):
    problem: ProblemInput
    params: ACOParams = Field(default_factory=ACOParams)
    save_to_history: bool = True


class ACOSolveResponse(BaseModel):
    routes: list[list[int]]
    cost: float | None
    feasible: bool
    execution_time_ms: float
    convergence_history: list[float] = Field(default_factory=list)
    history_id: str | None = None


class ExactRequest(BaseModel):
    problem: ProblemInput
    method: Literal["brute_force", "held_karp"] = Field(default="brute_force")
    max_nodes: int = Field(default=12, ge=2)
    save_to_history: bool = True


class ExactResponse(BaseModel):
    routes: list[list[int]]
    cost: float | None
    feasible: bool
    execution_time_ms: float
    convergence_history: list[float] = Field(default_factory=list)
    history_id: str | None = None


class CompareRequest(BaseModel):
    problem: ProblemInput
    aco_params: ACOParams = Field(default_factory=ACOParams)
    method: Literal["brute_force", "held_karp"] = Field(default="brute_force")
    max_nodes: int = Field(default=12, ge=2)
    save_to_history: bool = True


class CompareResponse(BaseModel):
    aco: ACOSolveResponse
    exact: ExactResponse | None = None
    exact_error: str | None = None
    cost_diff: float | None = None
    optimality_gap_pct: float | None = None
    history_id: str | None = None


class HistoryEntry(BaseModel):
    id: str
    solver: Literal["aco", "exact", "compare"]
    feasible: bool | None = None
    cost: float | None = None
    execution_time_ms: float | None = None
    n_nodes: int | None = None
    vehicles: int | None = None
    optimality_gap_pct: float | None = None
    exact_error: str | None = None


class HistoryResponse(BaseModel):
    items: list[HistoryEntry]
    total: int
