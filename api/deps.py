from functools import lru_cache
from typing import Annotated
from uuid import uuid4

from fastapi import Depends

from api.service import ACOService, ExactService, HistoryStore, OptimizationService


@lru_cache
def get_history_store() -> HistoryStore:
    return HistoryStore()


GetHistoryStoreDep = Annotated[HistoryStore, Depends(get_history_store)]


def get_aco_service(history_store: GetHistoryStoreDep) -> ACOService:
    return ACOService(history_store=history_store)


GetACOServiceDep = Annotated[ACOService, Depends(get_aco_service)]


def get_exact_service(history_store: GetHistoryStoreDep) -> ExactService:
    return ExactService(history_store=history_store)


GetExactServiceDep = Annotated[ExactService, Depends(get_exact_service)]


def get_optimization_service(history_store: GetHistoryStoreDep) -> OptimizationService:
    return OptimizationService(history_store=history_store)


GetOptimizationServiceDep = Annotated[
    OptimizationService, Depends(get_optimization_service)
]


class InMemoryHistoryStore:
    def __init__(self) -> None:
        self._runs: dict[str, dict[str, object]] = {}

    def save_run(self, payload: dict[str, object]) -> str:
        run_id = uuid4().hex[:8]
        self._runs[run_id] = {"id": run_id, **payload}
        return run_id

    def list_runs(self) -> list[dict[str, object]]:
        return list(self._runs.values())


@lru_cache
def get_history_store() -> HistoryStore:
    return InMemoryHistoryStore()


HistoryStoreDep = Annotated[HistoryStore, Depends(get_history_store)]


def get_aco_service(store: HistoryStoreDep) -> ACOService:
    return ACOService(history_store=store)


def get_exact_service(store: HistoryStoreDep) -> ExactService:
    return ExactService(history_store=store)


def get_optimization_service(store: HistoryStoreDep) -> OptimizationService:
    return OptimizationService(history_store=store)


GetACOServiceDep = Annotated[ACOService, Depends(get_aco_service)]
GetExactServiceDep = Annotated[ExactService, Depends(get_exact_service)]
GetOptimizationServiceDep = Annotated[
    OptimizationService, Depends(get_optimization_service)
]
