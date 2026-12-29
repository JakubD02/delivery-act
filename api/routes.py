from typing import Literal

from fastapi import APIRouter, HTTPException, Query, status

from api.deps import (
    GetACOServiceDep,
    GetExactServiceDep,
    GetOptimizationServiceDep,
    HistoryStoreDep,
)
from api.schemas import (
    ACOSolveRequest,
    ACOSolveResponse,
    CompareRequest,
    CompareResponse,
    ExactRequest,
    ExactResponse,
    HistoryEntry,
    HistoryResponse,
)
from api.service import ACOService, ExactService, OptimizationService

router = APIRouter(prefix="/api/v1", tags=["routing"])


@router.post("/solve/aco", response_model=ACOSolveResponse)
def solve_with_aco(
    payload: ACOSolveRequest, service: ACOService = GetACOServiceDep
) -> ACOSolveResponse:
    try:
        return service.solve(payload)
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(e),
        ) from e


@router.post("/solve/exact", response_model=ExactResponse)
def solve_with_exact(
    payload: ExactRequest, service: ExactService = GetExactServiceDep
) -> ExactResponse:
    try:
        return service.solve(payload)
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(e),
        ) from e


@router.post("/compare", response_model=CompareResponse)
def compare_solutions(
    payload: CompareRequest,
    service: OptimizationService = GetOptimizationServiceDep,
) -> CompareResponse:
    try:
        return service.compare(payload)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc


@router.get("/history", response_model=HistoryResponse)
def get_history(
    store: HistoryStoreDep,
    solver: Literal["aco", "exact", "compare"] | None = None,
    limit: int = Query(default=20, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> HistoryResponse:
    records = list(reversed(store.list_runs()))
    if solver is not None:
        records = [r for r in records if r.get("solver") == solver]

    total = len(records)
    page = records[offset : offset + limit]
    items = [HistoryEntry.model_validate(r) for r in page]
    return HistoryResponse(items=items, total=total)
