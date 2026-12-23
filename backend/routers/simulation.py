"""Performance 화면용 전략 비교 시뮬레이션·민감도 분석 라우터 (`/api/simulate*`)."""

from __future__ import annotations

from fastapi import APIRouter, Request

from backend.schemas import (
    SensitivityRequest,
    SensitivityResponse,
    SimulateRequest,
    SimulateResponse,
)
from backend.services.simulation_service import SimulationService

router = APIRouter(prefix="/api", tags=["Performance Simulation"])


def _get_service(request: Request) -> SimulationService:
    return SimulationService(
        db=request.app.state.db,
        store=request.app.state.store,
        settings=request.app.state.settings,
    )


@router.post(
    "/simulate",
    response_model=SimulateResponse,
    summary="4대 전략(무작위·최저비용·최대IG·FabCheck) 비교 시뮬레이션",
)
def run_simulation(payload: SimulateRequest, request: Request) -> SimulateResponse:
    return SimulateResponse.model_validate(_get_service(request).run_simulation(payload))


@router.post(
    "/simulate/sensitivity",
    response_model=SensitivityResponse,
    summary="정지 손실 단가(r) 변동에 따른 4대 전략 민감도 분석",
)
def run_sensitivity(payload: SensitivityRequest, request: Request) -> SensitivityResponse:
    return SensitivityResponse.model_validate(_get_service(request).run_sensitivity(payload))
