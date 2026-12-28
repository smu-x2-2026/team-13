"""시스템 헬스체크 라우터 (`GET /api/health`)."""

from __future__ import annotations

from fastapi import APIRouter, Request

from backend.errors import FabCheckAPIError
from backend.schemas import HealthResponse

router = APIRouter(prefix="/api", tags=["System"])


@router.get("/health", response_model=HealthResponse, summary="백엔드·데이터·DB 상태 확인")
def get_health(request: Request) -> HealthResponse:
    repo = request.app.state.db
    store = request.app.state.store
    settings = request.app.state.settings

    if not repo.health_ping():
        raise FabCheckAPIError(
            status_code=503,
            error_code="DB_UNAVAILABLE",
            message="데이터베이스 연결 상태를 확인할 수 없습니다.",
        )

    return HealthResponse(
        status="ok",
        dataset_version=store.dataset_version,
        default_model=settings.default_model_key,
        n_cases_loaded=store.n_cases,
        db_backend=settings.db_backend,
        allow_test_eval=settings.allow_test_eval,
        demo_mode=settings.demo_mode,
    )
