"""Troubleshooting 화면용 세션·단계 진행·리포트 내보내기 라우터 (`/api/sessions/*`)."""

from __future__ import annotations

from typing import Annotated, Iterator, List, Literal

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import Response
from pydantic import ValidationError

from backend.db import DatabaseRepository
from backend.errors import FabCheckAPIError
from backend.schemas import (
    CreateSessionRequest,
    OutcomeType,
    SessionListItemSchema,
    SessionReplay,
    SessionResponse,
    SessionStepRequest,
    SimulateStepRequest,
)
from backend.services.session_service import SessionService

router = APIRouter(prefix="/api/sessions", tags=["Troubleshooting"])


def _get_service(request: Request) -> Iterator[SessionService]:
    state = request.app.state
    if not state.settings.demo_mode:
        yield SessionService(db=state.db, store=state.store, settings=state.settings)
        return
    # 공개 데모는 세션을 서버에 남기지 않는다. 브라우저가 보낸 입력 기록을 이 요청에서만
    # 쓰는 임시 DB에 재현하므로, 서버 인스턴스가 바뀌어도 점검을 이어 갈 수 있다.
    db = DatabaseRepository("sqlite:///:memory:")
    try:
        service = SessionService(db=db, store=state.store, settings=state.settings)
        saved = request.headers.get("X-Session-Replay")
        if saved:
            try:
                replay = SessionReplay.model_validate_json(saved)
            except ValidationError as exc:
                raise FabCheckAPIError(
                    status_code=422,
                    error_code="VALIDATION_ERROR",
                    message="브라우저에 저장된 점검 이력을 읽을 수 없습니다.",
                ) from exc
            service.replay(replay)
        yield service
    finally:
        db.close()


Service = Annotated[SessionService, Depends(_get_service)]


@router.post("", response_model=SessionResponse, summary="새 트러블슈팅 점검 세션 시작")
def create_session(payload: CreateSessionRequest, service: Service) -> SessionResponse:
    return service.create_session(payload)


@router.get("", response_model=List[SessionListItemSchema], summary="저장된 과거 점검 세션 목록 조회")
def list_sessions(
    service: Service,
    limit: int = Query(50, ge=1, le=200, description="최대 조회 건수"),
) -> List[SessionListItemSchema]:
    return service.list_sessions(limit=limit)


@router.get("/{session_id}", response_model=SessionResponse, summary="특정 점검 세션 현재 상태 및 이력 복원")
def get_session(session_id: str, service: Service) -> SessionResponse:
    return service.get_session(session_id)


@router.post(
    "/{session_id}/step",
    response_model=SessionResponse,
    summary="검사 결과(NORMAL/ABNORMAL/HOLD) 입력 및 베이즈 확률 갱신",
)
def apply_step(
    session_id: str, payload: SessionStepRequest, service: Service
) -> SessionResponse:
    return service.apply_step(
        session_id=session_id, test_id=payload.test_id, outcome=payload.outcome
    )


@router.post(
    "/{session_id}/preview-step",
    response_model=OutcomeType,
    summary="선택한 검사와 회차의 예시 결과만 조회 (세션 변경 없음)",
)
def preview_step(
    session_id: str, payload: SimulateStepRequest, service: Service
) -> str:
    return service.preview_step(
        session_id=session_id, test_id=payload.test_id, repeat_id=payload.repeat_id
    )


@router.post(
    "/{session_id}/simulate-step",
    response_model=SessionResponse,
    summary="시연용: 선택한 검사 1건의 잠재 결과를 꺼내어 즉시 단계 진행",
)
def simulate_step(
    session_id: str, payload: SimulateStepRequest, service: Service
) -> SessionResponse:
    return service.simulate_step(
        session_id=session_id, test_id=payload.test_id, repeat_id=payload.repeat_id
    )


@router.get("/{session_id}/export", summary="점검 이력 리포트 다운로드 (Markdown / CSV)")
def export_session(
    session_id: str,
    service: Service,
    format: Literal["markdown", "csv"] = Query("markdown", description="내보내기 형식"),
) -> Response:
    content, media_type, filename = service.export_session(session_id, fmt=format)
    return Response(
        content=content.encode("utf-8"),
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
