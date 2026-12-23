"""Troubleshooting 화면용 세션·단계 진행·리포트 내보내기 라우터 (`/api/sessions/*`)."""

from __future__ import annotations

from typing import List, Literal

from fastapi import APIRouter, Query, Request
from fastapi.responses import Response

from backend.schemas import (
    CreateSessionRequest,
    OutcomeType,
    SessionListItemSchema,
    SessionResponse,
    SessionStepRequest,
    SimulateStepRequest,
)
from backend.services.session_service import SessionService

router = APIRouter(prefix="/api/sessions", tags=["Troubleshooting"])


def _get_service(request: Request) -> SessionService:
    return SessionService(
        db=request.app.state.db,
        store=request.app.state.store,
        settings=request.app.state.settings,
    )


@router.post("", response_model=SessionResponse, summary="새 트러블슈팅 점검 세션 시작")
def create_session(payload: CreateSessionRequest, request: Request) -> SessionResponse:
    return _get_service(request).create_session(payload)


@router.get("", response_model=List[SessionListItemSchema], summary="저장된 과거 점검 세션 목록 조회")
def list_sessions(
    request: Request,
    limit: int = Query(50, ge=1, le=200, description="최대 조회 건수"),
) -> List[SessionListItemSchema]:
    return _get_service(request).list_sessions(limit=limit)


@router.get("/{session_id}", response_model=SessionResponse, summary="특정 점검 세션 현재 상태 및 이력 복원")
def get_session(session_id: str, request: Request) -> SessionResponse:
    return _get_service(request).get_session(session_id)


@router.post(
    "/{session_id}/step",
    response_model=SessionResponse,
    summary="검사 결과(NORMAL/ABNORMAL/HOLD) 입력 및 베이즈 확률 갱신",
)
def apply_step(
    session_id: str, payload: SessionStepRequest, request: Request
) -> SessionResponse:
    return _get_service(request).apply_step(
        session_id=session_id, test_id=payload.test_id, outcome=payload.outcome
    )


@router.post(
    "/{session_id}/preview-step",
    response_model=OutcomeType,
    summary="선택한 검사와 회차의 예시 결과만 조회 (세션 변경 없음)",
)
def preview_step(
    session_id: str, payload: SimulateStepRequest, request: Request
) -> str:
    return _get_service(request).preview_step(
        session_id=session_id, test_id=payload.test_id, repeat_id=payload.repeat_id
    )


@router.post(
    "/{session_id}/simulate-step",
    response_model=SessionResponse,
    summary="시연용: 선택한 검사 1건의 잠재 결과를 꺼내어 즉시 단계 진행",
)
def simulate_step(
    session_id: str, payload: SimulateStepRequest, request: Request
) -> SessionResponse:
    return _get_service(request).simulate_step(
        session_id=session_id, test_id=payload.test_id, repeat_id=payload.repeat_id
    )


@router.get("/{session_id}/export", summary="점검 이력 리포트 다운로드 (Markdown / CSV)")
def export_session(
    session_id: str,
    request: Request,
    format: Literal["markdown", "csv"] = Query("markdown", description="내보내기 형식"),
) -> Response:
    content, media_type, filename = _get_service(request).export_session(session_id, fmt=format)
    return Response(
        content=content.encode("utf-8"),
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
