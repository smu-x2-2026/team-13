"""Settings 화면용 검사 단가·정지 손실·종료 기준 조회/수정/초기화 라우터 (`/api/settings*`)."""

from __future__ import annotations

from fastapi import APIRouter, Request

from backend.errors import FabCheckAPIError
from backend.schemas import AppSettingsSchema
from backend.services.settings_service import (
    SETTINGS_DB_KEY,
    build_default_settings,
    get_effective_settings,
)

router = APIRouter(prefix="/api/settings", tags=["Settings"])


@router.get("", response_model=AppSettingsSchema, summary="현재 검사 단가·정지 손실·종료 기준 조회")
def get_settings(request: Request) -> AppSettingsSchema:
    return get_effective_settings(
        db=request.app.state.db,
        store=request.app.state.store,
        default_model_key=request.app.state.settings.default_model_key,
    )


@router.put("", response_model=AppSettingsSchema, summary="검사 단가·정지 손실·종료 기준 영구 저장")
def update_settings(payload: AppSettingsSchema, request: Request) -> AppSettingsSchema:
    expected_ids = {"T01", "T02", "T03", "T04", "T05"}
    given_ids = [item.test_id for item in payload.test_catalog]
    if len(given_ids) != len(set(given_ids)) or set(given_ids) != expected_ids:
        raise FabCheckAPIError(
            status_code=422,
            error_code="VALIDATION_ERROR",
            message="test_catalog에는 T01~T05 5개 검사가 중복 없이 모두 포함되어야 합니다.",
            detail={"expected": sorted(expected_ids), "given": given_ids},
        )

    request.app.state.db.save_setting(SETTINGS_DB_KEY, payload.model_dump())
    return payload


@router.post("/reset", response_model=AppSettingsSchema, summary="명세서 확정 기본 설정으로 초기화")
def reset_settings(request: Request) -> AppSettingsSchema:
    request.app.state.db.delete_setting(SETTINGS_DB_KEY)
    return build_default_settings(
        store=request.app.state.store,
        default_model_key=request.app.state.settings.default_model_key,
    )
