"""도메인 예외 및 FastAPI 표준 에러 응답 핸들러."""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

logger = logging.getLogger("fabcheck.backend")


class FabCheckAPIError(Exception):
    """비즈니스 규칙·도메인 오류를 표준 JSON으로 변환하기 위한 예외."""

    def __init__(
        self,
        status_code: int,
        error_code: str,
        message: str,
        detail: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_code = error_code
        self.message = message
        self.detail = detail or {}


def register_exception_handlers(app: FastAPI) -> None:
    """모든 4xx/5xx 에러를 `{error_code, message, detail}` 통일 포맷으로 반환한다."""

    @app.exception_handler(FabCheckAPIError)
    async def handle_domain_error(_: Request, exc: FabCheckAPIError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error_code": exc.error_code,
                "message": exc.message,
                "detail": exc.detail,
            },
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={
                "error_code": "VALIDATION_ERROR",
                "message": "요청 입력값이 계약 규격에 맞지 않습니다.",
                "detail": {"errors": jsonable_encoder(exc.errors())},
            },
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error on %s %s: %s", request.method, request.url.path, exc)
        return JSONResponse(
            status_code=500,
            content={
                "error_code": "INTERNAL_SERVER_ERROR",
                "message": "서버 내부 처리 중 오류가 발생했습니다.",
                "detail": {},
            },
        )
