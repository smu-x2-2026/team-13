"""FabCheck FastAPI 애플리케이션 진입점 및 앱 팩토리."""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Optional

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware

from backend.config import BackendSettings
from backend.db import DatabaseRepository
from backend.errors import register_exception_handlers
from backend.routers import cases, dashboard, health, predict, sessions, simulation
from backend.routers import settings as settings_router
from backend.services.data_store import FabCheckDataStore

logger = logging.getLogger("fabcheck.backend")


def create_app(settings: Optional[BackendSettings] = None) -> FastAPI:
    """테스트와 운영 환경에서 동일하게 재사용할 수 있는 FastAPI 앱 팩토리."""
    cfg = settings if settings is not None else BackendSettings.from_env()

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        store = FabCheckDataStore(data_dir=cfg.data_dir)
        db = DatabaseRepository(database_url=cfg.database_url)
        app_instance.state.settings = cfg
        app_instance.state.store = store
        app_instance.state.db = db
        logger.info(
            "FabCheck backend ready: version=%s cases=%d db=%s",
            store.dataset_version,
            store.n_cases,
            cfg.db_backend,
        )
        try:
            yield
        finally:
            db.close()

    app_instance = FastAPI(
        title="FabCheck AI Backend API",
        version="2.2.0",
        description=(
            "300 mm PECVD 박막 두께 불균일 원인 확률 추정(공식 9개 시나리오) 및 "
            "비용 대비 기대 정보이득(IG_j / C_j) 순차 검사 추천 백엔드 API"
        ),
        lifespan=lifespan,
    )

    app_instance.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.cors_origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app_instance.middleware("http")
    async def add_observability_headers(request: Request, call_next: Any) -> Response:
        req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        start = time.perf_counter()
        response: Response = await call_next(request)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        response.headers["X-Request-ID"] = req_id
        response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
        return response

    register_exception_handlers(app_instance)
    app_instance.include_router(health.router)
    app_instance.include_router(dashboard.router)
    app_instance.include_router(cases.router)
    app_instance.include_router(predict.router)
    app_instance.include_router(sessions.router)
    app_instance.include_router(simulation.router)
    app_instance.include_router(settings_router.router)
    return app_instance


# `uvicorn backend.main:app --reload --port 8000` 실행용 기본 인스턴스
app = create_app()
