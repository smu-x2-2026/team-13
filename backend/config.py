"""환경변수 기반 백엔드 설정 관리."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = REPO_ROOT / "data" / "generated" / "v2"
DEFAULT_DB_PATH = REPO_ROOT / "data" / "fabcheck_backend.db"


def _parse_bool(raw: str | None, default: bool = False) -> bool:
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


DEFAULT_CORS_ORIGINS: Tuple[str, ...] = (
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
)


def _parse_origins(raw: str | None) -> Tuple[str, ...]:
    if not raw:
        return DEFAULT_CORS_ORIGINS
    items = [part.strip() for part in raw.split(",") if part.strip()]
    return tuple(items) if items else DEFAULT_CORS_ORIGINS


@dataclass(frozen=True)
class BackendSettings:
    """FabCheck FastAPI 실행 설정."""

    data_dir: Path = DEFAULT_DATA_DIR
    database_url: str = f"sqlite:///{DEFAULT_DB_PATH}"
    cors_origins: Tuple[str, ...] = DEFAULT_CORS_ORIGINS
    allow_test_eval: bool = False
    demo_mode: bool = False
    default_model_key: str = "direct_nine_scenario"

    @classmethod
    def from_env(cls) -> "BackendSettings":
        data_dir_env = os.getenv("FABCHECK_DATA_DIR")
        data_dir = Path(data_dir_env).expanduser().resolve() if data_dir_env else DEFAULT_DATA_DIR
        db_url = os.getenv("DATABASE_URL", f"sqlite:///{DEFAULT_DB_PATH}")
        return cls(
            data_dir=data_dir,
            database_url=db_url,
            cors_origins=_parse_origins(os.getenv("CORS_ORIGINS")),
            allow_test_eval=_parse_bool(os.getenv("ALLOW_TEST_EVAL"), default=False),
            demo_mode=_parse_bool(os.getenv("DEMO_MODE"), default=False),
            default_model_key=os.getenv("DEFAULT_MODEL_KEY", "direct_nine_scenario"),
        )

    @property
    def db_backend(self) -> str:
        lower = self.database_url.lower()
        if lower.startswith("sqlite"):
            return "sqlite"
        if lower.startswith("postgresql") or lower.startswith("postgres"):
            return "postgresql"
        return "unknown"
