"""DATABASE_URL 추상화 영속 계층 (로컬 기본 SQLite, 배포 시 PostgreSQL 확장 경계 제공)."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _resolve_sqlite_target(database_url: str) -> str:
    if database_url in {"sqlite:///:memory:", "sqlite://"}:
        return ":memory:"
    prefix = "sqlite:///"
    if not database_url.startswith(prefix):
        raise ValueError(
            f"현재 런타임은 sqlite:/// URL을 기본 지원합니다 (PostgreSQL 전환 시 드라이버 연결 필요): {database_url}"
        )
    path_str = database_url[len(prefix) :]
    db_path = Path(path_str)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return str(db_path)


class DatabaseRepository:
    """트러블슈팅 세션, 단계별 감사 로그, 앱 설정, 시뮬레이션 이력을 영속 저장하는 Repository."""

    def __init__(self, database_url: str) -> None:
        self.database_url = database_url
        self._sqlite_target = _resolve_sqlite_target(database_url)
        # :memory: DB는 단일 커넥션을 유지해야 테이블이 사라지지 않음
        self._persistent_conn: Optional[sqlite3.Connection] = None
        if self._sqlite_target == ":memory:":
            self._persistent_conn = sqlite3.connect(":memory:", check_same_thread=False)
            self._persistent_conn.row_factory = sqlite3.Row
            self._persistent_conn.execute("PRAGMA foreign_keys = ON;")
        self.init_schema()

    def _connect(self) -> sqlite3.Connection:
        if self._persistent_conn is not None:
            return self._persistent_conn
        conn = sqlite3.connect(self._sqlite_target, timeout=5.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA busy_timeout = 5000;")
        return conn

    def close(self) -> None:
        if self._persistent_conn is not None:
            self._persistent_conn.close()
            self._persistent_conn = None

    def init_schema(self) -> None:
        conn = self._connect()
        try:
            if self._persistent_conn is None:
                # 파일 기반 SQLite의 동시 읽기/쓰기 잠금(database is locked) 완화
                conn.execute("PRAGMA journal_mode = WAL;")
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS troubleshooting_sessions (
                    session_id TEXT PRIMARY KEY,
                    case_id TEXT NOT NULL,
                    model_key TEXT NOT NULL,
                    status TEXT NOT NULL,
                    stop_reason TEXT,
                    config_json TEXT NOT NULL,
                    initial_probs_json TEXT NOT NULL,
                    current_probs_json TEXT NOT NULL,
                    predicted_scenario TEXT NOT NULL,
                    top_probability REAL NOT NULL,
                    direct_fee_krw10k REAL NOT NULL,
                    downtime_loss_krw10k REAL NOT NULL,
                    total_cost_krw10k REAL NOT NULL,
                    total_duration_min REAL NOT NULL,
                    total_downtime_min REAL NOT NULL,
                    n_tests INTEGER NOT NULL,
                    n_holds INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS session_steps (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    step_no INTEGER NOT NULL,
                    test_id TEXT NOT NULL,
                    outcome TEXT NOT NULL,
                    update_status TEXT NOT NULL,
                    expected_ig_bits REAL NOT NULL,
                    score_bits_per_krw10k REAL NOT NULL,
                    direct_fee_krw10k REAL NOT NULL,
                    downtime_loss_krw10k REAL NOT NULL,
                    total_cost_krw10k REAL NOT NULL,
                    duration_min REAL NOT NULL,
                    downtime_min REAL NOT NULL,
                    entropy_before_bits REAL NOT NULL,
                    entropy_after_bits REAL NOT NULL,
                    probs_after_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES troubleshooting_sessions(session_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_session_steps_sid
                    ON session_steps(session_id, step_no);

                CREATE TABLE IF NOT EXISTS app_settings (
                    setting_key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS simulation_runs (
                    run_id TEXT PRIMARY KEY,
                    split TEXT NOT NULL,
                    model_key TEXT NOT NULL,
                    config_json TEXT NOT NULL,
                    summary_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            conn.commit()
        finally:
            if self._persistent_conn is None:
                conn.close()

    # --- Settings CRUD ---
    def get_setting(self, key: str) -> Optional[Dict[str, Any]]:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT value_json FROM app_settings WHERE setting_key = ?", (key,)
            ).fetchone()
            return json.loads(row["value_json"]) if row else None
        finally:
            if self._persistent_conn is None:
                conn.close()

    def save_setting(self, key: str, value: Dict[str, Any]) -> None:
        now = utc_now_iso()
        conn = self._connect()
        try:
            conn.execute(
                """
                INSERT INTO app_settings (setting_key, value_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(setting_key) DO UPDATE SET
                    value_json = excluded.value_json,
                    updated_at = excluded.updated_at
                """,
                (key, json.dumps(value, ensure_ascii=False), now),
            )
            conn.commit()
        finally:
            if self._persistent_conn is None:
                conn.close()

    def delete_setting(self, key: str) -> None:
        conn = self._connect()
        try:
            conn.execute("DELETE FROM app_settings WHERE setting_key = ?", (key,))
            conn.commit()
        finally:
            if self._persistent_conn is None:
                conn.close()

    # --- Sessions CRUD ---
    def create_session(self, record: Dict[str, Any]) -> None:
        conn = self._connect()
        try:
            conn.execute(
                """
                INSERT INTO troubleshooting_sessions (
                    session_id, case_id, model_key, status, stop_reason,
                    config_json, initial_probs_json, current_probs_json,
                    predicted_scenario, top_probability,
                    direct_fee_krw10k, downtime_loss_krw10k, total_cost_krw10k,
                    total_duration_min, total_downtime_min,
                    n_tests, n_holds, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["session_id"],
                    record["case_id"],
                    record["model_key"],
                    record["status"],
                    record["stop_reason"],
                    json.dumps(record["config"], ensure_ascii=False),
                    json.dumps(record["initial_probs"], ensure_ascii=False),
                    json.dumps(record["current_probs"], ensure_ascii=False),
                    record["predicted_scenario"],
                    record["top_probability"],
                    record["direct_fee_krw10k"],
                    record["downtime_loss_krw10k"],
                    record["total_cost_krw10k"],
                    record["total_duration_min"],
                    record["total_downtime_min"],
                    record["n_tests"],
                    record["n_holds"],
                    record["created_at"],
                    record["updated_at"],
                ),
            )
            conn.commit()
        finally:
            if self._persistent_conn is None:
                conn.close()

    def append_step_and_update_session(
        self, session_update: Dict[str, Any], step: Dict[str, Any]
    ) -> None:
        conn = self._connect()
        try:
            conn.execute(
                """
                INSERT INTO session_steps (
                    session_id, step_no, test_id, outcome, update_status,
                    expected_ig_bits, score_bits_per_krw10k,
                    direct_fee_krw10k, downtime_loss_krw10k, total_cost_krw10k,
                    duration_min, downtime_min,
                    entropy_before_bits, entropy_after_bits,
                    probs_after_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    step["session_id"],
                    step["step_no"],
                    step["test_id"],
                    step["outcome"],
                    step["update_status"],
                    step["expected_ig_bits"],
                    step["score_bits_per_krw10k"],
                    step["direct_fee_krw10k"],
                    step["downtime_loss_krw10k"],
                    step["total_cost_krw10k"],
                    step["duration_min"],
                    step["downtime_min"],
                    step["entropy_before_bits"],
                    step["entropy_after_bits"],
                    json.dumps(step["probs_after"], ensure_ascii=False),
                    step["created_at"],
                ),
            )
            conn.execute(
                """
                UPDATE troubleshooting_sessions SET
                    status = ?,
                    stop_reason = ?,
                    current_probs_json = ?,
                    predicted_scenario = ?,
                    top_probability = ?,
                    direct_fee_krw10k = ?,
                    downtime_loss_krw10k = ?,
                    total_cost_krw10k = ?,
                    total_duration_min = ?,
                    total_downtime_min = ?,
                    n_tests = ?,
                    n_holds = ?,
                    updated_at = ?
                WHERE session_id = ?
                """,
                (
                    session_update["status"],
                    session_update["stop_reason"],
                    json.dumps(session_update["current_probs"], ensure_ascii=False),
                    session_update["predicted_scenario"],
                    session_update["top_probability"],
                    session_update["direct_fee_krw10k"],
                    session_update["downtime_loss_krw10k"],
                    session_update["total_cost_krw10k"],
                    session_update["total_duration_min"],
                    session_update["total_downtime_min"],
                    session_update["n_tests"],
                    session_update["n_holds"],
                    session_update["updated_at"],
                    session_update["session_id"],
                ),
            )
            conn.commit()
        finally:
            if self._persistent_conn is None:
                conn.close()

    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT * FROM troubleshooting_sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
            if row is None:
                return None
            step_rows = conn.execute(
                "SELECT * FROM session_steps WHERE session_id = ? ORDER BY step_no ASC",
                (session_id,),
            ).fetchall()
            return self._row_to_session(row, step_rows)
        finally:
            if self._persistent_conn is None:
                conn.close()

    def list_sessions(self, limit: int = 50) -> List[Dict[str, Any]]:
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT session_id, case_id, model_key, status, stop_reason,
                       predicted_scenario, top_probability, total_cost_krw10k,
                       n_tests, created_at, updated_at
                FROM troubleshooting_sessions
                ORDER BY updated_at DESC, session_id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            if self._persistent_conn is None:
                conn.close()

    def save_simulation_run(
        self,
        run_id: str,
        split: str,
        model_key: str,
        config: Dict[str, Any],
        summary: Dict[str, Any],
    ) -> None:
        conn = self._connect()
        try:
            conn.execute(
                """
                INSERT INTO simulation_runs (run_id, split, model_key, config_json, summary_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    split,
                    model_key,
                    json.dumps(config, ensure_ascii=False),
                    json.dumps(summary, ensure_ascii=False),
                    utc_now_iso(),
                ),
            )
            conn.commit()
        finally:
            if self._persistent_conn is None:
                conn.close()

    def health_ping(self) -> bool:
        conn = self._connect()
        try:
            row = conn.execute("SELECT 1 AS ok").fetchone()
            return bool(row and row["ok"] == 1)
        finally:
            if self._persistent_conn is None:
                conn.close()

    @staticmethod
    def _row_to_session(
        row: sqlite3.Row, step_rows: List[sqlite3.Row]
    ) -> Dict[str, Any]:
        steps = [
            {
                "step_no": int(sr["step_no"]),
                "test_id": str(sr["test_id"]),
                "outcome": str(sr["outcome"]),
                "update_status": str(sr["update_status"]),
                "expected_ig_bits": float(sr["expected_ig_bits"]),
                "score_bits_per_krw10k": float(sr["score_bits_per_krw10k"]),
                "direct_fee_krw10k": float(sr["direct_fee_krw10k"]),
                "downtime_loss_krw10k": float(sr["downtime_loss_krw10k"]),
                "total_cost_krw10k": float(sr["total_cost_krw10k"]),
                "duration_min": float(sr["duration_min"]),
                "downtime_min": float(sr["downtime_min"]),
                "entropy_before_bits": float(sr["entropy_before_bits"]),
                "entropy_after_bits": float(sr["entropy_after_bits"]),
                "probs_after": json.loads(sr["probs_after_json"]),
                "created_at": str(sr["created_at"]),
            }
            for sr in step_rows
        ]
        return {
            "session_id": str(row["session_id"]),
            "case_id": str(row["case_id"]),
            "model_key": str(row["model_key"]),
            "status": str(row["status"]),
            "stop_reason": row["stop_reason"],
            "config": json.loads(row["config_json"]),
            "initial_probs": json.loads(row["initial_probs_json"]),
            "current_probs": json.loads(row["current_probs_json"]),
            "predicted_scenario": str(row["predicted_scenario"]),
            "top_probability": float(row["top_probability"]),
            "direct_fee_krw10k": float(row["direct_fee_krw10k"]),
            "downtime_loss_krw10k": float(row["downtime_loss_krw10k"]),
            "total_cost_krw10k": float(row["total_cost_krw10k"]),
            "total_duration_min": float(row["total_duration_min"]),
            "total_downtime_min": float(row["total_downtime_min"]),
            "n_tests": int(row["n_tests"]),
            "n_holds": int(row["n_holds"]),
            "history": steps,
            "created_at": str(row["created_at"]),
            "updated_at": str(row["updated_at"]),
        }
