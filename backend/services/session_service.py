"""Troubleshooting 세션 생명주기, 베이즈 갱신, SQLite 감사 로그 및 리포트 내보내기 서비스."""

from __future__ import annotations

import csv
import io
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np

from backend.config import BackendSettings
from backend.db import DatabaseRepository, utc_now_iso
from backend.errors import FabCheckAPIError
from backend.schemas import (
    CreateSessionRequest,
    RecommendationItemSchema,
    SessionCostSummarySchema,
    SessionListItemSchema,
    SessionReplay,
    SessionResponse,
    SessionStepRecordSchema,
    TestCatalogItemSchema,
)
from backend.services.data_store import FabCheckDataStore
from backend.services.settings_service import (
    format_recommendation_item,
    get_effective_settings,
)
from recommendation_engine import (
    NINE_SCENARIOS,
    TestSpec,
    bayesian_update,
    rank_candidate_tests,
    shannon_entropy_bits,
)


def _new_session_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    suffix = uuid.uuid4().hex[:6].upper()
    return f"SES-{stamp}-{suffix}"


def _top_scenario(probs: Dict[str, float]) -> Tuple[str, float]:
    best_sc = max(NINE_SCENARIOS, key=lambda s: (probs[s], -NINE_SCENARIOS.index(s)))
    return best_sc, float(probs[best_sc])


def _entropy_of_dict(probs: Dict[str, float]) -> float:
    vec = np.array([float(probs[s]) for s in NINE_SCENARIOS], dtype=float)
    return shannon_entropy_bits(vec)


def _catalog_from_session_config(cfg_dict: Dict[str, Any]) -> Dict[str, TestSpec]:
    out: Dict[str, TestSpec] = {}
    for item in cfg_dict["test_catalog"]:
        out[str(item["test_id"])] = TestSpec(
            test_id=str(item["test_id"]),
            target_cause_id=str(item["target_cause_id"]),
            test_name=str(item["test_name"]),
            fee_krw10k=float(item["fee_krw10k"]),
            duration_min=float(item["duration_min"]),
            downtime_min=float(item["downtime_min"]),
        )
    return out


def _feasible_remaining_tests(
    remaining: List[str],
    catalog: Dict[str, TestSpec],
    downtime_rate: float,
    cur_total_cost: float,
    cur_duration_min: float,
    max_budget: Optional[float],
    max_time: Optional[float],
) -> Tuple[List[str], Optional[str]]:
    feasible: List[str] = []
    blocked_by_budget = False
    blocked_by_time = False
    for tid in remaining:
        spec = catalog[tid]
        next_cost = cur_total_cost + spec.total_cost_krw10k(downtime_rate)
        next_time = cur_duration_min + spec.duration_min
        if max_budget is not None and next_cost > max_budget + 1e-9:
            blocked_by_budget = True
            continue
        if max_time is not None and next_time > max_time + 1e-9:
            blocked_by_time = True
            continue
        feasible.append(tid)
    if feasible:
        return feasible, None
    if blocked_by_budget:
        return [], "BUDGET_EXCEEDED"
    if blocked_by_time:
        return [], "TIME_EXCEEDED"
    return [], "NO_TESTS_REMAINING"


class SessionService:
    """트러블슈팅 세션 비즈니스 로직 서비스."""

    def __init__(
        self,
        db: DatabaseRepository,
        store: FabCheckDataStore,
        settings: BackendSettings,
    ) -> None:
        self.db = db
        self.store = store
        self.settings = settings

    def _build_session_response(self, rec: Dict[str, Any]) -> SessionResponse:
        cfg = rec["config"]
        catalog = _catalog_from_session_config(cfg)
        used = {step["test_id"] for step in rec["history"]}
        remaining = [tid for tid in sorted(catalog.keys()) if tid not in used]
        downtime_rate = float(cfg["downtime_rate_krw10k_per_min"])

        recommendations: List[RecommendationItemSchema] = []
        if rec["status"] == "IN_PROGRESS" and remaining:
            feasible, _ = _feasible_remaining_tests(
                remaining=remaining,
                catalog=catalog,
                downtime_rate=downtime_rate,
                cur_total_cost=float(rec["total_cost_krw10k"]),
                cur_duration_min=float(rec["total_duration_min"]),
                max_budget=cfg.get("max_budget_krw10k"),
                max_time=cfg.get("max_time_min"),
            )
            ranked = rank_candidate_tests(
                probs=rec["current_probs"],
                remaining_test_ids=feasible,
                catalog=catalog,
                likelihood=self.store.likelihood,
                downtime_rate_krw10k_per_min=downtime_rate,
            )
            recommendations = [
                format_recommendation_item(idx + 1, item) for idx, item in enumerate(ranked)
            ]

        return SessionResponse(
            session_id=rec["session_id"],
            case_id=rec["case_id"],
            model_key=rec["model_key"],
            status=rec["status"],
            stop_reason=rec["stop_reason"],
            predicted_scenario=rec["predicted_scenario"],
            top_probability=round(float(rec["top_probability"]), 6),
            entropy_bits=round(_entropy_of_dict(rec["current_probs"]), 6),
            current_probs={k: round(float(v), 6) for k, v in rec["current_probs"].items()},
            costs=SessionCostSummarySchema(
                direct_fee_krw10k=round(float(rec["direct_fee_krw10k"]), 4),
                downtime_loss_krw10k=round(float(rec["downtime_loss_krw10k"]), 4),
                total_cost_krw10k=round(float(rec["total_cost_krw10k"]), 4),
                total_duration_min=round(float(rec["total_duration_min"]), 4),
                total_downtime_min=round(float(rec["total_downtime_min"]), 4),
            ),
            remaining_tests=remaining,
            recommendations=recommendations,
            history=[SessionStepRecordSchema(**step) for step in rec["history"]],
            created_at=rec["created_at"],
            updated_at=rec["updated_at"],
        )

    def replay(self, saved: SessionReplay) -> None:
        """브라우저가 보관한 입력 기록을 처음부터 다시 계산해 세션을 복원한다."""
        self.create_session(saved.request, session_id=saved.session_id, at=saved.created_at)
        for step in saved.steps:
            self.apply_step(saved.session_id, step.test_id, step.outcome, at=step.at)

    def create_session(
        self,
        payload: CreateSessionRequest,
        session_id: Optional[str] = None,
        at: Optional[str] = None,
    ) -> SessionResponse:
        if not self.store.has_case(payload.case_id):
            raise FabCheckAPIError(
                status_code=404,
                error_code="CASE_NOT_FOUND",
                message=f"요청한 사례({payload.case_id})를 찾을 수 없습니다.",
                detail={"case_id": payload.case_id},
            )

        app_settings = get_effective_settings(
            self.db, self.store, default_model_key=self.settings.default_model_key
        )
        model_key = payload.model_key or app_settings.default_model_key
        conf_thr = (
            payload.confidence_threshold
            if payload.confidence_threshold is not None
            else app_settings.confidence_threshold
        )
        dt_rate = (
            payload.downtime_rate_krw10k_per_min
            if payload.downtime_rate_krw10k_per_min is not None
            else app_settings.downtime_rate_krw10k_per_min
        )
        max_tests = payload.max_tests if payload.max_tests is not None else app_settings.max_tests
        max_budget = (
            payload.max_budget_krw10k
            if payload.max_budget_krw10k is not None
            else app_settings.max_budget_krw10k
        )
        max_time = (
            payload.max_time_min if payload.max_time_min is not None else app_settings.max_time_min
        )

        # 세션 생성 시점의 검사 카탈로그 스냅샷을 함께 저장해 감사 추적성 보장
        cfg_snapshot = {
            "confidence_threshold": conf_thr,
            "downtime_rate_krw10k_per_min": dt_rate,
            "max_tests": max_tests,
            "max_budget_krw10k": max_budget,
            "max_time_min": max_time,
            "test_catalog": [
                TestCatalogItemSchema.model_validate(item).model_dump()
                for item in app_settings.test_catalog
            ],
        }

        inf = self.store.get_initial_inference(payload.case_id, model_key=model_key)
        init_probs = {k: float(v) for k, v in inf["probs_all"].items()}
        top_sc, top_p = _top_scenario(init_probs)

        catalog = _catalog_from_session_config(cfg_snapshot)
        if top_p >= conf_thr:
            status = "RESOLVED"
            stop_reason: Optional[str] = "CONFIDENCE_REACHED"
        else:
            feasible, block_reason = _feasible_remaining_tests(
                remaining=sorted(catalog.keys()),
                catalog=catalog,
                downtime_rate=dt_rate,
                cur_total_cost=0.0,
                cur_duration_min=0.0,
                max_budget=max_budget,
                max_time=max_time,
            )
            if not feasible:
                status = "UNRESOLVED"
                stop_reason = block_reason
            else:
                status = "IN_PROGRESS"
                stop_reason = None

        now = at or utc_now_iso()
        session_id = session_id or _new_session_id()
        record = {
            "session_id": session_id,
            "case_id": payload.case_id,
            "model_key": model_key,
            "status": status,
            "stop_reason": stop_reason,
            "config": cfg_snapshot,
            "initial_probs": init_probs,
            "current_probs": init_probs,
            "predicted_scenario": top_sc,
            "top_probability": top_p,
            "direct_fee_krw10k": 0.0,
            "downtime_loss_krw10k": 0.0,
            "total_cost_krw10k": 0.0,
            "total_duration_min": 0.0,
            "total_downtime_min": 0.0,
            "n_tests": 0,
            "n_holds": 0,
            "history": [],
            "created_at": now,
            "updated_at": now,
        }
        self.db.create_session(record)
        return self._build_session_response(record)

    def get_session(self, session_id: str) -> SessionResponse:
        rec = self.db.get_session(session_id)
        if rec is None:
            raise FabCheckAPIError(
                status_code=404,
                error_code="SESSION_NOT_FOUND",
                message=f"세션({session_id})을 찾을 수 없습니다.",
                detail={"session_id": session_id},
            )
        return self._build_session_response(rec)

    def list_sessions(self, limit: int = 50) -> List[SessionListItemSchema]:
        rows = self.db.list_sessions(limit=limit)
        return [SessionListItemSchema(**r) for r in rows]

    def apply_step(
        self, session_id: str, test_id: str, outcome: str, at: Optional[str] = None
    ) -> SessionResponse:
        rec = self.db.get_session(session_id)
        if rec is None:
            raise FabCheckAPIError(
                status_code=404,
                error_code="SESSION_NOT_FOUND",
                message=f"세션({session_id})을 찾을 수 없습니다.",
                detail={"session_id": session_id},
            )
        if rec["status"] != "IN_PROGRESS":
            raise FabCheckAPIError(
                status_code=400,
                error_code="SESSION_ALREADY_CLOSED",
                message=f"세션({session_id})은 이미 종료({rec['status']} / {rec['stop_reason']})되었습니다.",
                detail={"session_id": session_id, "status": rec["status"], "stop_reason": rec["stop_reason"]},
            )

        used = {step["test_id"] for step in rec["history"]}
        if test_id in used:
            raise FabCheckAPIError(
                status_code=400,
                error_code="TEST_ALREADY_USED",
                message=f"검사 {test_id}는 이미 이 세션에서 수행되었습니다(중복 갱신 방지).",
                detail={"session_id": session_id, "test_id": test_id},
            )

        cfg = rec["config"]
        catalog = _catalog_from_session_config(cfg)
        downtime_rate = float(cfg["downtime_rate_krw10k_per_min"])
        ranked = rank_candidate_tests(
            probs=rec["current_probs"],
            remaining_test_ids=[test_id],
            catalog=catalog,
            likelihood=self.store.likelihood,
            downtime_rate_krw10k_per_min=downtime_rate,
        )
        chosen = ranked[0]

        upd = bayesian_update(
            probs=rec["current_probs"],
            likelihood_for_test=self.store.likelihood[test_id],
            outcome=outcome,
        )

        # 비용·시간은 HOLD 여부와 무관하게 실제 수행분 누적
        new_direct = float(rec["direct_fee_krw10k"]) + chosen.direct_fee_krw10k
        new_dt_loss = float(rec["downtime_loss_krw10k"]) + chosen.downtime_loss_krw10k
        new_total_cost = new_direct + new_dt_loss
        new_dur = float(rec["total_duration_min"]) + chosen.duration_min
        new_dt = float(rec["total_downtime_min"]) + chosen.downtime_min
        new_n_tests = int(rec["n_tests"]) + 1
        new_n_holds = int(rec["n_holds"]) + (1 if outcome == "HOLD" else 0)

        new_probs = upd.posterior
        top_sc, top_p = _top_scenario(new_probs)
        remaining_after = [tid for tid in sorted(catalog.keys()) if tid not in used and tid != test_id]

        # 종료 조건 판정
        if upd.status == "LIKELIHOOD_ZERO_ERROR":
            new_status = "ERROR"
            new_stop: Optional[str] = "LIKELIHOOD_ZERO_ERROR"
        elif top_p >= float(cfg["confidence_threshold"]):
            new_status = "RESOLVED"
            new_stop = "CONFIDENCE_REACHED"
        elif new_n_tests >= int(cfg["max_tests"]):
            new_status = "UNRESOLVED"
            new_stop = "MAX_TESTS_REACHED"
        elif not remaining_after:
            new_status = "UNRESOLVED"
            new_stop = "NO_TESTS_REMAINING"
        else:
            feasible, block_reason = _feasible_remaining_tests(
                remaining=remaining_after,
                catalog=catalog,
                downtime_rate=downtime_rate,
                cur_total_cost=new_total_cost,
                cur_duration_min=new_dur,
                max_budget=cfg.get("max_budget_krw10k"),
                max_time=cfg.get("max_time_min"),
            )
            if not feasible:
                new_status = "UNRESOLVED"
                new_stop = block_reason
            else:
                new_status = "IN_PROGRESS"
                new_stop = None

        now = at or utc_now_iso()
        step_rec = {
            "session_id": session_id,
            "step_no": new_n_tests,
            "test_id": test_id,
            "outcome": outcome,
            "update_status": upd.status,
            "expected_ig_bits": round(chosen.expected_ig_bits, 6),
            "score_bits_per_krw10k": round(chosen.score_bits_per_krw10k, 6),
            "direct_fee_krw10k": round(chosen.direct_fee_krw10k, 4),
            "downtime_loss_krw10k": round(chosen.downtime_loss_krw10k, 4),
            "total_cost_krw10k": round(chosen.total_cost_krw10k, 4),
            "duration_min": round(chosen.duration_min, 4),
            "downtime_min": round(chosen.downtime_min, 4),
            "entropy_before_bits": round(upd.entropy_before_bits, 6),
            "entropy_after_bits": round(upd.entropy_after_bits, 6),
            "probs_after": {k: round(float(v), 6) for k, v in new_probs.items()},
            "created_at": now,
        }
        session_update = {
            "session_id": session_id,
            "status": new_status,
            "stop_reason": new_stop,
            "current_probs": new_probs,
            "predicted_scenario": top_sc,
            "top_probability": top_p,
            "direct_fee_krw10k": round(new_direct, 4),
            "downtime_loss_krw10k": round(new_dt_loss, 4),
            "total_cost_krw10k": round(new_total_cost, 4),
            "total_duration_min": round(new_dur, 4),
            "total_downtime_min": round(new_dt, 4),
            "n_tests": new_n_tests,
            "n_holds": new_n_holds,
            "updated_at": now,
        }
        self.db.append_step_and_update_session(session_update=session_update, step=step_rec)
        refreshed = self.db.get_session(session_id)
        assert refreshed is not None
        return self._build_session_response(refreshed)

    def preview_step(self, session_id: str, test_id: str, repeat_id: int) -> str:
        rec = self.db.get_session(session_id)
        if rec is None:
            raise FabCheckAPIError(
                status_code=404,
                error_code="SESSION_NOT_FOUND",
                message=f"세션({session_id})을 찾을 수 없습니다.",
                detail={"session_id": session_id},
            )
        if rec["status"] != "IN_PROGRESS":
            raise FabCheckAPIError(
                status_code=400,
                error_code="SESSION_ALREADY_CLOSED",
                message=f"세션({session_id})은 이미 종료({rec['status']})되었습니다.",
                detail={"session_id": session_id},
            )
        used = {step["test_id"] for step in rec["history"]}
        if test_id in used:
            raise FabCheckAPIError(
                status_code=400,
                error_code="TEST_ALREADY_USED",
                message=f"검사 {test_id}는 이미 이 세션에서 수행되었습니다.",
                detail={"session_id": session_id, "test_id": test_id},
            )
        return self.store.reveal_single_latent_outcome(
            case_id=rec["case_id"], test_id=test_id, repeat_id=repeat_id
        )

    def simulate_step(self, session_id: str, test_id: str, repeat_id: int) -> SessionResponse:
        outcome = self.preview_step(session_id, test_id, repeat_id)
        return self.apply_step(session_id=session_id, test_id=test_id, outcome=outcome)

    def export_session(
        self, session_id: str, fmt: Literal["markdown", "csv"]
    ) -> Tuple[str, str, str]:
        """세션 점검 이력을 Markdown 또는 CSV 텍스트와 (content_type, filename)으로 반환한다."""
        rec = self.db.get_session(session_id)
        if rec is None:
            raise FabCheckAPIError(
                status_code=404,
                error_code="SESSION_NOT_FOUND",
                message=f"세션({session_id})을 찾을 수 없습니다.",
                detail={"session_id": session_id},
            )

        if fmt == "csv":
            buf = io.StringIO()
            writer = csv.writer(buf)
            writer.writerow(
                [
                    "session_id",
                    "case_id",
                    "step_no",
                    "test_id",
                    "outcome",
                    "update_status",
                    "expected_ig_bits",
                    "score_bits_per_krw10k",
                    "direct_fee_krw10k",
                    "downtime_loss_krw10k",
                    "total_cost_krw10k",
                    "duration_min",
                    "downtime_min",
                    "entropy_before_bits",
                    "entropy_after_bits",
                    "created_at",
                ]
            )
            for s in rec["history"]:
                writer.writerow(
                    [
                        rec["session_id"],
                        rec["case_id"],
                        s["step_no"],
                        s["test_id"],
                        s["outcome"],
                        s["update_status"],
                        s["expected_ig_bits"],
                        s["score_bits_per_krw10k"],
                        s["direct_fee_krw10k"],
                        s["downtime_loss_krw10k"],
                        s["total_cost_krw10k"],
                        s["duration_min"],
                        s["downtime_min"],
                        s["entropy_before_bits"],
                        s["entropy_after_bits"],
                        s["created_at"],
                    ]
                )
            return (
                "\ufeff" + buf.getvalue(),
                "text/csv; charset=utf-8",
                f"{session_id}_report.csv",
            )

        lines = [
            f"# FabCheck 트러블슈팅 점검 리포트 (`{rec['session_id']}`)",
            "",
            f"- **사례 ID**: `{rec['case_id']}`",
            f"- **사용 모델**: `{rec['model_key']}`",
            f"- **상태 / 종료 사유**: `{rec['status']}` / `{rec['stop_reason'] or '진행 중'}`",
            f"- **최종 유력 시나리오**: `{rec['predicted_scenario']}` (`{rec['top_probability'] * 100:.2f}%`)",
            f"- **누적 총비용**: `{rec['total_cost_krw10k']:.2f}만 원` (직접비 `{rec['direct_fee_krw10k']:.2f}` + 정지손실 `{rec['downtime_loss_krw10k']:.2f}`)",
            f"- **누적 시간**: 총 소요 `{rec['total_duration_min']:.1f}분` / 실제 정지 `{rec['total_downtime_min']:.1f}분`",
            f"- **수행 검사 / 보류(HOLD)**: `{rec['n_tests']}회` / `{rec['n_holds']}회`",
            "",
            "## 최종 9개 시나리오 확률 분포",
            "",
            "| 시나리오 | 초기 확률 | 최종 확률 |",
            "| :--- | :---: | :---: |",
        ]
        for sc in NINE_SCENARIOS:
            p0 = float(rec["initial_probs"][sc]) * 100.0
            pf = float(rec["current_probs"][sc]) * 100.0
            lines.append(f"| `{sc}` | `{p0:.2f}%` | `{pf:.2f}%` |")

        lines.extend(
            [
                "",
                "## 단계별 검사 및 확률 갱신 이력",
                "",
                "| 단계 | 검사 | 결과 | 갱신 상태 | 기대 IG (bits) | 총비용 (만 원) | 정지 (분) | 엔트로피 변화 (bits) |",
                "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        if not rec["history"]:
            lines.append("| — | 수행된 추가 검사 없음 | — | — | — | 0 | 0 | — |")
        else:
            for s in rec["history"]:
                lines.append(
                    f"| {s['step_no']} | `{s['test_id']}` | `{s['outcome']}` | `{s['update_status']}` | "
                    f"`{s['expected_ig_bits']:.4f}` | `{s['total_cost_krw10k']:.1f}` | `{s['downtime_min']:.1f}` | "
                    f"`{s['entropy_before_bits']:.4f} → {s['entropy_after_bits']:.4f}` |"
                )
        lines.append("")
        return (
            "\n".join(lines),
            "text/markdown; charset=utf-8",
            f"{session_id}_report.md",
        )
