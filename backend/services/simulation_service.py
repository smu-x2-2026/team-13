"""Performance 화면용 4대 전략 시뮬레이션 및 정지 손실 단가 민감도 분석 서비스."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List

from backend.config import BackendSettings
from backend.db import DatabaseRepository
from backend.errors import FabCheckAPIError
from backend.schemas import SensitivityRequest, SimulateRequest
from backend.services.data_store import FabCheckDataStore
from backend.services.settings_service import (
    get_effective_settings,
    settings_to_catalog_map,
)
from recommendation_engine import StoppingConfig, evaluate_strategies_on_split


def _new_run_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    suffix = uuid.uuid4().hex[:6].upper()
    return f"SIM-{stamp}-{suffix}"


class SimulationService:
    """전략 A~D 시뮬레이션 및 민감도 분석 비즈니스 서비스."""

    def __init__(
        self,
        db: DatabaseRepository,
        store: FabCheckDataStore,
        settings: BackendSettings,
    ) -> None:
        self.db = db
        self.store = store
        self.settings = settings

    def _guard_test_split(self, split: str) -> None:
        if split == "test" and not self.settings.allow_test_eval:
            raise FabCheckAPIError(
                status_code=403,
                error_code="TEST_SPLIT_LOCKED",
                message=(
                    "test 분할(360건)은 6단계 최종 1회 평가용으로 잠겨 있습니다. "
                    "개발·튜닝 중에는 split='val'을 사용하고, 최종 평가 시에만 "
                    "ALLOW_TEST_EVAL=true로 잠금을 해제하세요."
                ),
                detail={"split": split, "allow_test_eval": False},
            )

    def _validate_repeat_ids(self, repeat_ids: List[int]) -> List[int]:
        if not repeat_ids:
            raise FabCheckAPIError(
                status_code=422,
                error_code="VALIDATION_ERROR",
                message="repeat_ids는 최소 1개 이상 지정해야 합니다.",
                detail={"repeat_ids": repeat_ids},
            )
        _, outcomes_df = self.store.get_evaluation_tables()
        valid_reps = sorted(int(r) for r in outcomes_df["repeat_id"].unique())
        invalid = [r for r in repeat_ids if r not in valid_reps]
        if invalid:
            raise FabCheckAPIError(
                status_code=422,
                error_code="VALIDATION_ERROR",
                message=f"허용되지 않는 repeat_id가 포함되었습니다: {invalid}",
                detail={"allowed": valid_reps, "invalid": invalid},
            )
        return sorted(set(int(r) for r in repeat_ids))

    def run_simulation(self, payload: SimulateRequest) -> Dict[str, Any]:
        self._guard_test_split(payload.split)
        clean_reps = self._validate_repeat_ids(payload.repeat_ids)

        app_settings = get_effective_settings(
            self.db, self.store, default_model_key=self.settings.default_model_key
        )
        catalog_map = settings_to_catalog_map(app_settings)
        cfg = StoppingConfig(
            confidence_threshold=(
                payload.confidence_threshold
                if payload.confidence_threshold is not None
                else app_settings.confidence_threshold
            ),
            max_tests=(
                payload.max_tests if payload.max_tests is not None else app_settings.max_tests
            ),
            downtime_rate_krw10k_per_min=(
                payload.downtime_rate_krw10k_per_min
                if payload.downtime_rate_krw10k_per_min is not None
                else app_settings.downtime_rate_krw10k_per_min
            ),
            max_budget_krw10k=(
                payload.max_budget_krw10k
                if payload.max_budget_krw10k is not None
                else app_settings.max_budget_krw10k
            ),
            max_time_min=(
                payload.max_time_min
                if payload.max_time_min is not None
                else app_settings.max_time_min
            ),
        )

        truth_df, outcomes_df = self.store.get_evaluation_tables()
        prob_df = self.store.prob_dfs[payload.model_key]

        result = evaluate_strategies_on_split(
            prob_df=prob_df,
            outcomes_df=outcomes_df,
            truth_df=truth_df,
            catalog=catalog_map,
            likelihood=self.store.likelihood,
            split=payload.split,
            config=cfg,
            repeat_ids=clean_reps,
            seed=payload.seed,
        )

        run_id = _new_run_id()
        response = {
            "run_id": run_id,
            "model_key": payload.model_key,
            **result,
        }
        # 공개 데모는 방문자의 실행 기록을 서버에 남기지 않는다.
        if not self.settings.demo_mode:
            self.db.save_simulation_run(
                run_id=run_id,
                split=payload.split,
                model_key=payload.model_key,
                config=result["config"],
                summary={
                    "fabcheck_cost_savings_pct": result["fabcheck_cost_savings_pct"],
                    "fabcheck": result["strategies"]["fabcheck"],
                },
            )
        return response

    def run_sensitivity(self, payload: SensitivityRequest) -> Dict[str, Any]:
        self._guard_test_split(payload.split)
        clean_reps = self._validate_repeat_ids(payload.repeat_ids)

        app_settings = get_effective_settings(
            self.db, self.store, default_model_key=self.settings.default_model_key
        )
        catalog_map = settings_to_catalog_map(app_settings)
        conf_thr = (
            payload.confidence_threshold
            if payload.confidence_threshold is not None
            else app_settings.confidence_threshold
        )
        truth_df, outcomes_df = self.store.get_evaluation_tables()
        prob_df = self.store.prob_dfs[payload.model_key]

        points: List[Dict[str, Any]] = []
        for rate in payload.downtime_rates:
            cfg = StoppingConfig(
                confidence_threshold=conf_thr,
                max_tests=app_settings.max_tests,
                downtime_rate_krw10k_per_min=float(rate),
                max_budget_krw10k=app_settings.max_budget_krw10k,
                max_time_min=app_settings.max_time_min,
            )
            res = evaluate_strategies_on_split(
                prob_df=prob_df,
                outcomes_df=outcomes_df,
                truth_df=truth_df,
                catalog=catalog_map,
                likelihood=self.store.likelihood,
                split=payload.split,
                config=cfg,
                repeat_ids=clean_reps,
                seed=payload.seed,
            )
            compact_strats = {
                sname: {
                    "mean_total_cost_krw10k": sdata["mean_total_cost_krw10k"],
                    "mean_direct_fee_krw10k": sdata["mean_direct_fee_krw10k"],
                    "mean_downtime_loss_krw10k": sdata["mean_downtime_loss_krw10k"],
                    "mean_duration_min": sdata["mean_duration_min"],
                    "mean_downtime_min": sdata["mean_downtime_min"],
                    "mean_tests": sdata["mean_tests"],
                    "accuracy": sdata["accuracy"],
                    "unresolved_rate": sdata["unresolved_rate"],
                }
                for sname, sdata in res["strategies"].items()
            }
            points.append(
                {
                    "downtime_rate_krw10k_per_min": float(rate),
                    "strategies": compact_strats,
                    "fabcheck_cost_savings_pct": res["fabcheck_cost_savings_pct"],
                }
            )

        return {
            "split": payload.split,
            "model_key": payload.model_key,
            "confidence_threshold": conf_thr,
            "repeat_ids": clean_reps,
            "points": points,
        }
