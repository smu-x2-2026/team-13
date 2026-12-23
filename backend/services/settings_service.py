"""앱 설정 조회·저장 및 추천 근거 문장 생성 공용 서비스."""

from __future__ import annotations

from typing import Dict, List

from backend.db import DatabaseRepository
from backend.schemas import AppSettingsSchema, RecommendationItemSchema, TestCatalogItemSchema
from backend.services.data_store import FabCheckDataStore
from recommendation_engine import RecommendationItem, StoppingConfig, TestSpec

SETTINGS_DB_KEY = "fabcheck_app_settings"


def build_default_settings(
    store: FabCheckDataStore, default_model_key: str = "direct_nine_scenario"
) -> AppSettingsSchema:
    catalog_items: List[TestCatalogItemSchema] = []
    for tid in sorted(store.default_catalog.keys()):
        spec = store.default_catalog[tid]
        catalog_items.append(
            TestCatalogItemSchema(
                test_id=spec.test_id,
                target_cause_id=spec.target_cause_id,
                test_name=spec.test_name,
                fee_krw10k=spec.fee_krw10k,
                duration_min=spec.duration_min,
                downtime_min=spec.downtime_min,
            )
        )
    return AppSettingsSchema(
        downtime_rate_krw10k_per_min=1.0,
        confidence_threshold=0.90,
        max_tests=5,
        max_budget_krw10k=None,
        max_time_min=None,
        default_model_key=default_model_key,  # type: ignore[arg-type]
        test_catalog=catalog_items,
    )


def get_effective_settings(
    db: DatabaseRepository,
    store: FabCheckDataStore,
    default_model_key: str = "direct_nine_scenario",
) -> AppSettingsSchema:
    saved = db.get_setting(SETTINGS_DB_KEY)
    if saved is None:
        return build_default_settings(store, default_model_key=default_model_key)
    return AppSettingsSchema.model_validate(saved)


def settings_to_catalog_map(app_settings: AppSettingsSchema) -> Dict[str, TestSpec]:
    return {
        item.test_id: TestSpec(
            test_id=item.test_id,
            target_cause_id=item.target_cause_id,
            test_name=item.test_name,
            fee_krw10k=item.fee_krw10k,
            duration_min=item.duration_min,
            downtime_min=item.downtime_min,
        )
        for item in app_settings.test_catalog
    }


def settings_to_stopping_config(app_settings: AppSettingsSchema) -> StoppingConfig:
    return StoppingConfig(
        confidence_threshold=app_settings.confidence_threshold,
        max_tests=app_settings.max_tests,
        downtime_rate_krw10k_per_min=app_settings.downtime_rate_krw10k_per_min,
        max_budget_krw10k=app_settings.max_budget_krw10k,
        max_time_min=app_settings.max_time_min,
    )


def format_recommendation_item(rank: int, item: RecommendationItem) -> RecommendationItemSchema:
    if rank == 1:
        rationale = (
            f"총비용 {item.total_cost_krw10k:g}만 원(직접비 {item.direct_fee_krw10k:g} + "
            f"정지손실 {item.downtime_loss_krw10k:g}) 대비 기대 정보이득 {item.expected_ig_bits:.4f} bits로 "
            f"효율({item.score_bits_per_krw10k:.5f} bit/만 원)이 가장 높습니다."
        )
    else:
        rationale = (
            f"총비용 {item.total_cost_krw10k:g}만 원(정지 {item.downtime_min:g}분), "
            f"기대 정보이득 {item.expected_ig_bits:.4f} bits, "
            f"효율 {item.score_bits_per_krw10k:.5f} bit/만 원 ({rank}순위)."
        )
    return RecommendationItemSchema(
        rank=rank,
        test_id=item.test_id,
        test_name=item.test_name,
        expected_ig_bits=round(item.expected_ig_bits, 6),
        direct_fee_krw10k=round(item.direct_fee_krw10k, 4),
        downtime_loss_krw10k=round(item.downtime_loss_krw10k, 4),
        total_cost_krw10k=round(item.total_cost_krw10k, 4),
        duration_min=round(item.duration_min, 4),
        downtime_min=round(item.downtime_min, 4),
        score_bits_per_krw10k=round(item.score_bits_per_krw10k, 6),
        p_abnormal_pred=round(item.p_abnormal_pred, 6),
        p_normal_pred=round(item.p_normal_pred, 6),
        rationale=rationale,
    )
