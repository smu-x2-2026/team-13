"""신규 웨이퍼 단건 실시간 9-시나리오 AI 추론 라우터 (`POST /api/predict`)."""

from __future__ import annotations

from fastapi import APIRouter, Request

from backend.schemas import PredictRequest, PredictResponse
from backend.services.settings_service import (
    format_recommendation_item,
    get_effective_settings,
    settings_to_catalog_map,
)
from multilabel_to_nine_converter import convert_multilabel_probs_to_nine
from recommendation_engine import rank_candidate_tests
from train_cause_model_v2 import NULLABLE_SENSOR_COLS, predict_case_v2_multi
from train_nine_scenario_model_v2 import predict_case_v2_nine_scenario

router = APIRouter(prefix="/api", tags=["Realtime Inference"])


@router.post(
    "/predict",
    response_model=PredictResponse,
    summary="신규 웨이퍼 수치 실시간 9-시나리오 확률 추정 및 1순위 검사 추천",
)
def predict_single_wafer(payload: PredictRequest, request: Request) -> PredictResponse:
    store = request.app.state.store
    db = request.app.state.db
    cfg = request.app.state.settings

    feature_dict = payload.model_dump(exclude={"model_key"})
    missing_sensors = [col for col in NULLABLE_SENSOR_COLS if feature_dict.get(col) is None]

    if payload.model_key == "direct_nine_scenario":
        pred = predict_case_v2_nine_scenario(feature_dict, store.artifact_direct_nine)
        probs_all = pred["probs_all"]
        probs_fault = pred["probs_fault_only"]
        predicted_scenario = pred["predicted_scenario"]
        ent_bits = pred["entropy_bits"]
        top_features = pred["top_features"]
    else:
        raw_mc = predict_case_v2_multi(feature_dict, store.artifact_multilabel)
        conv = convert_multilabel_probs_to_nine(
            raw_mc["probs_fault"],
            temperature=float(store.artifact_converter["temperature"]),
        )
        probs_all = conv["probs_all"]
        probs_fault = conv["probs_fault_only"]
        predicted_scenario = conv["predicted_scenario"]
        ent_bits = conv["entropy_bits"]
        top_features = raw_mc["top_features"]

    app_settings = get_effective_settings(db, store, default_model_key=cfg.default_model_key)
    catalog_map = settings_to_catalog_map(app_settings)
    ranked = rank_candidate_tests(
        probs=probs_all,
        remaining_test_ids=sorted(catalog_map.keys()),
        catalog=catalog_map,
        likelihood=store.likelihood,
        downtime_rate_krw10k_per_min=app_settings.downtime_rate_krw10k_per_min,
    )
    top_rec = format_recommendation_item(1, ranked[0]) if ranked else None

    return PredictResponse(
        model_key=payload.model_key,
        predicted_scenario=predicted_scenario,
        entropy_bits=round(float(ent_bits), 6),
        probs_all={k: round(float(v), 6) for k, v in probs_all.items()},
        probs_fault_only={k: round(float(v), 6) for k, v in probs_fault.items()},
        top_features=top_features,
        missing_sensors=missing_sensors,
        top_recommendation=top_rec,
    )
