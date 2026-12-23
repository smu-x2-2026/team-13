"""Wafer Analysis 화면용 사례 목록·상세 라우터 (`GET /api/cases`, `GET /api/cases/{case_id}`).

진단 중 정답 누수를 차단하기 위해 truth.csv와 미실시 test_outcomes.csv는 절대 반환하지 않는다.
"""

from __future__ import annotations

from typing import List, Literal, Optional

from fastapi import APIRouter, Query, Request

from backend.errors import FabCheckAPIError
from backend.schemas import (
    CaseDetailResponse,
    CaseListItemSchema,
    CaseListResponse,
    InitialInferenceSchema,
    ModelKey,
    WaferPointSchema,
)
from recommendation_engine import NINE_SCENARIOS

router = APIRouter(prefix="/api", tags=["Wafer Analysis"])

SortByField = Literal["case_id", "NU_pct", "entropy_bits", "top_probability", "gap_nm"]
SortOrder = Literal["asc", "desc"]


@router.get("/cases", response_model=CaseListResponse, summary="웨이퍼 사례 목록 조회 (필터·정렬·검색·페이지네이션)")
def list_cases(
    request: Request,
    chamber: Optional[Literal["A", "B", "C", "D"]] = Query(None, description="챔버 필터"),
    result: Optional[Literal["FAIL", "PASS"]] = Query(None, description="규격 판정 필터"),
    split: Optional[Literal["train", "val", "test"]] = Query(None, description="데이터 분할 필터"),
    predicted_scenario: Optional[str] = Query(None, description="초기 예측 시나리오 (C00~M03)"),
    search: Optional[str] = Query(None, description="case_id / wafer_id / lot_id 부분 검색"),
    model_key: ModelKey = Query("direct_nine_scenario", description="초기 예측 모델 키"),
    sort_by: SortByField = Query("case_id", description="정렬 기준 (case_id | NU_pct | entropy_bits | top_probability | gap_nm)"),
    sort_order: SortOrder = Query("asc", description="정렬 방향 (asc | desc)"),
    page: int = Query(1, ge=1, description="페이지 번호 (1부터 시작)"),
    page_size: int = Query(20, ge=1, le=100, description="페이지당 건수 (최대 100)"),
) -> CaseListResponse:
    if predicted_scenario is not None and predicted_scenario not in NINE_SCENARIOS:
        raise FabCheckAPIError(
            status_code=422,
            error_code="VALIDATION_ERROR",
            message=f"유효하지 않은 시나리오 필터입니다: {predicted_scenario}",
            detail={"allowed": list(NINE_SCENARIOS)},
        )

    store = request.app.state.store
    df = store.model_view_dfs[model_key]

    if chamber is not None:
        df = df[df["chamber"] == chamber]
    if result is not None:
        df = df[df["result"] == result]
    if split is not None:
        df = df[df["split"] == split]
    if predicted_scenario is not None:
        df = df[df["predicted_scenario"] == predicted_scenario]
    if search:
        q = search.strip().lower()
        mask = (
            df["case_id"].str.lower().str.contains(q, regex=False)
            | df["wafer_id"].str.lower().str.contains(q, regex=False)
            | df["lot_id"].str.lower().str.contains(q, regex=False)
        )
        df = df[mask]

    ascending = sort_order == "asc"
    if sort_by != "case_id" or not ascending:
        df = df.sort_values(
            by=[sort_by, "case_id"],
            ascending=[ascending, True],
            kind="mergesort",
        )

    total = int(len(df))
    start = (page - 1) * page_size
    page_df = df.iloc[start : start + page_size]

    items: List[CaseListItemSchema] = []
    for rec in page_df.to_dict(orient="records"):
        items.append(
            CaseListItemSchema(
                case_id=str(rec["case_id"]),
                wafer_id=str(rec["wafer_id"]),
                lot_id=str(rec["lot_id"]),
                chamber=str(rec["chamber"]),
                slot=int(rec["slot"]),
                split=str(rec["split"]),
                result=str(rec["result"]),
                mean_nm=round(float(rec["mean_nm"]), 4),
                gap_nm=round(float(rec["gap_nm"]), 4),
                NU_pct=round(float(rec["NU_pct"]), 4),
                predicted_scenario=str(rec["predicted_scenario"]),
                top_probability=round(float(rec["top_probability"]), 6),
                entropy_bits=round(float(rec["entropy_bits"]), 6),
                n_missing_sensors=int(rec["n_missing_sensors"]),
            )
        )

    return CaseListResponse(total=total, page=page, page_size=page_size, items=items)


@router.get(
    "/cases/{case_id}",
    response_model=CaseDetailResponse,
    summary="단일 웨이퍼 49점 맵·센서·초기 9시나리오 확률 상세 조회 (정답 비노출)",
)
def get_case_detail(
    case_id: str,
    request: Request,
    model_key: ModelKey = Query("direct_nine_scenario", description="초기 예측 모델 키"),
) -> CaseDetailResponse:
    store = request.app.state.store
    if not store.has_case(case_id):
        raise FabCheckAPIError(
            status_code=404,
            error_code="CASE_NOT_FOUND",
            message=f"요청한 사례({case_id})를 찾을 수 없습니다.",
            detail={"case_id": case_id},
        )

    rec = store.obs_by_case[case_id]
    sensors, missing = store.get_case_sensors(case_id)
    points_raw = store.points_by_wafer[str(rec["wafer_id"])]
    inf = store.get_initial_inference(case_id, model_key=model_key)

    wafer_summary = {
        "mean_nm": round(float(rec["mean_nm"]), 4),
        "center_nm": round(float(rec["center_nm"]), 4),
        "edge_mean_nm": round(float(rec["edge_mean_nm"]), 4),
        "gap_nm": round(float(rec["gap_nm"]), 4),
        "NU_pct": round(float(rec["NU_pct"]), 4),
    }

    return CaseDetailResponse(
        case_id=str(rec["case_id"]),
        wafer_id=str(rec["wafer_id"]),
        lot_id=str(rec["lot_id"]),
        chamber=str(rec["chamber"]),
        slot=int(rec["slot"]),
        split=str(rec["split"]),
        result=str(rec["result"]),
        wafer_summary=wafer_summary,
        sensors=sensors,
        missing_sensors=missing,
        points=[WaferPointSchema(**p) for p in points_raw],
        initial_inference=InitialInferenceSchema(**inf),
    )
