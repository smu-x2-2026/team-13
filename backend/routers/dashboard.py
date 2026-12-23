"""Dashboard 화면용 공정 현황 요약 라우터 (`GET /api/dashboard`)."""

from __future__ import annotations

from typing import List

from fastapi import APIRouter, Query, Request

from backend.schemas import (
    ChamberStatSchema,
    DashboardResponse,
    DashboardSummarySchema,
    LotTrendItemSchema,
    ModelKey,
    ScenarioCountSchema,
    SplitFilter,
)
from recommendation_engine import NINE_SCENARIOS
from train_cause_model_v2 import NULLABLE_SENSOR_COLS

router = APIRouter(prefix="/api", tags=["Dashboard"])


@router.get("/dashboard", response_model=DashboardResponse, summary="챔버·로트별 공정 불량 현황 요약")
def get_dashboard(
    request: Request,
    split: SplitFilter = Query("all", description="데이터 분할 필터 (all | train | val | test)"),
    model_key: ModelKey = Query("direct_nine_scenario", description="초기 예측 모델 키"),
) -> DashboardResponse:
    store = request.app.state.store
    df = store.model_view_dfs[model_key]

    if split != "all":
        df = df[df["split"] == split]

    total_wafers = int(len(df))
    fail_wafers = int((df["result"] == "FAIL").sum())
    pass_wafers = total_wafers - fail_wafers
    fail_rate_pct = round(fail_wafers / total_wafers * 100.0, 2) if total_wafers > 0 else 0.0
    mean_nu_pct = round(float(df["NU_pct"].mean()), 4) if total_wafers > 0 else 0.0
    mean_ent = round(float(df["entropy_bits"].mean()), 4) if total_wafers > 0 else 0.0

    # 9개 공정 센서 평균 결측률(%)
    miss_rate = (
        round(float(df[list(NULLABLE_SENSOR_COLS)].isna().to_numpy().mean()) * 100.0, 2)
        if total_wafers > 0
        else 0.0
    )

    by_chamber: List[ChamberStatSchema] = []
    for ch in ("A", "B", "C", "D"):
        sub = df[df["chamber"] == ch]
        c_tot = int(len(sub))
        c_fail = int((sub["result"] == "FAIL").sum())
        c_pass = c_tot - c_fail
        by_chamber.append(
            ChamberStatSchema(
                chamber=ch,
                total=c_tot,
                fail=c_fail,
                pass_count=c_pass,
                fail_rate_pct=round(c_fail / c_tot * 100.0, 2) if c_tot > 0 else 0.0,
                mean_nu_pct=round(float(sub["NU_pct"].mean()), 4) if c_tot > 0 else 0.0,
            )
        )

    sc_counts = df["predicted_scenario"].value_counts().to_dict()
    by_scenario = [
        ScenarioCountSchema(scenario=s, count=int(sc_counts.get(s, 0))) for s in NINE_SCENARIOS
    ]

    lot_trend: List[LotTrendItemSchema] = []
    if total_wafers > 0:
        for (lot_id, ch), grp in df.groupby(["lot_id", "chamber"], sort=True):
            lot_trend.append(
                LotTrendItemSchema(
                    lot_id=str(lot_id),
                    chamber=str(ch),
                    total=int(len(grp)),
                    fail=int((grp["result"] == "FAIL").sum()),
                    mean_nu_pct=round(float(grp["NU_pct"].mean()), 4),
                    mean_gap_nm=round(float(grp["gap_nm"].mean()), 4),
                )
            )

    return DashboardResponse(
        split=split,
        summary=DashboardSummarySchema(
            total_wafers=total_wafers,
            fail_wafers=fail_wafers,
            pass_wafers=pass_wafers,
            fail_rate_pct=fail_rate_pct,
            mean_nu_pct=mean_nu_pct,
            mean_entropy_bits=mean_ent,
            sensor_missing_rate_pct=miss_rate,
        ),
        by_chamber=by_chamber,
        by_predicted_scenario=by_scenario,
        lot_trend=lot_trend,
    )
