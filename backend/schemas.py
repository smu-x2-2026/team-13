"""FastAPI Pydantic v2 요청·응답 스키마 정의 (`docs/5-spec/spec.md` 계약 준수)."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, model_validator

ModelKey = Literal["direct_nine_scenario", "multilabel_converted9"]
OutcomeType = Literal["NORMAL", "ABNORMAL", "HOLD"]
SplitFilter = Literal["all", "train", "val", "test"]
EvalSplit = Literal["train", "val", "test"]
SessionStatus = Literal["IN_PROGRESS", "RESOLVED", "UNRESOLVED", "ERROR"]


class ErrorResponse(BaseModel):
    error_code: str
    message: str
    detail: Dict[str, Any] = Field(default_factory=dict)


class HealthResponse(BaseModel):
    status: Literal["ok"]
    dataset_version: str
    default_model: str
    n_cases_loaded: int
    db_backend: str
    allow_test_eval: bool
    demo_mode: bool


# --- Settings ---
class TestCatalogItemSchema(BaseModel):
    test_id: str
    target_cause_id: str
    test_name: str
    fee_krw10k: float = Field(..., ge=0.0)
    duration_min: float = Field(..., ge=0.0)
    downtime_min: float = Field(..., ge=0.0)

    @model_validator(mode="after")
    def validate_downtime_le_duration(self) -> "TestCatalogItemSchema":
        if self.downtime_min > self.duration_min + 1e-9:
            raise ValueError(
                f"{self.test_id}: downtime_min({self.downtime_min})은 duration_min({self.duration_min})을 초과할 수 없습니다."
            )
        if self.fee_krw10k <= 0.0 and self.downtime_min <= 0.0:
            raise ValueError(
                f"{self.test_id}: fee_krw10k와 downtime_min이 모두 0일 수 없습니다(0원 검사 방지)."
            )
        return self


class AppSettingsSchema(BaseModel):
    downtime_rate_krw10k_per_min: float = Field(1.0, ge=0.0, le=100.0)
    confidence_threshold: float = Field(0.90, ge=0.50, lt=1.0)
    max_tests: int = Field(5, ge=1, le=5)
    max_budget_krw10k: Optional[float] = Field(None, gt=0.0)
    max_time_min: Optional[float] = Field(None, gt=0.0)
    default_model_key: ModelKey = "direct_nine_scenario"
    test_catalog: List[TestCatalogItemSchema]


# --- Dashboard ---
class DashboardSummarySchema(BaseModel):
    total_wafers: int
    fail_wafers: int
    pass_wafers: int
    fail_rate_pct: float
    mean_nu_pct: float
    mean_entropy_bits: float
    sensor_missing_rate_pct: float


class ChamberStatSchema(BaseModel):
    chamber: str
    total: int
    fail: int
    pass_count: int = Field(..., alias="pass")
    fail_rate_pct: float
    mean_nu_pct: float

    model_config = {"populate_by_name": True}


class ScenarioCountSchema(BaseModel):
    scenario: str
    count: int


class LotTrendItemSchema(BaseModel):
    lot_id: str
    chamber: str
    total: int
    fail: int
    mean_nu_pct: float
    mean_gap_nm: float


class DashboardResponse(BaseModel):
    split: SplitFilter
    summary: DashboardSummarySchema
    by_chamber: List[ChamberStatSchema]
    by_predicted_scenario: List[ScenarioCountSchema]
    lot_trend: List[LotTrendItemSchema]


# --- Cases / Wafer Analysis ---
class CaseListItemSchema(BaseModel):
    case_id: str
    wafer_id: str
    lot_id: str
    chamber: str
    slot: int
    split: str
    result: str
    mean_nm: float
    gap_nm: float
    NU_pct: float
    predicted_scenario: str
    top_probability: float
    entropy_bits: float
    n_missing_sensors: int


class CaseListResponse(BaseModel):
    total: int
    page: int
    page_size: int
    items: List[CaseListItemSchema]


class WaferPointSchema(BaseModel):
    point_id: int
    radius_mm: int
    x_mm: float
    y_mm: float
    thickness_nm: float


class InitialInferenceSchema(BaseModel):
    model_key: ModelKey
    predicted_scenario: str
    entropy_bits: float
    probs_all: Dict[str, float]
    probs_fault_only: Dict[str, float]
    top_features: str


class CaseDetailResponse(BaseModel):
    case_id: str
    wafer_id: str
    lot_id: str
    chamber: str
    slot: int
    split: str
    result: str
    wafer_summary: Dict[str, float]
    sensors: Dict[str, Optional[float]]
    missing_sensors: List[str]
    points: List[WaferPointSchema]
    initial_inference: InitialInferenceSchema


# --- Troubleshooting Sessions ---
class CreateSessionRequest(BaseModel):
    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "case_id": "V2CASE00223",
                    "model_key": "direct_nine_scenario",
                    "confidence_threshold": 0.90,
                    "downtime_rate_krw10k_per_min": 1.0,
                    "max_tests": 5,
                }
            ]
        }
    }

    case_id: str = Field(..., min_length=1, description="점검할 웨이퍼 사례 ID (예: V2CASE00223)")
    model_key: Optional[ModelKey] = None
    confidence_threshold: Optional[float] = Field(None, ge=0.50, lt=1.0)
    downtime_rate_krw10k_per_min: Optional[float] = Field(None, ge=0.0, le=100.0)
    max_tests: Optional[int] = Field(None, ge=1, le=5)
    max_budget_krw10k: Optional[float] = Field(None, gt=0.0)
    max_time_min: Optional[float] = Field(None, gt=0.0)


class SessionStepRequest(BaseModel):
    model_config = {
        "json_schema_extra": {"examples": [{"test_id": "T02", "outcome": "ABNORMAL"}]}
    }

    test_id: Literal["T01", "T02", "T03", "T04", "T05"]
    outcome: OutcomeType


UTC_TIME_PATTERN = r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$"


class SessionReplayStep(SessionStepRequest):
    at: str = Field(..., pattern=UTC_TIME_PATTERN)


class SessionReplay(BaseModel):
    """공개 데모의 `X-Session-Replay` 헤더. 확률과 비용은 받지 않고 서버가 다시 계산한다."""

    session_id: str = Field(..., pattern=r"^SES-\d{8}-\d{6}-[0-9A-F]{6}$")
    created_at: str = Field(..., pattern=UTC_TIME_PATTERN)
    request: CreateSessionRequest
    steps: List[SessionReplayStep] = Field(default_factory=list, max_length=5)


class SimulateStepRequest(BaseModel):
    model_config = {
        "json_schema_extra": {"examples": [{"test_id": "T02", "repeat_id": 1}]}
    }

    test_id: Literal["T01", "T02", "T03", "T04", "T05"]
    repeat_id: int = Field(1, ge=1, le=3)


class RecommendationItemSchema(BaseModel):
    rank: int
    test_id: str
    test_name: str
    expected_ig_bits: float
    direct_fee_krw10k: float
    downtime_loss_krw10k: float
    total_cost_krw10k: float
    duration_min: float
    downtime_min: float
    score_bits_per_krw10k: float
    p_abnormal_pred: float
    p_normal_pred: float
    rationale: str


class SessionCostSummarySchema(BaseModel):
    direct_fee_krw10k: float
    downtime_loss_krw10k: float
    total_cost_krw10k: float
    total_duration_min: float
    total_downtime_min: float


class SessionStepRecordSchema(BaseModel):
    step_no: int
    test_id: str
    outcome: OutcomeType
    update_status: str
    expected_ig_bits: float
    score_bits_per_krw10k: float
    direct_fee_krw10k: float
    downtime_loss_krw10k: float
    total_cost_krw10k: float
    duration_min: float
    downtime_min: float
    entropy_before_bits: float
    entropy_after_bits: float
    probs_after: Dict[str, float]
    created_at: str


class SessionResponse(BaseModel):
    session_id: str
    case_id: str
    model_key: ModelKey
    status: SessionStatus
    stop_reason: Optional[str]
    predicted_scenario: str
    top_probability: float
    entropy_bits: float
    current_probs: Dict[str, float]
    costs: SessionCostSummarySchema
    remaining_tests: List[str]
    recommendations: List[RecommendationItemSchema]
    history: List[SessionStepRecordSchema]
    created_at: str
    updated_at: str


class SessionListItemSchema(BaseModel):
    session_id: str
    case_id: str
    model_key: ModelKey
    status: SessionStatus
    stop_reason: Optional[str]
    predicted_scenario: str
    top_probability: float
    total_cost_krw10k: float
    n_tests: int
    created_at: str
    updated_at: str


def _normalize_repeat_ids(repeat_ids: List[int]) -> List[int]:
    if not repeat_ids:
        raise ValueError("repeat_ids는 최소 1개 이상이어야 합니다.")
    invalid = [r for r in repeat_ids if r < 1 or r > 3]
    if invalid:
        raise ValueError(f"repeat_ids는 1~3 범위의 정수만 허용됩니다: {invalid}")
    return sorted(set(int(r) for r in repeat_ids))


# --- Simulation & Sensitivity ---
class SimulateRequest(BaseModel):
    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "split": "val",
                    "model_key": "direct_nine_scenario",
                    "confidence_threshold": 0.90,
                    "downtime_rate_krw10k_per_min": 1.0,
                    "max_tests": 5,
                    "repeat_ids": [1, 2, 3],
                    "seed": 20260402,
                }
            ]
        }
    }

    split: EvalSplit = "val"
    model_key: ModelKey = "direct_nine_scenario"
    confidence_threshold: Optional[float] = Field(None, ge=0.50, lt=1.0)
    downtime_rate_krw10k_per_min: Optional[float] = Field(None, ge=0.0, le=100.0)
    max_tests: Optional[int] = Field(None, ge=1, le=5)
    max_budget_krw10k: Optional[float] = Field(None, gt=0.0)
    max_time_min: Optional[float] = Field(None, gt=0.0)
    repeat_ids: List[int] = Field(default_factory=lambda: [1, 2, 3], min_length=1, max_length=3)
    seed: int = 20260402

    @model_validator(mode="after")
    def validate_repeat_ids(self) -> "SimulateRequest":
        self.repeat_ids = _normalize_repeat_ids(self.repeat_ids)
        return self


class SimulationConfigSummarySchema(BaseModel):
    confidence_threshold: float
    max_tests: int
    downtime_rate_krw10k_per_min: float
    max_budget_krw10k: Optional[float]
    max_time_min: Optional[float]


class NeededCasesSummarySchema(BaseModel):
    count_runs: int
    mean_total_cost_krw10k: float
    mean_tests: float
    accuracy: float
    unresolved_rate: float


class StrategySummarySchema(BaseModel):
    n_cases: int
    n_runs: int
    mean_total_cost_krw10k: float
    mean_direct_fee_krw10k: float
    mean_downtime_loss_krw10k: float
    mean_duration_min: float
    mean_downtime_min: float
    mean_tests: float
    accuracy: float
    resolved_rate: float
    unresolved_rate: float
    resolved_and_correct_rate: float
    stop_reason_counts: Dict[str, int]
    cases_requiring_tests: NeededCasesSummarySchema


class SimulateResponse(BaseModel):
    run_id: str
    model_key: ModelKey
    split: EvalSplit
    n_cases: int
    repeat_ids: List[int]
    config: SimulationConfigSummarySchema
    strategies: Dict[str, StrategySummarySchema]
    fabcheck_cost_savings_pct: Dict[str, Optional[float]]


class SensitivityRequest(BaseModel):
    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "split": "val",
                    "model_key": "direct_nine_scenario",
                    "downtime_rates": [0.5, 1.0, 2.0, 3.0, 5.0],
                    "repeat_ids": [1, 2, 3],
                    "seed": 20260402,
                }
            ]
        }
    }

    split: EvalSplit = "val"
    model_key: ModelKey = "direct_nine_scenario"
    downtime_rates: List[float] = Field(
        default_factory=lambda: [0.5, 1.0, 2.0, 3.0, 5.0], min_length=1, max_length=20
    )
    confidence_threshold: Optional[float] = Field(None, ge=0.50, lt=1.0)
    repeat_ids: List[int] = Field(default_factory=lambda: [1, 2, 3], min_length=1, max_length=3)
    seed: int = 20260402

    @model_validator(mode="after")
    def validate_rates_and_repeats(self) -> "SensitivityRequest":
        if not self.downtime_rates:
            raise ValueError("downtime_rates는 최소 1개 이상이어야 합니다.")
        if any(r < 0.0 or r > 100.0 for r in self.downtime_rates):
            raise ValueError("downtime_rates의 각 단가는 0.0~100.0 범위여야 합니다.")
        self.repeat_ids = _normalize_repeat_ids(self.repeat_ids)
        return self


class CompactStrategyStatSchema(BaseModel):
    mean_total_cost_krw10k: float
    mean_direct_fee_krw10k: float
    mean_downtime_loss_krw10k: float
    mean_duration_min: float
    mean_downtime_min: float
    mean_tests: float
    accuracy: float
    unresolved_rate: float


class SensitivityPointSchema(BaseModel):
    downtime_rate_krw10k_per_min: float
    strategies: Dict[str, CompactStrategyStatSchema]
    fabcheck_cost_savings_pct: Dict[str, Optional[float]]


class SensitivityResponse(BaseModel):
    split: EvalSplit
    model_key: ModelKey
    confidence_threshold: float
    repeat_ids: List[int]
    points: List[SensitivityPointSchema]


# --- Realtime Single Predict ---
class PredictRequest(BaseModel):
    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "model_key": "direct_nine_scenario",
                    "mean_nm": 99.214,
                    "center_nm": 104.587,
                    "edge_mean_nm": 94.987,
                    "gap_nm": 9.600,
                    "NU_pct": 4.980,
                    "r35_mean_nm": 103.985,
                    "r70_mean_nm": 102.245,
                    "r105_mean_nm": 99.204,
                    "r140_mean_nm": 94.987,
                    "r70_std_nm": 0.324,
                    "r105_std_nm": 0.257,
                    "r140_std_nm": 0.229,
                    "temp_center_C": 401.45,
                    "temp_edge_C": None,
                    "total_flow_sccm": 200.25,
                    "edge_flow_pct": 38.57,
                    "pressure_Torr": 1.925,
                    "time_s": 60.12,
                    "pressure_osc_pp_Torr": 0.069,
                    "pressure_std_Torr": None,
                    "repeat_meas_std_nm": 0.04,
                }
            ]
        }
    }

    model_key: ModelKey = "direct_nine_scenario"
    # 필수 12개 웨이퍼맵 계측 피처
    mean_nm: float = Field(..., allow_inf_nan=False)
    center_nm: float = Field(..., allow_inf_nan=False)
    edge_mean_nm: float = Field(..., allow_inf_nan=False)
    gap_nm: float = Field(..., allow_inf_nan=False)
    NU_pct: float = Field(..., ge=0.0, allow_inf_nan=False)
    r35_mean_nm: float = Field(..., allow_inf_nan=False)
    r70_mean_nm: float = Field(..., allow_inf_nan=False)
    r105_mean_nm: float = Field(..., allow_inf_nan=False)
    r140_mean_nm: float = Field(..., allow_inf_nan=False)
    r70_std_nm: float = Field(..., ge=0.0, allow_inf_nan=False)
    r105_std_nm: float = Field(..., ge=0.0, allow_inf_nan=False)
    r140_std_nm: float = Field(..., ge=0.0, allow_inf_nan=False)
    # 선택(결측 허용) 9개 공정 센서 피처
    temp_center_C: Optional[float] = Field(None, allow_inf_nan=False)
    temp_edge_C: Optional[float] = Field(None, allow_inf_nan=False)
    total_flow_sccm: Optional[float] = Field(None, allow_inf_nan=False)
    edge_flow_pct: Optional[float] = Field(None, allow_inf_nan=False)
    pressure_Torr: Optional[float] = Field(None, allow_inf_nan=False)
    time_s: Optional[float] = Field(None, allow_inf_nan=False)
    pressure_osc_pp_Torr: Optional[float] = Field(None, allow_inf_nan=False)
    pressure_std_Torr: Optional[float] = Field(None, allow_inf_nan=False)
    repeat_meas_std_nm: Optional[float] = Field(None, allow_inf_nan=False)


class PredictResponse(BaseModel):
    model_key: ModelKey
    predicted_scenario: str
    entropy_bits: float
    probs_all: Dict[str, float]
    probs_fault_only: Dict[str, float]
    top_features: str
    missing_sensors: List[str]
    top_recommendation: Optional[RecommendationItemSchema]
