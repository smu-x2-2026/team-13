"""서버 기동 시 v2 합성 데이터·모델 아티팩트·우도표를 검증하고 메모리에 캐싱하는 DataStore.

핵심 설계 원칙:
- 매 요청마다 CSV를 디스크에서 다시 읽지 않고 기동 시 1회 검증·색인하여 밀리초(ms) 단위 응답을 보장한다.
- 진단 조회용 테이블(wafers, points, initial_probabilities)과 평가 전용 테이블(truth, test_outcomes)을
  명확히 분리하여 진단 API에서 정답이 노출되는 데이터 누수를 구조적으로 차단한다.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from recommendation_engine import (  # noqa: E402
    NINE_SCENARIOS,
    TestSpec,
    load_likelihood_matrix,
    load_test_catalog,
)
from train_cause_model_v2 import NULLABLE_SENSOR_COLS  # noqa: E402
from train_nine_scenario_model_v2 import EIGHT_FAULT_SCENARIOS  # noqa: E402


def _clean_float_or_none(val: Any) -> Optional[float]:
    if val is None or pd.isna(val):
        return None
    f = float(val)
    return f if np.isfinite(f) else None


class FabCheckDataStore:
    """읽기 전용 v2 데이터셋·모델 아티팩트 인메모리 캐시."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir
        self._verify_required_files()

        self.metadata: Dict[str, Any] = json.loads(
            (data_dir / "metadata.json").read_text(encoding="utf-8")
        )
        self.dataset_version: str = str(self.metadata.get("dataset_version", "unknown"))

        # 1) 관측 테이블 로드
        self.cases_df = pd.read_csv(data_dir / "cases.csv")
        self.wafers_df = pd.read_csv(data_dir / "wafers.csv")
        self.points_df = pd.read_csv(data_dir / "points.csv")
        self.proc_df = pd.read_csv(data_dir / "process_log_summary.csv")
        self.splits_df = pd.read_csv(data_dir / "splits.csv")

        # 2) 평가 전용 테이블 (진단 API에서는 절대 직접 반환하지 않음)
        self._truth_df = pd.read_csv(data_dir / "truth.csv")
        self._outcomes_df = pd.read_csv(data_dir / "test_outcomes.csv")

        # 3) 검사 카탈로그 및 우도표 (무결성 자동 검증)
        self.default_catalog: Dict[str, TestSpec] = load_test_catalog(
            data_dir / "test_catalog.csv"
        )
        self.likelihood: Dict[str, Dict[str, Tuple[float, float]]] = load_likelihood_matrix(
            data_dir / "likelihood.csv", scenarios=NINE_SCENARIOS
        )

        # 4) 모델별 초기 9-시나리오 확률 CSV 및 실시간 추론 아티팩트
        self.prob_dfs: Dict[str, pd.DataFrame] = {
            "direct_nine_scenario": pd.read_csv(
                data_dir / "initial_probabilities_v2_nine_scenario.csv"
            ),
            "multilabel_converted9": pd.read_csv(
                data_dir / "initial_probabilities_v2_multilabel_converted9.csv"
            ),
        }
        self.artifact_direct_nine: Dict[str, Any] = json.loads(
            (data_dir / "model_artifact_v2_nine_scenario.json").read_text(encoding="utf-8")
        )
        self.artifact_multilabel: Dict[str, Any] = json.loads(
            (data_dir / "model_artifact_v2_multi_cause.json").read_text(encoding="utf-8")
        )
        self.artifact_converter: Dict[str, Any] = json.loads(
            (data_dir / "converter_artifact_v2_multilabel_to_9.json").read_text(encoding="utf-8")
        )

        # 5) 기동 시 무결성 검증
        self._validate_integrity()

        # 6) 고속 조회용 메모리 색인 구성
        self.obs_merged_df = (
            self.cases_df[["case_id", "wafer_id", "lot_id", "run_group_id", "chamber"]]
            .merge(self.wafers_df, on=["wafer_id", "lot_id", "chamber"], how="inner")
            .merge(self.proc_df, on="case_id", how="inner")
            .merge(self.splits_df[["case_id", "split"]], on="case_id", how="inner")
        )
        self.obs_by_case: Dict[str, Dict[str, Any]] = {}
        for rec in self.obs_merged_df.to_dict(orient="records"):
            self.obs_by_case[str(rec["case_id"])] = rec

        self.points_by_wafer: Dict[str, List[Dict[str, Any]]] = {}
        for wid, grp in self.points_df.groupby("wafer_id", sort=False):
            self.points_by_wafer[str(wid)] = [
                {
                    "point_id": int(r.point_id),
                    "radius_mm": int(r.radius_mm),
                    "x_mm": float(r.x_mm),
                    "y_mm": float(r.y_mm),
                    "thickness_nm": float(r.thickness_nm),
                }
                for r in grp.itertuples(index=False)
            ]

        self.probs_by_model: Dict[str, Dict[str, Dict[str, Any]]] = {}
        self.model_view_dfs: Dict[str, pd.DataFrame] = {}
        p_cols = [f"p_{s}" for s in NINE_SCENARIOS]
        n_missing_series = self.obs_merged_df[list(NULLABLE_SENSOR_COLS)].isna().sum(axis=1).astype(int)
        base_obs = self.obs_merged_df.assign(n_missing_sensors=n_missing_series)

        for mkey, pdf in self.prob_dfs.items():
            idx_map: Dict[str, Dict[str, Any]] = {}
            for rec in pdf.to_dict(orient="records"):
                idx_map[str(rec["case_id"])] = rec
            self.probs_by_model[mkey] = idx_map

            # 기동 시 1회 사전 병합해 GET /api/dashboard, GET /api/cases의 매 요청 중복 merge 제거
            slim_probs = pdf[["case_id", "predicted_scenario", "entropy_bits"] + p_cols].copy()
            slim_probs["top_probability"] = slim_probs[p_cols].max(axis=1).astype(float)
            self.model_view_dfs[mkey] = base_obs.merge(
                slim_probs[["case_id", "predicted_scenario", "entropy_bits", "top_probability"]],
                on="case_id",
                how="inner",
            )

        # 시연용 단건 잠재 결과 조회 인덱스: (case_id, repeat_id, test_id) -> outcome
        self._outcome_lookup: Dict[Tuple[str, int, str], str] = {}
        for r in self._outcomes_df.itertuples(index=False):
            self._outcome_lookup[(str(r.case_id), int(r.repeat_id), str(r.test_id))] = str(
                r.outcome
            )

    def _verify_required_files(self) -> None:
        required = (
            "metadata.json",
            "cases.csv",
            "wafers.csv",
            "points.csv",
            "process_log_summary.csv",
            "splits.csv",
            "truth.csv",
            "test_catalog.csv",
            "likelihood.csv",
            "test_outcomes.csv",
            "initial_probabilities_v2_nine_scenario.csv",
            "initial_probabilities_v2_multilabel_converted9.csv",
            "model_artifact_v2_nine_scenario.json",
            "model_artifact_v2_multi_cause.json",
            "converter_artifact_v2_multilabel_to_9.json",
        )
        missing = [f for f in required if not (self.data_dir / f).exists()]
        if missing:
            raise FileNotFoundError(
                f"필수 v2 데이터·모델 파일이 없습니다({self.data_dir}): {missing}. "
                "먼저 generate_fabcheck_data_v2.py, train_cause_model_v2.py, "
                "train_nine_scenario_model_v2.py, multilabel_to_nine_converter.py를 실행하세요."
            )

    def _validate_integrity(self) -> None:
        case_ids = set(self.cases_df["case_id"])
        if len(case_ids) != len(self.cases_df):
            raise ValueError("cases.csv에 중복된 case_id가 있습니다.")
        if set(self._truth_df["case_id"]) != case_ids or set(self.splits_df["case_id"]) != case_ids:
            raise ValueError("cases/truth/splits 간 case_id 집합이 일치하지 않습니다.")
        p_cols = [f"p_{s}" for s in NINE_SCENARIOS]
        for mkey, pdf in self.prob_dfs.items():
            if set(pdf["case_id"]) != case_ids:
                raise ValueError(f"{mkey} 초기 확률 CSV의 case_id가 cases.csv와 일치하지 않습니다.")
            p_mat = pdf[p_cols].to_numpy(dtype=float)
            if not np.all(np.isfinite(p_mat)) or np.any(p_mat < -1e-9) or np.any(p_mat > 1.0 + 1e-9):
                raise ValueError(f"{mkey} 초기 확률에 유효 범위를 벗어난 값이 있습니다.")
            if float(np.max(np.abs(p_mat.sum(axis=1) - 1.0))) > 1e-4:
                raise ValueError(f"{mkey} 초기 확률 행 합계가 1.0에서 벗어났습니다.")

    @property
    def n_cases(self) -> int:
        return len(self.cases_df)

    def has_case(self, case_id: str) -> bool:
        return case_id in self.obs_by_case

    def get_initial_inference(self, case_id: str, model_key: str) -> Dict[str, Any]:
        rec = self.probs_by_model[model_key][case_id]
        probs_all = {s: float(rec[f"p_{s}"]) for s in NINE_SCENARIOS}
        probs_fault = {s: float(rec[f"p_{s}_fault"]) for s in EIGHT_FAULT_SCENARIOS}
        return {
            "model_key": model_key,
            "predicted_scenario": str(rec["predicted_scenario"]),
            "entropy_bits": float(rec["entropy_bits"]),
            "probs_all": probs_all,
            "probs_fault_only": probs_fault,
            "top_features": str(rec["top_features"]),
        }

    def get_case_sensors(self, case_id: str) -> Tuple[Dict[str, Optional[float]], List[str]]:
        rec = self.obs_by_case[case_id]
        sensors: Dict[str, Optional[float]] = {}
        missing: List[str] = []
        for col in NULLABLE_SENSOR_COLS:
            val = _clean_float_or_none(rec.get(col))
            sensors[col] = val
            if val is None:
                missing.append(col)
        return sensors, missing

    def reveal_single_latent_outcome(self, case_id: str, test_id: str, repeat_id: int) -> str:
        """시연용: 사용자가 선택한 검사 1건의 잠재 결과만 단건 공개한다."""
        key = (case_id, int(repeat_id), test_id)
        if key not in self._outcome_lookup:
            raise KeyError(f"잠재 검사 결과를 찾을 수 없습니다: {key}")
        return self._outcome_lookup[key]

    def get_evaluation_tables(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """시뮬레이션 성능 평가 전용으로만 truth_df와 outcomes_df를 반환한다."""
        return self._truth_df, self._outcomes_df
