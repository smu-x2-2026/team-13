"""FabCheck 3단계 · 새 데이터 수신·검증·격리 게이트.

새 데이터가 들어왔을 때 다음 4단계를 순서대로 자동 검증한다:
1. 형식 및 물리 단위 검사 (필수 열, 자료형, 웨이퍼맵 비결측, 단위 오류 K/μm/Å/Pa 탐지)
2. 데이터 누수 및 분할 무결성 검사 (정답·참두께·검사결과 열 혼입 차단, lot_id/run_group_id 분할 누수 차단)
3. 기존 기준 데이터(train)와 분포 비교 (피처별 평균 z-shift, 센서 결측률 변화)
4. 기준 로직(공식 9-시나리오 모델) 채점 (확률 공리, 예측 분포, 품질 경고; 별도 정답 파일 제공 시 정확도/Log-Loss/ECE)

안전 원칙:
- 검사에 실패한 데이터는 학습·기준 데이터(`data/generated/v2/`)에 절대 섞지 않고
  사유(`rejection_reason.json`)와 함께 격리 디렉터리(`quarantine/<batch_id>/`)로 분리한다.
- 모든 배치에 대해 데이터 버전, 생성/수집 방법, 난수 시드를 매니페스트에 기록한다.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from evaluate_stage6_robustness import (  # noqa: E402
    PHYSICAL_BOUNDS,
    assess_input_data_quality,
    compute_calibration_summary,
    predict_batch_nine_scenario,
)
from recommendation_engine import NINE_SCENARIOS, shannon_entropy_bits  # noqa: E402
from train_cause_model_v2 import (  # noqa: E402
    BASE_FEATURE_COLS,
    NULLABLE_SENSOR_COLS,
    build_feature_table_v2,
)

DEFAULT_REFERENCE_DIR = REPO_ROOT / "data" / "generated" / "v2"
DEFAULT_INTAKE_ROOT = REPO_ROOT / "data" / "generated" / "intake"

# 49점 웨이퍼맵 계측 요약 12개 피처 (트리거 관측값이므로 비결측 필수)
REQUIRED_WAFERMAP_COLS: Tuple[str, ...] = (
    "mean_nm",
    "center_nm",
    "edge_mean_nm",
    "gap_nm",
    "NU_pct",
    "r35_mean_nm",
    "r70_mean_nm",
    "r105_mean_nm",
    "r140_mean_nm",
    "r70_std_nm",
    "r105_std_nm",
    "r140_std_nm",
)

# 관측 입력 파일에 절대 섞이면 안 되는 정답·내부 참값·검사결과 열
LEAKAGE_FORBIDDEN_OBS_COLS = frozenset(
    {
        "result",
        "scenario_id",
        "cause_id",
        "is_compound",
        "active_causes",
        "is_C01",
        "is_C02",
        "is_C03",
        "is_C04",
        "is_C05",
        "severity",
        "severity_level",
        "true_thickness_nm",
        "outcome",
    }
)

THICKNESS_MEAN_COLS: Tuple[str, ...] = (
    "mean_nm",
    "center_nm",
    "edge_mean_nm",
    "r35_mean_nm",
    "r70_mean_nm",
    "r105_mean_nm",
    "r140_mean_nm",
)
TEMP_COLS: Tuple[str, ...] = ("temp_center_C", "temp_edge_C")


def check_schema_and_units(df: pd.DataFrame) -> Dict[str, Any]:
    """1단계: 필수 열·자료형·결측·물리 단위(K/μm/Å/Pa 오기입 포함)를 검사한다."""
    errors: List[str] = []
    warnings: List[str] = []

    if df.empty:
        return {"passed": False, "errors": ["EMPTY_DATASET: 입력 데이터가 비어 있습니다."], "warnings": []}

    required_cols = ("case_id",) + REQUIRED_WAFERMAP_COLS + NULLABLE_SENSOR_COLS
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        errors.append(f"MISSING_REQUIRED_COLUMNS: 필수 열 누락 {missing_cols}")
        return {"passed": False, "errors": errors, "warnings": warnings}

    # case_id 유일성 및 비결측 검사
    if df["case_id"].isna().any():
        errors.append("NULL_CASE_ID: case_id에 결측값이 포함되어 있습니다.")
    if df["case_id"].astype(str).duplicated().any():
        dup_cnt = int(df["case_id"].astype(str).duplicated().sum())
        errors.append(f"DUPLICATE_CASE_ID: 중복된 case_id가 {dup_cnt}건 존재합니다.")

    # 수치형 변환 가능성 및 웨이퍼맵 비결측 검사
    numeric_cols = REQUIRED_WAFERMAP_COLS + NULLABLE_SENSOR_COLS
    num_df = pd.DataFrame(index=df.index)
    for col in numeric_cols:
        converted = pd.to_numeric(df[col], errors="coerce")
        non_null_orig = df[col].notna()
        bad_parse = non_null_orig & converted.isna()
        if bad_parse.any():
            errors.append(
                f"NON_NUMERIC_VALUE[{col}]: 숫자로 해석할 수 없는 값이 {int(bad_parse.sum())}건 있습니다."
            )
            continue
        if np.isinf(converted.dropna().to_numpy(dtype=float)).any():
            errors.append(f"INFINITE_VALUE[{col}]: 무한대(Inf) 값이 포함되어 있습니다.")
            continue
        num_df[col] = converted

    if errors:
        return {"passed": False, "errors": errors, "warnings": warnings}

    for col in REQUIRED_WAFERMAP_COLS:
        n_na = int(num_df[col].isna().sum())
        if n_na > 0:
            errors.append(
                f"MISSING_WAFERMAP_FEATURE[{col}]: 웨이퍼맵 필수 계측 열에 결측 {n_na}건 존재"
            )

    # 물리 단위 오류 특화 탐지 (단위 실수: °C→K, nm→μm/Å, Torr→Pa)
    for col in TEMP_COLS:
        vals = num_df[col].dropna().to_numpy(dtype=float)
        if len(vals) == 0:
            continue
        med = float(np.median(vals))
        lo, hi = PHYSICAL_BOUNDS[col]
        if 550.0 <= med <= 900.0:
            errors.append(
                f"UNIT_ERROR_KELVIN_SUSPECTED[{col}]: 중앙값 {med:.2f} -> °C(300~500) 대신 K 단위 혼입 의심"
            )
        elif np.any((vals < lo) | (vals > hi)):
            bad = int(np.sum((vals < lo) | (vals > hi)))
            errors.append(
                f"PHYSICAL_UNIT_OUT_OF_RANGE[{col}]: 허용 범위 [{lo}, {hi}] °C 이탈 {bad}건"
            )

    for col in THICKNESS_MEAN_COLS:
        vals = num_df[col].dropna().to_numpy(dtype=float)
        if len(vals) == 0:
            continue
        med = float(np.median(vals))
        if 0.0 < med < 5.0:
            errors.append(
                f"UNIT_ERROR_MICROMETER_SUSPECTED[{col}]: 중앙값 {med:.4f} -> nm(20~400) 대신 μm 단위 혼입 의심"
            )
        elif med > 500.0:
            errors.append(
                f"UNIT_ERROR_ANGSTROM_SUSPECTED[{col}]: 중앙값 {med:.2f} -> nm(20~400) 대신 Å 단위 혼입 의심"
            )
        elif np.any((vals < 10.0) | (vals > 500.0)):
            bad = int(np.sum((vals < 10.0) | (vals > 500.0)))
            errors.append(
                f"PHYSICAL_UNIT_OUT_OF_RANGE[{col}]: 허용 범위 [10, 500] nm 이탈 {bad}건"
            )

    pr_vals = num_df["pressure_Torr"].dropna().to_numpy(dtype=float)
    if len(pr_vals) > 0:
        pr_med = float(np.median(pr_vals))
        lo, hi = PHYSICAL_BOUNDS["pressure_Torr"]
        if pr_med > 50.0:
            errors.append(
                f"UNIT_ERROR_PASCAL_SUSPECTED[pressure_Torr]: 중앙값 {pr_med:.2f} -> Torr(0.1~10) 대신 Pa 단위 혼입 의심"
            )
        elif np.any((pr_vals < lo) | (pr_vals > hi)):
            bad = int(np.sum((pr_vals < lo) | (pr_vals > hi)))
            errors.append(
                f"PHYSICAL_UNIT_OUT_OF_RANGE[pressure_Torr]: 허용 범위 [{lo}, {hi}] Torr 이탈 {bad}건"
            )

    # 나머지 물리 범위 검사
    checked = set(TEMP_COLS) | set(THICKNESS_MEAN_COLS) | {"pressure_Torr"}
    for col, (lo, hi) in PHYSICAL_BOUNDS.items():
        if col in checked or col not in num_df.columns:
            continue
        vals = num_df[col].dropna().to_numpy(dtype=float)
        if len(vals) == 0:
            continue
        bad = int(np.sum((vals < lo) | (vals > hi)))
        if bad > 0:
            errors.append(f"PHYSICAL_UNIT_OUT_OF_RANGE[{col}]: 허용 범위 [{lo}, {hi}] 이탈 {bad}건")

    # 파생 계측 일관성 검사 (gap_nm == center_nm - edge_mean_nm)
    gap_err = np.abs((num_df["center_nm"] - num_df["edge_mean_nm"]) - num_df["gap_nm"])
    bad_gap = int(np.sum(gap_err > 0.1))
    if bad_gap > 0:
        warnings.append(f"DERIVED_GAP_MISMATCH: center_nm - edge_mean_nm != gap_nm ({bad_gap}건)")

    return {"passed": len(errors) == 0, "errors": errors, "warnings": warnings}


def check_leakage_and_splits(
    df: pd.DataFrame,
    reference_dir: Optional[Path] = DEFAULT_REFERENCE_DIR,
) -> Dict[str, Any]:
    """2단계: 관측 파일 내 정답/참값 열 혼입 및 lot_id/run_group_id 분할 누수를 차단한다."""
    errors: List[str] = []
    warnings: List[str] = []

    leaked_cols = sorted(LEAKAGE_FORBIDDEN_OBS_COLS.intersection(set(df.columns)))
    if leaked_cols:
        errors.append(
            f"LEAKAGE_FORBIDDEN_COLUMN: 관측 입력 파일에 정답·내부참값·검사결과 열 혼입 {leaked_cols}"
        )

    # 동일 lot_id / run_group_id가 서로 다른 split(train/val/test)에 걸치는지 검사
    if "split" in df.columns:
        valid_splits = {"train", "val", "test"}
        unknown_splits = sorted(set(df["split"].astype(str).unique()) - valid_splits)
        if unknown_splits:
            errors.append(f"INVALID_SPLIT_VALUES: 허용되지 않은 split 값 {unknown_splits}")

        for group_col, code in (("lot_id", "LOT_SPLIT_LEAKAGE"), ("run_group_id", "RUN_GROUP_SPLIT_LEAKAGE")):
            if group_col in df.columns:
                n_splits_per_grp = df.groupby(group_col)["split"].nunique()
                leaked_grps = n_splits_per_grp[n_splits_per_grp > 1].index.astype(str).tolist()
                if leaked_grps:
                    errors.append(
                        f"{code}: 동일 {group_col}가 복수 분할에 걸침 ({len(leaked_grps)}개, 예: {leaked_grps[:3]})"
                    )

    # 기존 기준 데이터셋의 test 분할과 ID/로트/그룹 겹침 검사
    if reference_dir is not None and (reference_dir / "splits.csv").exists():
        ref_splits = pd.read_csv(reference_dir / "splits.csv")
        ref_test_cases = set(ref_splits.loc[ref_splits["split"] == "test", "case_id"].astype(str))
        overlap_cases = ref_test_cases.intersection(set(df["case_id"].astype(str)))
        if overlap_cases:
            errors.append(
                f"TEST_CASE_OVERLAP_LEAKAGE: 기존 보존 test 분할과 case_id {len(overlap_cases)}건 중복"
            )
        if (reference_dir / "cases.csv").exists():
            ref_cases = pd.read_csv(reference_dir / "cases.csv").merge(
                ref_splits[["case_id", "split"]], on="case_id", how="inner"
            )
            ref_test = ref_cases[ref_cases["split"] == "test"]
            for grp_col in ("lot_id", "run_group_id"):
                if grp_col in df.columns and grp_col in ref_test.columns:
                    ref_test_grps = set(ref_test[grp_col].astype(str))
                    ov = ref_test_grps.intersection(set(df[grp_col].astype(str)))
                    if ov:
                        errors.append(
                            f"TEST_GROUP_OVERLAP_LEAKAGE[{grp_col}]: 기존 보존 test 분할과 {len(ov)}개 그룹 중복"
                        )

    return {"passed": len(errors) == 0, "errors": errors, "warnings": warnings}


def compare_distribution_vs_reference(
    df: pd.DataFrame,
    reference_dir: Path = DEFAULT_REFERENCE_DIR,
) -> Dict[str, Any]:
    """3단계: 새 배치의 피처 평균·결측률을 기존 v2 train 분할과 비교한다."""
    ref_raw = build_feature_table_v2(reference_dir)
    ref_splits = pd.read_csv(reference_dir / "splits.csv")
    ref_train = ref_raw.merge(ref_splits[["case_id", "split"]], on="case_id", how="inner")
    ref_train = ref_train[ref_train["split"] == "train"].reset_index(drop=True)

    feature_shifts: Dict[str, Dict[str, Optional[float]]] = {}
    drift_warnings: List[str] = []

    compare_cols = [c for c in BASE_FEATURE_COLS if c in df.columns and c in ref_train.columns]
    for col in compare_cols:
        r_vals = pd.to_numeric(ref_train[col], errors="coerce").dropna().to_numpy(dtype=float)
        n_vals = pd.to_numeric(df[col], errors="coerce").dropna().to_numpy(dtype=float)
        if len(r_vals) == 0 or len(n_vals) == 0:
            feature_shifts[col] = {"ref_mean": None, "new_mean": None, "z_shift": None}
            continue
        r_mean = float(np.mean(r_vals))
        r_std = float(np.std(r_vals))
        n_mean = float(np.mean(n_vals))
        z_shift = (n_mean - r_mean) / r_std if r_std > 1e-8 else 0.0
        feature_shifts[col] = {
            "ref_mean": round(r_mean, 4),
            "new_mean": round(n_mean, 4),
            "z_shift": round(z_shift, 4),
        }
        if abs(z_shift) >= 2.0:
            drift_warnings.append(f"FEATURE_SHIFT[{col}]: z_shift={z_shift:+.2f}")

    ref_miss = float(ref_train[list(NULLABLE_SENSOR_COLS)].isna().to_numpy().mean())
    new_miss = float(df[list(NULLABLE_SENSOR_COLS)].isna().to_numpy().mean())
    delta_miss = new_miss - ref_miss
    if abs(delta_miss) >= 0.15:
        drift_warnings.append(
            f"MISSING_RATE_SHIFT: ref={ref_miss * 100:.1f}% -> new={new_miss * 100:.1f}% "
            f"({delta_miss * 100:+.1f}%p)"
        )

    return {
        "ref_train_n_cases": int(len(ref_train)),
        "new_batch_n_cases": int(len(df)),
        "ref_sensor_missing_rate": round(ref_miss, 4),
        "new_sensor_missing_rate": round(new_miss, 4),
        "delta_sensor_missing_rate": round(delta_miss, 4),
        "drift_warnings": drift_warnings,
        "feature_shifts": feature_shifts,
    }


def score_with_baseline_model(
    df: pd.DataFrame,
    reference_dir: Path = DEFAULT_REFERENCE_DIR,
    labels_df: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """4단계: 공식 9-시나리오 기준 모델로 새 배치를 채점한다 (파생 피처 재계산 포함)."""
    artifact = json.loads(
        (reference_dir / "model_artifact_v2_nine_scenario.json").read_text(encoding="utf-8")
    )
    work_df = df.copy()
    if "temp_diff_C" in work_df.columns:
        work_df["temp_diff_C"] = np.nan
    if "pressure_mean_err_Torr" in work_df.columns:
        work_df["pressure_mean_err_Torr"] = np.nan

    probs = predict_batch_nine_scenario(work_df, artifact)
    if not np.all(np.isfinite(probs)):
        raise ValueError("기준 모델 예측 확률에 NaN/Inf가 발생했습니다.")
    max_sum_err = float(np.max(np.abs(probs.sum(axis=1) - 1.0)))
    preds_idx = np.argmax(probs, axis=1)
    pred_labels = [NINE_SCENARIOS[i] for i in preds_idx]
    entropies = [shannon_entropy_bits(probs[i]) for i in range(len(probs))]

    pred_counts = {s: int(pred_labels.count(s)) for s in NINE_SCENARIOS}
    quality = assess_input_data_quality(df)

    out: Dict[str, Any] = {
        "n_scored": int(len(df)),
        "prob_sum_max_abs_err": float(f"{max_sum_err:.3e}"),
        "mean_entropy_bits": round(float(np.mean(entropies)), 4),
        "mean_max_prob": round(float(np.mean(np.max(probs, axis=1))), 4),
        "requires_additional_test_rate_at_090": round(
            float(np.mean(np.max(probs, axis=1) < 0.90)), 4
        ),
        "predicted_scenario_counts": pred_counts,
        "data_quality_summary": quality,
        "supervised_metrics": None,
    }

    if labels_df is not None:
        if "case_id" not in labels_df.columns or "scenario_id" not in labels_df.columns:
            raise ValueError("별도 정답 파일에는 case_id와 scenario_id 열이 필요합니다.")
        merged = (
            pd.DataFrame({"case_id": df["case_id"].astype(str), "_row_idx": np.arange(len(df))})
            .merge(
                labels_df[["case_id", "scenario_id"]].assign(
                    case_id=lambda x: x["case_id"].astype(str)
                ),
                on="case_id",
                how="inner",
            )
            .sort_values("_row_idx")
        )
        valid_sc = set(NINE_SCENARIOS)
        unknown_sc = sorted(set(merged["scenario_id"].astype(str)) - valid_sc)
        if unknown_sc:
            raise ValueError(f"정답 파일에 공식 9개 시나리오 외 라벨이 포함됨: {unknown_sc}")
        sc_idx = {s: i for i, s in enumerate(NINE_SCENARIOS)}
        y_true = merged["scenario_id"].map(sc_idx).to_numpy(dtype=int)
        p_sub = probs[merged["_row_idx"].to_numpy(dtype=int)]
        out["supervised_metrics"] = compute_calibration_summary(y_true, p_sub)

    return out


def ingest_new_data(
    input_csv: Path,
    batch_id: str,
    dataset_version: str,
    source_method: str,
    seed: Optional[int] = None,
    reference_dir: Path = DEFAULT_REFERENCE_DIR,
    intake_root: Path = DEFAULT_INTAKE_ROOT,
    labels_csv: Optional[Path] = None,
) -> Dict[str, Any]:
    """새 데이터 CSV에 대해 4단계 검증을 수행하고 합격(accepted) 또는 불합격 격리(quarantine)한다."""
    df = pd.read_csv(input_csv)
    timestamp_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    step1 = check_schema_and_units(df)
    step2 = check_leakage_and_splits(df, reference_dir=reference_dir)

    all_errors = list(step1["errors"]) + list(step2["errors"])
    accepted = len(all_errors) == 0

    step3: Optional[Dict[str, Any]] = None
    step4: Optional[Dict[str, Any]] = None
    if accepted:
        step3 = compare_distribution_vs_reference(df, reference_dir=reference_dir)
        labels_df = pd.read_csv(labels_csv) if labels_csv is not None else None
        step4 = score_with_baseline_model(df, reference_dir=reference_dir, labels_df=labels_df)

    manifest: Dict[str, Any] = {
        "batch_id": batch_id,
        "status": "ACCEPTED" if accepted else "QUARANTINED",
        "accepted": accepted,
        "timestamp_utc": timestamp_utc,
        "provenance": {
            "dataset_version": dataset_version,
            "source_method": source_method,
            "seed": seed,
            "original_filename": input_csv.name,
            "n_rows": int(len(df)),
        },
        "step1_schema_and_units": step1,
        "step2_leakage_and_splits": step2,
        "step3_distribution_vs_train": step3,
        "step4_baseline_model_scoring": step4,
        "rejection_reasons": all_errors,
    }

    if accepted:
        dest_dir = intake_root / "accepted" / batch_id
        dest_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(input_csv, dest_dir / input_csv.name)
        manifest_path = dest_dir / "intake_manifest.json"
        manifest["stored_dir"] = str(dest_dir)
        manifest["manifest_path"] = str(manifest_path)
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    else:
        dest_dir = intake_root / "quarantine" / batch_id
        dest_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(input_csv, dest_dir / input_csv.name)
        reason_path = dest_dir / "rejection_reason.json"
        manifest["stored_dir"] = str(dest_dir)
        manifest["rejection_reason_path"] = str(reason_path)
        reason_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="FabCheck 3단계 새 데이터 수신·검증·격리 게이트"
    )
    parser.add_argument("--input-csv", type=Path, required=True, help="신규 관측 데이터 CSV 경로")
    parser.add_argument("--batch-id", type=str, required=True, help="배치 식별자")
    parser.add_argument("--dataset-version", type=str, required=True, help="데이터 버전")
    parser.add_argument("--source-method", type=str, required=True, help="생성 또는 수집 방법")
    parser.add_argument("--seed", type=int, default=None, help="난수 시드 (합성 데이터인 경우)")
    parser.add_argument("--labels-csv", type=Path, default=None, help="별도 분리된 평가용 정답 CSV")
    parser.add_argument("--reference-dir", type=Path, default=DEFAULT_REFERENCE_DIR)
    parser.add_argument("--intake-root", type=Path, default=DEFAULT_INTAKE_ROOT)
    args = parser.parse_args()

    res = ingest_new_data(
        input_csv=args.input_csv,
        batch_id=args.batch_id,
        dataset_version=args.dataset_version,
        source_method=args.source_method,
        seed=args.seed,
        reference_dir=args.reference_dir,
        intake_root=args.intake_root,
        labels_csv=args.labels_csv,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    if not res["accepted"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
