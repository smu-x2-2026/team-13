"""기존 v2 멀티라벨(`v2_multi_cause`) 출력을 공식 9개 시나리오 결합확률(합 = 1.0)로 변환하는 모듈.

원인별 독립 확률 p_k = P(C_k = 1 | x) (k = 1..5)로부터
공식 9개 시나리오 Ω_9 = {C00, C01, C02, C03, C04, C05, M01, M02, M03} 각각의
독립 결합확률 u(S) = ∏_{k∈S} p_k ∏_{k∉S} (1 - p_k)를 계산한 뒤,
Ω_9 범위로 조건부 정규화하여 합이 1.0인 9개 시나리오 확률 분포를 생성한다.

- 선택적으로 `val`(360건)에서만 1-파라미터 Temperature Scaling을 적합해 확률 보정을 수행한다.
- `test`(360건) 라벨은 최종 평가용으로 보존하며 절대 참조하지 않는다.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Tuple

import numpy as np
import pandas as pd

from train_cause_model_v2 import (
    DEFAULT_SEED,
    FAULT_CAUSES,
    entropy_bits,
    fit_temperature_multiclass,
    softmax,
)
from train_nine_scenario_model_v2 import (
    EIGHT_FAULT_SCENARIOS,
    NINE_SCENARIOS,
    nine_scenario_metrics,
)

# 공식 9개 시나리오별 활성 원인 집합 매핑
SCENARIO_ACTIVE_SET: Dict[str, Tuple[str, ...]] = {
    "C00": (),
    "C01": ("C01",),
    "C02": ("C02",),
    "C03": ("C03",),
    "C04": ("C04",),
    "C05": ("C05",),
    "M01": ("C03", "C04"),
    "M02": ("C01", "C02"),
    "M03": ("C01", "C05"),
}


def multilabel_matrix_to_nine_raw(probs_fault_mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """(N, 5) 원인별 독립 확률 행렬을 (N, 9) 공식 9개 시나리오 확률 행렬로 변환한다.

    Returns:
        probs_9: 각 행의 합이 1.0이고 모든 원소가 [0, 1]인 (N, 9) 확률 행렬.
        residual_mass: 공식 9개 시나리오 외 미정의 조합(23개)에 할당되었던 잔여 질량 (N,).
    """
    p = np.asarray(probs_fault_mat, dtype=float)
    if p.ndim == 1:
        p = p.reshape(1, -1)
    if p.shape[1] != len(FAULT_CAUSES):
        raise ValueError(f"원인 확률 열 수는 {len(FAULT_CAUSES)}개여야 합니다: {p.shape}")
    if not np.all(np.isfinite(p)):
        raise ValueError("원인 확률에 NaN 또는 무한대 값이 포함되어 있습니다.")

    p_clip = np.clip(p, 0.0, 1.0)
    q_clip = 1.0 - p_clip

    n = p_clip.shape[0]
    unnorm = np.ones((n, len(NINE_SCENARIOS)), dtype=float)
    cause_to_col = {c: i for i, c in enumerate(FAULT_CAUSES)}

    for s_idx, sid in enumerate(NINE_SCENARIOS):
        active = set(SCENARIO_ACTIVE_SET[sid])
        col_prod = np.ones(n, dtype=float)
        for cname, c_idx in cause_to_col.items():
            if cname in active:
                col_prod *= p_clip[:, c_idx]
            else:
                col_prod *= q_clip[:, c_idx]
        unnorm[:, s_idx] = col_prod

    mass_in_scope = np.sum(unnorm, axis=1)
    residual_mass = np.clip(1.0 - mass_in_scope, 0.0, 1.0)

    # 극단 입력(예: 5원인 모두 1.0 → 공식 9개 시나리오의 unnorm 합이 0) 방어
    safe_probs = np.empty_like(unnorm)
    valid = mass_in_scope > 1e-15
    safe_probs[valid] = unnorm[valid] / mass_in_scope[valid, None]
    if np.any(~valid):
        safe_probs[~valid] = 1.0 / len(NINE_SCENARIOS)

    return safe_probs, residual_mass


def apply_temperature_to_probs(probs_9: np.ndarray, temperature: float) -> np.ndarray:
    """9개 시나리오 확률 분포에 로그-확률 기반 Temperature Scaling을 적용한다."""
    if temperature <= 0.0 or not np.isfinite(temperature):
        raise ValueError(f"temperature는 양의 유한값이어야 합니다: {temperature}")
    if abs(temperature - 1.0) < 1e-12:
        p = np.clip(probs_9, 0.0, 1.0)
        return p / np.sum(p, axis=1, keepdims=True)
    log_p = np.log(np.clip(probs_9, 1e-12, 1.0))
    return softmax(log_p / float(temperature))


def convert_multilabel_probs_to_nine(
    probs_fault: Mapping[str, float],
    temperature: float = 1.0,
) -> Dict[str, Any]:
    """단건 멀티라벨 원인 확률 딕셔너리(`C01`~`C05`)를 공식 9개 시나리오 확률로 변환한다."""
    vec = np.array([float(probs_fault[c]) for c in FAULT_CAUSES], dtype=float).reshape(1, -1)
    raw_9, residual = multilabel_matrix_to_nine_raw(vec)
    cal_9 = apply_temperature_to_probs(raw_9, temperature=temperature)[0]

    probs_all = {cname: float(cal_9[i]) for i, cname in enumerate(NINE_SCENARIOS)}
    fault_sub = cal_9[1:]
    fault_sum = float(fault_sub.sum())
    fault_norm = (
        fault_sub / fault_sum
        if fault_sum > 1e-12
        else np.full(len(EIGHT_FAULT_SCENARIOS), 1.0 / len(EIGHT_FAULT_SCENARIOS))
    )
    probs_fault_8 = {fname: float(fault_norm[i]) for i, fname in enumerate(EIGHT_FAULT_SCENARIOS)}

    return {
        "probs_all": probs_all,
        "probs_fault_only": probs_fault_8,
        "predicted_scenario": NINE_SCENARIOS[int(np.argmax(cal_9))],
        "entropy_bits": float(entropy_bits(cal_9.reshape(1, -1))[0]),
        "out_of_scope_residual_mass": float(residual[0]),
        "temperature": float(temperature),
    }


def convert_v2_multilabel_dataset(
    data_dir: Path,
    calibrate_on_val: bool = True,
) -> Dict[str, Any]:
    """`initial_probabilities_v2_multi_cause.csv`를 9개 시나리오 결합확률 CSV로 변환·검증한다.

    주의:
    - 보정 계수 `temperature`는 오직 `val`(360건)에서만 적합한다.
    - `test`(360건) 라벨은 평가하지 않고 보존한다.
    """
    mc_csv = pd.read_csv(data_dir / "initial_probabilities_v2_multi_cause.csv")
    truth = pd.read_csv(data_dir / "truth.csv")
    splits = pd.read_csv(data_dir / "splits.csv")

    # splits와 1:1 정렬 검증
    merged_obs = mc_csv[
        ["case_id", "split", "p_C01", "p_C02", "p_C03", "p_C04", "p_C05", "top_features"]
    ].merge(splits[["case_id", "split"]], on=["case_id", "split"], how="inner")
    if len(merged_obs) != len(mc_csv):
        raise ValueError("initial_probabilities_v2_multi_cause.csv와 splits.csv 조인이 불일치합니다.")

    p_fault_all = merged_obs[[f"p_{c}" for c in FAULT_CAUSES]].to_numpy(dtype=float)
    raw_9_all, residual_all = multilabel_matrix_to_nine_raw(p_fault_all)

    # val(360건) 라벨만 결합하여 변환 성능 측정 및 Temperature 보정 적합 (test 라벨 미참조)
    val_mask = (merged_obs["split"] == "val").to_numpy()
    val_df = merged_obs.loc[val_mask, ["case_id"]].merge(
        truth[["case_id", "scenario_id", "is_compound", "severity_level"]],
        on="case_id",
        how="inner",
    )
    sc_to_idx = {s: i for i, s in enumerate(NINE_SCENARIOS)}
    y_val = val_df["scenario_id"].map(sc_to_idx).to_numpy(dtype=int)
    val_is_comp = val_df["is_compound"].to_numpy(dtype=bool)

    raw_9_val = raw_9_all[val_mask]
    val_raw_metrics = nine_scenario_metrics(y_val, raw_9_val, val_is_comp)

    if calibrate_on_val:
        val_log_p = np.log(np.clip(raw_9_val, 1e-12, 1.0))
        best_temp = fit_temperature_multiclass(val_log_p, y_val)
    else:
        best_temp = 1.0

    cal_9_all = apply_temperature_to_probs(raw_9_all, temperature=best_temp)
    cal_9_val = cal_9_all[val_mask]
    val_cal_metrics = nine_scenario_metrics(y_val, cal_9_val, val_is_comp)

    # 강도별(normal / weak / medium / strong) val 정확도·엔트로피
    val_ent = entropy_bits(cal_9_val)
    val_preds = np.argmax(cal_9_val, axis=1)
    val_by_severity: Dict[str, Dict[str, float]] = {}
    for sev_lvl in ("normal", "weak", "medium", "strong"):
        m = (val_df["severity_level"] == sev_lvl).to_numpy()
        if np.any(m):
            val_by_severity[sev_lvl] = {
                "count": int(np.sum(m)),
                "accuracy": round(float(np.mean(val_preds[m] == y_val[m])), 4),
                "mean_entropy_bits": round(float(np.mean(val_ent[m])), 4),
            }

    # 전체 1,800건 변환 확률 CSV 저장 (9개 시나리오 직접 모델과 완전 동일한 22열, 정답 열 배제)
    all_ent = entropy_bits(cal_9_all)
    rows: List[Dict[str, Any]] = []
    for idx in range(len(merged_obs)):
        p_vec = cal_9_all[idx]
        fault_sub = p_vec[1:]
        fault_sum = float(fault_sub.sum())
        fault_norm = (
            fault_sub / fault_sum
            if fault_sum > 1e-12
            else np.full(len(EIGHT_FAULT_SCENARIOS), 1.0 / len(EIGHT_FAULT_SCENARIOS))
        )
        row_out: Dict[str, Any] = {
            "case_id": merged_obs.loc[idx, "case_id"],
            "split": merged_obs.loc[idx, "split"],
            "predicted_scenario": NINE_SCENARIOS[int(np.argmax(p_vec))],
            "entropy_bits": round(float(all_ent[idx]), 6),
        }
        for ci, cname in enumerate(NINE_SCENARIOS):
            row_out[f"p_{cname}"] = round(float(p_vec[ci]), 6)
        for fi, fname in enumerate(EIGHT_FAULT_SCENARIOS):
            row_out[f"p_{fname}_fault"] = round(float(fault_norm[fi]), 6)
        row_out["top_features"] = merged_obs.loc[idx, "top_features"]
        rows.append(row_out)

    pd.DataFrame(rows).to_csv(
        data_dir / "initial_probabilities_v2_multilabel_converted9.csv",
        index=False,
        encoding="utf-8-sig",
    )

    converter_artifact: Dict[str, Any] = {
        "scenario": "v2_multilabel_converted9",
        "source_model": "v2_multi_cause",
        "seed": DEFAULT_SEED,
        "classes": list(NINE_SCENARIOS),
        "fault_classes": list(EIGHT_FAULT_SCENARIOS),
        "scenario_active_set": {k: list(v) for k, v in SCENARIO_ACTIVE_SET.items()},
        "temperature": best_temp,
        "val_mean_out_of_scope_residual_mass": round(float(np.mean(residual_all[val_mask])), 6),
        "val_max_out_of_scope_residual_mass": round(float(np.max(residual_all[val_mask])), 6),
    }
    (data_dir / "converter_artifact_v2_multilabel_to_9.json").write_text(
        json.dumps(converter_artifact, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    report: Dict[str, Any] = {
        "scenario": "v2_multilabel_converted9",
        "source_model": "v2_multi_cause",
        "classes": list(NINE_SCENARIOS),
        "split_sizes": {
            "train": int((merged_obs["split"] == "train").sum()),
            "val": int(np.sum(val_mask)),
            "test": int((merged_obs["split"] == "test").sum()),
        },
        "test_evaluated": False,
        "test_preserved_for_final_evaluation": True,
        "converter_temperature": best_temp,
        "val_out_of_scope_residual_mass": {
            "mean": round(float(np.mean(residual_all[val_mask])), 6),
            "max": round(float(np.max(residual_all[val_mask])), 6),
        },
        "val_raw": val_raw_metrics,
        "val_calibrated": val_cal_metrics,
        "val_by_severity": val_by_severity,
    }
    (data_dir / "model_validation_report_v2_multilabel_converted9.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="FabCheck v2 멀티라벨 출력을 공식 9개 시나리오 결합확률로 변환"
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "generated" / "v2",
        help="v2 생성 데이터 디렉터리 (기본: data/generated/v2)",
    )
    parser.add_argument(
        "--no-calibrate",
        action="store_true",
        help="val Temperature Scaling 없이 원시 조건부 결합확률만 저장",
    )
    args = parser.parse_args()

    report = convert_v2_multilabel_dataset(
        data_dir=args.data_dir, calibrate_on_val=not args.no_calibrate
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
