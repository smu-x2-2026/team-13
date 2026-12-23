"""FabCheck v2 공식 9개 시나리오(C00~C05, M01~M03) 직접 분류·확률 보정 파이프라인.

기존 v2 멀티라벨 모델(`scripts/train_cause_model_v2.py` 및 산출물)은 전혀 수정하지 않고,
동일한 `data/generated/v2/` 데이터(1,800건)와 동일한 `train/val/test` 분할(1,080/360/360)을 사용하여
9개 공식 시나리오에 대한 직접 다중분류 확률(합 = 1.0)을 추정·보정한다.

- 모델 선택 및 Temperature Scaling 확률 보정은 오직 `val`(360건)에서만 수행한다.
- `test`(360건)는 멀티라벨 변환 방식과의 공정한 최종 비교·평가를 위해 라벨 평가 없이 보존한다.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from train_cause_model_v2 import (
    BASE_FEATURE_COLS,
    DEFAULT_SEED,
    FEATURE_COLS_V2,
    FORBIDDEN_INPUT_COLS,
    MultinomialLogisticRegressionNP,
    RandomForestClassifierNP,
    SensorImputer,
    Standardizer,
    _compute_c00_baseline,
    binary_ece,
    build_feature_table_v2,
    classification_metrics,
    entropy_bits,
    fit_temperature_multiclass,
    softmax,
    top_feature_deviations,
)

NINE_SCENARIOS: Tuple[str, ...] = (
    "C00",
    "C01",
    "C02",
    "C03",
    "C04",
    "C05",
    "M01",
    "M02",
    "M03",
)
EIGHT_FAULT_SCENARIOS: Tuple[str, ...] = (
    "C01",
    "C02",
    "C03",
    "C04",
    "C05",
    "M01",
    "M02",
    "M03",
)

# 복합 원인(M01=C03+C04, M02=C01+C02, M03=C01+C05)의 동시 발생(AND) 신호를 포착하기 위한
# 8개 핵심 물리·계측 관측 축의 이차·교호작용 피처 대상
INTERACTION_BASE_COLS: Tuple[str, ...] = (
    "temp_diff_C",
    "edge_flow_pct",
    "r140_std_nm",
    "pressure_osc_pp_Torr",
    "pressure_std_Torr",
    "repeat_meas_std_nm",
    "gap_nm",
    "NU_pct",
)


def build_interaction_features(
    X_base_std: np.ndarray,
    base_feature_cols: Tuple[str, ...] = FEATURE_COLS_V2,
    interaction_cols: Tuple[str, ...] = INTERACTION_BASE_COLS,
) -> np.ndarray:
    """표준화된 32개 기본 피처에 8개 핵심 물리 변수의 이차·교호작용 항(36개)을 결합한다."""
    idxs = [base_feature_cols.index(c) for c in interaction_cols]
    extras: List[np.ndarray] = []
    for a_i in range(len(idxs)):
        col_a = X_base_std[:, idxs[a_i]]
        for b_i in range(a_i, len(idxs)):
            col_b = X_base_std[:, idxs[b_i]]
            extras.append((col_a * col_b).reshape(-1, 1))
    return np.hstack([X_base_std] + extras)


def classwise_calibration_error(
    y_true: np.ndarray,
    probs: np.ndarray,
    class_names: Tuple[str, ...] = NINE_SCENARIOS,
    n_bins: int = 10,
) -> Tuple[float, Dict[str, float]]:
    """9개 클래스별 이진 ECE와 그 산술평균(Classwise ECE)을 계산한다.

    검사 추천(기대 정보이득 IG_j)은 최댓값 클래스뿐 아니라 전체 9개 확률 벡터를
    사용하므로, top-label ECE와 함께 classwise ECE를 별도 추적한다.
    """
    per_class_ece: Dict[str, float] = {}
    vals: List[float] = []
    for idx, cname in enumerate(class_names):
        y_bin = (y_true == idx).astype(int)
        ce = binary_ece(y_bin, probs[:, idx], n_bins=n_bins)
        per_class_ece[cname] = round(ce, 4)
        vals.append(ce)
    return round(float(np.mean(vals)), 4), per_class_ece


def reliability_bins(
    y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10
) -> List[Dict[str, Any]]:
    """Top-label 신뢰도 구간별(reliability diagram) 실제 정확도와 평균 예측 확률을 집계한다."""
    conf = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    acc = (preds == y_true).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows: List[Dict[str, Any]] = []
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        mask = (conf >= lo) & (conf <= hi) if i == 0 else (conf > lo) & (conf <= hi)
        cnt = int(np.sum(mask))
        rows.append(
            {
                "bin": f"{lo:.1f}-{hi:.1f}",
                "count": cnt,
                "mean_confidence": round(float(np.mean(conf[mask])), 4) if cnt > 0 else None,
                "empirical_accuracy": round(float(np.mean(acc[mask])), 4) if cnt > 0 else None,
            }
        )
    return rows


def nine_scenario_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    is_compound: np.ndarray,
    class_names: Tuple[str, ...] = NINE_SCENARIOS,
) -> Dict[str, Any]:
    """9개 시나리오 직접 분류의 정확도·확률 보정·단일/복합 세부 지표를 일괄 계산한다."""
    base = classification_metrics(y_true, probs, class_names=class_names)
    cw_ece, per_class_ece = classwise_calibration_error(y_true, probs, class_names=class_names)
    preds = np.argmax(probs, axis=1)
    single_mask = ~is_compound

    single_acc = float(np.mean(preds[single_mask] == y_true[single_mask])) if np.any(single_mask) else 0.0
    comp_acc = float(np.mean(preds[is_compound] == y_true[is_compound])) if np.any(is_compound) else 0.0

    for cname in class_names:
        base["per_class"][cname]["ece"] = per_class_ece[cname]

    return {
        **base,
        "classwise_ece": cw_ece,
        "single_accuracy": round(single_acc, 4),
        "compound_accuracy": round(comp_acc, 4),
        "reliability_bins": reliability_bins(y_true, probs),
    }


def _transform_for_model(
    X_base_std: np.ndarray, artifact: Dict[str, Any]
) -> np.ndarray:
    """아티팩트 설정에 따라 기본 32피처 또는 교호작용 결합 68피처를 구성한다."""
    if artifact.get("use_interactions", False):
        fcols = tuple(artifact["feature_cols"])
        icols = tuple(artifact["interaction_cols"])
        X_int = build_interaction_features(X_base_std, fcols, icols)
        int_mean = np.array(artifact["interaction_standardizer"]["mean"], dtype=float)
        int_std = np.array(artifact["interaction_standardizer"]["std"], dtype=float)
        return (X_int - int_mean) / int_std
    return X_base_std


def predict_case_v2_nine_scenario(
    feature_dict: Dict[str, Any], artifact: Dict[str, Any]
) -> Dict[str, Any]:
    """공식 9개 시나리오(C00~C05, M01~M03) 단건 실시간 추론 (결측 센서 허용, 확률 합 = 1.0)."""
    imputer = SensorImputer.from_dict(artifact["imputer_medians"])
    x_raw = imputer.transform_dict(feature_dict)
    mean = np.array(artifact["standardizer"]["mean"], dtype=float)
    std = np.array(artifact["standardizer"]["std"], dtype=float)
    x_base_std = ((x_raw - mean) / std).reshape(1, -1)
    x_model = _transform_for_model(x_base_std, artifact)

    model_info = artifact["model"]
    if model_info["model_type"] == "logistic_regression":
        W = np.array(model_info["W"], dtype=float)
        b = np.array(model_info["b"], dtype=float)
        logits = x_model @ W + b
    elif model_info["model_type"] == "random_forest":
        tree_probs = []
        row = x_model[0]
        for node in model_info["trees"]:
            cur = node
            while not cur["leaf"]:
                cur = cur["left"] if row[cur["feat"]] <= cur["thr"] else cur["right"]
            tree_probs.append(cur["probs"])
        probs_raw = np.mean(tree_probs, axis=0, keepdims=True)
        logits = np.log(np.clip(probs_raw, 1e-12, 1.0))
    else:
        raise ValueError(f"지원하지 않는 모델 형식: {model_info['model_type']}")

    temp = float(artifact["temperature"])
    probs = softmax(logits / temp)[0]
    classes = tuple(artifact["classes"])
    probs_all = {c: float(probs[i]) for i, c in enumerate(classes)}

    # 불량 8개 시나리오(C01~C05, M01~M03) 조건부 정규화 확률 (합 = 1.0)
    fault_raw = np.array([probs_all[c] for c in EIGHT_FAULT_SCENARIOS], dtype=float)
    fault_sum = float(fault_raw.sum())
    fault_norm = (
        fault_raw / fault_sum
        if fault_sum > 1e-12
        else np.full(len(EIGHT_FAULT_SCENARIOS), 1.0 / len(EIGHT_FAULT_SCENARIOS))
    )
    probs_fault = {c: float(fault_norm[i]) for i, c in enumerate(EIGHT_FAULT_SCENARIOS)}

    c00_mean = np.array(artifact["c00_baseline"]["mean"], dtype=float)
    c00_std = np.array(artifact["c00_baseline"]["std"], dtype=float)
    evidence = top_feature_deviations(x_raw, c00_mean, c00_std, BASE_FEATURE_COLS, top_k=3)

    return {
        "probs_all": probs_all,
        "probs_fault_only": probs_fault,
        "predicted_scenario": classes[int(np.argmax(probs))],
        "entropy_bits": float(entropy_bits(probs.reshape(1, -1))[0]),
        "top_features": evidence,
    }


def train_and_evaluate_nine_scenario_v2(
    data_dir: Path, seed: int = DEFAULT_SEED
) -> Dict[str, Any]:
    """9개 공식 시나리오 직접 분류 모델을 학습·검증·보정하고 산출물을 저장한다.

    주의:
    - 전처리(SensorImputer, Standardizer, c00_baseline)는 오직 `train`(1,080건)에서만 추정한다.
    - 후보 모델 비교 및 Temperature Scaling 보정은 오직 `val`(360건)에서만 수행한다.
    - `test`(360건)는 최종 모델 선정 후 평가를 위해 라벨 평가를 전혀 수행하지 않고 보존한다.
    """
    if not FORBIDDEN_INPUT_COLS.isdisjoint(set(FEATURE_COLS_V2)):
        raise ValueError("FEATURE_COLS_V2에 금지된 식별자 또는 정답 열이 포함되었습니다.")

    raw_df = build_feature_table_v2(data_dir)
    truth = pd.read_csv(data_dir / "truth.csv")
    splits = pd.read_csv(data_dir / "splits.csv")

    # 학습·검증에는 train/val 라벨만 결합하고, test 라벨은 평가용으로 보존(미참조)
    full_obs = raw_df.merge(splits[["case_id", "split"]], on="case_id", how="inner")
    tr_va_obs = full_obs[full_obs["split"].isin(("train", "val"))].merge(
        truth[["case_id", "scenario_id", "is_compound", "severity_level"]],
        on="case_id",
        how="inner",
    )

    sc_to_idx = {s: i for i, s in enumerate(NINE_SCENARIOS)}
    tr_va_obs["y"] = tr_va_obs["scenario_id"].map(sc_to_idx).astype(int)

    tr_raw = tr_va_obs[tr_va_obs["split"] == "train"].reset_index(drop=True)
    va_raw = tr_va_obs[tr_va_obs["split"] == "val"].reset_index(drop=True)
    n_test = int((full_obs["split"] == "test").sum())

    # 1) train 분할 전용 전처리 (결측 대치 + 표준화 + 설명용 정상 기준)
    imputer = SensorImputer().fit(tr_raw)
    tr = imputer.transform_df(tr_raw)
    va = imputer.transform_df(va_raw)
    all_imp = imputer.transform_df(full_obs)

    X_tr_raw = tr[list(FEATURE_COLS_V2)].to_numpy(dtype=float)
    X_va_raw = va[list(FEATURE_COLS_V2)].to_numpy(dtype=float)
    y_tr = tr["y"].to_numpy(dtype=int)
    y_va = va["y"].to_numpy(dtype=int)
    va_is_comp = va["is_compound"].to_numpy(dtype=bool)

    scaler = Standardizer().fit(X_tr_raw)
    X_tr_std = scaler.transform(X_tr_raw)
    X_va_std = scaler.transform(X_va_raw)

    c00_mask = (tr["scenario_id"] == "C00").to_numpy()
    c00_mean, c00_std = _compute_c00_baseline(tr_raw, X_tr_raw, c00_mask)

    # 교호작용 결합 피처 및 train 전용 표준화기
    X_tr_int_raw = build_interaction_features(X_tr_std)
    X_va_int_raw = build_interaction_features(X_va_std)
    int_scaler = Standardizer().fit(X_tr_int_raw)
    X_tr_int = int_scaler.transform(X_tr_int_raw)
    X_va_int = int_scaler.transform(X_va_int_raw)

    val_comp: Dict[str, Any] = {}

    # 2) Prior Baseline (val)
    prior_p = np.bincount(y_tr, minlength=len(NINE_SCENARIOS)).astype(float) / len(y_tr)
    val_comp["prior_baseline"] = nine_scenario_metrics(
        y_va, np.tile(prior_p, (len(va), 1)), va_is_comp
    )

    # 3) ID-Only 누수 점검 (chamber + slot만 입력)
    ch_map = {ch: i for i, ch in enumerate(("A", "B", "C", "D"))}

    def _id_features(frame: pd.DataFrame) -> np.ndarray:
        oh = np.eye(4, dtype=float)[frame["chamber"].map(ch_map).to_numpy(dtype=int)]
        slot_norm = (frame["slot"].to_numpy(dtype=float).reshape(-1, 1) - 3.5) / 2.0
        return np.hstack([oh, slot_norm])

    id_model = MultinomialLogisticRegressionNP(
        n_classes=len(NINE_SCENARIOS), l2=0.1, max_iter=600
    ).fit(_id_features(tr), y_tr)
    val_comp["id_only_leakage_check"] = nine_scenario_metrics(
        y_va, id_model.predict_proba(_id_features(va)), va_is_comp
    )

    # 4) 후보 모델 A: L2 다항 로지스틱 회귀 (선형 32피처)
    lr_lin = MultinomialLogisticRegressionNP(
        n_classes=len(NINE_SCENARIOS), l2=0.02, lr=0.25, max_iter=1500
    ).fit(X_tr_std, y_tr)
    lr_lin_va_logits = lr_lin.predict_logits(X_va_std)
    lr_lin_va_raw = nine_scenario_metrics(y_va, softmax(lr_lin_va_logits), va_is_comp)
    lr_lin_temp = fit_temperature_multiclass(lr_lin_va_logits, y_va)
    lr_lin_va_cal = nine_scenario_metrics(
        y_va, softmax(lr_lin_va_logits / lr_lin_temp), va_is_comp
    )

    # 5) 후보 모델 B: L2 다항 로지스틱 회귀 (물리 교호작용 68피처)
    lr_int = MultinomialLogisticRegressionNP(
        n_classes=len(NINE_SCENARIOS), l2=0.05, lr=0.20, max_iter=1500
    ).fit(X_tr_int, y_tr)
    lr_int_va_logits = lr_int.predict_logits(X_va_int)
    lr_int_va_raw = nine_scenario_metrics(y_va, softmax(lr_int_va_logits), va_is_comp)
    lr_int_temp = fit_temperature_multiclass(lr_int_va_logits, y_va)
    lr_int_va_cal = nine_scenario_metrics(
        y_va, softmax(lr_int_va_logits / lr_int_temp), va_is_comp
    )

    # 6) 후보 모델 C: 랜덤 포레스트 (순수 NumPy, 32피처)
    rf_model = RandomForestClassifierNP(
        n_classes=len(NINE_SCENARIOS),
        n_estimators=80,
        max_depth=7,
        min_samples_leaf=3,
        seed=seed,
    ).fit(X_tr_std, y_tr)
    rf_va_logits = rf_model.predict_logits(X_va_std)
    rf_va_raw = nine_scenario_metrics(y_va, softmax(rf_va_logits), va_is_comp)
    rf_temp = fit_temperature_multiclass(rf_va_logits, y_va)
    rf_va_cal = nine_scenario_metrics(y_va, softmax(rf_va_logits / rf_temp), va_is_comp)

    val_comp.update(
        {
            "logistic_regression_linear_raw": lr_lin_va_raw,
            "logistic_regression_linear_calibrated": {
                "temperature": lr_lin_temp,
                **lr_lin_va_cal,
            },
            "logistic_regression_interaction_raw": lr_int_va_raw,
            "logistic_regression_interaction_calibrated": {
                "temperature": lr_int_temp,
                **lr_int_va_cal,
            },
            "random_forest_raw": rf_va_raw,
            "random_forest_calibrated": {"temperature": rf_temp, **rf_va_cal},
        }
    )

    # 검증 세트(val) 보정 Log-Loss -> Brier Score -> -Macro F1 기준으로 최종 모델 선택
    candidates = [
        ("logistic_regression_linear", False, lr_lin, lr_lin_temp, lr_lin_va_raw, lr_lin_va_cal),
        ("logistic_regression_interaction", True, lr_int, lr_int_temp, lr_int_va_raw, lr_int_va_cal),
        ("random_forest", False, rf_model, rf_temp, rf_va_raw, rf_va_cal),
    ]
    candidates.sort(
        key=lambda item: (
            item[5]["log_loss"],
            item[5]["brier_score"],
            -item[5]["macro_f1"],
        )
    )
    selected_name, use_int, selected_model, selected_temp, selected_val_raw, selected_val_cal = (
        candidates[0]
    )

    # 강도별(normal / weak / medium / strong) 검증 세트(val) 정확도 및 평균 엔트로피
    va_sel_logits = selected_model.predict_logits(X_va_int if use_int else X_va_std)
    va_sel_probs = softmax(va_sel_logits / selected_temp)
    va_ent = entropy_bits(va_sel_probs)
    va_preds = np.argmax(va_sel_probs, axis=1)
    val_by_severity: Dict[str, Dict[str, float]] = {}
    for sev_lvl in ("normal", "weak", "medium", "strong"):
        mask = (va["severity_level"] == sev_lvl).to_numpy()
        if np.any(mask):
            val_by_severity[sev_lvl] = {
                "count": int(np.sum(mask)),
                "accuracy": round(float(np.mean(va_preds[mask] == y_va[mask])), 4),
                "mean_entropy_bits": round(float(np.mean(va_ent[mask])), 4),
            }

    # 전체 1,800건(train/val/test) 예측 확률 CSV 저장 (정답 열 배제, test 라벨 미참조)
    all_X_raw = all_imp[list(FEATURE_COLS_V2)].to_numpy(dtype=float)
    all_X_base_std = scaler.transform(all_X_raw)
    all_X_model = (
        int_scaler.transform(build_interaction_features(all_X_base_std))
        if use_int
        else all_X_base_std
    )
    all_probs = softmax(selected_model.predict_logits(all_X_model) / selected_temp)
    all_ent = entropy_bits(all_probs)

    prob_rows: List[Dict[str, Any]] = []
    for idx in range(len(all_imp)):
        p_vec = all_probs[idx]
        fault_sub = p_vec[1:]
        fault_sum = float(fault_sub.sum())
        fault_norm = (
            fault_sub / fault_sum
            if fault_sum > 1e-12
            else np.full(len(EIGHT_FAULT_SCENARIOS), 1.0 / len(EIGHT_FAULT_SCENARIOS))
        )
        row_out: Dict[str, Any] = {
            "case_id": all_imp.loc[idx, "case_id"],
            "split": all_imp.loc[idx, "split"],
            "predicted_scenario": NINE_SCENARIOS[int(np.argmax(p_vec))],
            "entropy_bits": round(float(all_ent[idx]), 6),
        }
        for ci, cname in enumerate(NINE_SCENARIOS):
            row_out[f"p_{cname}"] = round(float(p_vec[ci]), 6)
        for fi, fname in enumerate(EIGHT_FAULT_SCENARIOS):
            row_out[f"p_{fname}_fault"] = round(float(fault_norm[fi]), 6)
        row_out["top_features"] = top_feature_deviations(
            all_X_raw[idx], c00_mean, c00_std, BASE_FEATURE_COLS
        )
        prob_rows.append(row_out)

    pd.DataFrame(prob_rows).to_csv(
        data_dir / "initial_probabilities_v2_nine_scenario.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # 단건 실시간 추론용 아티팩트 저장
    artifact: Dict[str, Any] = {
        "scenario": "v2_nine_scenario",
        "model_name": selected_name,
        "seed": seed,
        "classes": list(NINE_SCENARIOS),
        "fault_classes": list(EIGHT_FAULT_SCENARIOS),
        "feature_cols": list(FEATURE_COLS_V2),
        "use_interactions": use_int,
        "interaction_cols": list(INTERACTION_BASE_COLS) if use_int else [],
        "imputer_medians": imputer.to_dict(),
        "standardizer": scaler.to_dict(),
        "interaction_standardizer": int_scaler.to_dict() if use_int else None,
        "c00_baseline": {"mean": c00_mean.tolist(), "std": c00_std.tolist()},
        "temperature": selected_temp,
        "model": selected_model.to_dict(),
    }
    (data_dir / "model_artifact_v2_nine_scenario.json").write_text(
        json.dumps(artifact, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    report: Dict[str, Any] = {
        "scenario": "v2_nine_scenario",
        "seed": seed,
        "n_base_features": len(FEATURE_COLS_V2),
        "n_model_features": int(X_tr_int.shape[1] if use_int else X_tr_std.shape[1]),
        "classes": list(NINE_SCENARIOS),
        "split_sizes": {"train": len(tr), "val": len(va), "test": n_test},
        "test_evaluated": False,
        "test_preserved_for_final_evaluation": True,
        "validation_comparison": val_comp,
        "selected_model": selected_name,
        "selected_temperature": selected_temp,
        "selected_val_raw": selected_val_raw,
        "selected_val_calibrated": selected_val_cal,
        "val_by_severity": val_by_severity,
    }
    (data_dir / "model_validation_report_v2_nine_scenario.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="FabCheck v2 공식 9개 시나리오 직접 분류 모델 학습·보정"
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "generated" / "v2",
        help="v2 생성 데이터 디렉터리 (기본: data/generated/v2)",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    report = train_and_evaluate_nine_scenario_v2(data_dir=args.data_dir, seed=args.seed)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
