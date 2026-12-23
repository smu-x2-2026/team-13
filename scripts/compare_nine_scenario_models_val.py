"""동일한 검증 세트(val, 360건)에서 두 9-시나리오 확률 산출 방식을 비교·선정하는 스크립트.

비교 대상:
1) `multilabel_converted9_raw`: 기존 v2_multi_cause 독립 확률 → 공식 9개 시나리오 조건부 결합확률 (T=1.0)
2) `multilabel_converted9_calibrated`: 위 변환 확률 + val Temperature Scaling 보정
3) `direct_nine_scenario_calibrated`: 공식 9개 시나리오 직접 분류 모델(Interaction LR) + val Temperature Scaling

중요 원칙:
- 모든 분류·보정·4단계 순차 검사 추천(전략 A~D) 비교는 오직 `val`(360건)에서만 수행한다.
- `test`(360건)는 최종 모델 확정 이후 단 1회 최종 평가용으로 보존하며 절대 참조하지 않는다.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

from multilabel_to_nine_converter import (
    convert_v2_multilabel_dataset,
    multilabel_matrix_to_nine_raw,
)
from recommendation_engine import (
    StoppingConfig,
    evaluate_strategies_on_split,
    load_likelihood_matrix,
    load_test_catalog,
)
from train_cause_model_v2 import FAULT_CAUSES
from train_nine_scenario_model_v2 import (
    NINE_SCENARIOS,
    nine_scenario_metrics,
    train_and_evaluate_nine_scenario_v2,
)


def _ensure_inputs(data_dir: Path) -> None:
    if not (data_dir / "initial_probabilities_v2_nine_scenario.csv").exists():
        train_and_evaluate_nine_scenario_v2(data_dir=data_dir)
    if not (data_dir / "initial_probabilities_v2_multilabel_converted9.csv").exists():
        convert_v2_multilabel_dataset(data_dir=data_dir, calibrate_on_val=True)


def compare_models_on_val(
    data_dir: Path,
    confidence_threshold: float = 0.90,
    downtime_rate: float = 1.0,
    seed: int = 20260402,
) -> Dict[str, Any]:
    """동일한 `val`(360건) 분할에서 변환 방식과 직접 분류 방식을 비교하고 최종 모델을 선정한다."""
    _ensure_inputs(data_dir)

    truth = pd.read_csv(data_dir / "truth.csv")
    splits = pd.read_csv(data_dir / "splits.csv")
    outcomes = pd.read_csv(data_dir / "test_outcomes.csv")
    catalog = load_test_catalog(data_dir / "test_catalog.csv")
    likelihood = load_likelihood_matrix(data_dir / "likelihood.csv", scenarios=NINE_SCENARIOS)

    mc_raw_csv = pd.read_csv(data_dir / "initial_probabilities_v2_multi_cause.csv")
    conv_cal_csv = pd.read_csv(data_dir / "initial_probabilities_v2_multilabel_converted9.csv")
    direct_csv = pd.read_csv(data_dir / "initial_probabilities_v2_nine_scenario.csv")

    conv_report = json.loads(
        (data_dir / "model_validation_report_v2_multilabel_converted9.json").read_text(
            encoding="utf-8"
        )
    )
    direct_report = json.loads(
        (data_dir / "model_validation_report_v2_nine_scenario.json").read_text(encoding="utf-8")
    )

    # 오직 val(360건)만 결합 — test 라벨은 절대 사용하지 않음
    val_truth = splits[splits["split"] == "val"][["case_id", "split"]].merge(
        truth[["case_id", "scenario_id", "is_compound"]], on="case_id", how="inner"
    )
    sc_to_idx = {s: i for i, s in enumerate(NINE_SCENARIOS)}
    y_val = val_truth["scenario_id"].map(sc_to_idx).to_numpy(dtype=int)
    val_is_comp = val_truth["is_compound"].to_numpy(dtype=bool)
    p_cols = [f"p_{s}" for s in NINE_SCENARIOS]

    # 1) 멀티라벨 → 9시나리오 변환 (Raw, T=1.0) DataFrame 구성 (val 행)
    mc_val = val_truth[["case_id", "split"]].merge(
        mc_raw_csv[["case_id"] + [f"p_{c}" for c in FAULT_CAUSES]], on="case_id", how="inner"
    )
    raw_9_mat, _ = multilabel_matrix_to_nine_raw(
        mc_val[[f"p_{c}" for c in FAULT_CAUSES]].to_numpy(dtype=float)
    )
    conv_raw_val_df = mc_val[["case_id", "split"]].copy()
    for i, s in enumerate(NINE_SCENARIOS):
        conv_raw_val_df[f"p_{s}"] = raw_9_mat[:, i]

    # 2) 멀티라벨 → 9시나리오 변환 (Calibrated) 정렬
    conv_cal_val_df = val_truth[["case_id", "split"]].merge(
        conv_cal_csv[["case_id"] + p_cols], on="case_id", how="inner"
    )
    conv_cal_mat = conv_cal_val_df[p_cols].to_numpy(dtype=float)

    # 3) 9시나리오 직접 분류 (Calibrated) 정렬
    direct_val_df = val_truth[["case_id", "split"]].merge(
        direct_csv[["case_id"] + p_cols], on="case_id", how="inner"
    )
    direct_mat = direct_val_df[p_cols].to_numpy(dtype=float)

    # 분류·확률 보정 성능 비교 (val 360건)
    cls_comp: Dict[str, Any] = {
        "multilabel_converted9_raw": {
            "temperature": 1.0,
            **nine_scenario_metrics(y_val, raw_9_mat, val_is_comp),
        },
        "multilabel_converted9_calibrated": {
            "temperature": conv_report["converter_temperature"],
            **nine_scenario_metrics(y_val, conv_cal_mat, val_is_comp),
        },
        "direct_nine_scenario_calibrated": {
            "temperature": direct_report["selected_temperature"],
            "selected_base_model": direct_report["selected_model"],
            **nine_scenario_metrics(y_val, direct_mat, val_is_comp),
        },
    }

    # 4단계 검사 추천 엔진 시뮬레이션 비교 (val 분할 × 전체 repeat_id)
    repeat_ids = tuple(sorted(int(r) for r in outcomes["repeat_id"].unique()))
    cfg = StoppingConfig(
        confidence_threshold=confidence_threshold,
        max_tests=5,
        downtime_rate_krw10k_per_min=downtime_rate,
    )
    sim_comp: Dict[str, Any] = {
        "multilabel_converted9_raw": evaluate_strategies_on_split(
            prob_df=conv_raw_val_df,
            outcomes_df=outcomes,
            truth_df=truth,
            catalog=catalog,
            likelihood=likelihood,
            split="val",
            config=cfg,
            repeat_ids=repeat_ids,
            seed=seed,
        ),
        "multilabel_converted9_calibrated": evaluate_strategies_on_split(
            prob_df=conv_cal_val_df,
            outcomes_df=outcomes,
            truth_df=truth,
            catalog=catalog,
            likelihood=likelihood,
            split="val",
            config=cfg,
            repeat_ids=repeat_ids,
            seed=seed,
        ),
        "direct_nine_scenario_calibrated": evaluate_strategies_on_split(
            prob_df=direct_val_df,
            outcomes_df=outcomes,
            truth_df=truth,
            catalog=catalog,
            likelihood=likelihood,
            split="val",
            config=cfg,
            repeat_ids=repeat_ids,
            seed=seed,
        ),
    }

    # 최종 모델 선정 규칙:
    # 1순위: val Log-Loss (정확도 + 확률 보정을 동시에 반영하는 엄격 적절 점수 규칙)
    # 2순위: val Multiclass Brier Score
    # 3순위: val Classwise ECE (9개 클래스 전체 보정 오차)
    # 4순위: -val Macro F1
    ranked = sorted(
        cls_comp.items(),
        key=lambda item: (
            item[1]["log_loss"],
            item[1]["brier_score"],
            item[1]["classwise_ece"],
            -item[1]["macro_f1"],
        ),
    )
    winner_key, winner_metrics = ranked[0]
    runner_up_key, runner_up_metrics = ranked[1]

    summary_table = {}
    for key, m in cls_comp.items():
        fab_sim = sim_comp[key]["strategies"]["fabcheck"]
        summary_table[key] = {
            "val_accuracy": m["accuracy"],
            "val_single_accuracy": m["single_accuracy"],
            "val_compound_accuracy": m["compound_accuracy"],
            "val_macro_f1": m["macro_f1"],
            "val_log_loss": m["log_loss"],
            "val_brier_score": m["brier_score"],
            "val_ece": m["ece"],
            "val_classwise_ece": m["classwise_ece"],
            "val_mean_entropy_bits": m["mean_entropy_bits"],
            "val_fabcheck_mean_cost_krw10k": fab_sim["mean_total_cost_krw10k"],
            "val_fabcheck_mean_tests": fab_sim["mean_tests"],
            "val_fabcheck_accuracy": fab_sim["accuracy"],
            "val_fabcheck_unresolved_rate": fab_sim["unresolved_rate"],
            "val_fabcheck_savings_vs_random_pct": sim_comp[key]["fabcheck_cost_savings_pct"].get(
                "vs_random"
            ),
            "val_fabcheck_savings_vs_max_ig_pct": sim_comp[key]["fabcheck_cost_savings_pct"].get(
                "vs_max_ig"
            ),
        }

    report: Dict[str, Any] = {
        "evaluation_split": "val",
        "val_n_cases": int(len(val_truth)),
        "test_n_cases_preserved": int((splits["split"] == "test").sum()),
        "test_evaluated": False,
        "test_preserved_for_final_evaluation": True,
        "selection_rule": "val log_loss asc -> brier_score asc -> classwise_ece asc -> macro_f1 desc",
        "selected_final_model": winner_key,
        "runner_up_model": runner_up_key,
        "selection_margin_vs_runner_up": {
            "log_loss_delta": round(winner_metrics["log_loss"] - runner_up_metrics["log_loss"], 4),
            "brier_delta": round(
                winner_metrics["brier_score"] - runner_up_metrics["brier_score"], 4
            ),
            "classwise_ece_delta": round(
                winner_metrics["classwise_ece"] - runner_up_metrics["classwise_ece"], 4
            ),
            "macro_f1_delta": round(winner_metrics["macro_f1"] - runner_up_metrics["macro_f1"], 4),
            "accuracy_delta": round(winner_metrics["accuracy"] - runner_up_metrics["accuracy"], 4),
        },
        "summary_table": summary_table,
        "classification_and_calibration_val": cls_comp,
        "stage4_simulation_val": sim_comp,
    }
    (data_dir / "model_selection_val_comparison.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="동일 val(360건)에서 멀티라벨 변환 vs 9-시나리오 직접 모델 비교 및 선정"
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "generated" / "v2",
        help="v2 데이터 디렉터리 (기본: data/generated/v2)",
    )
    parser.add_argument("--confidence-threshold", type=float, default=0.90)
    parser.add_argument("--downtime-rate", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=20260402)
    args = parser.parse_args()

    report = compare_models_on_val(
        data_dir=args.data_dir,
        confidence_threshold=args.confidence_threshold,
        downtime_rate=args.downtime_rate,
        seed=args.seed,
    )
    print(json.dumps(report["summary_table"], ensure_ascii=False, indent=2))
    print(f"\nSELECTED FINAL MODEL (val): {report['selected_final_model']}")


if __name__ == "__main__":
    main()
