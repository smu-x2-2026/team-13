"""FabCheck v2.2 신규 배치(+1,200건, 총 3,000건 규모) 유입·게이트 검증·학습 확장 실험.

핵심 공정성 원칙:
1. 기존 v2.1 공식 데이터(`data/generated/v2/`, 1,800건)와 이미 1회 평가된 v2.1 `test`(360건)는
   전혀 수정하지 않으며, v2.2 학습·보정·평가에 v2.1 `test` 360건을 단 1건도 재사용하지 않는다.
2. 신규 배치 1,200건은 완전히 새로운 시드(`seed = 20260501`)와 독립 ID 접두사(`V22*`)로
   생성하여 기존 로트·`run_group_id`·`case_id`와 0% 겹침을 보장한다.
3. 생성된 신규 1,200건은 반드시 3단계 새 데이터 검증 게이트(`ingest_new_data.py`)를
   통과한 뒤에만 학습 확장(`900건` 추가 → `train 1,980건`)과 독립 신규 holdout(`300건`)에 사용한다.
4. v2.2 확장 모델은 (a) 2단계 평가 하네스(`eval_harness.py`, `v2.1 val 360건`)로 자동 채점하고,
   (b) 완전히 새로운 `v22_holdout`(300건 × 3회 = 900 runs)에서 v2.1 모델(`train 1,080건`)과
   동일 조건으로 정면 비교한다.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import eval_harness as eh  # noqa: E402
import generate_fabcheck_data_v2 as gen_v2  # noqa: E402
import ingest_new_data as intake  # noqa: E402
from evaluate_stage6_benchmark import _cluster_bootstrap_ci  # noqa: E402
from evaluate_stage6_robustness import (  # noqa: E402
    _build_outcome_map,
    _simulate_all_strategies,
    _summarize_runs_table,
    compute_calibration_summary,
    mask_sensor_dataframe,
    predict_batch_nine_scenario,
)
from recommendation_engine import (  # noqa: E402
    NINE_SCENARIOS,
    StoppingConfig,
    load_likelihood_matrix,
    load_test_catalog,
)
from train_cause_model_v2 import (  # noqa: E402
    FEATURE_COLS_V2,
    MultinomialLogisticRegressionNP,
    SensorImputer,
    Standardizer,
    build_feature_table_v2,
    fit_temperature_multiclass,
    softmax,
)
from train_nine_scenario_model_v2 import (  # noqa: E402
    INTERACTION_BASE_COLS,
    build_interaction_features,
)

DEFAULT_V21_DIR = REPO_ROOT / "data" / "generated" / "v2"
DEFAULT_V22_DIR = REPO_ROOT / "data" / "generated" / "v22_expansion"
DEFAULT_BASELINE_PATH = REPO_ROOT / "docs" / "5-spec" / "baseline_val_metrics.json"
V22_BATCH_SEED = 20260501
V22_DATASET_VERSION = "2.2.0-new-batch-1200"


def generate_v22_new_batch(
    output_dir: Path,
    seed: int = V22_BATCH_SEED,
    n_single_groups_per_cause: int = 32,
    n_compound_groups_per_pair: int = 16,
    wafers_per_group: int = 5,
    n_repeats: int = 3,
) -> Dict[str, Any]:
    """기존 v2.1과 ID·시드가 완전히 분리된 신규 1,200건 배치를 생성하고 75/25 층화 분할한다.

    - 단일 6종 × 32그룹 × 5웨이퍼 = 960건 (720 train_add / 240 holdout)
    - 복합 3쌍 × 16그룹 × 5웨이퍼 = 240건 (180 train_add / 60 holdout)
    - 총 1,200건 (240개 독립 run_group_id, 900 train_add + 300 holdout)
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    gen_v2.generate_dataset_v2(
        output_dir=output_dir,
        seed=seed,
        n_single_groups_per_cause=n_single_groups_per_cause,
        n_compound_groups_per_pair=n_compound_groups_per_pair,
        wafers_per_group=wafers_per_group,
        n_repeats=n_repeats,
        hold_rate=0.03,
        missing_rate=0.15,
    )

    # 기존 v2.1 ID(V2CASE/V2W/V2L/V2RG)와 100% 분리되도록 V22 접두사로 치환
    id_tables = (
        "cases.csv",
        "wafers.csv",
        "points.csv",
        "point_truth.csv",
        "process_log_summary.csv",
        "truth.csv",
        "splits.csv",
        "test_outcomes.csv",
    )
    id_cols = ("case_id", "wafer_id", "lot_id", "run_group_id")
    for fname in id_tables:
        fpath = output_dir / fname
        df = pd.read_csv(fpath)
        for col in id_cols:
            if col in df.columns:
                df[col] = df[col].astype(str).str.replace("^V2", "V22", regex=True)
        df.to_csv(fpath, index=False)

    # (scenario_id, chamber)별 run_group_id 단위 75% train_add / 25% holdout 완전 균등 층화 분할
    cases_df = pd.read_csv(output_dir / "cases.csv")
    truth_df = pd.read_csv(output_dir / "truth.csv")
    rg_meta = (
        cases_df[["run_group_id", "chamber"]]
        .drop_duplicates()
        .merge(
            cases_df[["case_id", "run_group_id"]].merge(
                truth_df[["case_id", "scenario_id"]], on="case_id", how="inner"
            )[["run_group_id", "scenario_id"]].drop_duplicates(),
            on="run_group_id",
            how="inner",
        )
    )
    rng = np.random.default_rng(seed + 77)
    rg_split: Dict[str, str] = {}
    for (_, _), grp in rg_meta.groupby(["scenario_id", "chamber"], sort=True):
        rgs = grp["run_group_id"].to_numpy().copy()
        rng.shuffle(rgs)
        n_holdout = max(1, len(rgs) // 4)  # 8 -> 2, 4 -> 1 (정확히 25%)
        for i, rg in enumerate(rgs):
            rg_split[str(rg)] = "holdout" if i < n_holdout else "train_add"

    splits_df = cases_df[["case_id", "lot_id", "run_group_id"]].merge(
        truth_df[["case_id", "scenario_id", "cause_id", "is_compound"]], on="case_id", how="inner"
    )
    splits_df["v22_role"] = splits_df["run_group_id"].map(rg_split)
    # 3단계 검증 게이트 호환용 split 열 (train_add -> train, holdout -> val)
    splits_df["split"] = splits_df["v22_role"].map({"train_add": "train", "holdout": "val"})
    splits_df.to_csv(output_dir / "splits.csv", index=False)

    return {
        "n_cases_total": int(len(splits_df)),
        "n_train_add": int((splits_df["v22_role"] == "train_add").sum()),
        "n_holdout": int((splits_df["v22_role"] == "holdout").sum()),
        "n_run_groups_train_add": int(
            splits_df.loc[splits_df["v22_role"] == "train_add", "run_group_id"].nunique()
        ),
        "n_run_groups_holdout": int(
            splits_df.loc[splits_df["v22_role"] == "holdout", "run_group_id"].nunique()
        ),
        "seed": seed,
        "dataset_version": V22_DATASET_VERSION,
    }


def _train_nine_scenario_artifact(
    tr_raw: pd.DataFrame,
    va_raw: pd.DataFrame,
    l2: float = 0.05,
    lr: float = 0.20,
    max_iter: int = 1500,
) -> Tuple[Dict[str, Any], np.ndarray]:
    """동일한 68피처 L2 다항 로지스틱 회귀 구조로 모델을 학습하고 val Temperature Scaling을 적용한다."""
    sc_idx = {s: i for i, s in enumerate(NINE_SCENARIOS)}
    y_tr = tr_raw["scenario_id"].map(sc_idx).to_numpy(dtype=int)
    y_va = va_raw["scenario_id"].map(sc_idx).to_numpy(dtype=int)

    imputer = SensorImputer().fit(tr_raw)
    tr = imputer.transform_df(tr_raw)
    va = imputer.transform_df(va_raw)

    X_tr_raw = tr[list(FEATURE_COLS_V2)].to_numpy(dtype=float)
    X_va_raw = va[list(FEATURE_COLS_V2)].to_numpy(dtype=float)

    scaler = Standardizer().fit(X_tr_raw)
    X_tr_std = scaler.transform(X_tr_raw)
    X_va_std = scaler.transform(X_va_raw)

    X_tr_int_raw = build_interaction_features(X_tr_std, FEATURE_COLS_V2, INTERACTION_BASE_COLS)
    X_va_int_raw = build_interaction_features(X_va_std, FEATURE_COLS_V2, INTERACTION_BASE_COLS)
    int_scaler = Standardizer().fit(X_tr_int_raw)
    X_tr = int_scaler.transform(X_tr_int_raw)
    X_va = int_scaler.transform(X_va_int_raw)

    model = MultinomialLogisticRegressionNP(
        n_classes=len(NINE_SCENARIOS), l2=l2, lr=lr, max_iter=max_iter
    ).fit(X_tr, y_tr)
    va_logits = model.predict_logits(X_va)
    temp = fit_temperature_multiclass(va_logits, y_va)
    va_probs = softmax(va_logits / temp)

    artifact = {
        "model_version": "2.2.0-expanded-train-1980",
        "classes": list(NINE_SCENARIOS),
        "feature_cols": list(FEATURE_COLS_V2),
        "use_interactions": True,
        "interaction_cols": list(INTERACTION_BASE_COLS),
        "imputer_medians": imputer.to_dict(),
        "standardizer": scaler.to_dict(),
        "interaction_standardizer": int_scaler.to_dict(),
        "model": model.to_dict(),
        "temperature": float(temp),
    }
    return artifact, va_probs


def run_v22_data_expansion_experiment(
    v21_dir: Path = DEFAULT_V21_DIR,
    v22_dir: Path = DEFAULT_V22_DIR,
    baseline_path: Path = DEFAULT_BASELINE_PATH,
    seed: int = V22_BATCH_SEED,
    n_bootstrap: int = 1000,
    n_single_groups_per_cause: int = 32,
    n_compound_groups_per_pair: int = 16,
    wafers_per_group: int = 5,
    write_outputs: bool = True,
) -> Dict[str, Any]:
    """신규 +1,200건 배치 생성 → 3단계 게이트 통과 → 학습량 확장(1,080→1,980건) → 하네스·독립 holdout 비교."""
    v22_dir.mkdir(parents=True, exist_ok=True)
    gen_meta = generate_v22_new_batch(
        output_dir=v22_dir,
        seed=seed,
        n_single_groups_per_cause=n_single_groups_per_cause,
        n_compound_groups_per_pair=n_compound_groups_per_pair,
        wafers_per_group=wafers_per_group,
        n_repeats=3,
    )

    # 1) 3단계 새 데이터 검증 게이트(ingest_new_data.py) 실제 통과 검증
    v22_obs_full = build_feature_table_v2(v22_dir)
    v22_splits = pd.read_csv(v22_dir / "splits.csv")
    v22_truth = pd.read_csv(v22_dir / "truth.csv")
    v22_outcomes = pd.read_csv(v22_dir / "test_outcomes.csv")

    obs_cols = (
        ["case_id", "lot_id", "run_group_id", "split"]
        + list(intake.REQUIRED_WAFERMAP_COLS)
        + list(intake.NULLABLE_SENSOR_COLS)
    )
    gate_input_df = v22_obs_full.merge(
        v22_splits[["case_id", "split"]], on="case_id", how="inner"
    )[obs_cols]
    gate_labels_df = v22_truth[["case_id", "scenario_id"]]

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        obs_csv = tmp_dir / "v22_new_batch_obs.csv"
        lbl_csv = tmp_dir / "v22_new_batch_labels.csv"
        gate_input_df.to_csv(obs_csv, index=False)
        gate_labels_df.to_csv(lbl_csv, index=False)
        intake_res = intake.ingest_new_data(
            input_csv=obs_csv,
            batch_id="v22_expansion_1200",
            dataset_version=V22_DATASET_VERSION,
            source_method="v2_physical_generator_new_seed_20260501",
            seed=seed,
            reference_dir=v21_dir,
            intake_root=v22_dir / "intake_gate" if write_outputs else tmp_dir / "intake_gate",
            labels_csv=lbl_csv,
        )

    if not intake_res["accepted"]:
        raise RuntimeError(f"신규 v2.2 배치가 3단계 검증 게이트를 통과하지 못했습니다: {intake_res['rejection_reasons']}")

    # 2) 기존 v2.1 train/val 로드 (v2.1 test 360건은 절대 배제!)
    v21_obs = build_feature_table_v2(v21_dir)
    v21_splits = pd.read_csv(v21_dir / "splits.csv")
    v21_truth = pd.read_csv(v21_dir / "truth.csv")
    v21_merged = (
        v21_obs.merge(v21_splits[["case_id", "split"]], on="case_id", how="inner")
        .query("split in ('train', 'val')")
        .merge(v21_truth[["case_id", "scenario_id", "is_compound"]], on="case_id", how="inner")
    )
    v21_train = v21_merged[v21_merged["split"] == "train"].sort_values("case_id").reset_index(drop=True)
    v21_val = v21_merged[v21_merged["split"] == "val"].sort_values("case_id").reset_index(drop=True)

    # 신규 v2.2 train_add(900건) 및 holdout(300건) 분리
    v22_merged = v22_obs_full.merge(
        v22_splits[["case_id", "v22_role"]], on="case_id", how="inner"
    ).merge(v22_truth[["case_id", "scenario_id", "is_compound"]], on="case_id", how="inner")
    v22_train_add = (
        v22_merged[v22_merged["v22_role"] == "train_add"].sort_values("case_id").reset_index(drop=True)
    )
    v22_holdout = (
        v22_merged[v22_merged["v22_role"] == "holdout"].sort_values("case_id").reset_index(drop=True)
    )

    # v2.1 test 360건과 0% 겹침 이중 확인
    v21_test_ids = set(v21_splits.loc[v21_splits["split"] == "test", "case_id"].astype(str))
    expanded_train = pd.concat([v21_train, v22_train_add], ignore_index=True)
    assert v21_test_ids.isdisjoint(set(expanded_train["case_id"].astype(str)))
    assert v21_test_ids.isdisjoint(set(v22_holdout["case_id"].astype(str)))

    # 3) v2.2 확장 모델 학습 (train 1,080 + 900 = 1,980건, val 보정은 v2.1 val 360건)
    v22_artifact, v22_val_probs = _train_nine_scenario_artifact(expanded_train, v21_val)
    v21_artifact = json.loads(
        (v21_dir / "model_artifact_v2_nine_scenario.json").read_text(encoding="utf-8")
    )

    # 4) 2단계 평가 하네스(eval_harness.py, v2.1 val 360건) 자동 채점
    v22_val_prob_df = pd.DataFrame({"case_id": v21_val["case_id"].astype(str), "split": "val"})
    for j, s in enumerate(NINE_SCENARIOS):
        v22_val_prob_df[f"p_{s}"] = v22_val_probs[:, j]

    baseline = eh.load_baseline(baseline_path)
    harness_cand = eh.evaluate_candidate(
        data_dir=v21_dir, split="val", candidate_probs_df=v22_val_prob_df
    )
    harness_verdict = eh.compare_against_baseline(harness_cand, baseline)

    # 5) 완전 독립 신규 holdout (v22_holdout 300건 × 3회 = 900 runs)에서 v2.1 vs v2.2 정면 비교
    catalog = load_test_catalog(v21_dir / "test_catalog.csv")
    likelihood = load_likelihood_matrix(v21_dir / "likelihood.csv", scenarios=NINE_SCENARIOS)
    cfg = StoppingConfig()
    repeat_ids = (1, 2, 3)
    out_map_h = _build_outcome_map(v22_outcomes, v22_holdout["case_id"].tolist(), repeat_ids)

    sc_idx = {s: i for i, s in enumerate(NINE_SCENARIOS)}
    y_holdout = v22_holdout["scenario_id"].map(sc_idx).to_numpy(dtype=int)

    holdout_clean = v22_holdout.copy()
    if "temp_diff_C" in holdout_clean.columns:
        holdout_clean["temp_diff_C"] = np.nan
    if "pressure_mean_err_Torr" in holdout_clean.columns:
        holdout_clean["pressure_mean_err_Torr"] = np.nan

    p_h_v21 = predict_batch_nine_scenario(holdout_clean, v21_artifact)
    p_h_v22 = predict_batch_nine_scenario(holdout_clean, v22_artifact)

    cal_h_v21 = compute_calibration_summary(y_holdout, p_h_v21)
    cal_h_v22 = compute_calibration_summary(y_holdout, p_h_v22)

    runs_h_v21, _ = _simulate_all_strategies(
        case_meta=v22_holdout,
        probs_matrix=p_h_v21,
        out_map=out_map_h,
        catalog=catalog,
        likelihood=likelihood,
        cfg=cfg,
        repeat_ids=repeat_ids,
        seed=seed,
        include_exact_dp=False,
    )
    runs_h_v22, _ = _simulate_all_strategies(
        case_meta=v22_holdout,
        probs_matrix=p_h_v22,
        out_map=out_map_h,
        catalog=catalog,
        likelihood=likelihood,
        cfg=cfg,
        repeat_ids=repeat_ids,
        seed=seed,
        include_exact_dp=False,
    )
    sum_h_v21 = _summarize_runs_table(runs_h_v21, strategies=("ai_only", "random", "min_cost", "max_ig", "fabcheck"))
    sum_h_v22 = _summarize_runs_table(runs_h_v22, strategies=("ai_only", "random", "min_cost", "max_ig", "fabcheck"))

    # 고확신 즉시 종료 오답 건수 비교 (v2.1 vs v2.2 on holdout)
    imm_err_v21 = int(
        np.sum((np.max(p_h_v21, axis=1) >= cfg.confidence_threshold) & (np.argmax(p_h_v21, axis=1) != y_holdout))
    )
    imm_err_v22 = int(
        np.sum((np.max(p_h_v22, axis=1) >= cfg.confidence_threshold) & (np.argmax(p_h_v22, axis=1) != y_holdout))
    )

    # run_group_id 클러스터 부트스트랩 95% CI (v2.2 vs v2.1 FabCheck 비용 차이)
    fab21 = runs_h_v21[runs_h_v21["strategy"] == "fabcheck"].set_index(["case_id", "repeat_id"])
    fab22 = runs_h_v22[runs_h_v22["strategy"] == "fabcheck"].set_index(["case_id", "repeat_id"])
    joined_h = fab21.merge(fab22, left_index=True, right_index=True, suffixes=("_v21", "_v22"))
    cost_saving_v22 = (joined_h["total_cost_krw10k_v21"] - joined_h["total_cost_krw10k_v22"]).to_numpy(dtype=float)
    clusters_h = joined_h["run_group_id_v21"].to_numpy(dtype=str)
    ci_v22_vs_v21 = _cluster_bootstrap_ci(clusters_h, cost_saving_v22, n_bootstrap=n_bootstrap, seed=seed + 501)

    # 6) 100% 센서 결측 스트레스 비교 (holdout 300건)
    h_masked100, _ = mask_sensor_dataframe(v22_holdout, mode="full_100")
    p_h100_v21 = predict_batch_nine_scenario(h_masked100, v21_artifact)
    p_h100_v22 = predict_batch_nine_scenario(h_masked100, v22_artifact)
    runs_h100_v21, _ = _simulate_all_strategies(
        case_meta=v22_holdout,
        probs_matrix=p_h100_v21,
        out_map=out_map_h,
        catalog=catalog,
        likelihood=likelihood,
        cfg=cfg,
        repeat_ids=repeat_ids,
        seed=seed,
        include_exact_dp=False,
    )
    runs_h100_v22, _ = _simulate_all_strategies(
        case_meta=v22_holdout,
        probs_matrix=p_h100_v22,
        out_map=out_map_h,
        catalog=catalog,
        likelihood=likelihood,
        cfg=cfg,
        repeat_ids=repeat_ids,
        seed=seed,
        include_exact_dp=False,
    )
    sum_h100_v21 = _summarize_runs_table(runs_h100_v21, strategies=("ai_only", "fabcheck"))
    sum_h100_v22 = _summarize_runs_table(runs_h100_v22, strategies=("ai_only", "fabcheck"))

    def _savings(s: Mapping[str, Any]) -> Dict[str, Optional[float]]:
        fc = s["fabcheck"]["mean_total_cost_krw10k"]
        return {
            f"vs_{k}": round((s[k]["mean_total_cost_krw10k"] - fc) / s[k]["mean_total_cost_krw10k"] * 100.0, 2)
            if s[k]["mean_total_cost_krw10k"] > 0
            else None
            for k in ("random", "min_cost", "max_ig")
        }

    report: Dict[str, Any] = {
        "experiment": "v2.2_data_expansion_to_3000",
        "v21_test_reused": False,
        "dataset_pool_summary": {
            "v21_total_cases": 1800,
            "v21_train_cases": int(len(v21_train)),
            "v21_val_cases": int(len(v21_val)),
            "v22_new_batch_cases": gen_meta["n_cases_total"],
            "v22_train_add_cases": gen_meta["n_train_add"],
            "v22_holdout_cases": gen_meta["n_holdout"],
            "total_pool_cases": 1800 + gen_meta["n_cases_total"],
            "expanded_train_cases": int(len(expanded_train)),
            "v22_seed": seed,
            "v22_dataset_version": V22_DATASET_VERSION,
        },
        "intake_gate_result": {
            "status": intake_res["status"],
            "accepted": intake_res["accepted"],
            "rejection_reasons": intake_res["rejection_reasons"],
            "drift_warnings": intake_res["step3_distribution_vs_train"]["drift_warnings"],
            "new_sensor_missing_rate": intake_res["step3_distribution_vs_train"]["new_sensor_missing_rate"],
            "v21_model_supervised_on_new_1200": intake_res["step4_baseline_model_scoring"]["supervised_metrics"],
        },
        "eval_harness_on_v21_val": {
            "verdict": harness_verdict,
            "v22_temperature": v22_artifact["temperature"],
            "v22_initial_ai": harness_cand["initial_ai"],
            "v22_fabcheck": harness_cand["stage4_strategies"]["fabcheck"],
            "v22_gates": harness_cand["fabcheck_gates"],
        },
        "independent_holdout_comparison": {
            "n_holdout_cases": int(len(v22_holdout)),
            "n_holdout_run_groups": int(v22_holdout["run_group_id"].nunique()),
            "n_holdout_runs": int(len(v22_holdout) * len(repeat_ids)),
            "v21_model_train_1080": {
                "initial_ai": {k: v for k, v in cal_h_v21.items() if k not in ("reliability_bins", "per_class_ece")},
                "immediate_stop_error_cases": imm_err_v21,
                "strategies": sum_h_v21,
                "fabcheck_savings_pct": _savings(sum_h_v21),
                "stress_100pct_wafermap_only": sum_h100_v21,
            },
            "v22_model_train_1980": {
                "initial_ai": {k: v for k, v in cal_h_v22.items() if k not in ("reliability_bins", "per_class_ece")},
                "immediate_stop_error_cases": imm_err_v22,
                "strategies": sum_h_v22,
                "fabcheck_savings_pct": _savings(sum_h_v22),
                "stress_100pct_wafermap_only": sum_h100_v22,
            },
            "paired_fabcheck_cost_saving_v22_vs_v21_krw10k": ci_v22_vs_v21,
        },
    }

    if write_outputs:
        json_path = v22_dir / "v22_expansion_report.json"
        json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        report["output_json"] = str(json_path)

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="FabCheck v2.2 신규 +1,200건(총 3,000건) 확장 실험")
    parser.add_argument("--v21-dir", type=Path, default=DEFAULT_V21_DIR)
    parser.add_argument("--v22-dir", type=Path, default=DEFAULT_V22_DIR)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE_PATH)
    parser.add_argument("--seed", type=int, default=V22_BATCH_SEED)
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args()

    res = run_v22_data_expansion_experiment(
        v21_dir=args.v21_dir,
        v22_dir=args.v22_dir,
        baseline_path=args.baseline,
        seed=args.seed,
        n_bootstrap=args.n_bootstrap,
        write_outputs=not args.no_write,
    )
    hv = res["eval_harness_on_v21_val"]["verdict"]
    h21 = res["independent_holdout_comparison"]["v21_model_train_1080"]
    h22 = res["independent_holdout_comparison"]["v22_model_train_1980"]
    print(
        f"[v2.2 Expansion] total_pool={res['dataset_pool_summary']['total_pool_cases']} | "
        f"gate={res['intake_gate_result']['status']} | harness={hv['status']} | "
        f"holdout v2.1 acc={h21['strategies']['fabcheck']['accuracy']:.4f} cost={h21['strategies']['fabcheck']['mean_total_cost_krw10k']:.2f} vs "
        f"v2.2 acc={h22['strategies']['fabcheck']['accuracy']:.4f} cost={h22['strategies']['fabcheck']['mean_total_cost_krw10k']:.2f}"
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
