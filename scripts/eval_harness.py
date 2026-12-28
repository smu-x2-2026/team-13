"""FabCheck 2단계 · 자동 평가 하네스 (`val` 전용, `test` 하드 차단).

로직(모델·피처·보정·검사 추천)을 변경할 때마다 `val`(360건) 분할에서만
4대 핵심 지표(Log-Loss, ECE, 원인 적중, 평균 비용)와 9개 원인별 회귀를
자동 채점하고 기준선(`docs/5-spec/baseline_val_metrics.json`)과 비교해
`IMPROVED` / `UNCHANGED` / `REJECTED`를 판정한다.

안전 원칙:
- 하네스는 오직 `split == "val"`만 허용한다.
- `split == "test"` 요청이나 `test` 행이 1건이라도 포함된 입력은 즉시 `PermissionError`로 실패한다.
- 기존 `frontend/`, `backend/`, 공식 v2 원본 데이터·모델 아티팩트는 수정하지 않는다.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from recommendation_engine import (  # noqa: E402
    CaseSimulationResult,
    NINE_SCENARIOS,
    RecommendationItem,
    StoppingConfig,
    TestSpec,
    bayesian_update,
    load_likelihood_matrix,
    load_test_catalog,
    rank_candidate_tests,
    shannon_entropy_bits,
    simulate_case,
    validate_prob_dict,
)
from train_nine_scenario_model_v2 import nine_scenario_metrics  # noqa: E402

DEFAULT_DATA_DIR = REPO_ROOT / "data" / "generated" / "v2"
DEFAULT_BASELINE_PATH = REPO_ROOT / "docs" / "5-spec" / "baseline_val_metrics.json"
DEFAULT_SEED = 20260402
DEFAULT_REPEAT_IDS: Tuple[int, ...] = (1, 2, 3)

# 사전 등록 합격 기준 (하네스 절대 불변 게이트)
PRE_REGISTERED_GATES: Dict[str, float] = {
    "max_accuracy_drop_vs_max_ig_pp": 1.0,
    "min_cost_savings_vs_random_pct": 30.0,
    "min_cost_savings_vs_max_ig_pct": 10.0,
}

# 기준선 대비 회귀 허용 오차 (초과 시 자동 REJECT)
DEFAULT_TOLERANCES: Dict[str, float] = {
    "max_log_loss_increase": 0.0020,
    "max_top_label_ece_increase": 0.0050,
    "max_classwise_ece_increase": 0.0030,
    "max_fabcheck_accuracy_drop": 0.0010,
    "max_initial_accuracy_drop": 0.0030,
    "max_unresolved_rate_increase": 0.0050,
    "max_cost_increase_krw10k": 0.5000,
    "max_per_scenario_recall_drop_pp": 2.0,
    "max_per_scenario_post_acc_drop_pp": 2.0,
    # 개선 인정 최소 임계값
    "min_log_loss_improvement": 0.0005,
    "min_ece_improvement": 0.0010,
    "min_accuracy_improvement": 0.0005,
    "min_cost_improvement_krw10k": 0.0500,
}

SelectorFn = Callable[[Sequence[RecommendationItem]], RecommendationItem]


def assert_val_only_split(split: str) -> None:
    """하네스가 `val` 외의 분할(특히 `test`)에 접근하려는 시도를 즉시 차단한다."""
    if split != "val":
        raise PermissionError(
            f"평가 하네스는 'val' 분할만 허용합니다. 요청된 분할 '{split}' 접근을 차단했습니다. "
            "(test 360건은 최종 확정 후 별도 공식 평가에서만 1회 사용합니다.)"
        )


def assert_no_test_rows(df: pd.DataFrame, label: str = "input") -> None:
    """평가 대상 DataFrame에 `split == 'test'` 행이 섞여 있으면 즉시 차단한다."""
    if "split" in df.columns:
        splits = set(df["split"].astype(str).unique())
        if "test" in splits:
            raise PermissionError(
                f"평가 하네스 {label} 데이터에 'test' 분할 행이 포함되어 있어 차단했습니다."
            )


def validate_probability_frame(
    prob_df: pd.DataFrame, scenarios: Sequence[str] = NINE_SCENARIOS, tol: float = 1e-4
) -> np.ndarray:
    """확률 테이블의 필수 열·유한성·[0,1] 범위·행 합=1 공리를 검증하고 행렬을 반환한다."""
    prob_cols = [f"p_{s}" for s in scenarios]
    missing_cols = [c for c in prob_cols if c not in prob_df.columns]
    if missing_cols:
        raise ValueError(f"확률 테이블에 필수 열이 누락되었습니다: {missing_cols}")

    mat = prob_df[prob_cols].to_numpy(dtype=float)
    if not np.all(np.isfinite(mat)):
        raise ValueError("확률 테이블에 NaN 또는 무한대 값이 포함되어 있습니다.")
    if np.any(mat < -1e-9) or np.any(mat > 1.0 + 1e-9):
        raise ValueError(
            f"확률 값이 [0, 1] 범위를 벗어났습니다: min={float(mat.min())}, max={float(mat.max())}"
        )
    row_sums = mat.sum(axis=1)
    max_sum_err = float(np.max(np.abs(row_sums - 1.0))) if len(row_sums) > 0 else 0.0
    if max_sum_err > tol:
        raise ValueError(f"확률 행 합계가 1.0 허용 오차({tol})를 초과했습니다: max_err={max_sum_err:.6f}")
    return mat


def _simulate_with_custom_selector(
    case_id: str,
    initial_probs: Mapping[str, float],
    latent_outcomes: Mapping[str, str],
    catalog: Mapping[str, TestSpec],
    likelihood: Mapping[str, Mapping[str, Tuple[float, float]]],
    selector_fn: SelectorFn,
    config: StoppingConfig,
    repeat_id: int,
    true_scenario: str,
    scenarios: Sequence[str] = NINE_SCENARIOS,
) -> CaseSimulationResult:
    """사용자 정의 후보 추천 함수(`selector_fn`)로 단건 순차 검사를 시뮬레이션한다."""
    p_vec = validate_prob_dict(initial_probs, scenarios=scenarios)
    cur_probs = {s: float(p_vec[i]) for i, s in enumerate(scenarios)}
    init_ent = shannon_entropy_bits(p_vec)

    remaining = sorted(catalog.keys())
    direct_fee_sum = 0.0
    dt_loss_sum = 0.0
    dur_sum = 0.0
    dt_sum = 0.0
    n_holds = 0
    n_steps = 0
    resolved = False
    stop_reason = "NO_TESTS_REMAINING"

    while True:
        top_sc = max(scenarios, key=lambda s: (cur_probs[s], -scenarios.index(s)))
        if cur_probs[top_sc] >= config.confidence_threshold:
            resolved = True
            stop_reason = "CONFIDENCE_REACHED"
            break
        if n_steps >= config.max_tests:
            stop_reason = "MAX_TESTS_REACHED"
            break
        if not remaining:
            stop_reason = "NO_TESTS_REMAINING"
            break

        ranked = rank_candidate_tests(
            probs=cur_probs,
            remaining_test_ids=remaining,
            catalog=catalog,
            likelihood=likelihood,
            downtime_rate_krw10k_per_min=config.downtime_rate_krw10k_per_min,
            scenarios=scenarios,
        )
        chosen = selector_fn(ranked)
        outcome = str(latent_outcomes[chosen.test_id])
        upd = bayesian_update(
            probs=cur_probs,
            likelihood_for_test=likelihood[chosen.test_id],
            outcome=outcome,
            scenarios=scenarios,
        )
        direct_fee_sum += chosen.direct_fee_krw10k
        dt_loss_sum += chosen.downtime_loss_krw10k
        dur_sum += chosen.duration_min
        dt_sum += chosen.downtime_min
        if outcome == "HOLD":
            n_holds += 1
        cur_probs = upd.posterior
        remaining.remove(chosen.test_id)
        n_steps += 1
        if upd.status == "LIKELIHOOD_ZERO_ERROR":
            stop_reason = "LIKELIHOOD_ZERO_ERROR"
            resolved = False
            break

    final_top_sc = max(scenarios, key=lambda s: (cur_probs[s], -scenarios.index(s)))
    final_ent = shannon_entropy_bits(np.array([cur_probs[s] for s in scenarios], dtype=float))
    return CaseSimulationResult(
        case_id=case_id,
        strategy="fabcheck",
        repeat_id=repeat_id,
        resolved=resolved,
        stop_reason=stop_reason,
        predicted_scenario=final_top_sc,
        top_probability=cur_probs[final_top_sc],
        initial_entropy_bits=init_ent,
        final_entropy_bits=final_ent,
        n_tests=n_steps,
        n_holds=n_holds,
        direct_fee_krw10k=round(direct_fee_sum, 4),
        downtime_loss_krw10k=round(dt_loss_sum, 4),
        total_cost_krw10k=round(direct_fee_sum + dt_loss_sum, 4),
        total_duration_min=round(dur_sum, 4),
        total_downtime_min=round(dt_sum, 4),
        final_probs=cur_probs,
        history=[],
        true_scenario=true_scenario,
        is_correct=(final_top_sc == true_scenario),
    )


def evaluate_candidate(
    data_dir: Path = DEFAULT_DATA_DIR,
    split: str = "val",
    candidate_probs_df: Optional[pd.DataFrame] = None,
    candidate_probs_csv: Optional[Path] = None,
    custom_fabcheck_selector: Optional[SelectorFn] = None,
    config: Optional[StoppingConfig] = None,
    repeat_ids: Sequence[int] = DEFAULT_REPEAT_IDS,
    seed: int = DEFAULT_SEED,
) -> Dict[str, Any]:
    """후보 확률 또는 후보 추천 전략을 `val`(360건) 분할에서 자동 채점한다."""
    assert_val_only_split(split)
    cfg = config if config is not None else StoppingConfig()

    splits_df = pd.read_csv(data_dir / "splits.csv")
    val_ids = set(splits_df.loc[splits_df["split"] == "val", "case_id"].astype(str))
    test_ids = set(splits_df.loc[splits_df["split"] == "test", "case_id"].astype(str))

    if candidate_probs_df is not None:
        raw_prob_df = candidate_probs_df.copy()
        assert_no_test_rows(raw_prob_df, label="candidate_probs_df")
    elif candidate_probs_csv is not None:
        raw_prob_df = pd.read_csv(candidate_probs_csv)
        # 파일에 전체 분할이 들어 있는 경우 val만 필터링하되, caller가 val 전용 DF로 test를 섞은 경우와 구분
        if "split" in raw_prob_df.columns:
            raw_prob_df = raw_prob_df[raw_prob_df["split"] == "val"].copy()
    else:
        full_prob = pd.read_csv(data_dir / "initial_probabilities_v2_nine_scenario.csv")
        raw_prob_df = full_prob[full_prob["split"] == "val"].copy()

    # case_id 기준 test 혼입 이중 차단 (split 열이 없거나 위조되어도 test case_id가 들어오면 즉시 실패)
    cand_ids = set(raw_prob_df["case_id"].astype(str))
    leaked_test_ids = cand_ids.intersection(test_ids)
    if leaked_test_ids:
        raise PermissionError(
            f"후보 확률 입력에 'test' 분할 case_id({len(leaked_test_ids)}건)가 포함되어 차단했습니다."
        )
    if cand_ids != val_ids:
        missing = len(val_ids - cand_ids)
        extra = len(cand_ids - val_ids)
        raise ValueError(
            f"후보 확률 case_id 집합이 val(360건)과 일치하지 않습니다 (누락={missing}, 초과={extra})."
        )

    truth_df = pd.read_csv(data_dir / "truth.csv")
    outcomes_df = pd.read_csv(data_dir / "test_outcomes.csv")
    catalog = load_test_catalog(data_dir / "test_catalog.csv")
    likelihood = load_likelihood_matrix(data_dir / "likelihood.csv", scenarios=NINE_SCENARIOS)

    val_df = (
        raw_prob_df.merge(
            truth_df[["case_id", "scenario_id", "is_compound"]], on="case_id", how="inner"
        )
        .sort_values("case_id")
        .reset_index(drop=True)
    )
    p_mat = validate_probability_frame(val_df, scenarios=NINE_SCENARIOS)
    sc_idx = {s: i for i, s in enumerate(NINE_SCENARIOS)}
    y_val = val_df["scenario_id"].map(sc_idx).to_numpy(dtype=int)
    is_comp = val_df["is_compound"].to_numpy(dtype=bool)

    cls_m = nine_scenario_metrics(y_val, p_mat, is_comp, class_names=NINE_SCENARIOS)

    # 잠재 검사 결과 인덱싱 (val case_id 전용)
    out_map: Dict[Tuple[str, int], Dict[str, str]] = {}
    out_sub = outcomes_df[
        outcomes_df["case_id"].isin(val_ids) & outcomes_df["repeat_id"].isin(repeat_ids)
    ]
    for row in out_sub.itertuples(index=False):
        out_map.setdefault((str(row.case_id), int(row.repeat_id)), {})[str(row.test_id)] = str(
            row.outcome
        )

    # 4대 전략 시뮬레이션 (random, min_cost, max_ig, fabcheck)
    strat_results: Dict[str, List[CaseSimulationResult]] = {}
    for strat in ("random", "min_cost", "max_ig", "fabcheck"):
        rng = np.random.default_rng(seed)
        res_list: List[CaseSimulationResult] = []
        for idx, row in enumerate(val_df.itertuples(index=False)):
            cid = str(row.case_id)
            true_sc = str(row.scenario_id)
            init_p = {s: float(p_mat[idx, j]) for j, s in enumerate(NINE_SCENARIOS)}
            for rep in repeat_ids:
                if strat == "fabcheck" and custom_fabcheck_selector is not None:
                    res = _simulate_with_custom_selector(
                        case_id=cid,
                        initial_probs=init_p,
                        latent_outcomes=out_map[(cid, int(rep))],
                        catalog=catalog,
                        likelihood=likelihood,
                        selector_fn=custom_fabcheck_selector,
                        config=cfg,
                        repeat_id=int(rep),
                        true_scenario=true_sc,
                        scenarios=NINE_SCENARIOS,
                    )
                else:
                    res = simulate_case(
                        case_id=cid,
                        initial_probs=init_p,
                        latent_outcomes=out_map[(cid, int(rep))],
                        catalog=catalog,
                        likelihood=likelihood,
                        strategy=strat,
                        config=cfg,
                        repeat_id=int(rep),
                        rng=rng,
                        true_scenario=true_sc,
                        scenarios=NINE_SCENARIOS,
                    )
                res_list.append(res)
        strat_results[strat] = res_list

    def _agg(results: Sequence[CaseSimulationResult]) -> Dict[str, Any]:
        return {
            "n_runs": len(results),
            "mean_total_cost_krw10k": round(float(np.mean([r.total_cost_krw10k for r in results])), 4),
            "mean_direct_fee_krw10k": round(float(np.mean([r.direct_fee_krw10k for r in results])), 4),
            "mean_downtime_loss_krw10k": round(
                float(np.mean([r.downtime_loss_krw10k for r in results])), 4
            ),
            "mean_tests": round(float(np.mean([r.n_tests for r in results])), 4),
            "accuracy": round(float(np.mean([bool(r.is_correct) for r in results])), 4),
            "resolved_rate": round(float(np.mean([r.resolved for r in results])), 4),
            "unresolved_rate": round(float(np.mean([not r.resolved for r in results])), 4),
            "resolved_and_correct_rate": round(
                float(np.mean([r.resolved and bool(r.is_correct) for r in results])), 4
            ),
        }

    strat_summary = {s: _agg(res) for s, res in strat_results.items()}
    fab_cost = strat_summary["fabcheck"]["mean_total_cost_krw10k"]
    rnd_cost = strat_summary["random"]["mean_total_cost_krw10k"]
    mig_cost = strat_summary["max_ig"]["mean_total_cost_krw10k"]

    sav_vs_rnd = round((rnd_cost - fab_cost) / rnd_cost * 100.0, 2) if rnd_cost > 0.0 else 0.0
    sav_vs_mig = round((mig_cost - fab_cost) / mig_cost * 100.0, 2) if mig_cost > 0.0 else 0.0
    acc_drop_vs_mig_pp = round(
        (strat_summary["max_ig"]["accuracy"] - strat_summary["fabcheck"]["accuracy"]) * 100.0, 4
    )

    # 9개 시나리오별 초기/검사 후 세부 성능
    per_scenario: Dict[str, Any] = {}
    fab_runs = strat_results["fabcheck"]
    for sc in NINE_SCENARIOS:
        sc_runs = [r for r in fab_runs if r.true_scenario == sc]
        per_scenario[sc] = {
            "initial_recall": cls_m["per_class"][sc]["recall"],
            "initial_f1": cls_m["per_class"][sc]["f1"],
            "initial_ece": cls_m["per_class"][sc]["ece"],
            "post_test_accuracy": round(float(np.mean([bool(r.is_correct) for r in sc_runs])), 4)
            if sc_runs
            else 0.0,
            "post_test_mean_cost_krw10k": round(
                float(np.mean([r.total_cost_krw10k for r in sc_runs])), 4
            )
            if sc_runs
            else 0.0,
            "support_cases": int(cls_m["per_class"][sc]["support"]),
        }

    return {
        "split": "val",
        "test_accessed": False,
        "n_cases": int(len(val_df)),
        "repeat_ids": list(repeat_ids),
        "seed": int(seed),
        "initial_ai": {
            "accuracy": cls_m["accuracy"],
            "single_accuracy": cls_m["single_accuracy"],
            "compound_accuracy": cls_m["compound_accuracy"],
            "macro_f1": cls_m["macro_f1"],
            "log_loss": cls_m["log_loss"],
            "brier_score": cls_m["brier_score"],
            "top_label_ece": cls_m["ece"],
            "classwise_ece": cls_m["classwise_ece"],
            "mean_entropy_bits": cls_m["mean_entropy_bits"],
        },
        "stage4_strategies": strat_summary,
        "fabcheck_gates": {
            "accuracy_drop_vs_max_ig_pp": acc_drop_vs_mig_pp,
            "savings_vs_random_pct": sav_vs_rnd,
            "savings_vs_max_ig_pct": sav_vs_mig,
        },
        "per_scenario": per_scenario,
    }


def compare_against_baseline(
    candidate: Mapping[str, Any],
    baseline: Mapping[str, Any],
    tolerances: Mapping[str, float] = DEFAULT_TOLERANCES,
) -> Dict[str, Any]:
    """후보 채점 결과를 기준선과 비교해 `IMPROVED` / `UNCHANGED` / `REJECTED`를 판정한다."""
    rejection_reasons: List[str] = []
    regressed_scenarios: List[Dict[str, Any]] = []
    improved_metrics: List[str] = []

    if candidate.get("split") != "val" or candidate.get("test_accessed", True):
        rejection_reasons.append("TEST_ACCESS_VIOLATION: 하네스는 val 분할만 허용합니다.")

    # 1) 사전 등록 절대 불변 게이트
    gates = candidate["fabcheck_gates"]
    if gates["accuracy_drop_vs_max_ig_pp"] > PRE_REGISTERED_GATES["max_accuracy_drop_vs_max_ig_pp"]:
        rejection_reasons.append(
            f"PRE_REG_ACCURACY_DROP: max_ig 대비 정확도 저하 "
            f"{gates['accuracy_drop_vs_max_ig_pp']:.2f}%p > 1.0%p"
        )
    if gates["savings_vs_random_pct"] < PRE_REGISTERED_GATES["min_cost_savings_vs_random_pct"]:
        rejection_reasons.append(
            f"PRE_REG_SAVINGS_RANDOM: 무작위 대비 절감률 "
            f"{gates['savings_vs_random_pct']:.2f}% < 30.0%"
        )
    if gates["savings_vs_max_ig_pct"] < PRE_REGISTERED_GATES["min_cost_savings_vs_max_ig_pct"]:
        rejection_reasons.append(
            f"PRE_REG_SAVINGS_MAX_IG: 최대IG 대비 절감률 "
            f"{gates['savings_vs_max_ig_pct']:.2f}% < 10.0%"
        )

    # 2) 기준선 대비 전역 회귀 차단
    c_ai, b_ai = candidate["initial_ai"], baseline["initial_ai"]
    c_fab, b_fab = candidate["stage4_strategies"]["fabcheck"], baseline["stage4_strategies"]["fabcheck"]

    d_log_loss = round(c_ai["log_loss"] - b_ai["log_loss"], 6)
    d_ece = round(c_ai["top_label_ece"] - b_ai["top_label_ece"], 6)
    d_cw_ece = round(c_ai["classwise_ece"] - b_ai["classwise_ece"], 6)
    d_init_acc = round(c_ai["accuracy"] - b_ai["accuracy"], 6)
    d_fab_acc = round(c_fab["accuracy"] - b_fab["accuracy"], 6)
    d_unres = round(c_fab["unresolved_rate"] - b_fab["unresolved_rate"], 6)
    d_cost = round(c_fab["mean_total_cost_krw10k"] - b_fab["mean_total_cost_krw10k"], 4)

    if d_log_loss > tolerances["max_log_loss_increase"]:
        rejection_reasons.append(
            f"LOG_LOSS_REGRESSION: {b_ai['log_loss']:.4f} -> {c_ai['log_loss']:.4f} (+{d_log_loss:.4f})"
        )
    if d_ece > tolerances["max_top_label_ece_increase"]:
        rejection_reasons.append(
            f"ECE_REGRESSION: {b_ai['top_label_ece']:.4f} -> {c_ai['top_label_ece']:.4f} (+{d_ece:.4f})"
        )
    if d_cw_ece > tolerances["max_classwise_ece_increase"]:
        rejection_reasons.append(
            f"CLASSWISE_ECE_REGRESSION: {b_ai['classwise_ece']:.4f} -> {c_ai['classwise_ece']:.4f} (+{d_cw_ece:.4f})"
        )
    if d_init_acc < -tolerances["max_initial_accuracy_drop"]:
        rejection_reasons.append(
            f"INITIAL_ACC_REGRESSION: {b_ai['accuracy']:.4f} -> {c_ai['accuracy']:.4f} ({d_init_acc:+.4f})"
        )
    if d_fab_acc < -tolerances["max_fabcheck_accuracy_drop"]:
        rejection_reasons.append(
            f"FABCHECK_ACC_REGRESSION: {b_fab['accuracy']:.4f} -> {c_fab['accuracy']:.4f} ({d_fab_acc:+.4f})"
        )
    if d_unres > tolerances["max_unresolved_rate_increase"]:
        rejection_reasons.append(
            f"UNRESOLVED_REGRESSION: {b_fab['unresolved_rate']:.4f} -> {c_fab['unresolved_rate']:.4f} (+{d_unres:.4f})"
        )
    if d_cost > tolerances["max_cost_increase_krw10k"]:
        rejection_reasons.append(
            f"COST_REGRESSION: {b_fab['mean_total_cost_krw10k']:.4f} -> "
            f"{c_fab['mean_total_cost_krw10k']:.4f}만 원 (+{d_cost:.4f})"
        )

    # 3) 9개 원인 유형별 회귀 감지
    for sc in NINE_SCENARIOS:
        b_sc = baseline["per_scenario"][sc]
        c_sc = candidate["per_scenario"][sc]
        rec_drop_pp = round((b_sc["initial_recall"] - c_sc["initial_recall"]) * 100.0, 2)
        post_drop_pp = round((b_sc["post_test_accuracy"] - c_sc["post_test_accuracy"]) * 100.0, 2)
        if rec_drop_pp > tolerances["max_per_scenario_recall_drop_pp"]:
            regressed_scenarios.append(
                {
                    "scenario": sc,
                    "metric": "initial_recall",
                    "baseline": b_sc["initial_recall"],
                    "candidate": c_sc["initial_recall"],
                    "drop_pp": rec_drop_pp,
                }
            )
            rejection_reasons.append(
                f"SCENARIO_RECALL_REGRESSION[{sc}]: {b_sc['initial_recall']:.4f} -> "
                f"{c_sc['initial_recall']:.4f} (-{rec_drop_pp:.2f}%p)"
            )
        if post_drop_pp > tolerances["max_per_scenario_post_acc_drop_pp"]:
            regressed_scenarios.append(
                {
                    "scenario": sc,
                    "metric": "post_test_accuracy",
                    "baseline": b_sc["post_test_accuracy"],
                    "candidate": c_sc["post_test_accuracy"],
                    "drop_pp": post_drop_pp,
                }
            )
            rejection_reasons.append(
                f"SCENARIO_POST_ACC_REGRESSION[{sc}]: {b_sc['post_test_accuracy']:.4f} -> "
                f"{c_sc['post_test_accuracy']:.4f} (-{post_drop_pp:.2f}%p)"
            )

    # 4) 개선 항목 탐지
    if d_log_loss <= -tolerances["min_log_loss_improvement"]:
        improved_metrics.append(f"log_loss ({d_log_loss:+.4f})")
    if d_ece <= -tolerances["min_ece_improvement"]:
        improved_metrics.append(f"top_label_ece ({d_ece:+.4f})")
    if d_init_acc >= tolerances["min_accuracy_improvement"]:
        improved_metrics.append(f"initial_accuracy ({d_init_acc:+.4f})")
    if d_fab_acc >= tolerances["min_accuracy_improvement"]:
        improved_metrics.append(f"fabcheck_accuracy ({d_fab_acc:+.4f})")
    if d_cost <= -tolerances["min_cost_improvement_krw10k"]:
        improved_metrics.append(f"fabcheck_mean_cost ({d_cost:+.4f}만 원)")

    if rejection_reasons:
        status = "REJECTED"
        passed = False
    elif improved_metrics:
        status = "IMPROVED"
        passed = True
    else:
        status = "UNCHANGED"
        passed = True

    return {
        "status": status,
        "passed": passed,
        "rejection_reasons": rejection_reasons,
        "regressed_scenarios": regressed_scenarios,
        "improved_metrics": improved_metrics,
        "deltas": {
            "log_loss": d_log_loss,
            "top_label_ece": d_ece,
            "classwise_ece": d_cw_ece,
            "initial_accuracy": d_init_acc,
            "fabcheck_accuracy": d_fab_acc,
            "fabcheck_unresolved_rate": d_unres,
            "fabcheck_mean_total_cost_krw10k": d_cost,
        },
    }


def save_baseline(metrics: Mapping[str, Any], path: Path = DEFAULT_BASELINE_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def load_baseline(path: Path = DEFAULT_BASELINE_PATH) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def run_bad_logic_verification_demo(
    data_dir: Path = DEFAULT_DATA_DIR, baseline_path: Path = DEFAULT_BASELINE_PATH
) -> Dict[str, Any]:
    """의도적으로 나쁜 로직 3종을 하네스에 투입해 모두 자동 탈락(REJECTED)하는지 확인한다."""
    baseline = load_baseline(baseline_path)
    full_prob = pd.read_csv(data_dir / "initial_probabilities_v2_nine_scenario.csv")
    val_prob = full_prob[full_prob["split"] == "val"].copy().reset_index(drop=True)
    truth_df = pd.read_csv(data_dir / "truth.csv")
    prob_cols = [f"p_{s}" for s in NINE_SCENARIOS]

    # 나쁜 로직 1: 극단적 과신(확률 보정 붕괴 — T=0.05 상당으로 로짓 증폭)
    bad1_df = val_prob.copy()
    p_raw = np.clip(bad1_df[prob_cols].to_numpy(dtype=float), 1e-12, 1.0)
    logits = np.log(p_raw) * 20.0
    logits -= logits.max(axis=1, keepdims=True)
    p_overconf = np.exp(logits)
    p_overconf /= p_overconf.sum(axis=1, keepdims=True)
    bad1_df[prob_cols] = p_overconf
    r1 = compare_against_baseline(
        evaluate_candidate(data_dir=data_dir, candidate_probs_df=bad1_df), baseline
    )

    # 나쁜 로직 2: 특정 원인(C02)만 의도적으로 C01로 오분류
    bad2_df = val_prob.copy()
    c02_ids = set(truth_df.loc[truth_df["scenario_id"] == "C02", "case_id"].astype(str))
    c02_mask = bad2_df["case_id"].astype(str).isin(c02_ids)
    # C02 중 5건의 확률을 C01=0.95로 오염
    c02_indices = bad2_df.index[c02_mask][:5]
    for c in prob_cols:
        bad2_df.loc[c02_indices, c] = 0.05 / 8.0
    bad2_df.loc[c02_indices, "p_C01"] = 0.95
    r2 = compare_against_baseline(
        evaluate_candidate(data_dir=data_dir, candidate_probs_df=bad2_df), baseline
    )

    # 나쁜 로직 3: 비용을 거꾸로 고르는 최악 추천기 (가장 비싼 검사 우선)
    def _worst_cost_selector(items: Sequence[RecommendationItem]) -> RecommendationItem:
        return max(items, key=lambda x: (x.total_cost_krw10k, x.test_id))

    r3 = compare_against_baseline(
        evaluate_candidate(data_dir=data_dir, custom_fabcheck_selector=_worst_cost_selector),
        baseline,
    )

    return {
        "bad_1_overconfident_calibration": r1,
        "bad_2_c02_scenario_regression": r2,
        "bad_3_worst_cost_recommender": r3,
        "all_bad_rejected": (not r1["passed"]) and (not r2["passed"]) and (not r3["passed"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="FabCheck 2단계 자동 평가 하네스 (val 전용, test 하드 차단)"
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE_PATH)
    parser.add_argument("--split", type=str, default="val", help="반드시 'val'만 허용")
    parser.add_argument(
        "--candidate-probs-csv",
        type=Path,
        default=None,
        help="평가할 후보 확률 CSV (생략 시 공식 v2 9-시나리오 CSV 채점)",
    )
    parser.add_argument(
        "--init-baseline",
        action="store_true",
        help="현재 val 기준 성능을 baseline JSON 파일에 저장",
    )
    parser.add_argument(
        "--run-bad-logic-demo",
        action="store_true",
        help="의도적 나쁜 로직 3종 자동 탈락 시험 실행",
    )
    args = parser.parse_args()

    try:
        assert_val_only_split(args.split)
    except PermissionError as exc:
        print(f"[HARNESS BLOCKED] {exc}", file=sys.stderr)
        sys.exit(2)

    if args.init_baseline:
        metrics = evaluate_candidate(
            data_dir=args.data_dir,
            split=args.split,
            candidate_probs_csv=args.candidate_probs_csv,
        )
        saved = save_baseline(metrics, args.baseline)
        print(
            f"[BASELINE SAVED] {saved} | "
            f"log_loss={metrics['initial_ai']['log_loss']:.4f}, "
            f"ece={metrics['initial_ai']['top_label_ece']:.4f}, "
            f"init_acc={metrics['initial_ai']['accuracy']:.4f}, "
            f"fab_acc={metrics['stage4_strategies']['fabcheck']['accuracy']:.4f}, "
            f"fab_cost={metrics['stage4_strategies']['fabcheck']['mean_total_cost_krw10k']:.4f}"
        )
        return

    if args.run_bad_logic_demo:
        demo = run_bad_logic_verification_demo(
            data_dir=args.data_dir, baseline_path=args.baseline
        )
        print(json.dumps(demo, ensure_ascii=False, indent=2))
        if not demo["all_bad_rejected"]:
            sys.exit(1)
        return

    baseline = load_baseline(args.baseline)
    cand = evaluate_candidate(
        data_dir=args.data_dir,
        split=args.split,
        candidate_probs_csv=args.candidate_probs_csv,
    )
    verdict = compare_against_baseline(cand, baseline)
    print(
        json.dumps(
            {
                "verdict": verdict,
                "candidate_summary": {
                    "initial_ai": cand["initial_ai"],
                    "fabcheck": cand["stage4_strategies"]["fabcheck"],
                    "gates": cand["fabcheck_gates"],
                },
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    if not verdict["passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
