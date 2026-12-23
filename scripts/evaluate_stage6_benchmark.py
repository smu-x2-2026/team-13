"""6단계 시뮬레이션·심층 성능 검증 및 실패·불리 사례 분석 리포트 생성 스크립트.

`docs/1-plan/roadmap.md` 06단계 완료 기준을 충족하기 위해 다음 5대 분석을 수행한다:
1. 4대 전략(A 무작위 · B 최저비용 · C 최대IG · D FabCheck) 종합 비교 (직접비/정지손실·소요/정지시간 분리)
2. 동일 `(case_id, repeat_id)` 대응 차이(Paired Difference) 및 독립 이상 구간(`run_group_id`) 클러스터 부트스트랩 95% 신뢰구간
3. 공식 9개 시나리오(`C00`~`C05`, `M01`~`M03`) 및 단일/복합별 세부 성능 비교
4. 분당 정지 손실(`r`) 및 종료 신뢰도(`theta`) 민감도 분석과 역전 구간 점검
5. 실패(오답)·미해결(`UNRESOLVED`)·불리(타 전략 대비 비용 초과) 사례 전량 추출 및 원인 분류

안전 원칙:
- 기본 실행은 `--split val` 드라이런만 수행한다.
- `test` 분할(360건)은 모델·비용표·종료 기준 최종 확정 후 `--split test --confirm-final-test`를
  명시적으로 전달한 경우에만 단 1회 실행할 수 있도록 잠금 보호한다.
- 합성 데이터 시뮬레이션 결과는 실제 생산라인 절감 실적이 아니며 리포트에 적용 한계를 명시한다.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from recommendation_engine import (  # noqa: E402
    NINE_SCENARIOS,
    StoppingConfig,
    evaluate_strategies_on_split,
    load_likelihood_matrix,
    load_test_catalog,
    simulate_case,
)

STRATEGIES: Tuple[str, ...] = ("random", "min_cost", "max_ig", "fabcheck")
STRATEGY_LABELS: Dict[str, str] = {
    "random": "A · 무작위",
    "min_cost": "B · 최저 비용",
    "max_ig": "C · 최대 정보이득",
    "fabcheck": "D · FabCheck",
}

# 6단계 사전 등록 합격 기준 (실험 전 고정)
PRE_REGISTERED_CRITERIA: Dict[str, Any] = {
    "max_accuracy_drop_vs_max_ig_pp": 1.0,
    "min_cost_savings_vs_random_pct": 30.0,
    "min_cost_savings_vs_max_ig_pct": 10.0,
    "confidence_threshold": 0.90,
    "max_tests": 5,
    "default_downtime_rate_krw10k_per_min": 1.0,
    "seed": 20260402,
    "n_bootstrap": 1000,
    "bootstrap_cluster_unit": "run_group_id",
}


def _guard_test_split(split: str, confirm_final_test: bool) -> None:
    if split == "test" and not confirm_final_test:
        raise PermissionError(
            "test 분할(360건)은 6단계 최종 1회 평가용으로 잠겨 있습니다. "
            "개발·점검 중에는 --split val을 사용하고, 모든 기준이 확정된 뒤 "
            "최종 평가 시에만 --split test --confirm-final-test를 지정하세요."
        )


def _classify_incorrect_reason(row: Mapping[str, Any]) -> str:
    n_tests = int(row["n_tests"])
    n_holds = int(row["n_holds"])
    if n_tests == 0:
        return "INITIAL_OVERCONFIDENT_MISCLASSIFICATION"
    if not bool(row["resolved"]):
        return "UNRESOLVED_MISCLASSIFICATION"
    if n_holds > 0:
        return "POST_TEST_WITH_HOLD_MISCLASSIFICATION"
    return "POST_TEST_MISCLASSIFICATION"


def _cluster_bootstrap_ci(
    cluster_ids: np.ndarray,
    values: np.ndarray,
    n_bootstrap: int,
    seed: int,
) -> Dict[str, float]:
    """독립 시나리오 구간(`run_group_id`) 단위 클러스터 부트스트랩으로 95% 신뢰구간을 추정한다."""
    if len(values) == 0:
        return {"mean": 0.0, "ci95_low": 0.0, "ci95_high": 0.0, "n_clusters": 0}

    unique_clusters, inv_idx = np.unique(cluster_ids, return_inverse=True)
    n_clusters = len(unique_clusters)
    if n_clusters == 1:
        m = float(np.mean(values))
        return {"mean": round(m, 4), "ci95_low": round(m, 4), "ci95_high": round(m, 4), "n_clusters": 1}

    # 클러스터별 합과 건수를 사전 집계해 고속 리샘플링 수행
    cluster_sums = np.bincount(inv_idx, weights=values, minlength=n_clusters)
    cluster_counts = np.bincount(inv_idx, minlength=n_clusters).astype(float)

    rng = np.random.default_rng(seed)
    sampled_idx = rng.integers(0, n_clusters, size=(n_bootstrap, n_clusters))
    boot_sums = cluster_sums[sampled_idx].sum(axis=1)
    boot_counts = cluster_counts[sampled_idx].sum(axis=1)
    boot_means = boot_sums / np.maximum(boot_counts, 1.0)

    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "mean": round(float(np.mean(values)), 4),
        "ci95_low": round(float(lo), 4),
        "ci95_high": round(float(hi), 4),
        "n_clusters": int(n_clusters),
    }


def _collect_detailed_runs(
    prob_df: pd.DataFrame,
    outcomes_df: pd.DataFrame,
    truth_df: pd.DataFrame,
    cases_df: pd.DataFrame,
    catalog: Mapping[str, Any],
    likelihood: Mapping[str, Mapping[str, Tuple[float, float]]],
    split: str,
    cfg: StoppingConfig,
    repeat_ids: Sequence[int],
    seed: int,
) -> pd.DataFrame:
    """지정 분할에서 4대 전략을 동일 조건으로 실행하고 사례·반복 단위 전체 원시 기록을 반환한다."""
    sub = (
        prob_df[prob_df["split"] == split]
        .merge(truth_df[["case_id", "scenario_id", "is_compound"]], on="case_id", how="inner")
        .merge(cases_df[["case_id", "lot_id", "run_group_id", "chamber"]], on="case_id", how="inner")
    )
    if sub.empty:
        raise ValueError(f"split='{split}'에 해당하는 사례가 없습니다.")

    out_map: Dict[Tuple[str, int], Dict[str, str]] = {}
    valid_ids = set(sub["case_id"])
    out_sub = outcomes_df[
        outcomes_df["case_id"].isin(valid_ids) & outcomes_df["repeat_id"].isin(repeat_ids)
    ]
    for row in out_sub.itertuples(index=False):
        out_map.setdefault((str(row.case_id), int(row.repeat_id)), {})[str(row.test_id)] = str(
            row.outcome
        )

    records: List[Dict[str, Any]] = []
    for strat in STRATEGIES:
        rng = np.random.default_rng(seed)
        for row in sub.itertuples(index=False):
            cid = str(row.case_id)
            true_sc = str(row.scenario_id)
            init_p = {s: float(getattr(row, f"p_{s}")) for s in NINE_SCENARIOS}
            init_top_sc = max(NINE_SCENARIOS, key=lambda s: (init_p[s], -NINE_SCENARIOS.index(s)))
            init_top_p = float(init_p[init_top_sc])

            for rep in repeat_ids:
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
                seq_str = " -> ".join(f"{h.test_id}:{h.outcome}" for h in res.history)
                records.append(
                    {
                        "case_id": cid,
                        "lot_id": str(row.lot_id),
                        "run_group_id": str(row.run_group_id),
                        "chamber": str(row.chamber),
                        "true_scenario": true_sc,
                        "is_compound": bool(row.is_compound),
                        "repeat_id": int(rep),
                        "strategy": strat,
                        "initial_top_scenario": init_top_sc,
                        "initial_top_prob": round(init_top_p, 6),
                        "predicted_scenario": res.predicted_scenario,
                        "top_probability": round(res.top_probability, 6),
                        "is_correct": bool(res.is_correct),
                        "resolved": bool(res.resolved),
                        "stop_reason": res.stop_reason,
                        "n_tests": int(res.n_tests),
                        "n_holds": int(res.n_holds),
                        "direct_fee_krw10k": round(res.direct_fee_krw10k, 4),
                        "downtime_loss_krw10k": round(res.downtime_loss_krw10k, 4),
                        "total_cost_krw10k": round(res.total_cost_krw10k, 4),
                        "total_duration_min": round(res.total_duration_min, 4),
                        "total_downtime_min": round(res.total_downtime_min, 4),
                        "initial_entropy_bits": round(res.initial_entropy_bits, 6),
                        "final_entropy_bits": round(res.final_entropy_bits, 6),
                        "test_sequence": seq_str,
                    }
                )
    return pd.DataFrame(records)


def _summarize_strategies(runs_df: pd.DataFrame) -> Tuple[Dict[str, Any], Dict[str, Optional[float]]]:
    summaries: Dict[str, Any] = {}
    for strat in STRATEGIES:
        sub = runs_df[runs_df["strategy"] == strat]
        needed = sub[sub["n_tests"] > 0]
        stop_counts = {str(k): int(v) for k, v in sub["stop_reason"].value_counts().to_dict().items()}
        summaries[strat] = {
            "n_cases": int(sub["case_id"].nunique()),
            "n_runs": int(len(sub)),
            "mean_total_cost_krw10k": round(float(sub["total_cost_krw10k"].mean()), 4),
            "mean_direct_fee_krw10k": round(float(sub["direct_fee_krw10k"].mean()), 4),
            "mean_downtime_loss_krw10k": round(float(sub["downtime_loss_krw10k"].mean()), 4),
            "mean_duration_min": round(float(sub["total_duration_min"].mean()), 4),
            "mean_downtime_min": round(float(sub["total_downtime_min"].mean()), 4),
            "mean_tests": round(float(sub["n_tests"].mean()), 4),
            "accuracy": round(float(sub["is_correct"].mean()), 4),
            "resolved_rate": round(float(sub["resolved"].mean()), 4),
            "unresolved_rate": round(float((~sub["resolved"]).mean()), 4),
            "resolved_and_correct_rate": round(
                float((sub["resolved"] & sub["is_correct"]).mean()), 4
            ),
            "stop_reason_counts": stop_counts,
            "cases_requiring_tests": {
                "count_runs": int(len(needed)),
                "mean_total_cost_krw10k": round(float(needed["total_cost_krw10k"].mean()), 4)
                if not needed.empty
                else 0.0,
                "mean_tests": round(float(needed["n_tests"].mean()), 4)
                if not needed.empty
                else 0.0,
                "accuracy": round(float(needed["is_correct"].mean()), 4)
                if not needed.empty
                else 0.0,
                "unresolved_rate": round(float((~needed["resolved"]).mean()), 4)
                if not needed.empty
                else 0.0,
            },
        }

    savings: Dict[str, Optional[float]] = {}
    fab_cost = summaries["fabcheck"]["mean_total_cost_krw10k"]
    for strat in STRATEGIES:
        if strat == "fabcheck":
            continue
        ref = summaries[strat]["mean_total_cost_krw10k"]
        savings[f"vs_{strat}"] = round((ref - fab_cost) / ref * 100.0, 2) if ref > 0.0 else None
    return summaries, savings


def _compute_paired_comparisons(
    runs_df: pd.DataFrame,
    n_bootstrap: int,
    seed: int,
) -> Dict[str, Any]:
    """동일 `(case_id, repeat_id)`에서 기준 전략 대비 FabCheck의 대응 차이와 95% 신뢰구간을 계산한다."""
    fab = runs_df[runs_df["strategy"] == "fabcheck"].set_index(["case_id", "repeat_id"])
    paired_out: Dict[str, Any] = {}

    for idx, base_strat in enumerate(("random", "min_cost", "max_ig")):
        base = runs_df[runs_df["strategy"] == base_strat].set_index(["case_id", "repeat_id"])
        joined = fab.merge(
            base, left_index=True, right_index=True, suffixes=("_fab", "_base"), how="inner"
        )

        # 양수(+) = FabCheck가 기준 전략보다 비용이 저렴함
        cost_diff = (joined["total_cost_krw10k_base"] - joined["total_cost_krw10k_fab"]).to_numpy(
            dtype=float
        )
        # 양수(+) = FabCheck 정확도가 기준 전략보다 높음 (%p 변환 전 비율)
        acc_diff_pp = (
            joined["is_correct_fab"].astype(float) - joined["is_correct_base"].astype(float)
        ).to_numpy(dtype=float) * 100.0
        clusters = joined["run_group_id_fab"].to_numpy(dtype=str)

        tol = 1e-6
        win_rate = float(np.mean(cost_diff > tol))
        tie_rate = float(np.mean(np.abs(cost_diff) <= tol))
        lose_rate = float(np.mean(cost_diff < -tol))

        # 둘 중 하나라도 1회 이상 검사를 수행한 비자명 사례 부분 집계
        active_mask = (joined["n_tests_fab"] > 0) | (joined["n_tests_base"] > 0)
        act_diff = cost_diff[active_mask.to_numpy(dtype=bool)]
        act_clusters = clusters[active_mask.to_numpy(dtype=bool)]

        paired_out[f"vs_{base_strat}"] = {
            "n_paired_runs": int(len(joined)),
            "cost_saving_krw10k_all": {
                **_cluster_bootstrap_ci(
                    clusters, cost_diff, n_bootstrap=n_bootstrap, seed=seed + idx * 17
                ),
                "median": round(float(np.median(cost_diff)), 4),
            },
            "accuracy_diff_pp_all": _cluster_bootstrap_ci(
                clusters, acc_diff_pp, n_bootstrap=n_bootstrap, seed=seed + idx * 17 + 1
            ),
            "cost_outcome_rates_all": {
                "fabcheck_cheaper_rate": round(win_rate, 4),
                "tie_rate": round(tie_rate, 4),
                "fabcheck_costlier_rate": round(lose_rate, 4),
            },
            "active_test_runs": {
                "count_runs": int(len(act_diff)),
                "cost_saving_krw10k": _cluster_bootstrap_ci(
                    act_clusters, act_diff, n_bootstrap=n_bootstrap, seed=seed + idx * 17 + 2
                ),
                "fabcheck_cheaper_rate": round(float(np.mean(act_diff > tol)), 4)
                if len(act_diff) > 0
                else 0.0,
                "tie_rate": round(float(np.mean(np.abs(act_diff) <= tol)), 4)
                if len(act_diff) > 0
                else 0.0,
                "fabcheck_costlier_rate": round(float(np.mean(act_diff < -tol)), 4)
                if len(act_diff) > 0
                else 0.0,
            },
        }
    return paired_out


def _compute_scenario_breakdown(runs_df: pd.DataFrame) -> Dict[str, Any]:
    by_scenario: Dict[str, Any] = {}
    for sc in NINE_SCENARIOS:
        sc_sub = runs_df[runs_df["true_scenario"] == sc]
        strat_map: Dict[str, Any] = {}
        for strat in STRATEGIES:
            s_sub = sc_sub[sc_sub["strategy"] == strat]
            strat_map[strat] = {
                "n_runs": int(len(s_sub)),
                "mean_total_cost_krw10k": round(float(s_sub["total_cost_krw10k"].mean()), 4)
                if not s_sub.empty
                else 0.0,
                "mean_tests": round(float(s_sub["n_tests"].mean()), 4)
                if not s_sub.empty
                else 0.0,
                "accuracy": round(float(s_sub["is_correct"].mean()), 4)
                if not s_sub.empty
                else 0.0,
                "unresolved_rate": round(float((~s_sub["resolved"]).mean()), 4)
                if not s_sub.empty
                else 0.0,
            }
        by_scenario[sc] = strat_map

    by_complexity: Dict[str, Any] = {}
    for label, is_comp in (("single_or_normal", False), ("compound", True)):
        c_sub = runs_df[runs_df["is_compound"] == is_comp]
        strat_map = {}
        for strat in STRATEGIES:
            s_sub = c_sub[c_sub["strategy"] == strat]
            strat_map[strat] = {
                "n_runs": int(len(s_sub)),
                "mean_total_cost_krw10k": round(float(s_sub["total_cost_krw10k"].mean()), 4)
                if not s_sub.empty
                else 0.0,
                "mean_tests": round(float(s_sub["n_tests"].mean()), 4)
                if not s_sub.empty
                else 0.0,
                "accuracy": round(float(s_sub["is_correct"].mean()), 4)
                if not s_sub.empty
                else 0.0,
                "unresolved_rate": round(float((~s_sub["resolved"]).mean()), 4)
                if not s_sub.empty
                else 0.0,
            }
        by_complexity[label] = strat_map

    return {"by_scenario": by_scenario, "by_complexity": by_complexity}


def _extract_failure_and_adverse_cases(runs_df: pd.DataFrame) -> Dict[str, Any]:
    """FabCheck의 오답, 미해결, 타 전략 대비 비용 불리 사례를 누락 없이 추출한다."""
    fab = runs_df[runs_df["strategy"] == "fabcheck"].copy()

    # 1) 오답 사례 전량
    wrong_df = fab[~fab["is_correct"]].sort_values(
        by=["n_tests", "total_cost_krw10k", "case_id", "repeat_id"],
        ascending=[False, False, True, True],
    )
    reason_counts: Dict[str, int] = {}
    incorrect_records: List[Dict[str, Any]] = []
    for rec in wrong_df.to_dict(orient="records"):
        reason = _classify_incorrect_reason(rec)
        reason_counts[reason] = reason_counts.get(reason, 0) + 1
        incorrect_records.append(
            {
                "case_id": rec["case_id"],
                "repeat_id": int(rec["repeat_id"]),
                "true_scenario": rec["true_scenario"],
                "initial_top_scenario": rec["initial_top_scenario"],
                "initial_top_prob": float(rec["initial_top_prob"]),
                "predicted_scenario": rec["predicted_scenario"],
                "top_probability": float(rec["top_probability"]),
                "resolved": bool(rec["resolved"]),
                "stop_reason": rec["stop_reason"],
                "n_tests": int(rec["n_tests"]),
                "n_holds": int(rec["n_holds"]),
                "total_cost_krw10k": float(rec["total_cost_krw10k"]),
                "test_sequence": rec["test_sequence"],
                "failure_category": reason,
            }
        )

    # 2) 미해결 사례 전량
    unres_df = fab[~fab["resolved"]].sort_values(
        by=["total_cost_krw10k", "case_id", "repeat_id"], ascending=[False, True, True]
    )
    unresolved_records: List[Dict[str, Any]] = [
        {
            "case_id": rec["case_id"],
            "repeat_id": int(rec["repeat_id"]),
            "true_scenario": rec["true_scenario"],
            "predicted_scenario": rec["predicted_scenario"],
            "is_correct": bool(rec["is_correct"]),
            "top_probability": float(rec["top_probability"]),
            "stop_reason": rec["stop_reason"],
            "n_tests": int(rec["n_tests"]),
            "n_holds": int(rec["n_holds"]),
            "total_cost_krw10k": float(rec["total_cost_krw10k"]),
            "test_sequence": rec["test_sequence"],
        }
        for rec in unres_df.to_dict(orient="records")
    ]

    # 3) 타 전략 대비 FabCheck가 비용이 더 비쌌던 불리 사례 (greedy 1-step 한계 투명 보고)
    fab_idx = fab.set_index(["case_id", "repeat_id"])
    adverse_by_baseline: Dict[str, Any] = {}
    for base_strat in ("random", "min_cost", "max_ig"):
        base_idx = runs_df[runs_df["strategy"] == base_strat].set_index(["case_id", "repeat_id"])
        joined = fab_idx.merge(
            base_idx, left_index=True, right_index=True, suffixes=("_fab", "_base"), how="inner"
        )
        joined["excess_cost_krw10k"] = (
            joined["total_cost_krw10k_fab"] - joined["total_cost_krw10k_base"]
        )
        worse = joined[joined["excess_cost_krw10k"] > 1e-6].sort_values(
            by=["excess_cost_krw10k", "total_cost_krw10k_fab"], ascending=[False, False]
        )
        top_records: List[Dict[str, Any]] = []
        for (cid, rep), r in worse.head(15).iterrows():
            top_records.append(
                {
                    "case_id": str(cid),
                    "repeat_id": int(rep),
                    "true_scenario": str(r["true_scenario_fab"]),
                    "fabcheck_cost_krw10k": float(r["total_cost_krw10k_fab"]),
                    "baseline_cost_krw10k": float(r["total_cost_krw10k_base"]),
                    "excess_cost_krw10k": round(float(r["excess_cost_krw10k"]), 4),
                    "fabcheck_correct": bool(r["is_correct_fab"]),
                    "baseline_correct": bool(r["is_correct_base"]),
                    "fabcheck_sequence": str(r["test_sequence_fab"]),
                    "baseline_sequence": str(r["test_sequence_base"]),
                }
            )
        adverse_by_baseline[f"vs_{base_strat}"] = {
            "count_costlier_runs": int(len(worse)),
            "unique_cases": int(len({str(cid) for cid, _ in worse.index})),
            "max_excess_cost_krw10k": round(float(worse["excess_cost_krw10k"].max()), 4)
            if not worse.empty
            else 0.0,
            "top_adverse_cases": top_records,
        }

    return {
        "incorrect_summary": {
            "count_runs": len(incorrect_records),
            "unique_cases": len({r["case_id"] for r in incorrect_records}),
            "by_category": reason_counts,
        },
        "incorrect_cases": incorrect_records,
        "unresolved_summary": {
            "count_runs": len(unresolved_records),
            "unique_cases": len({r["case_id"] for r in unresolved_records}),
        },
        "unresolved_cases": unresolved_records,
        "adverse_cost_cases": adverse_by_baseline,
    }


def _run_sensitivity_sweeps(
    prob_df: pd.DataFrame,
    outcomes_df: pd.DataFrame,
    truth_df: pd.DataFrame,
    catalog: Mapping[str, Any],
    likelihood: Mapping[str, Mapping[str, Tuple[float, float]]],
    split: str,
    repeat_ids: Sequence[int],
    seed: int,
    downtime_rates: Sequence[float],
    confidence_thresholds: Sequence[float],
    default_downtime_rate: float,
    default_threshold: float,
) -> Dict[str, Any]:
    by_rate: List[Dict[str, Any]] = []
    rate_reversals: List[Dict[str, Any]] = []
    for r in downtime_rates:
        res = evaluate_strategies_on_split(
            prob_df=prob_df,
            outcomes_df=outcomes_df,
            truth_df=truth_df,
            catalog=catalog,
            likelihood=likelihood,
            split=split,
            config=StoppingConfig(
                confidence_threshold=default_threshold,
                max_tests=5,
                downtime_rate_krw10k_per_min=float(r),
            ),
            repeat_ids=repeat_ids,
            seed=seed,
        )
        costs = {s: res["strategies"][s]["mean_total_cost_krw10k"] for s in STRATEGIES}
        best_cost_strat = min(STRATEGIES, key=lambda s: costs[s])
        if best_cost_strat != "fabcheck":
            rate_reversals.append(
                {
                    "downtime_rate_krw10k_per_min": float(r),
                    "cheapest_strategy": best_cost_strat,
                    "cheapest_cost": costs[best_cost_strat],
                    "fabcheck_cost": costs["fabcheck"],
                }
            )
        by_rate.append(
            {
                "downtime_rate_krw10k_per_min": float(r),
                "mean_total_cost_krw10k": costs,
                "accuracy": {s: res["strategies"][s]["accuracy"] for s in STRATEGIES},
                "fabcheck_cost_savings_pct": res["fabcheck_cost_savings_pct"],
            }
        )

    by_threshold: List[Dict[str, Any]] = []
    threshold_reversals: List[Dict[str, Any]] = []
    for thr in confidence_thresholds:
        res = evaluate_strategies_on_split(
            prob_df=prob_df,
            outcomes_df=outcomes_df,
            truth_df=truth_df,
            catalog=catalog,
            likelihood=likelihood,
            split=split,
            config=StoppingConfig(
                confidence_threshold=float(thr),
                max_tests=5,
                downtime_rate_krw10k_per_min=default_downtime_rate,
            ),
            repeat_ids=repeat_ids,
            seed=seed,
        )
        costs = {s: res["strategies"][s]["mean_total_cost_krw10k"] for s in STRATEGIES}
        best_cost_strat = min(STRATEGIES, key=lambda s: costs[s])
        if best_cost_strat != "fabcheck":
            threshold_reversals.append(
                {
                    "confidence_threshold": float(thr),
                    "cheapest_strategy": best_cost_strat,
                    "cheapest_cost": costs[best_cost_strat],
                    "fabcheck_cost": costs["fabcheck"],
                }
            )
        by_threshold.append(
            {
                "confidence_threshold": float(thr),
                "mean_total_cost_krw10k": costs,
                "accuracy": {s: res["strategies"][s]["accuracy"] for s in STRATEGIES},
                "unresolved_rate": {s: res["strategies"][s]["unresolved_rate"] for s in STRATEGIES},
                "fabcheck_cost_savings_pct": res["fabcheck_cost_savings_pct"],
            }
        )

    return {
        "by_downtime_rate": by_rate,
        "downtime_rate_reversals": rate_reversals,
        "by_confidence_threshold": by_threshold,
        "threshold_reversals": threshold_reversals,
    }


def _evaluate_acceptance_criteria(
    summaries: Mapping[str, Any],
    savings_pct: Mapping[str, Optional[float]],
) -> Dict[str, Any]:
    acc_drop_pp = round(
        (summaries["max_ig"]["accuracy"] - summaries["fabcheck"]["accuracy"]) * 100.0, 4
    )
    sav_rand = savings_pct.get("vs_random")
    sav_max_ig = savings_pct.get("vs_max_ig")

    checks = {
        "accuracy_drop_within_limit": acc_drop_pp
        <= PRE_REGISTERED_CRITERIA["max_accuracy_drop_vs_max_ig_pp"],
        "cost_savings_vs_random_met": (sav_rand is not None)
        and (sav_rand >= PRE_REGISTERED_CRITERIA["min_cost_savings_vs_random_pct"]),
        "cost_savings_vs_max_ig_met": (sav_max_ig is not None)
        and (sav_max_ig >= PRE_REGISTERED_CRITERIA["min_cost_savings_vs_max_ig_pct"]),
    }
    return {
        "criteria": PRE_REGISTERED_CRITERIA,
        "observed": {
            "accuracy_drop_vs_max_ig_pp": acc_drop_pp,
            "cost_savings_vs_random_pct": sav_rand,
            "cost_savings_vs_max_ig_pct": sav_max_ig,
        },
        "checks": checks,
        "all_passed": all(checks.values()),
    }


def render_markdown_report(report: Mapping[str, Any]) -> str:
    """발표·검토 문서에 바로 활용할 수 있는 6단계 Markdown 리포트를 생성한다."""
    split = report["split"]
    mode_tag = "최종 공식 평가 (1회 실행)" if split == "test" else "검증 분할 드라이런 (test 잠금 유지)"
    summaries = report["strategies"]
    savings = report["fabcheck_cost_savings_pct"]
    paired = report["paired_comparisons"]
    acc_eval = report["acceptance_evaluation"]
    failures = report["failure_and_adverse_analysis"]
    sens = report["sensitivity"]

    lines: List[str] = [
        f"# FabCheck 6단계 시뮬레이션 및 심층 성능 검증 리포트 (`{split}`)",
        "",
        f"> **구분**: {mode_tag} | **모델**: `{report['model_key']}` | **사례 수**: `{report['n_cases']}건` × `{len(report['repeat_ids'])}회 반복` (`{report['n_total_runs']} runs`)",
        "> **적용 한계**: 본 결과는 v2 교육용 합성 데이터 및 시뮬레이션 가정(우도표·단가표·종료 기준)에서 산출된 실험 결과이며, 실제 반도체 생산라인의 장비 성능이나 비용 절감 실적이 아닙니다.",
        "",
        "## 1. 사전 등록 기준 충족 여부",
        "",
        "| 검증 기준 | 사전 목표 | 실측 결과 | 판정 |",
        "| :--- | :---: | :---: | :---: |",
        f"| 최대 IG 대비 정확도 저하폭 | <= {PRE_REGISTERED_CRITERIA['max_accuracy_drop_vs_max_ig_pp']:.1f}%p | {acc_eval['observed']['accuracy_drop_vs_max_ig_pp']:+.2f}%p | {'PASS' if acc_eval['checks']['accuracy_drop_within_limit'] else 'FAIL'} |",
        f"| 무작위(A) 대비 비용 절감률 | >= {PRE_REGISTERED_CRITERIA['min_cost_savings_vs_random_pct']:.1f}% | {acc_eval['observed']['cost_savings_vs_random_pct']:.2f}% | {'PASS' if acc_eval['checks']['cost_savings_vs_random_met'] else 'FAIL'} |",
        f"| 최대 IG(C) 대비 비용 절감률 | >= {PRE_REGISTERED_CRITERIA['min_cost_savings_vs_max_ig_pct']:.1f}% | {acc_eval['observed']['cost_savings_vs_max_ig_pct']:.2f}% | {'PASS' if acc_eval['checks']['cost_savings_vs_max_ig_met'] else 'FAIL'} |",
        "",
        "## 2. 4대 전략 종합 비교표 (미해결 사례 포함 전량 집계)",
        "",
        "| 전략 | 평균 총비용 (만 원) | 직접비 (만 원) | 정지손실 (만 원) | 평균 검사 (회) | 소요/정지 (분) | 정확도 (%) | 미해결률 (%) | FabCheck 대비 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for strat in STRATEGIES:
        s = summaries[strat]
        sav_txt = "기준(D)" if strat == "fabcheck" else f"D가 {savings[f'vs_{strat}']:.2f}% 절감"
        lines.append(
            f"| {STRATEGY_LABELS[strat]} | {s['mean_total_cost_krw10k']:.2f} | "
            f"{s['mean_direct_fee_krw10k']:.2f} | {s['mean_downtime_loss_krw10k']:.2f} | "
            f"{s['mean_tests']:.4f} | {s['mean_duration_min']:.2f} / {s['mean_downtime_min']:.2f} | "
            f"{s['accuracy'] * 100:.2f}% | {s['unresolved_rate'] * 100:.2f}% | {sav_txt} |"
        )

    lines.extend(
        [
            "",
            "## 3. 사례별 대응 차이(Paired Difference) 및 95% 신뢰구간 (`run_group_id` 클러스터 부트스트랩)",
            "",
            "| 비교 대상 | 평균 비용 절감액 (만 원) | 95% CI (만 원) | 정확도 차이 (%p, 95% CI) | 전체 승/무/패 (%) | 검사 발생 건 승/무/패 (%) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for base in ("random", "min_cost", "max_ig"):
        p = paired[f"vs_{base}"]
        cs = p["cost_saving_krw10k_all"]
        ad = p["accuracy_diff_pp_all"]
        r_all = p["cost_outcome_rates_all"]
        r_act = p["active_test_runs"]
        lines.append(
            f"| {STRATEGY_LABELS[base]} 대비 | +{cs['mean']:.2f} | [{cs['ci95_low']:.2f}, {cs['ci95_high']:.2f}] | "
            f"{ad['mean']:+.2f} [{ad['ci95_low']:+.2f}, {ad['ci95_high']:+.2f}] | "
            f"{r_all['fabcheck_cheaper_rate'] * 100:.1f} / {r_all['tie_rate'] * 100:.1f} / {r_all['fabcheck_costlier_rate'] * 100:.1f} | "
            f"{r_act['fabcheck_cheaper_rate'] * 100:.1f} / {r_act['tie_rate'] * 100:.1f} / {r_act['fabcheck_costlier_rate'] * 100:.1f} ({r_act['count_runs']}건) |"
        )

    lines.extend(
        [
            "",
            "## 4. 9개 시나리오별 세부 성능 (비용 / 정확도)",
            "",
            "| 시나리오 | A 무작위 | B 최저비용 | C 최대IG | D FabCheck |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
    )
    for sc in NINE_SCENARIOS:
        sc_m = report["scenario_breakdown"]["by_scenario"][sc]
        row_cells = [
            f"{sc_m[s]['mean_total_cost_krw10k']:.2f}만 원 / {sc_m[s]['accuracy'] * 100:.1f}%"
            for s in STRATEGIES
        ]
        lines.append(f"| `{sc}` | " + " | ".join(row_cells) + " |")

    lines.extend(
        [
            "",
            "## 5. 민감도 분석 (정지 손실 단가 `r` 및 종료 기준 `theta`)",
            "",
            "### 5.1 분당 정지 손실(`r`) 변동",
            "",
            "| r (만 원/분) | A 무작위 | B 최저비용 | C 최대IG | D FabCheck | D 절감률 (vs A / vs B / vs C) |",
            "| :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for pt in sens["by_downtime_rate"]:
        c = pt["mean_total_cost_krw10k"]
        sv = pt["fabcheck_cost_savings_pct"]
        lines.append(
            f"| {pt['downtime_rate_krw10k_per_min']:g} | {c['random']:.2f} | {c['min_cost']:.2f} | "
            f"{c['max_ig']:.2f} | {c['fabcheck']:.2f} | "
            f"{sv['vs_random']:.1f}% / {sv['vs_min_cost']:.1f}% / {sv['vs_max_ig']:.1f}% |"
        )

    lines.extend(
        [
            "",
            "### 5.2 종료 신뢰도(`theta`) 변동",
            "",
            "| theta | A 무작위 | B 최저비용 | C 최대IG | D FabCheck | D 정확도 / 미해결률 |",
            "| :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for pt in sens["by_confidence_threshold"]:
        c = pt["mean_total_cost_krw10k"]
        lines.append(
            f"| {pt['confidence_threshold']:.2f} | {c['random']:.2f} | {c['min_cost']:.2f} | "
            f"{c['max_ig']:.2f} | {c['fabcheck']:.2f} | "
            f"{pt['accuracy']['fabcheck'] * 100:.2f}% / {pt['unresolved_rate']['fabcheck'] * 100:.2f}% |"
        )

    inc_sum = failures["incorrect_summary"]
    unr_sum = failures["unresolved_summary"]
    lines.extend(
        [
            "",
            "## 6. 실패·미해결·불리 사례 심층 분석 (투명 보고)",
            "",
            f"- **FabCheck 오답 건수**: `{inc_sum['count_runs']} runs` (고유 사례 `{inc_sum['unique_cases']}건`) — 유형 분포: `{inc_sum['by_category']}`",
            f"- **FabCheck 미해결(`UNRESOLVED`) 건수**: `{unr_sum['count_runs']} runs` (고유 사례 `{unr_sum['unique_cases']}건`)",
            f"- **타 전략 대비 FabCheck가 더 비쌌던 건수**: vs 무작위 `{failures['adverse_cost_cases']['vs_random']['count_costlier_runs']} runs`, vs 최저비용 `{failures['adverse_cost_cases']['vs_min_cost']['count_costlier_runs']} runs`, vs 최대IG `{failures['adverse_cost_cases']['vs_max_ig']['count_costlier_runs']} runs`",
            f"- **민감도 순위 역전 구간**: 정지단가 `{len(sens['downtime_rate_reversals'])}건`, 신뢰도 `{len(sens['threshold_reversals'])}건`",
            "",
            "### 6.1 FabCheck 오답 사례 (상위 10건)",
            "",
            "| case_id | repeat | 정답 | 예측 | 초기확률 | 검사수 | 총비용 | 유형 | 검사 경로 |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- |",
        ]
    )
    if not failures["incorrect_cases"]:
        lines.append("| — | — | 오답 없음 | — | — | — | — | — | — |")
    else:
        for rec in failures["incorrect_cases"][:10]:
            lines.append(
                f"| `{rec['case_id']}` | {rec['repeat_id']} | `{rec['true_scenario']}` | "
                f"`{rec['predicted_scenario']}` | {rec['initial_top_prob']:.3f} | {rec['n_tests']} | "
                f"{rec['total_cost_krw10k']:.1f} | `{rec['failure_category']}` | `{rec['test_sequence'] or '(0회 즉시종료)'}` |"
            )

    lines.extend(
        [
            "",
            "### 6.2 최저비용(B) 또는 최대IG(C) 대비 FabCheck가 불리했던 비용 초과 사례 (상위 10건)",
            "",
            "| 비교 전략 | case_id | repeat | 정답 | FabCheck 비용 | 기준 비용 | 초과액 | FabCheck 경로 | 기준 경로 |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- |",
        ]
    )
    adverse_rows: List[Tuple[str, Dict[str, Any]]] = []
    for base in ("min_cost", "max_ig"):
        for r in failures["adverse_cost_cases"][f"vs_{base}"]["top_adverse_cases"]:
            adverse_rows.append((STRATEGY_LABELS[base], r))
    adverse_rows.sort(key=lambda x: x[1]["excess_cost_krw10k"], reverse=True)
    if not adverse_rows:
        lines.append("| — | — | — | 불리 사례 없음 | — | — | — | — | — |")
    else:
        for b_label, rec in adverse_rows[:10]:
            lines.append(
                f"| {b_label} | `{rec['case_id']}` | {rec['repeat_id']} | `{rec['true_scenario']}` | "
                f"{rec['fabcheck_cost_krw10k']:.1f} | {rec['baseline_cost_krw10k']:.1f} | "
                f"+{rec['excess_cost_krw10k']:.1f} | `{rec['fabcheck_sequence']}` | `{rec['baseline_sequence']}` |"
            )

    lines.append("")
    return "\n".join(lines)


def run_stage6_benchmark(
    data_dir: Path,
    split: str = "val",
    confirm_final_test: bool = False,
    model_key: str = "direct_nine_scenario",
    confidence_threshold: float = 0.90,
    downtime_rate: float = 1.0,
    max_tests: int = 5,
    seed: int = 20260402,
    n_bootstrap: int = 1000,
    downtime_rates: Sequence[float] = (0.5, 1.0, 2.0, 3.0, 5.0),
    confidence_thresholds: Sequence[float] = (0.85, 0.90, 0.95),
    write_outputs: bool = True,
) -> Dict[str, Any]:
    """6단계 심층 벤치마크 및 실패 사례 분석을 수행하고 선택적으로 JSON/CSV/MD를 저장한다."""
    _guard_test_split(split=split, confirm_final_test=confirm_final_test)

    prob_filename = (
        "initial_probabilities_v2_nine_scenario.csv"
        if model_key == "direct_nine_scenario"
        else "initial_probabilities_v2_multilabel_converted9.csv"
    )
    prob_df = pd.read_csv(data_dir / prob_filename)
    outcomes_df = pd.read_csv(data_dir / "test_outcomes.csv")
    truth_df = pd.read_csv(data_dir / "truth.csv")
    cases_df = pd.read_csv(data_dir / "cases.csv")
    catalog = load_test_catalog(data_dir / "test_catalog.csv")
    likelihood = load_likelihood_matrix(data_dir / "likelihood.csv", scenarios=NINE_SCENARIOS)

    repeat_ids = tuple(sorted(int(r) for r in outcomes_df["repeat_id"].unique()))
    cfg = StoppingConfig(
        confidence_threshold=confidence_threshold,
        max_tests=max_tests,
        downtime_rate_krw10k_per_min=downtime_rate,
    )

    runs_df = _collect_detailed_runs(
        prob_df=prob_df,
        outcomes_df=outcomes_df,
        truth_df=truth_df,
        cases_df=cases_df,
        catalog=catalog,
        likelihood=likelihood,
        split=split,
        cfg=cfg,
        repeat_ids=repeat_ids,
        seed=seed,
    )

    summaries, savings_pct = _summarize_strategies(runs_df)
    paired = _compute_paired_comparisons(runs_df, n_bootstrap=n_bootstrap, seed=seed)
    scenario_breakdown = _compute_scenario_breakdown(runs_df)
    failure_and_adverse = _extract_failure_and_adverse_cases(runs_df)
    sensitivity = _run_sensitivity_sweeps(
        prob_df=prob_df,
        outcomes_df=outcomes_df,
        truth_df=truth_df,
        catalog=catalog,
        likelihood=likelihood,
        split=split,
        repeat_ids=repeat_ids,
        seed=seed,
        downtime_rates=downtime_rates,
        confidence_thresholds=confidence_thresholds,
        default_downtime_rate=downtime_rate,
        default_threshold=confidence_threshold,
    )
    acceptance = _evaluate_acceptance_criteria(summaries, savings_pct)

    report: Dict[str, Any] = {
        "split": split,
        "test_evaluated": bool(split == "test"),
        "model_key": model_key,
        "n_cases": int(runs_df["case_id"].nunique()),
        "repeat_ids": list(repeat_ids),
        "n_total_runs": int(len(runs_df[runs_df["strategy"] == "fabcheck"])),
        "config": {
            "confidence_threshold": confidence_threshold,
            "max_tests": max_tests,
            "downtime_rate_krw10k_per_min": downtime_rate,
            "seed": seed,
            "n_bootstrap": n_bootstrap,
        },
        "strategies": summaries,
        "fabcheck_cost_savings_pct": savings_pct,
        "paired_comparisons": paired,
        "scenario_breakdown": scenario_breakdown,
        "sensitivity": sensitivity,
        "failure_and_adverse_analysis": failure_and_adverse,
        "acceptance_evaluation": acceptance,
    }

    if write_outputs:
        json_path = data_dir / f"stage6_benchmark_{split}.json"
        csv_path = data_dir / f"stage6_case_results_{split}.csv"
        md_path = data_dir / f"stage6_report_{split}.md"

        json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        runs_df.to_csv(csv_path, index=False, encoding="utf-8")
        md_path.write_text(render_markdown_report(report), encoding="utf-8")
        report["output_files"] = {
            "json": str(json_path),
            "csv": str(csv_path),
            "markdown": str(md_path),
        }

    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="FabCheck 6단계 시뮬레이션·대응차이·실패사례 분석 리포트 생성"
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=REPO_ROOT / "data" / "generated" / "v2",
        help="v2 데이터 및 모델 산출물 폴더 경로",
    )
    parser.add_argument(
        "--split",
        choices=("val", "test"),
        default="val",
        help="평가 분할 (기본: val 드라이런, 최종 평가는 --split test --confirm-final-test 필요)",
    )
    parser.add_argument(
        "--confirm-final-test",
        action="store_true",
        help="최종 1회 test(360건) 평가 잠금 해제 확인 플래그",
    )
    parser.add_argument(
        "--model-key",
        choices=("direct_nine_scenario", "multilabel_converted9"),
        default="direct_nine_scenario",
        help="평가할 9-시나리오 초기 확률 모델 키",
    )
    parser.add_argument("--confidence-threshold", type=float, default=0.90)
    parser.add_argument("--downtime-rate", type=float, default=1.0)
    parser.add_argument("--max-tests", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20260402)
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = run_stage6_benchmark(
        data_dir=args.data_dir,
        split=args.split,
        confirm_final_test=args.confirm_final_test,
        model_key=args.model_key,
        confidence_threshold=args.confidence_threshold,
        downtime_rate=args.downtime_rate,
        max_tests=args.max_tests,
        seed=args.seed,
        n_bootstrap=args.n_bootstrap,
        write_outputs=True,
    )
    fab = report["strategies"]["fabcheck"]
    sav = report["fabcheck_cost_savings_pct"]
    inc = report["failure_and_adverse_analysis"]["incorrect_summary"]
    unr = report["failure_and_adverse_analysis"]["unresolved_summary"]
    print(f"[Stage 6 Benchmark 완료] split={report['split']} cases={report['n_cases']} runs={report['n_total_runs']}")
    print(
        f"  FabCheck: mean_cost={fab['mean_total_cost_krw10k']:.2f}만 원, "
        f"acc={fab['accuracy'] * 100:.2f}%, unresolved={fab['unresolved_rate'] * 100:.2f}%"
    )
    print(
        f"  절감률: vs_random={sav['vs_random']:.2f}%, "
        f"vs_min_cost={sav['vs_min_cost']:.2f}%, vs_max_ig={sav['vs_max_ig']:.2f}%"
    )
    print(
        f"  실패/미해결: incorrect={inc['count_runs']} runs ({inc['by_category']}), "
        f"unresolved={unr['count_runs']} runs"
    )
    print(f"  리포트: {report['output_files']['markdown']}")


if __name__ == "__main__":
    main()
