"""FabCheck 4단계: 비용 대비 기대 정보이득(IG_j / C_j) 기반 순차 검사 추천 및 베이즈 갱신 엔진.

README_FabCheck.md 05절 및 docs/5-spec/01-process.md 5~6절의 핵심 알고리즘을
공식 9개 시나리오(C00~C05, M01~M03)와 Noisy-OR 우도표(likelihood.csv) 위에서 구현한다.

핵심 원칙:
- 직접비(fee_krw10k)와 정지 손실(downtime_rate * downtime_min)을 분리 집계한다.
- 총 소요 시간(duration_min)과 실제 장비 정지 시간(downtime_min)을 분리 집계한다.
- HOLD 판정 시 원인 확률을 유지하고 실제 비용·시간만 누적한 뒤 잔여 후보에서 제외한다.
- 관찰 확률 q_j(y) = 0인 모순 입력 시 자동 갱신을 중단하고 오류 상태를 반환한다.
- 전략 A(무작위)·B(최저 비용)·C(최대 정보이득)·D(FabCheck, IG_j/C_j)를
  동일 사례·잠재 검사 결과·비용·종료 조건에서 비교하며, 미해결·불리한 사례도 모두 집계한다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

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
VALID_OUTCOMES = frozenset({"NORMAL", "ABNORMAL", "HOLD"})
VALID_STRATEGIES = frozenset({"random", "min_cost", "max_ig", "fabcheck"})


@dataclass(frozen=True)
class TestSpec:
    """추가 검사 1종의 직접비·총 소요 시간·실제 장비 정지 시간 명세."""

    test_id: str
    target_cause_id: str
    test_name: str
    fee_krw10k: float
    duration_min: float
    downtime_min: float

    def downtime_loss_krw10k(self, downtime_rate_krw10k_per_min: float = 1.0) -> float:
        return float(downtime_rate_krw10k_per_min) * self.downtime_min

    def total_cost_krw10k(self, downtime_rate_krw10k_per_min: float = 1.0) -> float:
        return self.fee_krw10k + self.downtime_loss_krw10k(downtime_rate_krw10k_per_min)


@dataclass(frozen=True)
class StoppingConfig:
    """순차 검사 종료 조건 설정."""

    confidence_threshold: float = 0.90
    max_tests: int = 5
    downtime_rate_krw10k_per_min: float = 1.0
    max_budget_krw10k: Optional[float] = None
    max_time_min: Optional[float] = None


@dataclass(frozen=True)
class RecommendationItem:
    """단일 검사 후보의 추천 점수·기대 정보이득·비용 분해 결과."""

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


@dataclass(frozen=True)
class UpdateResult:
    """검사 결과 입력 후 베이즈 사후 확률 갱신 결과."""

    status: str  # "UPDATED" | "HELD" | "LIKELIHOOD_ZERO_ERROR"
    posterior: Dict[str, float]
    entropy_before_bits: float
    entropy_after_bits: float
    observed_prob: float
    message: str


@dataclass
class StepRecord:
    """순차 검사 1단계 실행 기록."""

    step: int
    test_id: str
    outcome: str
    expected_ig_bits: float
    score_bits_per_krw10k: float
    direct_fee_krw10k: float
    downtime_loss_krw10k: float
    total_cost_krw10k: float
    duration_min: float
    downtime_min: float
    entropy_before_bits: float
    entropy_after_bits: float
    top_scenario_after: str
    top_prob_after: float
    update_status: str


@dataclass
class CaseSimulationResult:
    """단일 사례에 대한 순차 검사 시뮬레이션 결과."""

    case_id: str
    strategy: str
    repeat_id: int
    resolved: bool
    stop_reason: str
    predicted_scenario: str
    top_probability: float
    initial_entropy_bits: float
    final_entropy_bits: float
    n_tests: int
    n_holds: int
    direct_fee_krw10k: float
    downtime_loss_krw10k: float
    total_cost_krw10k: float
    total_duration_min: float
    total_downtime_min: float
    final_probs: Dict[str, float]
    history: List[StepRecord] = field(default_factory=list)
    true_scenario: Optional[str] = None
    is_correct: Optional[bool] = None


def validate_prob_dict(
    probs: Mapping[str, float],
    scenarios: Sequence[str] = NINE_SCENARIOS,
    tol: float = 1e-4,
) -> np.ndarray:
    """시나리오 확률 분포가 [0, 1] 범위와 합=1 공리를 만족하는지 검증하고 정규화 배열을 반환한다."""
    vec = np.array([float(probs[s]) for s in scenarios], dtype=float)
    if not np.all(np.isfinite(vec)):
        raise ValueError("확률 분포에 NaN 또는 무한대 값이 포함되어 있습니다.")
    if np.any(vec < -1e-9) or np.any(vec > 1.0 + 1e-9):
        raise ValueError(f"확률 값이 [0, 1] 범위를 벗어났습니다: min={vec.min()}, max={vec.max()}")
    s = float(np.sum(vec))
    if abs(s - 1.0) > tol:
        raise ValueError(f"확률 합이 1.0에서 허용 오차({tol})를 초과했습니다: sum={s:.6f}")
    vec = np.clip(vec, 0.0, 1.0)
    return vec / float(np.sum(vec))


def shannon_entropy_bits(p: np.ndarray) -> float:
    """확률 벡터의 섀넌 엔트로피 H(p) [bits]를 계산한다."""
    mask = p > 1e-15
    if not np.any(mask):
        return 0.0
    pm = p[mask]
    ent = float(-np.sum(pm * np.log2(pm)))
    return max(0.0, ent)


def load_test_catalog(path: Path) -> Dict[str, TestSpec]:
    """`test_catalog.csv`를 읽어 TestSpec 딕셔너리로 반환한다."""
    df = pd.read_csv(path)
    catalog: Dict[str, TestSpec] = {}
    for _, row in df.iterrows():
        tid = str(row["test_id"])
        catalog[tid] = TestSpec(
            test_id=tid,
            target_cause_id=str(row["target_cause_id"]),
            test_name=str(row["test_name"]),
            fee_krw10k=float(row["fee_krw10k"]),
            duration_min=float(row["duration_min"]),
            downtime_min=float(row["downtime_min"]),
        )
    return catalog


def load_likelihood_matrix(
    path: Path, scenarios: Sequence[str] = NINE_SCENARIOS
) -> Dict[str, Dict[str, Tuple[float, float]]]:
    """`likelihood.csv`를 읽어 `likelihood[test_id][scenario_id] = (p_normal, p_abnormal)` 형태로 반환한다."""
    df = pd.read_csv(path)
    key_col = "scenario_id" if "scenario_id" in df.columns else "cause_id"
    lik: Dict[str, Dict[str, Tuple[float, float]]] = {}
    for _, row in df.iterrows():
        sid = str(row[key_col])
        tid = str(row["test_id"])
        pn = float(row["p_normal"])
        pa = float(row["p_abnormal"])
        if not (0.0 <= pn <= 1.0 and 0.0 <= pa <= 1.0) or abs(pn + pa - 1.0) > 1e-5:
            raise ValueError(f"우도표 확률 공리 위반: ({sid}, {tid}) -> ({pn}, {pa})")
        lik.setdefault(tid, {})[sid] = (pn, pa)

    for tid, smap in lik.items():
        missing = [s for s in scenarios if s not in smap]
        if missing:
            raise ValueError(f"우도표 {tid}에 시나리오가 누락되었습니다: {missing}")
    return lik


def expected_information_gain(
    probs: Mapping[str, float],
    likelihood_for_test: Mapping[str, Tuple[float, float]],
    scenarios: Sequence[str] = NINE_SCENARIOS,
    hold_rate: float = 0.0,
) -> Tuple[float, float, float]:
    """특정 검사 j의 기대 정보이득 IG_j [bits]와 판독 가능 관찰 확률 (q_normal, q_abnormal)을 계산한다.

    HOLD 판정이 원인 시나리오와 독립이고 확률 hold_rate로 발생할 때,
    HOLD 시 사후 분포는 불변(IG_HOLD = 0)이므로 실제 기대 정보이득은
    IG_actual = (1 - hold_rate) * IG_readable 로 계산된다.
    기본값은 기존 호환성 유지를 위해 hold_rate = 0.0이며,
    모든 검사에 동일한 hold_rate가 적용되면 Greedy 추천 순위는 불변이다.
    """
    hr = float(hold_rate)
    if not np.isfinite(hr) or not (0.0 <= hr < 1.0):
        raise ValueError(f"hold_rate는 [0.0, 1.0) 범위의 유한 실수여야 합니다: {hold_rate}")

    p = validate_prob_dict(probs, scenarios=scenarios)
    h_before = shannon_entropy_bits(p)

    l_norm = np.array([likelihood_for_test[s][0] for s in scenarios], dtype=float)
    l_abn = np.array([likelihood_for_test[s][1] for s in scenarios], dtype=float)

    q_norm = float(np.sum(p * l_norm))
    q_abn = float(np.sum(p * l_abn))

    expected_h_after = 0.0
    if q_norm > 1e-15:
        p_post_norm = (p * l_norm) / q_norm
        expected_h_after += q_norm * shannon_entropy_bits(p_post_norm)
    if q_abn > 1e-15:
        p_post_abn = (p * l_abn) / q_abn
        expected_h_after += q_abn * shannon_entropy_bits(p_post_abn)

    ig_readable = max(0.0, h_before - expected_h_after)
    ig_actual = (1.0 - hr) * ig_readable
    return ig_actual, q_norm, q_abn


def bayesian_update(
    probs: Mapping[str, float],
    likelihood_for_test: Mapping[str, Tuple[float, float]],
    outcome: str,
    scenarios: Sequence[str] = NINE_SCENARIOS,
) -> UpdateResult:
    """검사 결과(`NORMAL`/`ABNORMAL`/`HOLD`)에 따라 9개 시나리오 확률을 베이즈 갱신한다."""
    if outcome not in VALID_OUTCOMES:
        raise ValueError(f"지원하지 않는 검사 결과입니다: {outcome}")

    p = validate_prob_dict(probs, scenarios=scenarios)
    h_before = shannon_entropy_bits(p)
    p_dict = {s: float(p[i]) for i, s in enumerate(scenarios)}

    if outcome == "HOLD":
        return UpdateResult(
            status="HELD",
            posterior=p_dict,
            entropy_before_bits=h_before,
            entropy_after_bits=h_before,
            observed_prob=1.0,
            message="HOLD 판정: 원인 확률을 유지하고 소요 비용·시간만 기록합니다.",
        )

    out_idx = 0 if outcome == "NORMAL" else 1
    l_vec = np.array([likelihood_for_test[s][out_idx] for s in scenarios], dtype=float)
    q_y = float(np.sum(p * l_vec))

    if q_y <= 1e-15:
        return UpdateResult(
            status="LIKELIHOOD_ZERO_ERROR",
            posterior=p_dict,
            entropy_before_bits=h_before,
            entropy_after_bits=h_before,
            observed_prob=0.0,
            message="모든 후보 시나리오에서 관찰 확률이 0입니다. 자동 갱신을 중단하고 입력과 가정을 검토하세요.",
        )

    post = (p * l_vec) / q_y
    post = post / float(np.sum(post))
    h_after = shannon_entropy_bits(post)
    post_dict = {s: float(post[i]) for i, s in enumerate(scenarios)}

    return UpdateResult(
        status="UPDATED",
        posterior=post_dict,
        entropy_before_bits=h_before,
        entropy_after_bits=h_after,
        observed_prob=q_y,
        message=f"{outcome} 반영 완료 (q_y={q_y:.4f}, H: {h_before:.4f} -> {h_after:.4f} bits)",
    )


def rank_candidate_tests(
    probs: Mapping[str, float],
    remaining_test_ids: Iterable[str],
    catalog: Mapping[str, TestSpec],
    likelihood: Mapping[str, Mapping[str, Tuple[float, float]]],
    downtime_rate_krw10k_per_min: float = 1.0,
    scenarios: Sequence[str] = NINE_SCENARIOS,
    hold_rate: float = 0.0,
) -> List[RecommendationItem]:
    """남은 검사 후보들에 대해 기대 정보이득과 비용 대비 점수(IG_j / C_j)를 계산하고 내림차순 정렬한다."""
    items: List[RecommendationItem] = []
    for tid in remaining_test_ids:
        spec = catalog[tid]
        dt_loss = spec.downtime_loss_krw10k(downtime_rate_krw10k_per_min)
        total_cost = spec.total_cost_krw10k(downtime_rate_krw10k_per_min)
        if total_cost <= 0.0:
            raise ValueError(f"검사 {tid}의 총비용은 양수여야 합니다: {total_cost}")
        ig, q_norm, q_abn = expected_information_gain(
            probs=probs,
            likelihood_for_test=likelihood[tid],
            scenarios=scenarios,
            hold_rate=hold_rate,
        )
        score = ig / total_cost
        items.append(
            RecommendationItem(
                test_id=tid,
                test_name=spec.test_name,
                expected_ig_bits=ig,
                direct_fee_krw10k=spec.fee_krw10k,
                downtime_loss_krw10k=dt_loss,
                total_cost_krw10k=total_cost,
                duration_min=spec.duration_min,
                downtime_min=spec.downtime_min,
                score_bits_per_krw10k=score,
                p_abnormal_pred=q_abn,
                p_normal_pred=q_norm,
            )
        )
    # 기본 정렬: 점수(IG/C) 내림차순 -> 비용 오름차순 -> test_id 오름차순 (결정론적 동점 처리)
    items.sort(key=lambda x: (-x.score_bits_per_krw10k, x.total_cost_krw10k, x.test_id))
    return items


def select_next_test(
    strategy: str,
    ranked_items: Sequence[RecommendationItem],
    rng: Optional[np.random.Generator] = None,
) -> RecommendationItem:
    """전략 A(random)·B(min_cost)·C(max_ig)·D(fabcheck)에 따라 다음 검사를 선택한다."""
    if strategy not in VALID_STRATEGIES:
        raise ValueError(f"지원하지 않는 전략입니다: {strategy}")
    if not ranked_items:
        raise ValueError("선택 가능한 남은 검사가 없습니다.")

    if strategy == "fabcheck":
        return ranked_items[0]
    if strategy == "min_cost":
        return min(ranked_items, key=lambda x: (x.total_cost_krw10k, -x.expected_ig_bits, x.test_id))
    if strategy == "max_ig":
        return min(ranked_items, key=lambda x: (-x.expected_ig_bits, x.total_cost_krw10k, x.test_id))
    # strategy == "random"
    gen = rng if rng is not None else np.random.default_rng(0)
    ordered = sorted(ranked_items, key=lambda x: x.test_id)
    idx = int(gen.integers(0, len(ordered)))
    return ordered[idx]


def simulate_case(
    case_id: str,
    initial_probs: Mapping[str, float],
    latent_outcomes: Mapping[str, str],
    catalog: Mapping[str, TestSpec],
    likelihood: Mapping[str, Mapping[str, Tuple[float, float]]],
    strategy: str = "fabcheck",
    config: Optional[StoppingConfig] = None,
    repeat_id: int = 1,
    rng: Optional[np.random.Generator] = None,
    true_scenario: Optional[str] = None,
    scenarios: Sequence[str] = NINE_SCENARIOS,
) -> CaseSimulationResult:
    """단일 사례에 대해 지정된 전략으로 순차 검사 시뮬레이션을 수행한다."""
    cfg = config if config is not None else StoppingConfig()
    p_vec = validate_prob_dict(initial_probs, scenarios=scenarios)
    cur_probs = {s: float(p_vec[i]) for i, s in enumerate(scenarios)}
    init_ent = shannon_entropy_bits(p_vec)

    remaining = sorted(catalog.keys())
    history: List[StepRecord] = []
    direct_fee_sum = 0.0
    dt_loss_sum = 0.0
    dur_sum = 0.0
    dt_sum = 0.0
    n_holds = 0
    stop_reason = "NO_TESTS_REMAINING"
    resolved = False

    while True:
        top_sc = max(scenarios, key=lambda s: (cur_probs[s], -scenarios.index(s)))
        top_p = cur_probs[top_sc]

        if top_p >= cfg.confidence_threshold:
            resolved = True
            stop_reason = "CONFIDENCE_REACHED"
            break
        if len(history) >= cfg.max_tests:
            stop_reason = "MAX_TESTS_REACHED"
            break
        if not remaining:
            stop_reason = "NO_TESTS_REMAINING"
            break

        # 예산/시간 상한이 설정된 경우, 한도 내 수행 가능한 후보만 필터링
        feasible = []
        for tid in remaining:
            spec = catalog[tid]
            next_cost = direct_fee_sum + dt_loss_sum + spec.total_cost_krw10k(
                cfg.downtime_rate_krw10k_per_min
            )
            next_time = dur_sum + spec.duration_min
            if cfg.max_budget_krw10k is not None and next_cost > cfg.max_budget_krw10k + 1e-9:
                continue
            if cfg.max_time_min is not None and next_time > cfg.max_time_min + 1e-9:
                continue
            feasible.append(tid)

        if not feasible:
            if cfg.max_budget_krw10k is not None:
                stop_reason = "BUDGET_EXCEEDED"
            else:
                stop_reason = "TIME_EXCEEDED"
            break

        ranked = rank_candidate_tests(
            probs=cur_probs,
            remaining_test_ids=feasible,
            catalog=catalog,
            likelihood=likelihood,
            downtime_rate_krw10k_per_min=cfg.downtime_rate_krw10k_per_min,
            scenarios=scenarios,
        )
        chosen = select_next_test(strategy=strategy, ranked_items=ranked, rng=rng)
        outcome = str(latent_outcomes[chosen.test_id])
        upd = bayesian_update(
            probs=cur_probs,
            likelihood_for_test=likelihood[chosen.test_id],
            outcome=outcome,
            scenarios=scenarios,
        )

        # 비용·시간은 HOLD 여부와 무관하게 실제 수행한 만큼 누적
        direct_fee_sum += chosen.direct_fee_krw10k
        dt_loss_sum += chosen.downtime_loss_krw10k
        dur_sum += chosen.duration_min
        dt_sum += chosen.downtime_min
        if outcome == "HOLD":
            n_holds += 1

        cur_probs = upd.posterior
        remaining.remove(chosen.test_id)

        after_top_sc = max(scenarios, key=lambda s: (cur_probs[s], -scenarios.index(s)))
        after_top_p = cur_probs[after_top_sc]
        history.append(
            StepRecord(
                step=len(history) + 1,
                test_id=chosen.test_id,
                outcome=outcome,
                expected_ig_bits=chosen.expected_ig_bits,
                score_bits_per_krw10k=chosen.score_bits_per_krw10k,
                direct_fee_krw10k=chosen.direct_fee_krw10k,
                downtime_loss_krw10k=chosen.downtime_loss_krw10k,
                total_cost_krw10k=chosen.total_cost_krw10k,
                duration_min=chosen.duration_min,
                downtime_min=chosen.downtime_min,
                entropy_before_bits=upd.entropy_before_bits,
                entropy_after_bits=upd.entropy_after_bits,
                top_scenario_after=after_top_sc,
                top_prob_after=after_top_p,
                update_status=upd.status,
            )
        )

        if upd.status == "LIKELIHOOD_ZERO_ERROR":
            stop_reason = "LIKELIHOOD_ZERO_ERROR"
            resolved = False
            break

    final_top_sc = max(scenarios, key=lambda s: (cur_probs[s], -scenarios.index(s)))
    final_top_p = cur_probs[final_top_sc]
    final_ent = shannon_entropy_bits(
        np.array([cur_probs[s] for s in scenarios], dtype=float)
    )
    is_correct = (final_top_sc == true_scenario) if true_scenario is not None else None

    return CaseSimulationResult(
        case_id=case_id,
        strategy=strategy,
        repeat_id=repeat_id,
        resolved=resolved,
        stop_reason=stop_reason,
        predicted_scenario=final_top_sc,
        top_probability=final_top_p,
        initial_entropy_bits=init_ent,
        final_entropy_bits=final_ent,
        n_tests=len(history),
        n_holds=n_holds,
        direct_fee_krw10k=round(direct_fee_sum, 4),
        downtime_loss_krw10k=round(dt_loss_sum, 4),
        total_cost_krw10k=round(direct_fee_sum + dt_loss_sum, 4),
        total_duration_min=round(dur_sum, 4),
        total_downtime_min=round(dt_sum, 4),
        final_probs=cur_probs,
        history=history,
        true_scenario=true_scenario,
        is_correct=is_correct,
    )


def evaluate_strategies_on_split(
    prob_df: pd.DataFrame,
    outcomes_df: pd.DataFrame,
    truth_df: pd.DataFrame,
    catalog: Mapping[str, TestSpec],
    likelihood: Mapping[str, Mapping[str, Tuple[float, float]]],
    split: str = "val",
    config: Optional[StoppingConfig] = None,
    repeat_ids: Sequence[int] = (1, 2, 3),
    seed: int = 20260402,
    strategies: Sequence[str] = ("random", "min_cost", "max_ig", "fabcheck"),
    scenarios: Sequence[str] = NINE_SCENARIOS,
) -> Dict[str, Any]:
    """지정된 분할(`val` 등)에서 4대 전략(A~D)을 동일 조건으로 비교 집계한다.

    미해결 사례와 오분류 사례도 모두 평균 비용·시간·정확도 집계에 포함한다.
    """
    cfg = config if config is not None else StoppingConfig()
    sub = prob_df[prob_df["split"] == split].merge(
        truth_df[["case_id", "scenario_id", "is_compound"]], on="case_id", how="inner"
    )
    if sub.empty:
        raise ValueError(f"split='{split}'에 해당하는 사례가 없습니다.")

    # (case_id, repeat_id) -> {test_id: outcome} 사전 인덱싱
    out_map: Dict[Tuple[str, int], Dict[str, str]] = {}
    valid_ids = set(sub["case_id"])
    out_sub = outcomes_df[
        outcomes_df["case_id"].isin(valid_ids) & outcomes_df["repeat_id"].isin(repeat_ids)
    ]
    for row in out_sub.itertuples(index=False):
        out_map.setdefault((str(row.case_id), int(row.repeat_id)), {})[str(row.test_id)] = str(
            row.outcome
        )

    strategy_summaries: Dict[str, Any] = {}
    for strat in strategies:
        rng = np.random.default_rng(seed)
        results: List[CaseSimulationResult] = []
        for row in sub.itertuples(index=False):
            cid = str(row.case_id)
            true_sc = str(row.scenario_id)
            init_p = {s: float(getattr(row, f"p_{s}")) for s in scenarios}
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
                    scenarios=scenarios,
                )
                results.append(res)

        n_runs = len(results)
        mean_cost = float(np.mean([r.total_cost_krw10k for r in results]))
        mean_direct = float(np.mean([r.direct_fee_krw10k for r in results]))
        mean_dt_loss = float(np.mean([r.downtime_loss_krw10k for r in results]))
        mean_dur = float(np.mean([r.total_duration_min for r in results]))
        mean_dt = float(np.mean([r.total_downtime_min for r in results]))
        mean_tests = float(np.mean([r.n_tests for r in results]))
        acc_all = float(np.mean([bool(r.is_correct) for r in results]))
        resolved_rate = float(np.mean([r.resolved for r in results]))
        unresolved_rate = 1.0 - resolved_rate
        resolved_and_correct = float(np.mean([r.resolved and bool(r.is_correct) for r in results]))

        # 초기 불확실 사례(0회 즉시 종료 제외, 실제 검사가 필요했던 사례) 부분 집계
        needed = [r for r in results if r.n_tests > 0]
        needed_summary = {
            "count_runs": len(needed),
            "mean_total_cost_krw10k": round(float(np.mean([r.total_cost_krw10k for r in needed])), 4)
            if needed
            else 0.0,
            "mean_tests": round(float(np.mean([r.n_tests for r in needed])), 4) if needed else 0.0,
            "accuracy": round(float(np.mean([bool(r.is_correct) for r in needed])), 4)
            if needed
            else 0.0,
            "unresolved_rate": round(float(np.mean([not r.resolved for r in needed])), 4)
            if needed
            else 0.0,
        }

        stop_counts: Dict[str, int] = {}
        for r in results:
            stop_counts[r.stop_reason] = stop_counts.get(r.stop_reason, 0) + 1

        strategy_summaries[strat] = {
            "n_cases": int(len(sub)),
            "n_runs": n_runs,
            "mean_total_cost_krw10k": round(mean_cost, 4),
            "mean_direct_fee_krw10k": round(mean_direct, 4),
            "mean_downtime_loss_krw10k": round(mean_dt_loss, 4),
            "mean_duration_min": round(mean_dur, 4),
            "mean_downtime_min": round(mean_dt, 4),
            "mean_tests": round(mean_tests, 4),
            "accuracy": round(acc_all, 4),
            "resolved_rate": round(resolved_rate, 4),
            "unresolved_rate": round(unresolved_rate, 4),
            "resolved_and_correct_rate": round(resolved_and_correct, 4),
            "stop_reason_counts": stop_counts,
            "cases_requiring_tests": needed_summary,
        }

    # FabCheck(전략 D) 대비 타 전략 비용 절감률 (%)
    cost_savings_pct: Dict[str, Optional[float]] = {}
    if "fabcheck" in strategy_summaries:
        d_cost = strategy_summaries["fabcheck"]["mean_total_cost_krw10k"]
        for strat, sdata in strategy_summaries.items():
            if strat == "fabcheck":
                continue
            ref_cost = sdata["mean_total_cost_krw10k"]
            if ref_cost > 0.0:
                cost_savings_pct[f"vs_{strat}"] = round((ref_cost - d_cost) / ref_cost * 100.0, 2)
            else:
                cost_savings_pct[f"vs_{strat}"] = None

    return {
        "split": split,
        "n_cases": int(len(sub)),
        "repeat_ids": list(repeat_ids),
        "config": {
            "confidence_threshold": cfg.confidence_threshold,
            "max_tests": cfg.max_tests,
            "downtime_rate_krw10k_per_min": cfg.downtime_rate_krw10k_per_min,
            "max_budget_krw10k": cfg.max_budget_krw10k,
            "max_time_min": cfg.max_time_min,
        },
        "strategies": strategy_summaries,
        "fabcheck_cost_savings_pct": cost_savings_pct,
    }
