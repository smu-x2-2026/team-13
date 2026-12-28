"""6단계 확장 강건성·신뢰성 검증 및 Exact DP 오프라인 비교 스크립트.

기존 공식 6단계 벤치마크(`scripts/evaluate_stage6_benchmark.py`)와 공식 v2 데이터·모델을
전혀 변경하지 않고, 최종 `test`(360건) 1회 평가 전에 필요한 5가지 보강 검증을 수행한다:

1. AI Only 기준선(무검사) vs 전략 A~D + 전략 E(Exact DP 오프라인 비교) 및 HOLD 0.97 정합성 검증
2. 고결측 스트레스 벤치마크 (`30%`/`50%` 고정 시드 20개 + `100%` 웨이퍼맵 단독 + 온도/유량/압력 계통별 결측)
   - 파생 피처(`temp_diff_C`, `pressure_mean_err_Torr`) 동시 결측 처리로 누수 차단
   - `run_group_id` 단위 클러스터 집계·부트스트랩 95% 신뢰구간 산출
3. 검사 우도표 오차 민감도 분석 (`baseline`, `+5%p`, `-5%p`, `-10%p`)
   - 단일 원인(`C00~C05`) 민감도·특이도 교란 후 `[0.01, 0.99]` 클리핑 및 복합 원인 Noisy-OR 재계산
   - 공식 잠재 검사 결과(`test_outcomes.csv`)는 동일 유지
4. 확률 신뢰성 보강 (`Risk-Coverage Curve` + 센서 결측률별 Top-label/Classwise ECE)
5. 입력 데이터 품질 경고 요약 (고결측·물리 범위 이탈·파생값 모순 비파괴 진단)

안전 원칙:
- 기본 실행은 `--split val`만 허용하며, `test` 분할은 `--split test --confirm-final-test`가
  명시되지 않으면 무조건 실행을 차단한다.
- 합성 데이터 및 가상 스트레스 실험 결과는 실제 생산라인 실측 성능으로 해석하지 않으며
  모든 가정과 한계를 리포트에 명시한다.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from evaluate_stage6_benchmark import (  # noqa: E402
    _cluster_bootstrap_ci,
    _guard_test_split,
)
from generate_fabcheck_data_v2 import (  # noqa: E402
    COMPOUND_PAIRS,
    LIKELIHOOD_ABNORMAL_SINGLE,
    SINGLE_CAUSES,
    TEST_CATALOG,
)
from recommendation_engine import (  # noqa: E402
    CaseSimulationResult,
    NINE_SCENARIOS,
    StepRecord,
    StoppingConfig,
    TestSpec,
    bayesian_update,
    expected_information_gain,
    load_likelihood_matrix,
    load_test_catalog,
    rank_candidate_tests,
    shannon_entropy_bits,
    simulate_case,
    validate_prob_dict,
)
from train_cause_model_v2 import (  # noqa: E402
    FEATURE_COLS_V2,
    NULLABLE_SENSOR_COLS,
    SensorImputer,
    brier_score_multiclass,
    build_feature_table_v2,
    expected_calibration_error,
    log_loss_score,
    softmax,
)
from train_nine_scenario_model_v2 import (  # noqa: E402
    _transform_for_model,
    classwise_calibration_error,
    reliability_bins,
)

BASE_STRATEGIES: Tuple[str, ...] = ("random", "min_cost", "max_ig", "fabcheck")
ALL_COMPARED_STRATEGIES: Tuple[str, ...] = (
    "ai_only",
    "random",
    "min_cost",
    "max_ig",
    "fabcheck",
    "exact_dp",
)
STRATEGY_LABELS: Dict[str, str] = {
    "ai_only": "0 · AI Only (무검사)",
    "random": "A · 무작위",
    "min_cost": "B · 최저 비용",
    "max_ig": "C · 최대 정보이득",
    "fabcheck": "D · FabCheck (Greedy)",
    "exact_dp": "E · Exact DP (오프라인)",
}

SUBSYSTEM_SENSOR_GROUPS: Dict[str, Tuple[str, ...]] = {
    "subsystem_temperature": ("temp_center_C", "temp_edge_C"),
    "subsystem_flow": ("total_flow_sccm", "edge_flow_pct"),
    "subsystem_pressure": ("pressure_Torr", "pressure_osc_pp_Torr", "pressure_std_Torr"),
}

DEFAULT_HOLD_RATE: float = 0.03
DEFAULT_SEED: int = 20260402
DEFAULT_RISK_COVERAGE_THRESHOLDS: Tuple[float, ...] = (
    0.50,
    0.60,
    0.70,
    0.75,
    0.80,
    0.85,
    0.90,
    0.95,
    0.98,
    0.99,
)

# 공정 명세(01-process.md) 기반 합리적 관측 허용 범위 (가상 스트레스/품질 경고용)
PHYSICAL_BOUNDS: Dict[str, Tuple[float, float]] = {
    "temp_center_C": (300.0, 500.0),
    "temp_edge_C": (300.0, 500.0),
    "total_flow_sccm": (100.0, 2000.0),
    "edge_flow_pct": (0.0, 100.0),
    "pressure_Torr": (0.1, 10.0),
    "time_s": (10.0, 600.0),
    "pressure_osc_pp_Torr": (0.0, 5.0),
    "pressure_std_Torr": (0.0, 5.0),
    "repeat_meas_std_nm": (0.0, 20.0),
    "mean_nm": (10.0, 500.0),
    "center_nm": (10.0, 500.0),
    "edge_mean_nm": (10.0, 500.0),
    "NU_pct": (0.0, 50.0),
}


# ---------------------------------------------------------------------------
# 1. Exact DP Lookahead (오프라인 비교 전용, 기존 엔진 비변경)
# ---------------------------------------------------------------------------


class ExactDPSolver:
    """5개 검사(최대 4^5 = 1,024 상태)에 대한 Exact DP 기대비용 최소화 솔버.

    상태는 각 검사의 수행 결과 코드 튜플(0=미실시, 1=NORMAL, 2=ABNORMAL, 3=HOLD)로 표현한다.
    동일 초기 확률에 대해 `solve()`를 1회 수행하면 repeat_id=1..3 시뮬레이션에 그대로 재사용할 수 있다.
    """

    def __init__(
        self,
        initial_probs: Mapping[str, float],
        catalog: Mapping[str, TestSpec],
        likelihood: Mapping[str, Mapping[str, Tuple[float, float]]],
        config: StoppingConfig,
        hold_rate: float = DEFAULT_HOLD_RATE,
        scenarios: Sequence[str] = NINE_SCENARIOS,
    ) -> None:
        if not (0.0 <= hold_rate < 1.0):
            raise ValueError(f"hold_rate는 [0.0, 1.0) 범위여야 합니다: {hold_rate}")
        self.scenarios = tuple(scenarios)
        self.test_ids = tuple(sorted(catalog.keys()))
        self.n_tests_total = len(self.test_ids)
        self.catalog = catalog
        self.config = config
        self.hold_rate = float(hold_rate)

        self.init_p = validate_prob_dict(initial_probs, scenarios=self.scenarios)
        self.costs = np.array(
            [
                catalog[tid].total_cost_krw10k(config.downtime_rate_krw10k_per_min)
                for tid in self.test_ids
            ],
            dtype=float,
        )
        self.durations = np.array(
            [catalog[tid].duration_min for tid in self.test_ids], dtype=float
        )
        self.l_norm = np.array(
            [[likelihood[tid][s][0] for s in self.scenarios] for tid in self.test_ids],
            dtype=float,
        )
        self.l_abn = np.array(
            [[likelihood[tid][s][1] for s in self.scenarios] for tid in self.test_ids],
            dtype=float,
        )

        self._memo: Dict[Tuple[int, ...], Tuple[float, Optional[int]]] = {}
        self.solve_time_ms: float = 0.0
        self.n_states_visited: int = 0
        self.expected_dp_cost_krw10k: float = 0.0
        self.expected_greedy_cost_krw10k: float = 0.0

    def _feasible_indices(self, state: Tuple[int, ...]) -> List[int]:
        used_cost = 0.0
        used_time = 0.0
        n_done = 0
        for i, code in enumerate(state):
            if code != 0:
                used_cost += self.costs[i]
                used_time += self.durations[i]
                n_done += 1
        if n_done >= self.config.max_tests:
            return []

        feasible: List[int] = []
        for i, code in enumerate(state):
            if code != 0:
                continue
            if (
                self.config.max_budget_krw10k is not None
                and used_cost + self.costs[i] > self.config.max_budget_krw10k + 1e-9
            ):
                continue
            if (
                self.config.max_time_min is not None
                and used_time + self.durations[i] > self.config.max_time_min + 1e-9
            ):
                continue
            feasible.append(i)
        return feasible

    def _bellman(self, state: Tuple[int, ...], p: np.ndarray) -> Tuple[float, Optional[int]]:
        cached = self._memo.get(state)
        if cached is not None:
            return cached

        if float(np.max(p)) >= self.config.confidence_threshold:
            res = (0.0, None)
            self._memo[state] = res
            return res

        feasible = self._feasible_indices(state)
        if not feasible:
            res = (0.0, None)
            self._memo[state] = res
            return res

        hr = self.hold_rate
        best_val = float("inf")
        best_key = (float("inf"), float("inf"), "")
        best_action: Optional[int] = None

        for i in feasible:
            q_val = float(self.costs[i])

            if hr > 0.0:
                st_hold = state[:i] + (3,) + state[i + 1 :]
                v_hold, _ = self._bellman(st_hold, p)
                q_val += hr * v_hold

            readable_w = 1.0 - hr
            p_n_unnorm = p * self.l_norm[i]
            q_n = float(np.sum(p_n_unnorm))
            if q_n > 1e-15:
                st_n = state[:i] + (1,) + state[i + 1 :]
                v_n, _ = self._bellman(st_n, p_n_unnorm / q_n)
                q_val += readable_w * q_n * v_n

            p_a_unnorm = p * self.l_abn[i]
            q_a = float(np.sum(p_a_unnorm))
            if q_a > 1e-15:
                st_a = state[:i] + (2,) + state[i + 1 :]
                v_a, _ = self._bellman(st_a, p_a_unnorm / q_a)
                q_val += readable_w * q_a * v_a

            cand_key = (round(q_val, 12), float(self.costs[i]), self.test_ids[i])
            if cand_key < best_key:
                best_key = cand_key
                best_val = q_val
                best_action = i

        res = (best_val, best_action)
        self._memo[state] = res
        return res

    def _eval_greedy_expected_cost(
        self,
        state: Tuple[int, ...],
        p: np.ndarray,
        memo_g: Dict[Tuple[int, ...], float],
    ) -> float:
        cached = memo_g.get(state)
        if cached is not None:
            return cached
        if float(np.max(p)) >= self.config.confidence_threshold:
            memo_g[state] = 0.0
            return 0.0
        feasible = self._feasible_indices(state)
        if not feasible:
            memo_g[state] = 0.0
            return 0.0

        h_before = shannon_entropy_bits(p)
        best_i = feasible[0]
        best_key = (-1.0, float("inf"), "")
        for i in feasible:
            p_n = p * self.l_norm[i]
            q_n = float(np.sum(p_n))
            p_a = p * self.l_abn[i]
            q_a = float(np.sum(p_a))
            exp_h = 0.0
            if q_n > 1e-15:
                exp_h += q_n * shannon_entropy_bits(p_n / q_n)
            if q_a > 1e-15:
                exp_h += q_a * shannon_entropy_bits(p_a / q_a)
            ig = (1.0 - self.hold_rate) * max(0.0, h_before - exp_h)
            score = ig / float(self.costs[i])
            key = (-round(score, 12), float(self.costs[i]), self.test_ids[i])
            if best_key[0] == -1.0 or key < best_key:
                best_key = key
                best_i = i

        hr = self.hold_rate
        total = float(self.costs[best_i])
        if hr > 0.0:
            st_h = state[:best_i] + (3,) + state[best_i + 1 :]
            total += hr * self._eval_greedy_expected_cost(st_h, p, memo_g)
        readable_w = 1.0 - hr
        p_n = p * self.l_norm[best_i]
        q_n = float(np.sum(p_n))
        if q_n > 1e-15:
            st_n = state[:best_i] + (1,) + state[best_i + 1 :]
            total += readable_w * q_n * self._eval_greedy_expected_cost(st_n, p_n / q_n, memo_g)
        p_a = p * self.l_abn[best_i]
        q_a = float(np.sum(p_a))
        if q_a > 1e-15:
            st_a = state[:best_i] + (2,) + state[best_i + 1 :]
            total += readable_w * q_a * self._eval_greedy_expected_cost(st_a, p_a / q_a, memo_g)

        memo_g[state] = total
        return total

    def solve(self, compute_greedy_expected: bool = False) -> "ExactDPSolver":
        init_state = (0,) * self.n_tests_total
        t0 = time.perf_counter()
        val, _ = self._bellman(init_state, self.init_p)
        t1 = time.perf_counter()
        self.solve_time_ms = (t1 - t0) * 1000.0
        self.n_states_visited = len(self._memo)
        self.expected_dp_cost_krw10k = float(val)
        if compute_greedy_expected:
            self.expected_greedy_cost_krw10k = self._eval_greedy_expected_cost(
                init_state, self.init_p, {}
            )
        return self

    def best_action_for_state(self, state: Tuple[int, ...]) -> Optional[str]:
        entry = self._memo.get(state)
        if entry is None or entry[1] is None:
            return None
        return self.test_ids[entry[1]]


def simulate_case_exact_dp(
    case_id: str,
    initial_probs: Mapping[str, float],
    latent_outcomes: Mapping[str, str],
    catalog: Mapping[str, TestSpec],
    likelihood: Mapping[str, Mapping[str, Tuple[float, float]]],
    config: Optional[StoppingConfig] = None,
    repeat_id: int = 1,
    true_scenario: Optional[str] = None,
    hold_rate: float = DEFAULT_HOLD_RATE,
    scenarios: Sequence[str] = NINE_SCENARIOS,
    solver: Optional[ExactDPSolver] = None,
) -> CaseSimulationResult:
    """Exact DP 최적 정책(전략 E, 오프라인 비교 전용)으로 단건 순차 검사를 시뮬레이션한다."""
    cfg = config if config is not None else StoppingConfig()
    p_vec = validate_prob_dict(initial_probs, scenarios=scenarios)
    cur_probs = {s: float(p_vec[i]) for i, s in enumerate(scenarios)}
    init_ent = shannon_entropy_bits(p_vec)

    dp = solver
    if dp is None:
        dp = ExactDPSolver(
            initial_probs=cur_probs,
            catalog=catalog,
            likelihood=likelihood,
            config=cfg,
            hold_rate=hold_rate,
            scenarios=scenarios,
        ).solve()

    tid_to_idx = {tid: idx for idx, tid in enumerate(dp.test_ids)}
    state = [0] * len(dp.test_ids)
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
            stop_reason = "BUDGET_EXCEEDED" if cfg.max_budget_krw10k is not None else "TIME_EXCEEDED"
            break

        chosen_tid = dp.best_action_for_state(tuple(state))
        if chosen_tid is None or chosen_tid not in feasible:
            # 방어적 폴백 (정상 DP 트리에서는 도달하지 않음)
            ranked = rank_candidate_tests(
                probs=cur_probs,
                remaining_test_ids=feasible,
                catalog=catalog,
                likelihood=likelihood,
                downtime_rate_krw10k_per_min=cfg.downtime_rate_krw10k_per_min,
                scenarios=scenarios,
                hold_rate=hold_rate,
            )
            chosen_tid = ranked[0].test_id

        spec = catalog[chosen_tid]
        dt_loss = spec.downtime_loss_krw10k(cfg.downtime_rate_krw10k_per_min)
        total_cost = spec.total_cost_krw10k(cfg.downtime_rate_krw10k_per_min)
        ig, _, _ = expected_information_gain(
            probs=cur_probs,
            likelihood_for_test=likelihood[chosen_tid],
            scenarios=scenarios,
            hold_rate=hold_rate,
        )
        score = ig / total_cost

        outcome = str(latent_outcomes[chosen_tid])
        upd = bayesian_update(
            probs=cur_probs,
            likelihood_for_test=likelihood[chosen_tid],
            outcome=outcome,
            scenarios=scenarios,
        )

        direct_fee_sum += spec.fee_krw10k
        dt_loss_sum += dt_loss
        dur_sum += spec.duration_min
        dt_sum += spec.downtime_min
        if outcome == "HOLD":
            n_holds += 1
            state[tid_to_idx[chosen_tid]] = 3
        elif outcome == "NORMAL":
            state[tid_to_idx[chosen_tid]] = 1
        else:
            state[tid_to_idx[chosen_tid]] = 2

        cur_probs = upd.posterior
        remaining.remove(chosen_tid)

        after_top_sc = max(scenarios, key=lambda s: (cur_probs[s], -scenarios.index(s)))
        after_top_p = cur_probs[after_top_sc]
        history.append(
            StepRecord(
                step=len(history) + 1,
                test_id=chosen_tid,
                outcome=outcome,
                expected_ig_bits=ig,
                score_bits_per_krw10k=score,
                direct_fee_krw10k=spec.fee_krw10k,
                downtime_loss_krw10k=dt_loss,
                total_cost_krw10k=total_cost,
                duration_min=spec.duration_min,
                downtime_min=spec.downtime_min,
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
        strategy="exact_dp",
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


# ---------------------------------------------------------------------------
# 2. 공통 추론·마스킹·우도 교란·품질 경고 유틸리티
# ---------------------------------------------------------------------------


def mask_sensor_dataframe(
    obs_df: pd.DataFrame,
    mode: str,
    target_rate: Optional[float] = None,
    seed: int = DEFAULT_SEED,
) -> Tuple[pd.DataFrame, float]:
    """관측 피처 테이블에 결측을 주입한다. 파생 피처 누수 방지를 위해 파생 열을 함께 초기화한다.

    Args:
        obs_df: `build_feature_table_v2()` 결과 중 평가 대상 분할 행.
        mode: `"baseline"` | `"target_rate"` | `"full_100"` | `"subsystem_temperature"` |
              `"subsystem_flow"` | `"subsystem_pressure"`.
        target_rate: `mode == "target_rate"`일 때 전체 9개 센서 목표 결측률 (예: 0.30, 0.50).
        seed: 추가 마스킹 난수 시드.

    Returns:
        (마스킹된 DataFrame, 실제 9개 공정 센서 결측률)
    """
    out = obs_df.copy()
    sensor_cols = list(NULLABLE_SENSOR_COLS)

    if mode == "baseline":
        pass
    elif mode == "full_100":
        for col in sensor_cols:
            out[col] = np.nan
    elif mode in SUBSYSTEM_SENSOR_GROUPS:
        for col in SUBSYSTEM_SENSOR_GROUPS[mode]:
            out[col] = np.nan
    elif mode == "target_rate":
        if target_rate is None or not (0.0 <= target_rate <= 1.0):
            raise ValueError(f"target_rate는 [0.0, 1.0] 범위여야 합니다: {target_rate}")
        mat = out[sensor_cols].to_numpy(dtype=float, copy=True)
        existing_na = np.isnan(mat)
        cur_rate = float(np.mean(existing_na))
        if target_rate > cur_rate:
            p_add = min(1.0, (target_rate - cur_rate) / max(1.0 - cur_rate, 1e-12))
            rng = np.random.default_rng(seed)
            add_mask = (~existing_na) & (rng.random(mat.shape) < p_add)
            mat[add_mask] = np.nan
            for idx, col in enumerate(sensor_cols):
                out[col] = mat[:, idx]
    else:
        raise ValueError(f"지원하지 않는 마스킹 모드입니다: {mode}")

    # 핵심 누수 방지: 파생 피처(temp_diff_C, pressure_mean_err_Torr)를 명시적으로 초기화하여
    # SensorImputer.transform_df()가 반드시 마스킹+대치된 센서 값에서만 재계산하도록 강제한다.
    if "temp_diff_C" in out.columns:
        out["temp_diff_C"] = np.nan
    if "pressure_mean_err_Torr" in out.columns:
        out["pressure_mean_err_Torr"] = np.nan

    actual_rate = float(out[sensor_cols].isna().to_numpy().mean())
    return out, actual_rate


def predict_batch_nine_scenario(
    obs_df: pd.DataFrame,
    artifact: Mapping[str, Any],
) -> np.ndarray:
    """학습된 공식 9-시나리오 모델 아티팩트로 관측 DataFrame을 배치 추론한다 (train 전처리 고정)."""
    imputer = SensorImputer.from_dict(artifact["imputer_medians"])
    imp_df = imputer.transform_df(obs_df)
    X_raw = imp_df[list(FEATURE_COLS_V2)].to_numpy(dtype=float)

    mean = np.array(artifact["standardizer"]["mean"], dtype=float)
    std = np.array(artifact["standardizer"]["std"], dtype=float)
    X_base_std = (X_raw - mean) / std
    X_model = _transform_for_model(X_base_std, dict(artifact))

    model_info = artifact["model"]
    if model_info["model_type"] == "logistic_regression":
        W = np.array(model_info["W"], dtype=float)
        b = np.array(model_info["b"], dtype=float)
        logits = X_model @ W + b
    elif model_info["model_type"] == "random_forest":
        tree_probs_list = []
        for row in X_model:
            t_probs = []
            for node in model_info["trees"]:
                cur = node
                while not cur["leaf"]:
                    cur = cur["left"] if row[cur["feat"]] <= cur["thr"] else cur["right"]
                t_probs.append(cur["probs"])
            tree_probs_list.append(np.mean(t_probs, axis=0))
        probs_raw = np.array(tree_probs_list, dtype=float)
        logits = np.log(np.clip(probs_raw, 1e-12, 1.0))
    else:
        raise ValueError(f"지원하지 않는 모델 형식입니다: {model_info['model_type']}")

    temp = float(artifact["temperature"])
    probs = softmax(logits / temp)
    return probs


def build_perturbed_likelihood(
    delta_pp: float,
    clip_min: float = 0.01,
    clip_max: float = 0.99,
) -> Dict[str, Dict[str, Tuple[float, float]]]:
    """단일 원인(C00~C05) 민감도·특이도에 delta_pp를 가산하고 [0.01, 0.99] 클리핑 후 Noisy-OR 재계산.

    - 타겟 원인 검사(민감도 P(ABNORMAL | target)): p_abn' = clip(p_abn + delta, clip_min, clip_max)
    - 비타겟 원인 검사(특이도 P(NORMAL | non-target)): p_norm' = clip(p_norm + delta, clip_min, clip_max),
      즉 p_abn' = 1.0 - p_norm' = clip(p_abn - delta, clip_min, clip_max)
    - 복합 원인(M01~M03): 교란된 단일 원인 우도로부터 Noisy-OR(1 - (1 - L_A)(1 - L_B)) 재계산.
    """
    if not (0.0 < clip_min < clip_max < 1.0):
        raise ValueError("clip 범위는 (0, 1) 내부에서 clip_min < clip_max여야 합니다.")

    target_by_test = {str(t["test_id"]): str(t["target_cause_id"]) for t in TEST_CATALOG}
    test_ids = tuple(sorted(target_by_test.keys()))

    single_abn: Dict[str, Dict[str, float]] = {}
    for cid in SINGLE_CAUSES:
        single_abn[cid] = {}
        for tid in test_ids:
            base_abn = float(LIKELIHOOD_ABNORMAL_SINGLE[cid][tid])
            if target_by_test[tid] == cid:
                # 민감도 P(ABN | target) 변화
                new_abn = float(np.clip(base_abn + delta_pp, clip_min, clip_max))
            else:
                # 특이도 P(NORM | non-target) 변화 -> 위양성률 p_abn은 반대 방향
                base_norm = 1.0 - base_abn
                new_norm = float(np.clip(base_norm + delta_pp, clip_min, clip_max))
                new_abn = 1.0 - new_norm
            single_abn[cid][tid] = round(new_abn, 6)

    lik: Dict[str, Dict[str, Tuple[float, float]]] = {tid: {} for tid in test_ids}
    for cid in SINGLE_CAUSES:
        for tid in test_ids:
            pa = single_abn[cid][tid]
            pn = round(1.0 - pa, 6)
            lik[tid][cid] = (pn, pa)

    for mid, (ca, cb) in COMPOUND_PAIRS.items():
        for tid in test_ids:
            la = single_abn[ca][tid]
            lb = single_abn[cb][tid]
            pa = float(np.clip(1.0 - (1.0 - la) * (1.0 - lb), clip_min, clip_max))
            pa = round(pa, 6)
            pn = round(1.0 - pa, 6)
            lik[tid][mid] = (pn, pa)

    return lik


def assess_input_data_quality(
    obs_df: pd.DataFrame,
    high_missing_threshold: float = 0.30,
) -> Dict[str, Any]:
    """관측 데이터의 품질 경고(고결측·계통 전량 결측·물리 범위 이탈·파생값 모순)를 비파괴 진단한다."""
    n = len(obs_df)
    if n == 0:
        return {"n_cases": 0, "any_warning_count": 0, "any_warning_rate": 0.0, "warning_counts": {}}

    sensor_cols = list(NULLABLE_SENSOR_COLS)
    miss_frac = obs_df[sensor_cols].isna().mean(axis=1).to_numpy(dtype=float)
    high_miss = miss_frac >= high_missing_threshold

    subsys_full_miss: Dict[str, np.ndarray] = {}
    for gname, cols in SUBSYSTEM_SENSOR_GROUPS.items():
        subsys_full_miss[gname] = obs_df[list(cols)].isna().all(axis=1).to_numpy(dtype=bool)

    phys_outlier = np.zeros(n, dtype=bool)
    for col, (lo, hi) in PHYSICAL_BOUNDS.items():
        if col not in obs_df.columns:
            continue
        vals = obs_df[col].to_numpy(dtype=float)
        valid = ~np.isnan(vals)
        phys_outlier |= valid & ((vals < lo) | (vals > hi))

    derived_inconsistent = np.zeros(n, dtype=bool)
    if {"temp_center_C", "temp_edge_C", "temp_diff_C"}.issubset(obs_df.columns):
        tc = obs_df["temp_center_C"].to_numpy(dtype=float)
        te = obs_df["temp_edge_C"].to_numpy(dtype=float)
        td = obs_df["temp_diff_C"].to_numpy(dtype=float)
        valid = (~np.isnan(tc)) & (~np.isnan(te)) & (~np.isnan(td))
        derived_inconsistent |= valid & (np.abs((tc - te) - td) > 1e-3)
    if {"pressure_Torr", "pressure_mean_err_Torr"}.issubset(obs_df.columns):
        pr = obs_df["pressure_Torr"].to_numpy(dtype=float)
        pe = obs_df["pressure_mean_err_Torr"].to_numpy(dtype=float)
        valid = (~np.isnan(pr)) & (~np.isnan(pe))
        derived_inconsistent |= valid & (np.abs((pr - 2.0) - pe) > 1e-3)
    if {"center_nm", "edge_mean_nm", "gap_nm"}.issubset(obs_df.columns):
        cn = obs_df["center_nm"].to_numpy(dtype=float)
        en = obs_df["edge_mean_nm"].to_numpy(dtype=float)
        gn = obs_df["gap_nm"].to_numpy(dtype=float)
        valid = (~np.isnan(cn)) & (~np.isnan(en)) & (~np.isnan(gn))
        derived_inconsistent |= valid & (np.abs((cn - en) - gn) > 0.05)

    any_subsys = np.zeros(n, dtype=bool)
    for arr in subsys_full_miss.values():
        any_subsys |= arr
    any_warn = high_miss | any_subsys | phys_outlier | derived_inconsistent

    counts = {
        "HIGH_SENSOR_MISSINGNESS": int(np.sum(high_miss)),
        "SUBSYSTEM_TEMP_ALL_MISSING": int(np.sum(subsys_full_miss["subsystem_temperature"])),
        "SUBSYSTEM_FLOW_ALL_MISSING": int(np.sum(subsys_full_miss["subsystem_flow"])),
        "SUBSYSTEM_PRESSURE_ALL_MISSING": int(np.sum(subsys_full_miss["subsystem_pressure"])),
        "PHYSICAL_RANGE_OUTLIER": int(np.sum(phys_outlier)),
        "DERIVED_VALUE_INCONSISTENCY": int(np.sum(derived_inconsistent)),
    }
    return {
        "n_cases": int(n),
        "mean_sensor_missing_rate": round(float(np.mean(miss_frac)), 4),
        "any_warning_count": int(np.sum(any_warn)),
        "any_warning_rate": round(float(np.mean(any_warn)), 4),
        "warning_counts": counts,
    }


def compute_risk_coverage_curve(
    y_true: np.ndarray,
    probs: np.ndarray,
    thresholds: Sequence[float] = DEFAULT_RISK_COVERAGE_THRESHOLDS,
) -> Dict[str, Any]:
    """신뢰도 임계값별 Risk-Coverage Curve 및 AURC(Area Under Risk-Coverage)를 계산한다."""
    conf = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    correct = preds == y_true
    n = len(y_true)

    points: List[Dict[str, Any]] = []
    for tau in thresholds:
        acc_mask = conf >= float(tau)
        cnt = int(np.sum(acc_mask))
        cov = cnt / n if n > 0 else 0.0
        if cnt > 0:
            sel_acc = float(np.mean(correct[acc_mask]))
            sel_risk = 1.0 - sel_acc
            imm_err_cnt = int(np.sum(~correct[acc_mask]))
        else:
            sel_acc = None
            sel_risk = 0.0
            imm_err_cnt = 0
        points.append(
            {
                "threshold": round(float(tau), 4),
                "accepted_cases": cnt,
                "deferred_cases": int(n - cnt),
                "coverage": round(cov, 4),
                "deferred_rate": round(1.0 - cov, 4),
                "selective_accuracy": round(sel_acc, 4) if sel_acc is not None else None,
                "selective_risk": round(sel_risk, 4) if cnt > 0 else None,
                "immediate_error_count": imm_err_cnt,
                "overall_immediate_error_rate": round(imm_err_cnt / n, 4) if n > 0 else 0.0,
            }
        )

    # 표준 비모수 AURC: 신뢰도 내림차순 정렬 후 상위 k건 누적 오답률 평균
    order = np.argsort(-conf)
    sorted_err = (~correct[order]).astype(float)
    cum_risks = np.cumsum(sorted_err) / np.arange(1, n + 1, dtype=float)
    aurc = float(np.mean(cum_risks)) if n > 0 else 0.0

    return {"aurc": round(aurc, 6), "points": points}


def compute_calibration_summary(
    y_true: np.ndarray, probs: np.ndarray
) -> Dict[str, Any]:
    """초기 AI 확률의 정확도·Top-label ECE·Classwise ECE·Log-loss·Brier·Reliability Bins를 계산한다."""
    preds = np.argmax(probs, axis=1)
    cw_ece, per_class_ece = classwise_calibration_error(y_true, probs, class_names=NINE_SCENARIOS)
    return {
        "n_samples": int(len(y_true)),
        "accuracy": round(float(np.mean(preds == y_true)), 4),
        "top_label_ece": round(expected_calibration_error(y_true, probs), 4),
        "classwise_ece": cw_ece,
        "log_loss": round(log_loss_score(y_true, probs), 4),
        "brier_score": round(brier_score_multiclass(y_true, probs, len(NINE_SCENARIOS)), 4),
        "mean_max_prob": round(float(np.mean(np.max(probs, axis=1))), 4),
        "per_class_ece": per_class_ece,
        "reliability_bins": reliability_bins(y_true, probs),
    }


# ---------------------------------------------------------------------------
# 3. 공통 시뮬레이션 실행기 (AI Only + A~D + E Exact DP)
# ---------------------------------------------------------------------------


def _build_outcome_map(
    outcomes_df: pd.DataFrame, valid_ids: Sequence[str], repeat_ids: Sequence[int]
) -> Dict[Tuple[str, int], Dict[str, str]]:
    id_set = set(valid_ids)
    sub = outcomes_df[
        outcomes_df["case_id"].isin(id_set) & outcomes_df["repeat_id"].isin(repeat_ids)
    ]
    out_map: Dict[Tuple[str, int], Dict[str, str]] = {}
    for row in sub.itertuples(index=False):
        out_map.setdefault((str(row.case_id), int(row.repeat_id)), {})[str(row.test_id)] = str(
            row.outcome
        )
    return out_map


def _simulate_all_strategies(
    case_meta: pd.DataFrame,
    probs_matrix: np.ndarray,
    out_map: Mapping[Tuple[str, int], Mapping[str, str]],
    catalog: Mapping[str, TestSpec],
    likelihood: Mapping[str, Mapping[str, Tuple[float, float]]],
    cfg: StoppingConfig,
    repeat_ids: Sequence[int],
    seed: int,
    include_exact_dp: bool = True,
    dp_hold_rate: float = DEFAULT_HOLD_RATE,
    compute_dp_expected_gap: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """동일 초기 확률·잠재 검사 결과·비용·종료 조건에서 AI Only + A~D (+ E Exact DP)를 실행한다."""
    strategies = ALL_COMPARED_STRATEGIES if include_exact_dp else ALL_COMPARED_STRATEGIES[:-1]
    n_cases = len(case_meta)
    case_ids = case_meta["case_id"].astype(str).tolist()
    run_groups = case_meta["run_group_id"].astype(str).tolist()
    true_scs = case_meta["scenario_id"].astype(str).tolist()
    is_comps = case_meta["is_compound"].astype(bool).tolist()

    init_prob_dicts = [
        {s: float(probs_matrix[i, j]) for j, s in enumerate(NINE_SCENARIOS)}
        for i in range(n_cases)
    ]

    # Exact DP는 초기 확률에만 의존하므로 case_id당 1회만 풀고 repeat_id 1..3에 재사용
    dp_solvers: List[Optional[ExactDPSolver]] = [None] * n_cases
    dp_times_ms: List[float] = []
    dp_exp_costs: List[float] = []
    greedy_exp_costs: List[float] = []
    if include_exact_dp:
        for i in range(n_cases):
            max_p = float(np.max(probs_matrix[i]))
            if max_p >= cfg.confidence_threshold:
                continue
            solver = ExactDPSolver(
                initial_probs=init_prob_dicts[i],
                catalog=catalog,
                likelihood=likelihood,
                config=cfg,
                hold_rate=dp_hold_rate,
                scenarios=NINE_SCENARIOS,
            ).solve(compute_greedy_expected=compute_dp_expected_gap)
            dp_solvers[i] = solver
            dp_times_ms.append(solver.solve_time_ms)
            if compute_dp_expected_gap:
                dp_exp_costs.append(solver.expected_dp_cost_krw10k)
                greedy_exp_costs.append(solver.expected_greedy_cost_krw10k)

    records: List[Dict[str, Any]] = []
    for strat in strategies:
        rng = np.random.default_rng(seed)
        for i in range(n_cases):
            cid = case_ids[i]
            rg = run_groups[i]
            true_sc = true_scs[i]
            is_comp = is_comps[i]
            init_p = init_prob_dicts[i]
            top_init_sc = max(NINE_SCENARIOS, key=lambda s: (init_p[s], -NINE_SCENARIOS.index(s)))
            top_init_p = float(init_p[top_init_sc])
            requires_test = top_init_p < cfg.confidence_threshold

            for rep in repeat_ids:
                if strat == "ai_only":
                    resolved = not requires_test
                    records.append(
                        {
                            "case_id": cid,
                            "run_group_id": rg,
                            "true_scenario": true_sc,
                            "is_compound": is_comp,
                            "repeat_id": int(rep),
                            "strategy": strat,
                            "requires_test": requires_test,
                            "initial_top_scenario": top_init_sc,
                            "initial_top_prob": round(top_init_p, 6),
                            "predicted_scenario": top_init_sc,
                            "top_probability": round(top_init_p, 6),
                            "is_correct": top_init_sc == true_sc,
                            "resolved": resolved,
                            "stop_reason": "CONFIDENCE_REACHED"
                            if resolved
                            else "UNRESOLVED_INITIAL_ONLY",
                            "n_tests": 0,
                            "n_holds": 0,
                            "direct_fee_krw10k": 0.0,
                            "downtime_loss_krw10k": 0.0,
                            "total_cost_krw10k": 0.0,
                            "total_duration_min": 0.0,
                            "total_downtime_min": 0.0,
                        }
                    )
                    continue

                if strat == "exact_dp":
                    res = simulate_case_exact_dp(
                        case_id=cid,
                        initial_probs=init_p,
                        latent_outcomes=out_map[(cid, int(rep))],
                        catalog=catalog,
                        likelihood=likelihood,
                        config=cfg,
                        repeat_id=int(rep),
                        true_scenario=true_sc,
                        hold_rate=dp_hold_rate,
                        scenarios=NINE_SCENARIOS,
                        solver=dp_solvers[i],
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

                records.append(
                    {
                        "case_id": cid,
                        "run_group_id": rg,
                        "true_scenario": true_sc,
                        "is_compound": is_comp,
                        "repeat_id": int(rep),
                        "strategy": strat,
                        "requires_test": requires_test,
                        "initial_top_scenario": top_init_sc,
                        "initial_top_prob": round(top_init_p, 6),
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
                    }
                )

    dp_meta: Dict[str, Any] = {
        "n_uncertain_cases_solved": len(dp_times_ms),
        "solve_time_ms_median": round(float(np.median(dp_times_ms)), 3) if dp_times_ms else 0.0,
        "solve_time_ms_max": round(float(np.max(dp_times_ms)), 3) if dp_times_ms else 0.0,
        "hold_rate_assumed": dp_hold_rate,
    }
    if compute_dp_expected_gap and dp_exp_costs:
        mean_g = float(np.mean(greedy_exp_costs))
        mean_d = float(np.mean(dp_exp_costs))
        dp_meta["uncertain_mean_expected_cost_greedy_krw10k"] = round(mean_g, 4)
        dp_meta["uncertain_mean_expected_cost_dp_krw10k"] = round(mean_d, 4)
        dp_meta["theoretical_expected_cost_reduction_pct"] = (
            round((mean_g - mean_d) / mean_g * 100.0, 2) if mean_g > 0.0 else 0.0
        )

    return pd.DataFrame(records), dp_meta


def _summarize_runs_table(
    runs_df: pd.DataFrame,
    strategies: Sequence[str] = ALL_COMPARED_STRATEGIES,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for strat in strategies:
        sub = runs_df[runs_df["strategy"] == strat]
        if sub.empty:
            continue
        req = sub[sub["requires_test"]]
        imm_err = (~sub["requires_test"]) & (~sub["is_correct"])
        out[strat] = {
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
            "immediate_stop_error_rate": round(float(imm_err.mean()), 4),
            "requires_test_rate": round(float(sub["requires_test"].mean()), 4),
            "uncertain_subset": {
                "count_runs": int(len(req)),
                "mean_total_cost_krw10k": round(float(req["total_cost_krw10k"].mean()), 4)
                if not req.empty
                else 0.0,
                "mean_tests": round(float(req["n_tests"].mean()), 4) if not req.empty else 0.0,
                "accuracy": round(float(req["is_correct"].mean()), 4) if not req.empty else 0.0,
                "resolved_and_correct_rate": round(
                    float((req["resolved"] & req["is_correct"]).mean()), 4
                )
                if not req.empty
                else 0.0,
                "unresolved_rate": round(float((~req["resolved"]).mean()), 4)
                if not req.empty
                else 0.0,
            },
        }
    return out


def _verify_hold_scaling_invariance(
    probs_matrix: np.ndarray,
    catalog: Mapping[str, TestSpec],
    likelihood: Mapping[str, Mapping[str, Tuple[float, float]]],
    cfg: StoppingConfig,
    hold_rate: float = DEFAULT_HOLD_RATE,
) -> Dict[str, Any]:
    """균일 hold_rate(0.03) 반영 시 IG_actual = 0.97 * IG_readable 및 Greedy 순위 100% 일치를 검증한다."""
    all_tids = sorted(catalog.keys())
    n_checked = 0
    n_rank_identical = 0
    max_ratio_err = 0.0

    for i in range(len(probs_matrix)):
        p_dict = {s: float(probs_matrix[i, j]) for j, s in enumerate(NINE_SCENARIOS)}
        r0 = rank_candidate_tests(
            probs=p_dict,
            remaining_test_ids=all_tids,
            catalog=catalog,
            likelihood=likelihood,
            downtime_rate_krw10k_per_min=cfg.downtime_rate_krw10k_per_min,
            hold_rate=0.0,
        )
        rh = rank_candidate_tests(
            probs=p_dict,
            remaining_test_ids=all_tids,
            catalog=catalog,
            likelihood=likelihood,
            downtime_rate_krw10k_per_min=cfg.downtime_rate_krw10k_per_min,
            hold_rate=hold_rate,
        )
        n_checked += 1
        if [x.test_id for x in r0] == [x.test_id for x in rh]:
            n_rank_identical += 1
        m0 = {x.test_id: x.expected_ig_bits for x in r0}
        mh = {x.test_id: x.expected_ig_bits for x in rh}
        for tid in all_tids:
            if m0[tid] > 1e-12:
                err = abs((mh[tid] / m0[tid]) - (1.0 - hold_rate))
                max_ratio_err = max(max_ratio_err, err)

    return {
        "hold_rate": hold_rate,
        "expected_scale_factor": round(1.0 - hold_rate, 6),
        "cases_checked": n_checked,
        "ranking_identical_cases": n_rank_identical,
        "ranking_identical_rate": round(n_rank_identical / max(n_checked, 1), 6),
        "max_scale_ratio_error": float(f"{max_ratio_err:.3e}"),
        "note": (
            "모든 검사에 동일한 HOLD 확률(3%)이 적용될 때 IG_actual = 0.97 * IG_readable이며 "
            "Greedy 추천 순위·비용·정확도는 100% 불변이다. 기본 엔진 호환성 유지를 위해 "
            "hold_rate=0.0 기본값을 보존하고 선택 인자로 지원한다."
        ),
    }


# ---------------------------------------------------------------------------
# 4. 메인 강건성·신뢰성·DP 통합 실행 파이프라인
# ---------------------------------------------------------------------------


def run_stage6_robustness(
    data_dir: Path,
    split: str = "val",
    confirm_final_test: bool = False,
    n_missing_seeds: int = 20,
    n_bootstrap: int = 1000,
    seed: int = DEFAULT_SEED,
    include_exact_dp: bool = True,
    write_outputs: bool = True,
    output_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """6단계 확장 강건성·신뢰성·Exact DP 오프라인 비교를 일괄 실행한다."""
    _guard_test_split(split, confirm_final_test)

    artifact = json.loads(
        (data_dir / "model_artifact_v2_nine_scenario.json").read_text(encoding="utf-8")
    )
    prob_df = pd.read_csv(data_dir / "initial_probabilities_v2_nine_scenario.csv")
    outcomes_df = pd.read_csv(data_dir / "test_outcomes.csv")
    truth_df = pd.read_csv(data_dir / "truth.csv")
    cases_df = pd.read_csv(data_dir / "cases.csv")
    splits_df = pd.read_csv(data_dir / "splits.csv")
    catalog = load_test_catalog(data_dir / "test_catalog.csv")
    likelihood_base = load_likelihood_matrix(
        data_dir / "likelihood.csv", scenarios=NINE_SCENARIOS
    )

    # 분할 관측 테이블 (순서 고정)
    raw_obs = build_feature_table_v2(data_dir)
    split_obs = (
        raw_obs.merge(splits_df[["case_id", "split"]], on="case_id", how="inner")
        .merge(truth_df[["case_id", "scenario_id", "is_compound"]], on="case_id", how="inner")
    )
    split_obs = (
        split_obs[split_obs["split"] == split]
        .sort_values("case_id")
        .reset_index(drop=True)
    )
    if split_obs.empty:
        raise ValueError(f"split='{split}'에 해당하는 사례가 없습니다.")

    sc_to_idx = {s: i for i, s in enumerate(NINE_SCENARIOS)}
    y_true = split_obs["scenario_id"].map(sc_to_idx).to_numpy(dtype=int)
    repeat_ids = (1, 2, 3)
    cfg = StoppingConfig()
    out_map = _build_outcome_map(outcomes_df, split_obs["case_id"].tolist(), repeat_ids)

    # 공식 CSV 초기 확률과 배치 재추론 일치 검증 (일관성 보장)
    base_probs_pred = predict_batch_nine_scenario(split_obs, artifact)
    csv_sub = (
        prob_df[prob_df["split"] == split]
        .sort_values("case_id")
        .reset_index(drop=True)
    )
    csv_probs = csv_sub[[f"p_{s}" for s in NINE_SCENARIOS]].to_numpy(dtype=float)
    max_repro_diff = float(np.max(np.abs(base_probs_pred - csv_probs)))

    # -----------------------------------------------------------------------
    # 섹션 1: AI Only 기준선 vs 전략 A~D + E(Exact DP) + HOLD 0.97 정합성
    # -----------------------------------------------------------------------
    base_runs_df, base_dp_meta = _simulate_all_strategies(
        case_meta=split_obs,
        probs_matrix=csv_probs,
        out_map=out_map,
        catalog=catalog,
        likelihood=likelihood_base,
        cfg=cfg,
        repeat_ids=repeat_ids,
        seed=seed,
        include_exact_dp=include_exact_dp,
        dp_hold_rate=DEFAULT_HOLD_RATE,
        compute_dp_expected_gap=True,
    )
    base_summary = _summarize_runs_table(base_runs_df)

    # AI Only 대비 추가 검사 이득 정량화
    ai_only_s = base_summary["ai_only"]
    fab_s = base_summary["fabcheck"]
    acc_gain_all_pp = round((fab_s["accuracy"] - ai_only_s["accuracy"]) * 100.0, 2)
    rc_gain_all_pp = round(
        (fab_s["resolved_and_correct_rate"] - ai_only_s["resolved_and_correct_rate"]) * 100.0, 2
    )
    acc_gain_unc_pp = round(
        (fab_s["uncertain_subset"]["accuracy"] - ai_only_s["uncertain_subset"]["accuracy"]) * 100.0,
        2,
    )
    ai_only_comparison: Dict[str, Any] = {
        "strategies": base_summary,
        "fabcheck_vs_ai_only": {
            "all_accuracy_gain_pp": acc_gain_all_pp,
            "all_resolved_and_correct_gain_pp": rc_gain_all_pp,
            "all_added_cost_krw10k": fab_s["mean_total_cost_krw10k"],
            "cost_per_1pp_accuracy_gain_krw10k": round(
                fab_s["mean_total_cost_krw10k"] / acc_gain_all_pp, 4
            )
            if acc_gain_all_pp > 0.0
            else None,
            "uncertain_accuracy_gain_pp": acc_gain_unc_pp,
            "uncertain_added_cost_krw10k": fab_s["uncertain_subset"]["mean_total_cost_krw10k"],
        },
        "hold_scaling_verification": _verify_hold_scaling_invariance(
            csv_probs, catalog, likelihood_base, cfg, hold_rate=DEFAULT_HOLD_RATE
        ),
    }

    # Exact DP vs FabCheck 대응 비교 (run_group_id 클러스터 부트스트랩)
    dp_comparison: Dict[str, Any] = {"enabled": include_exact_dp, "solver_meta": base_dp_meta}
    if include_exact_dp:
        fab_idx = base_runs_df[base_runs_df["strategy"] == "fabcheck"].set_index(
            ["case_id", "repeat_id"]
        )
        dp_idx = base_runs_df[base_runs_df["strategy"] == "exact_dp"].set_index(
            ["case_id", "repeat_id"]
        )
        jdf = fab_idx.merge(
            dp_idx, left_index=True, right_index=True, suffixes=("_fab", "_dp"), how="inner"
        )
        diff_all = (jdf["total_cost_krw10k_fab"] - jdf["total_cost_krw10k_dp"]).to_numpy(dtype=float)
        clusters_all = jdf["run_group_id_fab"].to_numpy(dtype=str)
        req_mask = jdf["requires_test_fab"].to_numpy(dtype=bool)
        diff_req = diff_all[req_mask]
        clusters_req = clusters_all[req_mask]
        fab_unc_cost = float(base_summary["fabcheck"]["uncertain_subset"]["mean_total_cost_krw10k"])
        dp_unc_cost = float(base_summary["exact_dp"]["uncertain_subset"]["mean_total_cost_krw10k"])
        realized_red_pct = (
            round((fab_unc_cost - dp_unc_cost) / fab_unc_cost * 100.0, 2)
            if fab_unc_cost > 0.0
            else 0.0
        )
        dp_comparison["paired_dp_vs_fabcheck"] = {
            "all_cost_saving_krw10k": _cluster_bootstrap_ci(
                clusters_all, diff_all, n_bootstrap=n_bootstrap, seed=seed + 301
            ),
            "uncertain_cost_saving_krw10k": _cluster_bootstrap_ci(
                clusters_req, diff_req, n_bootstrap=n_bootstrap, seed=seed + 302
            ),
            "uncertain_realized_reduction_pct": realized_red_pct,
            "uncertain_dp_cheaper_runs": int(np.sum(diff_req > 1e-6)),
            "uncertain_tie_runs": int(np.sum(np.abs(diff_req) <= 1e-6)),
            "uncertain_dp_costlier_runs": int(np.sum(diff_req < -1e-6)),
            "uncertain_total_runs": int(len(diff_req)),
        }

    # -----------------------------------------------------------------------
    # 섹션 2: 고결측 스트레스 벤치마크 + 결측률별 확률 신뢰성
    # -----------------------------------------------------------------------
    missing_conditions = [
        ("baseline_15pct", "baseline", None, 1),
        ("missing_30pct", "target_rate", 0.30, int(n_missing_seeds)),
        ("missing_50pct", "target_rate", 0.50, int(n_missing_seeds)),
        ("missing_100pct_wafermap_only", "full_100", 1.00, 1),
        ("subsystem_temperature", "subsystem_temperature", None, 1),
        ("subsystem_flow", "subsystem_flow", None, 1),
        ("subsystem_pressure", "subsystem_pressure", None, 1),
    ]

    stress_results: Dict[str, Any] = {}
    calibration_by_condition: Dict[str, Any] = {}
    quality_by_condition: Dict[str, Any] = {}

    for cond_idx, (cname, mode, target_r, n_seeds) in enumerate(missing_conditions):
        all_probs_list: List[np.ndarray] = []
        all_y_list: List[np.ndarray] = []
        run_frames: List[pd.DataFrame] = []
        actual_rates: List[float] = []
        c00_imm_err_count = 0
        total_imm_err_count = 0

        for s_i in range(n_seeds):
            m_seed = seed + 1000 * (cond_idx + 1) + s_i
            masked_df, act_rate = mask_sensor_dataframe(
                split_obs, mode=mode, target_rate=target_r, seed=m_seed
            )
            actual_rates.append(act_rate)
            if s_i == 0:
                quality_by_condition[cname] = assess_input_data_quality(masked_df)

            probs_m = predict_batch_nine_scenario(masked_df, artifact)
            all_probs_list.append(probs_m)
            all_y_list.append(y_true)

            runs_m, _ = _simulate_all_strategies(
                case_meta=split_obs,
                probs_matrix=probs_m,
                out_map=out_map,
                catalog=catalog,
                likelihood=likelihood_base,
                cfg=cfg,
                repeat_ids=repeat_ids,
                seed=seed + s_i,
                include_exact_dp=include_exact_dp,
                dp_hold_rate=DEFAULT_HOLD_RATE,
                compute_dp_expected_gap=False,
            )
            runs_m["mask_seed_idx"] = s_i
            run_frames.append(runs_m)

            # 즉시 종료 오답 중 C00 예측 쏠림 추적
            max_p = np.max(probs_m, axis=1)
            preds_m = np.argmax(probs_m, axis=1)
            imm_err_mask = (max_p >= cfg.confidence_threshold) & (preds_m != y_true)
            total_imm_err_count += int(np.sum(imm_err_mask))
            c00_imm_err_count += int(np.sum(imm_err_mask & (preds_m == 0)))

        cat_runs = pd.concat(run_frames, ignore_index=True)
        cat_probs = np.vstack(all_probs_list)
        cat_y = np.concatenate(all_y_list)

        strat_sum = _summarize_runs_table(cat_runs)
        fab_c = strat_sum["fabcheck"]["mean_total_cost_krw10k"]
        savings = {}
        for ref_s in ("random", "min_cost", "max_ig", "exact_dp"):
            if ref_s in strat_sum:
                rc = strat_sum[ref_s]["mean_total_cost_krw10k"]
                savings[f"vs_{ref_s}"] = round((rc - fab_c) / rc * 100.0, 2) if rc > 0.0 else None

        # run_group_id 단위 클러스터 통계 (다중 시드 반복을 독립 표본으로 부풀리지 않도록 클러스터 평균 선집계)
        fab_r = cat_runs[cat_runs["strategy"] == "fabcheck"]
        rnd_r = cat_runs[cat_runs["strategy"] == "random"]
        mig_r = cat_runs[cat_runs["strategy"] == "max_ig"]

        grp_fab = fab_r.groupby("run_group_id", sort=True)["total_cost_krw10k"].mean()
        grp_rnd = rnd_r.groupby("run_group_id", sort=True)["total_cost_krw10k"].mean()
        grp_mig = mig_r.groupby("run_group_id", sort=True)["total_cost_krw10k"].mean()
        grp_ids = grp_fab.index.to_numpy(dtype=str)

        ci_vs_rnd = _cluster_bootstrap_ci(
            grp_ids,
            (grp_rnd - grp_fab).to_numpy(dtype=float),
            n_bootstrap=n_bootstrap,
            seed=seed + 2000 + cond_idx * 10,
        )
        ci_vs_mig = _cluster_bootstrap_ci(
            grp_ids,
            (grp_mig - grp_fab).to_numpy(dtype=float),
            n_bootstrap=n_bootstrap,
            seed=seed + 2000 + cond_idx * 10 + 1,
        )

        dp_ci_vs_fab = None
        if include_exact_dp and "exact_dp" in strat_sum:
            dp_r = cat_runs[cat_runs["strategy"] == "exact_dp"]
            grp_dp = dp_r.groupby("run_group_id", sort=True)["total_cost_krw10k"].mean()
            dp_ci_vs_fab = _cluster_bootstrap_ci(
                grp_ids,
                (grp_fab - grp_dp).to_numpy(dtype=float),
                n_bootstrap=n_bootstrap,
                seed=seed + 2000 + cond_idx * 10 + 2,
            )

        stress_results[cname] = {
            "mode": mode,
            "n_mask_seeds": n_seeds,
            "actual_sensor_missing_rate": round(float(np.mean(actual_rates)), 4),
            "initial_ai_accuracy": round(float(np.mean(np.argmax(cat_probs, axis=1) == cat_y)), 4),
            "requires_test_rate": strat_sum["fabcheck"]["requires_test_rate"],
            "immediate_stop_error_cases_total": total_imm_err_count,
            "immediate_stop_error_predicted_c00": c00_imm_err_count,
            "strategies": strat_sum,
            "fabcheck_cost_savings_pct": savings,
            "cluster_paired_cost_saving_krw10k": {
                "fabcheck_vs_random": ci_vs_rnd,
                "fabcheck_vs_max_ig": ci_vs_mig,
                "exact_dp_vs_fabcheck": dp_ci_vs_fab,
            },
        }
        calibration_by_condition[cname] = compute_calibration_summary(cat_y, cat_probs)

    # -----------------------------------------------------------------------
    # 섹션 3: 검사 우도표 오차 민감도 분석
    # -----------------------------------------------------------------------
    likelihood_conditions = [
        ("baseline_0pp", 0.00),
        ("optimistic_plus_5pp", 0.05),
        ("conservative_minus_5pp", -0.05),
        ("conservative_minus_10pp", -0.10),
    ]
    likelihood_sensitivity: Dict[str, Any] = {}
    for l_idx, (lname, delta) in enumerate(likelihood_conditions):
        lik_mod = (
            likelihood_base if abs(delta) < 1e-12 else build_perturbed_likelihood(delta_pp=delta)
        )
        runs_l, _ = _simulate_all_strategies(
            case_meta=split_obs,
            probs_matrix=csv_probs,
            out_map=out_map,
            catalog=catalog,
            likelihood=lik_mod,
            cfg=cfg,
            repeat_ids=repeat_ids,
            seed=seed,
            include_exact_dp=include_exact_dp,
            dp_hold_rate=DEFAULT_HOLD_RATE,
            compute_dp_expected_gap=False,
        )
        lsum = _summarize_runs_table(runs_l)
        fab_l = lsum["fabcheck"]["mean_total_cost_krw10k"]
        sav_l = {}
        for ref_s in ("random", "min_cost", "max_ig", "exact_dp"):
            if ref_s in lsum:
                rc = lsum[ref_s]["mean_total_cost_krw10k"]
                sav_l[f"vs_{ref_s}"] = round((rc - fab_l) / rc * 100.0, 2) if rc > 0.0 else None

        # 우도표 교란 시 우도=0 에러 발생 건수 추적 (클리핑으로 0건이어야 함)
        zero_err_cnt = int((runs_l["stop_reason"] == "LIKELIHOOD_ZERO_ERROR").sum())
        likelihood_sensitivity[lname] = {
            "delta_pp": round(delta * 100.0, 1),
            "clip_bounds": [0.01, 0.99],
            "noisy_or_recomputed": abs(delta) >= 1e-12,
            "likelihood_zero_error_runs": zero_err_cnt,
            "strategies": lsum,
            "fabcheck_cost_savings_pct": sav_l,
        }

    # -----------------------------------------------------------------------
    # 섹션 4: 확률 신뢰성 보강 (Risk-Coverage Curve + 결측률별 ECE)
    # -----------------------------------------------------------------------
    # 기본(15%), 50%(시드 0), 100% 대표 Risk-Coverage Curve 산출
    rc_curves: Dict[str, Any] = {
        "baseline_15pct": compute_risk_coverage_curve(y_true, csv_probs),
    }
    for rc_name, rc_mode, rc_rate in (
        ("missing_50pct_seed0", "target_rate", 0.50),
        ("missing_100pct_wafermap_only", "full_100", 1.00),
    ):
        mdf, _ = mask_sensor_dataframe(split_obs, mode=rc_mode, target_rate=rc_rate, seed=seed + 999)
        pm = predict_batch_nine_scenario(mdf, artifact)
        rc_curves[rc_name] = compute_risk_coverage_curve(y_true, pm)

    report: Dict[str, Any] = {
        "split": split,
        "test_evaluated": split == "test",
        "n_cases": int(len(split_obs)),
        "n_run_groups": int(split_obs["run_group_id"].nunique()),
        "repeat_ids": list(repeat_ids),
        "seed": seed,
        "n_missing_seeds": int(n_missing_seeds),
        "n_bootstrap": int(n_bootstrap),
        "baseline_prob_repro_max_abs_diff": float(f"{max_repro_diff:.3e}"),
        "ai_only_and_strategy_comparison": ai_only_comparison,
        "exact_dp_offline_comparison": dp_comparison,
        "high_missingness_stress": stress_results,
        "likelihood_error_sensitivity": likelihood_sensitivity,
        "probability_reliability": {
            "risk_coverage_curves": rc_curves,
            "calibration_by_missingness": calibration_by_condition,
        },
        "input_data_quality_warnings": quality_by_condition,
        "caveats_and_limitations": [
            "본 검증은 합성 데이터(v2)와 가상 스트레스 조건(고결측 마스킹·우도 오차 교란) 기반이며 실제 반도체 팹 실측 성능이나 비용 절감 실적으로 해석할 수 없다.",
            "val 분할(360건)은 9-시나리오 모델 선택 및 Temperature Scaling에도 사용되었으므로, 본 리포트의 수치를 근거로 임계값이나 하이퍼파라미터를 사후 튜닝하지 않는다.",
            "100% 센서 결측 조건은 15% 결측 분포로 학습된 모델에 대한 분포 이동(Covariate Shift) 스트레스 실험이며, 결측 플래그 동시 활성화 및 중앙값 대치 영향으로 약한 불량이 C00(정상)으로 치우칠 수 있다.",
            "Exact DP(전략 E)는 기존 공식 Greedy 엔진(전략 D)을 대체하지 않는 오프라인 이론적 비교 기준선이다.",
        ],
    }

    if write_outputs:
        target_dir = output_dir if output_dir is not None else data_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        json_path = target_dir / f"stage6_robustness_report_{split}.json"
        md_path = target_dir / f"stage6_robustness_report_{split}.md"
        json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        md_path.write_text(render_robustness_markdown(report), encoding="utf-8")
        report["output_files"] = {"json": str(json_path), "markdown": str(md_path)}

    return report


def render_robustness_markdown(report: Mapping[str, Any]) -> str:
    """강건성·신뢰성·Exact DP 오프라인 비교 리포트를 한국어 Markdown으로 렌더링한다."""
    split = report["split"]
    lines: List[str] = [
        f"# FabCheck 6단계 강건성·신뢰성 검증 및 Exact DP 오프라인 비교 리포트 (`{split}`)",
        "",
        f"- 평가 분할: `{split}` (`{report['n_cases']}`건, 독립 `run_group_id` `{report['n_run_groups']}`개, 반복 `{report['repeat_ids']}`)",
        f"- 고결측 반복 시드 수(`30%`/`50%`): `{report['n_missing_seeds']}`개 (`run_group_id` 단위 클러스터 통계 적용)",
        f"- `test` 평가 여부: `{report['test_evaluated']}`",
        f"- 초기 확률 CSV 대비 배치 재추론 최대 오차: `{report['baseline_prob_repro_max_abs_diff']}`",
        "",
        "## 1. AI Only 기준선 vs 전략 A~D + E(Exact DP 오프라인)",
        "",
        "| 전략 | 전체 평균비용(만원) | 전체 정확도 | 진단완료·정답률 | 미해결률 | 추가검사대상 비용(만원) | 추가검사대상 정확도 | 추가검사대상 평균검사수 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    strats = report["ai_only_and_strategy_comparison"]["strategies"]
    for s in ALL_COMPARED_STRATEGIES:
        if s not in strats:
            continue
        d = strats[s]
        u = d["uncertain_subset"]
        lines.append(
            f"| {STRATEGY_LABELS[s]} | {d['mean_total_cost_krw10k']:.2f} | "
            f"{d['accuracy'] * 100:.2f}% | {d['resolved_and_correct_rate'] * 100:.2f}% | "
            f"{d['unresolved_rate'] * 100:.2f}% | {u['mean_total_cost_krw10k']:.2f} | "
            f"{u['accuracy'] * 100:.2f}% | {u['mean_tests']:.2f} |"
        )

    vs_ai = report["ai_only_and_strategy_comparison"]["fabcheck_vs_ai_only"]
    hv = report["ai_only_and_strategy_comparison"]["hold_scaling_verification"]
    lines.extend(
        [
            "",
            f"- **AI Only 대비 FabCheck(전략 D) 이득**: 전체 정확도 `+{vs_ai['all_accuracy_gain_pp']:.2f}%p`, "
            f"진단완료·정답률 `+{vs_ai['all_resolved_and_correct_gain_pp']:.2f}%p`, "
            f"추가 검사 대상 정확도 `+{vs_ai['uncertain_accuracy_gain_pp']:.2f}%p` "
            f"(전체 평균 추가 비용 `{vs_ai['all_added_cost_krw10k']:.2f}만 원`)",
            f"- **HOLD 3% 기대 정보이득 정합성 검증**: `IG_actual = 0.97 × IG_readable` "
            f"(최대 비율 오차 `{hv['max_scale_ratio_error']}`), "
            f"전체 `{hv['cases_checked']}`건 중 Greedy 추천 순위 일치 `{hv['ranking_identical_cases']}`건 (`{hv['ranking_identical_rate'] * 100:.2f}%`)",
        ]
    )

    dp_cmp = report["exact_dp_offline_comparison"]
    if dp_cmp.get("enabled"):
        sm = dp_cmp["solver_meta"]
        pd_dp = dp_cmp["paired_dp_vs_fabcheck"]
        lines.extend(
            [
                f"- **Exact DP(전략 E) 오프라인 비교**: 추가 검사 대상 실현 비용 절감률 "
                f"`{pd_dp['uncertain_realized_reduction_pct']:.2f}%`, "
                f"이론적 기대비용 절감률 `{sm.get('theoretical_expected_cost_reduction_pct', 0.0):.2f}%`, "
                f"대응 결과(저렴/동일/비쌈) = `{pd_dp['uncertain_dp_cheaper_runs']}` / "
                f"`{pd_dp['uncertain_tie_runs']}` / `{pd_dp['uncertain_dp_costlier_runs']}` "
                f"(총 `{pd_dp['uncertain_total_runs']}`회), "
                f"단건 풀이 중앙값 `{sm['solve_time_ms_median']:.2f}ms` (최대 `{sm['solve_time_ms_max']:.2f}ms`)",
            ]
        )

    lines.extend(
        [
            "",
            "## 2. 고결측 스트레스 벤치마크 (파생 피처 동시 마스킹 적용)",
            "",
            "| 조건 | 실결측률 | 시드수 | 초기AI 정확도 | 추가검사 비율 | AI Only 완료정답률 | FabCheck 비용(만원) | FabCheck 정확도 | Exact DP 비용(만원) | FabCheck vs 무작위 | FabCheck vs 최대IG |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )

    for cname, cdata in report["high_missingness_stress"].items():
        s = cdata["strategies"]
        dp_cost_str = (
            f"{s['exact_dp']['mean_total_cost_krw10k']:.2f}" if "exact_dp" in s else "-"
        )
        vs_r = cdata["fabcheck_cost_savings_pct"].get("vs_random")
        vs_m = cdata["fabcheck_cost_savings_pct"].get("vs_max_ig")
        vs_r_str = f"{vs_r:.2f}%" if vs_r is not None else "-"
        vs_m_str = f"{vs_m:.2f}%" if vs_m is not None else "-"
        lines.append(
            f"| `{cname}` | {cdata['actual_sensor_missing_rate'] * 100:.1f}% | "
            f"{cdata['n_mask_seeds']} | {cdata['initial_ai_accuracy'] * 100:.2f}% | "
            f"{cdata['requires_test_rate'] * 100:.2f}% | "
            f"{s['ai_only']['resolved_and_correct_rate'] * 100:.2f}% | "
            f"{s['fabcheck']['mean_total_cost_krw10k']:.2f} | "
            f"{s['fabcheck']['accuracy'] * 100:.2f}% | {dp_cost_str} | {vs_r_str} | {vs_m_str} |"
        )

    # 100% 결측 C00 쏠림 주석
    full100 = report["high_missingness_stress"].get("missing_100pct_wafermap_only")
    if full100:
        lines.extend(
            [
                "",
                f"- **100% 센서 결측(웨이퍼맵 단독) 주의 관찰**: 즉시 종료 오답 `{full100['immediate_stop_error_cases_total']}`건 중 "
                f"`{full100['immediate_stop_error_predicted_c00']}`건이 `C00`(정상)으로 예측됨 "
                "(15% 결측 분포로 학습된 모델의 분포 이동(Covariate Shift) 특성).",
            ]
        )

    lines.extend(
        [
            "",
            "## 3. 검사 우도표 오차 민감도 분석 (가상 스트레스 조건, Noisy-OR 재계산)",
            "",
            "| 우도 오차 조건 | 민감도·특이도 변화 | 우도=0 에러 | FabCheck 비용(만원) | FabCheck 정확도 | FabCheck 미해결률 | Exact DP 비용(만원) | FabCheck vs 무작위 | FabCheck vs 최대IG |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for lname, ldata in report["likelihood_error_sensitivity"].items():
        s = ldata["strategies"]
        dp_c = f"{s['exact_dp']['mean_total_cost_krw10k']:.2f}" if "exact_dp" in s else "-"
        vs_r = ldata["fabcheck_cost_savings_pct"].get("vs_random")
        vs_m = ldata["fabcheck_cost_savings_pct"].get("vs_max_ig")
        lines.append(
            f"| `{lname}` | {ldata['delta_pp']:+.1f}%p | {ldata['likelihood_zero_error_runs']} | "
            f"{s['fabcheck']['mean_total_cost_krw10k']:.2f} | "
            f"{s['fabcheck']['accuracy'] * 100:.2f}% | "
            f"{s['fabcheck']['unresolved_rate'] * 100:.2f}% | {dp_c} | "
            f"{f'{vs_r:.2f}%' if vs_r is not None else '-'} | "
            f"{f'{vs_m:.2f}%' if vs_m is not None else '-'} |"
        )

    lines.extend(
        [
            "",
            "## 4. 확률 신뢰성 보강 (결측률별 ECE 및 Risk-Coverage Curve)",
            "",
            "### 4-1. 조건별 초기 AI 확률 보정 지표",
            "",
            "| 조건 | 표본수 | 정확도 | Top-label ECE | Classwise ECE | Log-Loss | Brier Score | 평균 최대확률 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for cname, cal in report["probability_reliability"]["calibration_by_missingness"].items():
        lines.append(
            f"| `{cname}` | {cal['n_samples']} | {cal['accuracy'] * 100:.2f}% | "
            f"{cal['top_label_ece']:.4f} | {cal['classwise_ece']:.4f} | "
            f"{cal['log_loss']:.4f} | {cal['brier_score']:.4f} | {cal['mean_max_prob']:.4f} |"
        )

    rc_base = report["probability_reliability"]["risk_coverage_curves"]["baseline_15pct"]
    lines.extend(
        [
            "",
            f"### 4-2. 기본 조건(`baseline_15pct`) Risk-Coverage Curve (AURC = `{rc_base['aurc']:.6f}`)",
            "",
            "| 신뢰도 임계값 | 즉시종료 비율(Coverage) | 추가검사 회부율 | 즉시종료 선택정확도 | 즉시종료 오진율(Risk) | 즉시종료 오답 건수 |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for pt in rc_base["points"]:
        sa = f"{pt['selective_accuracy'] * 100:.2f}%" if pt["selective_accuracy"] is not None else "-"
        sr = f"{pt['selective_risk'] * 100:.2f}%" if pt["selective_risk"] is not None else "-"
        lines.append(
            f"| {pt['threshold']:.2f} | {pt['coverage'] * 100:.2f}% | "
            f"{pt['deferred_rate'] * 100:.2f}% | {sa} | {sr} | {pt['immediate_error_count']} |"
        )

    lines.extend(
        [
            "",
            "## 5. 입력 데이터 품질 경고 요약 (비파괴 진단)",
            "",
            "| 조건 | 평균 센서 결측률 | 경고 발동 사례 | 경고 발동률 | 고결측(>=30%) | 물리범위 이탈 | 파생값 모순 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for cname, q in report["input_data_quality_warnings"].items():
        wc = q["warning_counts"]
        lines.append(
            f"| `{cname}` | {q['mean_sensor_missing_rate'] * 100:.1f}% | "
            f"{q['any_warning_count']} / {q['n_cases']} | {q['any_warning_rate'] * 100:.2f}% | "
            f"{wc['HIGH_SENSOR_MISSINGNESS']} | {wc['PHYSICAL_RANGE_OUTLIER']} | "
            f"{wc['DERIVED_VALUE_INCONSISTENCY']} |"
        )

    lines.extend(["", "## 6. 적용 한계 및 주의사항", ""])
    for note in report["caveats_and_limitations"]:
        lines.append(f"- {note}")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="FabCheck 6단계 확장 강건성·신뢰성 검증 및 Exact DP 오프라인 비교"
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=REPO_ROOT / "data" / "generated" / "v2",
        help="v2 생성 데이터 디렉터리",
    )
    parser.add_argument(
        "--split",
        choices=("val", "test"),
        default="val",
        help="평가 분할 (기본: val, test는 --confirm-final-test 필수)",
    )
    parser.add_argument(
        "--confirm-final-test",
        action="store_true",
        help="최종 1회 test 평가 잠금 해제 플래그",
    )
    parser.add_argument(
        "--n-missing-seeds",
        type=int,
        default=20,
        help="30%/50% 고결측 반복 시드 수 (기본: 20)",
    )
    parser.add_argument(
        "--n-bootstrap",
        type=int,
        default=1000,
        help="run_group_id 클러스터 부트스트랩 반복 수 (기본: 1000)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="고정 난수 시드",
    )
    parser.add_argument(
        "--no-exact-dp",
        action="store_true",
        help="Exact DP 오프라인 비교 비활성화",
    )
    parser.add_argument(
        "--no-write",
        action="store_true",
        help="JSON/Markdown 리포트 파일을 저장하지 않음",
    )
    args = parser.parse_args()

    report = run_stage6_robustness(
        data_dir=args.data_dir,
        split=args.split,
        confirm_final_test=args.confirm_final_test,
        n_missing_seeds=args.n_missing_seeds,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
        include_exact_dp=not args.no_exact_dp,
        write_outputs=not args.no_write,
    )
    fab = report["ai_only_and_strategy_comparison"]["strategies"]["fabcheck"]
    ai0 = report["ai_only_and_strategy_comparison"]["strategies"]["ai_only"]
    print(
        f"[Stage6 Robustness:{report['split']}] "
        f"AI_Only acc={ai0['accuracy']:.4f} (resolved_ok={ai0['resolved_and_correct_rate']:.4f}) | "
        f"FabCheck cost={fab['mean_total_cost_krw10k']:.2f} acc={fab['accuracy']:.4f} "
        f"(resolved_ok={fab['resolved_and_correct_rate']:.4f})"
    )
    if "output_files" in report:
        print(f"Saved JSON: {report['output_files']['json']}")
        print(f"Saved MD  : {report['output_files']['markdown']}")


if __name__ == "__main__":
    main()
