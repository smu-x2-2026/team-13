"""FabCheck 4단계 · 하네스 기반 단일 가설 개선 반복 루프.

`docs/5-spec/prompts.md` 4단계 규칙을 엄격히 강제한다:
- 순서: 최다 오답 원인 분석 -> 단일 가설 1개 변경 -> 임시 후보 학습/보정 -> `eval_harness` 자동 채점
       -> IMPROVED면 채택 제안(공식 코드 자동 덮어쓰기 없음), REJECTED/UNCHANGED면 즉시 원복
- 최대 5회까지만 실행하며, **2회 연속 개선되지 않으면 즉시 중단**한다.
- 하네스 채점 기준과 테스트는 절대 변경하지 않으며, `test`(360건)는 전혀 접근하지 않는다.
- 실패한 시도까지 포함해 매 회차의 가설·변경 내용·앞뒤 숫자·판정을 `logs/run-log.md`에 기록한다.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import eval_harness as eh  # noqa: E402
from recommendation_engine import NINE_SCENARIOS  # noqa: E402
from train_cause_model_v2 import (  # noqa: E402
    DEFAULT_SEED,
    FEATURE_COLS_V2,
    NULLABLE_SENSOR_COLS,
    SensorImputer,
    Standardizer,
    build_feature_table_v2,
    fit_temperature_multiclass,
    log_loss_score,
    softmax,
)
from train_nine_scenario_model_v2 import (  # noqa: E402
    INTERACTION_BASE_COLS,
    build_interaction_features,
)

DEFAULT_DATA_DIR = REPO_ROOT / "data" / "generated" / "v2"
DEFAULT_BASELINE_PATH = REPO_ROOT / "docs" / "5-spec" / "baseline_val_metrics.json"
DEFAULT_LOG_PATH = REPO_ROOT / "logs" / "run-log.md"
MAX_ITERATIONS = 5
MAX_CONSECUTIVE_NO_IMPROVE = 2


class WeightedMultinomialLR:
    """표본 가중치를 지원하는 순수 NumPy L2 다항 로지스틱 회귀 (가설 실험용)."""

    def __init__(
        self, n_classes: int, l2: float = 0.05, lr: float = 0.20, max_iter: int = 1500
    ) -> None:
        self.n_classes = n_classes
        self.l2 = l2
        self.lr = lr
        self.max_iter = max_iter
        self.W: Optional[np.ndarray] = None
        self.b: Optional[np.ndarray] = None

    def fit(
        self, X: np.ndarray, y: np.ndarray, sample_weight: Optional[np.ndarray] = None
    ) -> "WeightedMultinomialLR":
        n, d = X.shape
        self.W = np.zeros((d, self.n_classes), dtype=float)
        self.b = np.zeros((1, self.n_classes), dtype=float)
        y_oh = np.eye(self.n_classes, dtype=float)[y]
        if sample_weight is None:
            sw = np.full((n, 1), 1.0 / n, dtype=float)
        else:
            w = np.asarray(sample_weight, dtype=float).reshape(-1, 1)
            sw = w / float(np.sum(w))
        vW = np.zeros_like(self.W)
        vb = np.zeros_like(self.b)
        beta = 0.85
        for _ in range(self.max_iter):
            probs = softmax(X @ self.W + self.b)
            diff = (probs - y_oh) * sw
            gW = X.T @ diff + self.l2 * self.W
            gb = np.sum(diff, axis=0, keepdims=True)
            vW = beta * vW + (1.0 - beta) * gW
            vb = beta * vb + (1.0 - beta) * gb
            self.W -= self.lr * vW
            self.b -= self.lr * vb
        return self

    def predict_logits(self, X: np.ndarray) -> np.ndarray:
        assert self.W is not None and self.b is not None
        return X @ self.W + self.b


def _load_train_val_only(data_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    """`train`과 `val` 분할만 불러온다 (`test` 라벨·행은 절대 참조하지 않음)."""
    raw_df = build_feature_table_v2(data_dir)
    splits_df = pd.read_csv(data_dir / "splits.csv")
    truth_df = pd.read_csv(data_dir / "truth.csv")

    merged = (
        raw_df.merge(splits_df[["case_id", "split"]], on="case_id", how="inner")
        .query("split in ('train', 'val')")
        .merge(truth_df[["case_id", "scenario_id", "is_compound"]], on="case_id", how="inner")
    )
    sc_idx = {s: i for i, s in enumerate(NINE_SCENARIOS)}
    merged["y"] = merged["scenario_id"].map(sc_idx).astype(int)

    tr = merged[merged["split"] == "train"].sort_values("case_id").reset_index(drop=True)
    va = merged[merged["split"] == "val"].sort_values("case_id").reset_index(drop=True)
    return tr, va, tr["y"].to_numpy(dtype=int), va["y"].to_numpy(dtype=int)


def _train_eval_hypothesis_probs(
    tr_raw: pd.DataFrame,
    va_raw: pd.DataFrame,
    y_tr: np.ndarray,
    y_va: np.ndarray,
    *,
    neutralize_partial_temp_diff: bool = False,
    l2: float = 0.05,
    add_missing_physics_interactions: bool = False,
    balanced_class_weights: bool = False,
    fine_temp_grid: bool = False,
) -> pd.DataFrame:
    """단일 가설 옵션 1개만 바꾼 후보 모델을 train에서 학습하고 val 확률 DataFrame을 반환한다."""
    imputer = SensorImputer().fit(tr_raw)
    tr = imputer.transform_df(tr_raw)
    va = imputer.transform_df(va_raw)

    if neutralize_partial_temp_diff:
        # temp_center_C 또는 temp_edge_C 중 하나라도 결측이면 가짜 온도차(실측-중앙값)를
        # train 정상 양쪽 관측 중앙값으로 중립화한다.
        both_obs_tr = (~tr_raw["temp_center_C"].isna()) & (~tr_raw["temp_edge_C"].isna())
        med_td = float(
            np.nanmedian((tr_raw.loc[both_obs_tr, "temp_center_C"] - tr_raw.loc[both_obs_tr, "temp_edge_C"]).to_numpy(dtype=float))
        )
        tr_partial = tr_raw["temp_center_C"].isna() | tr_raw["temp_edge_C"].isna()
        va_partial = va_raw["temp_center_C"].isna() | va_raw["temp_edge_C"].isna()
        tr.loc[tr_partial.to_numpy(), "temp_diff_C"] = med_td
        va.loc[va_partial.to_numpy(), "temp_diff_C"] = med_td

    X_tr_raw = tr[list(FEATURE_COLS_V2)].to_numpy(dtype=float)
    X_va_raw = va[list(FEATURE_COLS_V2)].to_numpy(dtype=float)

    scaler = Standardizer().fit(X_tr_raw)
    X_tr_std = scaler.transform(X_tr_raw)
    X_va_std = scaler.transform(X_va_raw)

    X_tr_int_raw = build_interaction_features(X_tr_std, FEATURE_COLS_V2, INTERACTION_BASE_COLS)
    X_va_int_raw = build_interaction_features(X_va_std, FEATURE_COLS_V2, INTERACTION_BASE_COLS)

    if add_missing_physics_interactions:
        miss_cols = (
            "temp_center_C_missing",
            "temp_edge_C_missing",
            "edge_flow_pct_missing",
            "repeat_meas_std_nm_missing",
        )
        phys_cols = ("gap_nm", "NU_pct")
        m_idxs = [FEATURE_COLS_V2.index(c) for c in miss_cols]
        p_idxs = [FEATURE_COLS_V2.index(c) for c in phys_cols]
        tr_ex = [
            (X_tr_std[:, mi] * X_tr_std[:, pi]).reshape(-1, 1)
            for mi in m_idxs
            for pi in p_idxs
        ]
        va_ex = [
            (X_va_std[:, mi] * X_va_std[:, pi]).reshape(-1, 1)
            for mi in m_idxs
            for pi in p_idxs
        ]
        X_tr_int_raw = np.hstack([X_tr_int_raw] + tr_ex)
        X_va_int_raw = np.hstack([X_va_int_raw] + va_ex)

    int_scaler = Standardizer().fit(X_tr_int_raw)
    X_tr = int_scaler.transform(X_tr_int_raw)
    X_va = int_scaler.transform(X_va_int_raw)

    sw = None
    if balanced_class_weights:
        counts = np.bincount(y_tr, minlength=len(NINE_SCENARIOS)).astype(float)
        inv = len(y_tr) / (len(NINE_SCENARIOS) * np.maximum(counts, 1.0))
        sw = inv[y_tr]

    model = WeightedMultinomialLR(
        n_classes=len(NINE_SCENARIOS), l2=l2, lr=0.20, max_iter=1500
    ).fit(X_tr, y_tr, sample_weight=sw)
    va_logits = model.predict_logits(X_va)

    if fine_temp_grid:
        temps = np.linspace(0.10, 2.00, 381)
        best_t = 1.0
        best_nll = float("inf")
        for t in temps:
            nll = log_loss_score(y_va, softmax(va_logits / float(t)))
            if nll < best_nll:
                best_nll = nll
                best_t = float(t)
        temp = best_t
    else:
        temp = fit_temperature_multiclass(va_logits, y_va)

    va_probs = softmax(va_logits / temp)
    out_df = pd.DataFrame({"case_id": va["case_id"].astype(str), "split": "val"})
    for j, s in enumerate(NINE_SCENARIOS):
        out_df[f"p_{s}"] = va_probs[:, j]
    return out_df


def build_default_hypotheses() -> List[Dict[str, Any]]:
    """최다 오답 원인(C02, M03) 분석에 기반한 단일 가설 5종."""
    return [
        {
            "id": "H1",
            "target_cause": "C02/M03/C01 (한쪽 온도 센서 결측 4건)",
            "hypothesis": "temp_center_C 또는 temp_edge_C 한쪽만 결측일 때 발생하는 가짜 temp_diff_C(실측-중앙값)를 train 양측 관측 중앙값으로 중립화하면 C02->C01 등 오분류가 줄어든다.",
            "change": "단일 변경: 한쪽 온도 센서 결측 시 temp_diff_C 중립화 (l2=0.05 등 나머지 고정)",
            "params": {"neutralize_partial_temp_diff": True},
        },
        {
            "id": "H2",
            "target_cause": "C02/M02 경계 (edge_flow_pct 결측 2건)",
            "hypothesis": "핵심 결측 플래그(온도·유량·반복성)와 웨이퍼맵(gap_nm, NU_pct)의 교호작용 항 8개를 추가하면 센서 결측 시 웨이퍼맵 기반 보정 판별력이 올라간다.",
            "change": "단일 변경: 결측×웨이퍼맵 교호작용 8피처 추가 (68->76피처, 나머지 고정)",
            "params": {"add_missing_physics_interactions": True},
        },
        {
            "id": "H3",
            "target_cause": "C02/M03 (L2 과소적합 점검)",
            "hypothesis": "L2 정규화를 0.05에서 0.02로 낮추면 약한/복합 경계의 결정력이 높아져 Log-Loss와 원인 적중률이 개선된다.",
            "change": "단일 변경: Multinomial LR L2 정규화 0.05 -> 0.02",
            "params": {"l2": 0.02},
        },
        {
            "id": "H4",
            "target_cause": "M03 (복합 시나리오 표본비 1:2 불균형)",
            "hypothesis": "단일(48건) 대비 복합(24건)의 2:1 표본 불균형을 역빈도 클래스 가중치로 보정하면 M03 등 복합 원인 Recall이 개선된다.",
            "change": "단일 변경: 학습 손실에 역빈도 클래스 가중치 적용",
            "params": {"balanced_class_weights": True},
        },
        {
            "id": "H5",
            "target_cause": "고확신 즉시 종료 오답 (C02 90.5%/91.4%)",
            "hypothesis": "Temperature Scaling 격자를 0.005 단위로 세밀화하면 확률 보정(Log-Loss/ECE)이 미세 개선된다.",
            "change": "단일 변경: Temperature 탐색 격자 세밀화 (0.10~2.00, step 0.005)",
            "params": {"fine_temp_grid": True},
        },
    ]


def run_improvement_loop(
    data_dir: Path = DEFAULT_DATA_DIR,
    baseline_path: Path = DEFAULT_BASELINE_PATH,
    hypotheses: Optional[Sequence[Mapping[str, Any]]] = None,
    max_iterations: int = MAX_ITERATIONS,
    max_consecutive_no_improve: int = MAX_CONSECUTIVE_NO_IMPROVE,
    log_path: Optional[Path] = DEFAULT_LOG_PATH,
) -> Dict[str, Any]:
    """단일 가설 개선 반복 루프를 실행하고 성공·실패 시도를 모두 기록한다."""
    baseline = eh.load_baseline(baseline_path)
    tr_raw, va_raw, y_tr, y_va = _load_train_val_only(data_dir)
    hyps = list(hypotheses) if hypotheses is not None else build_default_hypotheses()

    b_ai = baseline["initial_ai"]
    b_fab = baseline["stage4_strategies"]["fabcheck"]

    records: List[Dict[str, Any]] = []
    consecutive_no_improve = 0
    stopped_early_reason: Optional[str] = None
    accepted_proposals: List[Dict[str, Any]] = []

    for idx, hyp in enumerate(hyps[:max_iterations], start=1):
        cand_probs = _train_eval_hypothesis_probs(
            tr_raw, va_raw, y_tr, y_va, **dict(hyp["params"])
        )
        cand_metrics = eh.evaluate_candidate(
            data_dir=data_dir, split="val", candidate_probs_df=cand_probs
        )
        verdict = eh.compare_against_baseline(cand_metrics, baseline)

        c_ai = cand_metrics["initial_ai"]
        c_fab = cand_metrics["stage4_strategies"]["fabcheck"]

        if verdict["status"] == "IMPROVED":
            action = "PROPOSE_ADOPT (공식 코드 미덮어쓰기, 승인 대기)"
            consecutive_no_improve = 0
            accepted_proposals.append(
                {
                    "iteration": idx,
                    "id": hyp["id"],
                    "change": hyp["change"],
                    "improved_metrics": verdict["improved_metrics"],
                    "deltas": verdict["deltas"],
                }
            )
        else:
            action = "REVERTED (미채택·원복)"
            consecutive_no_improve += 1

        rec = {
            "iteration": idx,
            "id": hyp["id"],
            "target_cause": hyp["target_cause"],
            "hypothesis": hyp["hypothesis"],
            "change": hyp["change"],
            "before": {
                "log_loss": b_ai["log_loss"],
                "ece": b_ai["top_label_ece"],
                "init_acc": b_ai["accuracy"],
                "fab_acc": b_fab["accuracy"],
                "fab_cost": b_fab["mean_total_cost_krw10k"],
                "c02_recall": baseline["per_scenario"]["C02"]["initial_recall"],
                "m03_recall": baseline["per_scenario"]["M03"]["initial_recall"],
            },
            "after": {
                "log_loss": c_ai["log_loss"],
                "ece": c_ai["top_label_ece"],
                "init_acc": c_ai["accuracy"],
                "fab_acc": c_fab["accuracy"],
                "fab_cost": c_fab["mean_total_cost_krw10k"],
                "c02_recall": cand_metrics["per_scenario"]["C02"]["initial_recall"],
                "m03_recall": cand_metrics["per_scenario"]["M03"]["initial_recall"],
            },
            "verdict": verdict["status"],
            "passed_harness": verdict["passed"],
            "improved_metrics": verdict["improved_metrics"],
            "rejection_reasons": verdict["rejection_reasons"],
            "action": action,
            "consecutive_no_improve": consecutive_no_improve,
        }
        records.append(rec)

        if consecutive_no_improve >= max_consecutive_no_improve:
            stopped_early_reason = (
                f"{max_consecutive_no_improve}회 연속 미개선으로 규칙에 따라 자동 중단 "
                f"(실행 회차: {idx}/{min(len(hyps), max_iterations)})"
            )
            break

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "split": "val",
        "test_accessed": False,
        "max_iterations": max_iterations,
        "max_consecutive_no_improve": max_consecutive_no_improve,
        "iterations_executed": len(records),
        "stopped_early_reason": stopped_early_reason,
        "accepted_proposals": accepted_proposals,
        "records": records,
    }

    if log_path is not None:
        append_to_run_log(summary, log_path)

    return summary


def append_to_run_log(summary: Mapping[str, Any], log_path: Path) -> None:
    """가설·변경·앞뒤 숫자·판정을 실패 시도 포함 전량 `logs/run-log.md`에 추가 기록한다."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    existing = log_path.read_text(encoding="utf-8") if log_path.exists() else "# 실행 기록\n"

    lines: List[str] = [
        "",
        f"## 4단계 하네스 기반 개선 반복 기록 (`{summary['timestamp_utc']}`, `val` 360건, `test` 미접근)",
        "",
        f"- 규칙: 1회 1가설 · 최대 `{summary['max_iterations']}`회 · `{summary['max_consecutive_no_improve']}`회 연속 미개선 시 중단 · 하네스 기준/테스트 무변경",
        f"- 실행 결과: 총 `{summary['iterations_executed']}`회 실행 / 채택 제안 `{len(summary['accepted_proposals'])}`건",
    ]
    if summary.get("stopped_early_reason"):
        lines.append(f"- 중단 사유: {summary['stopped_early_reason']}")

    lines.extend(
        [
            "",
            "| 회차 | ID | 대상 원인 | 바꾼 것 (단일 가설) | Log-Loss (전→후) | ECE (전→후) | 초기정확도 (전→후) | FabCheck 정확도/비용 (전→후) | 판정 및 조치 |",
            "|---:|---|---|---|---:|---:|---:|---|---|",
        ]
    )

    for rec in summary["records"]:
        b, a = rec["before"], rec["after"]
        reason_tail = ""
        if rec["rejection_reasons"]:
            reason_tail = f" / 사유: {'; '.join(rec['rejection_reasons'][:2])}"
        elif rec["improved_metrics"]:
            reason_tail = f" / 개선: {', '.join(rec['improved_metrics'])}"
        lines.append(
            f"| {rec['iteration']} | {rec['id']} | {rec['target_cause']} | {rec['change']} | "
            f"{b['log_loss']:.4f} → {a['log_loss']:.4f} | "
            f"{b['ece']:.4f} → {a['ece']:.4f} | "
            f"{b['init_acc']:.4f} → {a['init_acc']:.4f} | "
            f"{b['fab_acc']:.4f} ({b['fab_cost']:.2f}만) → {a['fab_acc']:.4f} ({a['fab_cost']:.2f}만) | "
            f"**{rec['verdict']}** ({rec['action']}){reason_tail} |"
        )

    lines.append("")
    for rec in summary["records"]:
        lines.append(f"- **{rec['id']} 가설**: {rec['hypothesis']}")
        if rec["rejection_reasons"]:
            lines.append(f"  - 탈락/미개선 상세: `{' | '.join(rec['rejection_reasons'])}`")
    lines.append("")

    combined = existing.rstrip("\n") + "\n" + "\n".join(lines)
    log_path.write_text(combined, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="FabCheck 4단계 하네스 기반 개선 반복 루프")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE_PATH)
    parser.add_argument("--log-path", type=Path, default=DEFAULT_LOG_PATH)
    parser.add_argument("--max-iterations", type=int, default=MAX_ITERATIONS)
    parser.add_argument("--max-consecutive-no-improve", type=int, default=MAX_CONSECUTIVE_NO_IMPROVE)
    parser.add_argument("--no-log", action="store_true", help="logs/run-log.md에 기록하지 않음")
    args = parser.parse_args()

    res = run_improvement_loop(
        data_dir=args.data_dir,
        baseline_path=args.baseline,
        max_iterations=args.max_iterations,
        max_consecutive_no_improve=args.max_consecutive_no_improve,
        log_path=None if args.no_log else args.log_path,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
