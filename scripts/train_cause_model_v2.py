"""FabCheck v2 현실화 시나리오 AI 원인 확률 추정 모델 학습·보정·검증 파이프라인.

v1 산출물(data/generated/)을 전혀 건드리지 않고 data/generated/v2/ 데이터로
두 가지 v2 트랙을 학습·검증한다.

- Track 1 (`v2_noisy_single`): 단일 원인 부분집합(1,440건) + 센서 드리프트/15% 결측.
  v1과 동일한 16열 스키마 CSV(`initial_probabilities_v2_noisy_single.csv`)를 출력하여
  4~6단계 팀원이 알고리즘 수정 없이 바로 교체 연동할 수 있도록 한다.
- Track 2 (`v2_multi_cause`): 단일 6종 + 복합 3쌍(1,800건) 전체에 대해
  원인별 독립 이진 분류기(sigmoid L2 로지스틱 회귀 + 원인별 Temperature Scaling)를 학습하여
  복합 불량 동시 발생 확률(`p_C01`~`p_C05`)과 정상 확률(`p_C00_normal`)을 추정한다.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

SINGLE_CAUSES: Tuple[str, ...] = ("C00", "C01", "C02", "C03", "C04", "C05")
FAULT_CAUSES: Tuple[str, ...] = ("C01", "C02", "C03", "C04", "C05")
DEFAULT_SEED = 20260402

NULLABLE_SENSOR_COLS: Tuple[str, ...] = (
    "temp_center_C",
    "temp_edge_C",
    "total_flow_sccm",
    "edge_flow_pct",
    "pressure_Torr",
    "time_s",
    "pressure_osc_pp_Torr",
    "pressure_std_Torr",
    "repeat_meas_std_nm",
)
MISSING_FLAG_COLS: Tuple[str, ...] = tuple(f"{c}_missing" for c in NULLABLE_SENSOR_COLS)

BASE_FEATURE_COLS: Tuple[str, ...] = (
    "temp_center_C",
    "temp_edge_C",
    "temp_diff_C",
    "total_flow_sccm",
    "edge_flow_pct",
    "pressure_Torr",
    "time_s",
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
    "pressure_mean_err_Torr",
    "pressure_osc_pp_Torr",
    "pressure_std_Torr",
    "repeat_meas_std_nm",
)

FEATURE_COLS_V2: Tuple[str, ...] = BASE_FEATURE_COLS + MISSING_FLAG_COLS

FORBIDDEN_INPUT_COLS = frozenset(
    {
        "case_id",
        "wafer_id",
        "lot_id",
        "slot",
        "start_time",
        "chamber",
        "run_group_id",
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
        "seed",
        "split",
    }
)


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_v = np.exp(shifted)
    return exp_v / np.sum(exp_v, axis=1, keepdims=True)


def sigmoid(logits: np.ndarray) -> np.ndarray:
    clipped = np.clip(logits, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def entropy_bits(probs: np.ndarray) -> np.ndarray:
    p = np.clip(probs, 1e-12, 1.0)
    return -np.sum(probs * np.log2(p), axis=1)


def binary_entropy_bits(probs: np.ndarray) -> np.ndarray:
    p = np.clip(probs, 1e-12, 1.0 - 1e-12)
    return -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))


def log_loss_score(y_true: np.ndarray, probs: np.ndarray) -> float:
    p = np.clip(probs[np.arange(len(y_true)), y_true], 1e-12, 1.0)
    return float(-np.mean(np.log(p)))


def brier_score_multiclass(y_true: np.ndarray, probs: np.ndarray, n_classes: int) -> float:
    one_hot = np.eye(n_classes, dtype=float)[y_true]
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def expected_calibration_error(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    conf = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    acc = (preds == y_true).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (conf >= lo) & (conf <= hi) if i == 0 else (conf > lo) & (conf <= hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(acc[mask])) - float(np.mean(conf[mask])))
    return float(ece)


def binary_log_loss(y_true: np.ndarray, probs: np.ndarray) -> float:
    p = np.clip(probs, 1e-12, 1.0 - 1e-12)
    return float(-np.mean(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p)))


def binary_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (probs >= lo) & (probs <= hi) if i == 0 else (probs > lo) & (probs <= hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(y_true[mask])) - float(np.mean(probs[mask])))
    return float(ece)


def binary_roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """순수 NumPy 기반 Mann-Whitney U 순위 공식 ROC-AUC."""
    y = y_true.astype(int)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(scores)
    sorted_s = scores[order]
    ranks = np.empty(len(scores), dtype=float)
    i = 0
    while i < len(sorted_s):
        j = i
        while j + 1 < len(sorted_s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    sum_pos_ranks = float(np.sum(ranks[y == 1]))
    auc = (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def classification_metrics(
    y_true: np.ndarray, probs: np.ndarray, class_names: Tuple[str, ...] = SINGLE_CAUSES
) -> Dict[str, Any]:
    n_classes = len(class_names)
    preds = np.argmax(probs, axis=1)
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for yt, yp in zip(y_true, preds):
        cm[int(yt), int(yp)] += 1

    per_class: Dict[str, Dict[str, float]] = {}
    f1s: List[float] = []
    recalls: List[float] = []
    for idx, cname in enumerate(class_names):
        tp = int(cm[idx, idx])
        fp = int(cm[:, idx].sum() - tp)
        fn = int(cm[idx, :].sum() - tp)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[cname] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": int(cm[idx, :].sum()),
        }
        f1s.append(f1)
        recalls.append(rec)

    return {
        "accuracy": round(float(np.mean(preds == y_true)), 4),
        "macro_recall": round(float(np.mean(recalls)), 4),
        "macro_f1": round(float(np.mean(f1s)), 4),
        "log_loss": round(log_loss_score(y_true, probs), 4),
        "brier_score": round(brier_score_multiclass(y_true, probs, n_classes), 4),
        "ece": round(expected_calibration_error(y_true, probs), 4),
        "mean_entropy_bits": round(float(np.mean(entropy_bits(probs))), 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def binary_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> Dict[str, Any]:
    preds = (probs >= threshold).astype(int)
    tp = int(np.sum((y_true == 1) & (preds == 1)))
    fp = int(np.sum((y_true == 0) & (preds == 1)))
    fn = int(np.sum((y_true == 1) & (preds == 0)))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "roc_auc": round(binary_roc_auc(y_true, probs), 4),
        "bce_loss": round(binary_log_loss(y_true, probs), 4),
        "brier_score": round(float(np.mean((probs - y_true) ** 2)), 4),
        "ece": round(binary_ece(y_true, probs), 4),
        "support_pos": int(np.sum(y_true == 1)),
    }


def build_feature_table_v2(data_dir: Path) -> pd.DataFrame:
    """검사 전 관측 테이블만으로 원시 피처 테이블을 구성한다 (결측 NaN 보존)."""
    cases = pd.read_csv(data_dir / "cases.csv")
    wafers = pd.read_csv(data_dir / "wafers.csv")
    points = pd.read_csv(data_dir / "points.csv")
    proc = pd.read_csv(data_dir / "process_log_summary.csv")

    rad_stats = (
        points.groupby(["wafer_id", "radius_mm"])["thickness_nm"]
        .agg(["mean", "std"])
        .unstack("radius_mm")
    )
    radial_df = pd.DataFrame(index=rad_stats.index)
    for r in (35, 70, 105, 140):
        radial_df[f"r{r}_mean_nm"] = rad_stats[("mean", r)]
    for r in (70, 105, 140):
        radial_df[f"r{r}_std_nm"] = rad_stats[("std", r)]
    radial_df = radial_df.reset_index()

    df = (
        cases[["case_id", "wafer_id", "lot_id", "run_group_id", "chamber"]]
        .merge(wafers, on=["wafer_id", "lot_id", "chamber"], how="inner")
        .merge(radial_df, on="wafer_id", how="inner")
        .merge(proc, on="case_id", how="inner")
    )
    if not FORBIDDEN_INPUT_COLS.isdisjoint(set(FEATURE_COLS_V2)):
        raise ValueError("FEATURE_COLS_V2에 금지된 식별자 또는 정답 열이 포함되었습니다.")
    return df


class SensorImputer:
    """train 분할에서만 센서 중앙값을 추정하고 결측 플래그+파생 변수를 생성한다."""

    def __init__(self) -> None:
        self.medians_: Dict[str, float] = {}

    def fit(self, df: pd.DataFrame) -> "SensorImputer":
        self.medians_ = {}
        for col in NULLABLE_SENSOR_COLS:
            self.medians_[col] = float(np.nanmedian(df[col].to_numpy(dtype=float)))
        return self

    def transform_df(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        for col in NULLABLE_SENSOR_COLS:
            is_miss = out[col].isna()
            out[f"{col}_missing"] = is_miss.astype(float)
            out[col] = out[col].fillna(self.medians_[col]).astype(float)
        out["temp_diff_C"] = out["temp_center_C"] - out["temp_edge_C"]
        out["pressure_mean_err_Torr"] = out["pressure_Torr"] - 2.0
        return out

    def transform_dict(self, feature_dict: Dict[str, Any]) -> np.ndarray:
        vals: Dict[str, float] = {}
        for col in NULLABLE_SENSOR_COLS:
            raw = feature_dict.get(col, np.nan)
            is_miss = raw is None or (isinstance(raw, float) and np.isnan(raw)) or pd.isna(raw)
            vals[f"{col}_missing"] = 1.0 if is_miss else 0.0
            vals[col] = self.medians_[col] if is_miss else float(raw)
        vals["temp_diff_C"] = vals["temp_center_C"] - vals["temp_edge_C"]
        vals["pressure_mean_err_Torr"] = vals["pressure_Torr"] - 2.0
        for col in BASE_FEATURE_COLS:
            if col not in vals:
                vals[col] = float(feature_dict[col])
        return np.array([vals[c] for c in FEATURE_COLS_V2], dtype=float)

    def to_dict(self) -> Dict[str, float]:
        return dict(self.medians_)

    @classmethod
    def from_dict(cls, medians: Dict[str, float]) -> "SensorImputer":
        imp = cls()
        imp.medians_ = {k: float(v) for k, v in medians.items()}
        return imp


class Standardizer:
    """train 분할에서만 평균·표준편차를 추정하는 표준화 변환기."""

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "Standardizer":
        self.mean_ = np.mean(X, axis=0)
        std = np.std(X, axis=0)
        self.std_ = np.where(std < 1e-8, 1.0, std)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.std_ is not None
        return (X - self.mean_) / self.std_

    def to_dict(self) -> Dict[str, List[float]]:
        assert self.mean_ is not None and self.std_ is not None
        return {"mean": self.mean_.tolist(), "std": self.std_.tolist()}


class MultinomialLogisticRegressionNP:
    """순수 NumPy 기반 L2 정규화 다항 로지스틱 회귀."""

    def __init__(
        self, n_classes: int, l2: float = 0.05, lr: float = 0.25, max_iter: int = 1200
    ) -> None:
        self.n_classes = n_classes
        self.l2 = l2
        self.lr = lr
        self.max_iter = max_iter
        self.W: np.ndarray | None = None
        self.b: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MultinomialLogisticRegressionNP":
        n, d = X.shape
        self.W = np.zeros((d, self.n_classes), dtype=float)
        self.b = np.zeros((1, self.n_classes), dtype=float)
        y_oh = np.eye(self.n_classes, dtype=float)[y]
        vW = np.zeros_like(self.W)
        vb = np.zeros_like(self.b)
        beta = 0.85
        for _ in range(self.max_iter):
            probs = softmax(X @ self.W + self.b)
            diff = (probs - y_oh) / n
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

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return softmax(self.predict_logits(X))

    def to_dict(self) -> Dict[str, Any]:
        assert self.W is not None and self.b is not None
        return {"model_type": "logistic_regression", "W": self.W.tolist(), "b": self.b.tolist()}


class BinaryLogisticRegressionNP:
    """순수 NumPy 기반 L2 정규화 이진 로지스틱 회귀 (멀티라벨 독립 분류용)."""

    def __init__(self, l2: float = 0.04, lr: float = 0.25, max_iter: int = 1200) -> None:
        self.l2 = l2
        self.lr = lr
        self.max_iter = max_iter
        self.w: np.ndarray | None = None
        self.b: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "BinaryLogisticRegressionNP":
        n, d = X.shape
        y_f = y.astype(float)
        self.w = np.zeros(d, dtype=float)
        self.b = 0.0
        vw = np.zeros_like(self.w)
        vb = 0.0
        beta = 0.85
        for _ in range(self.max_iter):
            probs = sigmoid(X @ self.w + self.b)
            diff = (probs - y_f) / n
            gw = X.T @ diff + self.l2 * self.w
            gb = float(np.sum(diff))
            vw = beta * vw + (1.0 - beta) * gw
            vb = beta * vb + (1.0 - beta) * gb
            self.w -= self.lr * vw
            self.b -= self.lr * vb
        return self

    def predict_logits(self, X: np.ndarray) -> np.ndarray:
        assert self.w is not None
        return X @ self.w + self.b

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return sigmoid(self.predict_logits(X))

    def to_dict(self) -> Dict[str, Any]:
        assert self.w is not None
        return {"w": self.w.tolist(), "b": float(self.b)}


class DecisionTreeClassifierNP:
    """순수 NumPy 기반 CART 결정트리."""

    def __init__(
        self,
        n_classes: int,
        max_depth: int = 6,
        min_samples_leaf: int = 4,
        max_features: int = 6,
        alpha: float = 0.5,
    ) -> None:
        self.n_classes = n_classes
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.alpha = alpha
        self.tree_: Dict[str, Any] = {}

    def _gini(self, counts: np.ndarray) -> float:
        total = counts.sum()
        if total == 0:
            return 0.0
        p = counts / total
        return float(1.0 - np.sum(p * p))

    def _leaf(self, y: np.ndarray) -> Dict[str, Any]:
        counts = np.bincount(y, minlength=self.n_classes).astype(float)
        probs = (counts + self.alpha) / (counts.sum() + self.alpha * self.n_classes)
        return {"leaf": True, "probs": probs.tolist()}

    def _build(
        self, X: np.ndarray, y: np.ndarray, depth: int, rng: np.random.Generator
    ) -> Dict[str, Any]:
        n, d = X.shape
        if depth >= self.max_depth or n < 2 * self.min_samples_leaf or np.unique(y).size == 1:
            return self._leaf(y)
        feat_idx = rng.choice(d, size=min(self.max_features, d), replace=False)
        best_gini = float("inf")
        best_feat = -1
        best_thr = 0.0
        for f in feat_idx:
            col = X[:, f]
            uniq = np.unique(col)
            if uniq.size < 2:
                continue
            thresholds = (
                np.quantile(col, np.linspace(0.08, 0.92, 16))
                if uniq.size > 16
                else 0.5 * (uniq[:-1] + uniq[1:])
            )
            for thr in thresholds:
                left_mask = col <= thr
                n_left = int(np.sum(left_mask))
                n_right = n - n_left
                if n_left < self.min_samples_leaf or n_right < self.min_samples_leaf:
                    continue
                g_left = self._gini(np.bincount(y[left_mask], minlength=self.n_classes))
                g_right = self._gini(np.bincount(y[~left_mask], minlength=self.n_classes))
                weighted = (n_left * g_left + n_right * g_right) / n
                if weighted < best_gini:
                    best_gini = weighted
                    best_feat = int(f)
                    best_thr = float(thr)
        if best_feat == -1:
            return self._leaf(y)
        left_mask = X[:, best_feat] <= best_thr
        return {
            "leaf": False,
            "feat": best_feat,
            "thr": best_thr,
            "left": self._build(X[left_mask], y[left_mask], depth + 1, rng),
            "right": self._build(X[~left_mask], y[~left_mask], depth + 1, rng),
        }

    def fit(self, X: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> "DecisionTreeClassifierNP":
        self.tree_ = self._build(X, y, 0, rng)
        return self

    def _predict_one(self, row: np.ndarray, node: Dict[str, Any]) -> List[float]:
        while not node["leaf"]:
            node = node["left"] if row[node["feat"]] <= node["thr"] else node["right"]
        return node["probs"]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.array([self._predict_one(row, self.tree_) for row in X], dtype=float)


class RandomForestClassifierNP:
    """순수 NumPy 기반 랜덤 포레스트 분류기."""

    def __init__(
        self,
        n_classes: int,
        n_estimators: int = 60,
        max_depth: int = 6,
        min_samples_leaf: int = 4,
        seed: int = DEFAULT_SEED,
    ) -> None:
        self.n_classes = n_classes
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.seed = seed
        self.trees_: List[DecisionTreeClassifierNP] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RandomForestClassifierNP":
        rng = np.random.default_rng(self.seed)
        n, d = X.shape
        max_features = max(2, int(round(np.sqrt(d))))
        self.trees_ = []
        for _ in range(self.n_estimators):
            idx = rng.integers(0, n, size=n)
            tree = DecisionTreeClassifierNP(
                n_classes=self.n_classes,
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                max_features=max_features,
            ).fit(X[idx], y[idx], rng)
            self.trees_.append(tree)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        all_p = np.mean([t.predict_proba(X) for t in self.trees_], axis=0)
        return all_p / np.sum(all_p, axis=1, keepdims=True)

    def predict_logits(self, X: np.ndarray) -> np.ndarray:
        probs = np.clip(self.predict_proba(X), 1e-12, 1.0)
        return np.log(probs)

    def to_dict(self) -> Dict[str, Any]:
        return {"model_type": "random_forest", "trees": [t.tree_ for t in self.trees_]}


def fit_temperature_multiclass(logits_val: np.ndarray, y_val: np.ndarray) -> float:
    grid = np.linspace(0.25, 4.0, 151)
    best_t = 1.0
    best_loss = float("inf")
    for t in grid:
        loss = log_loss_score(y_val, softmax(logits_val / t))
        if loss < best_loss:
            best_loss = loss
            best_t = float(t)
    fine = np.linspace(max(0.15, best_t - 0.1), best_t + 0.1, 81)
    for t in fine:
        loss = log_loss_score(y_val, softmax(logits_val / t))
        if loss < best_loss:
            best_loss = loss
            best_t = float(t)
    return round(best_t, 4)


def fit_temperature_binary(logits_val: np.ndarray, y_val: np.ndarray) -> float:
    grid = np.linspace(0.25, 4.0, 151)
    best_t = 1.0
    best_loss = float("inf")
    for t in grid:
        loss = binary_log_loss(y_val, sigmoid(logits_val / t))
        if loss < best_loss:
            best_loss = loss
            best_t = float(t)
    fine = np.linspace(max(0.15, best_t - 0.1), best_t + 0.1, 81)
    for t in fine:
        loss = binary_log_loss(y_val, sigmoid(logits_val / t))
        if loss < best_loss:
            best_loss = loss
            best_t = float(t)
    return round(best_t, 4)


def _compute_c00_baseline(
    tr_raw: pd.DataFrame, X_tr_imp: np.ndarray, c00_mask: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """정상군(train C00)의 결측 대치 전 원시 관측값으로 설명용 기준(mean, std)을 계산한다."""
    raw_c00 = tr_raw.loc[c00_mask].copy()
    raw_c00["temp_diff_C"] = raw_c00["temp_center_C"] - raw_c00["temp_edge_C"]
    raw_c00["pressure_mean_err_Torr"] = raw_c00["pressure_Torr"] - 2.0
    base_mat = raw_c00[list(BASE_FEATURE_COLS)].to_numpy(dtype=float)

    c00_mean = np.mean(X_tr_imp[c00_mask], axis=0)
    c00_std = np.std(X_tr_imp[c00_mask], axis=0)
    n_base = len(BASE_FEATURE_COLS)
    base_mean = np.nanmean(base_mat, axis=0)
    base_std = np.nanstd(base_mat, axis=0)
    c00_mean[:n_base] = np.where(np.isnan(base_mean), c00_mean[:n_base], base_mean)
    c00_std[:n_base] = np.where(np.isnan(base_std), c00_std[:n_base], base_std)
    c00_std = np.where(c00_std < 1e-8, 1.0, c00_std)
    return c00_mean, c00_std


def top_feature_deviations(
    x_raw: np.ndarray,
    c00_mean: np.ndarray,
    c00_std: np.ndarray,
    feature_cols: Tuple[str, ...] = BASE_FEATURE_COLS,
    top_k: int = 3,
) -> str:
    """정상군(train C00) 대비 z-score 이탈이 큰 상위 k개 기본 변수를 요약한다."""
    n_base = len(feature_cols)
    z = (x_raw[:n_base] - c00_mean[:n_base]) / c00_std[:n_base]
    order = np.argsort(np.abs(z))[::-1][:top_k]
    return "; ".join(f"{feature_cols[i]} ({z[i]:+.1f}σ)" for i in order)


def predict_case_v2_single(
    feature_dict: Dict[str, Any], artifact: Dict[str, Any]
) -> Dict[str, Any]:
    """Track 1 (`v2_noisy_single`) 단건 실시간 추론 (결측 센서 입력 허용)."""
    imputer = SensorImputer.from_dict(artifact["imputer_medians"])
    x_raw = imputer.transform_dict(feature_dict)
    mean = np.array(artifact["standardizer"]["mean"], dtype=float)
    std = np.array(artifact["standardizer"]["std"], dtype=float)
    x_std = ((x_raw - mean) / std).reshape(1, -1)

    model_info = artifact["model"]
    if model_info["model_type"] == "logistic_regression":
        W = np.array(model_info["W"], dtype=float)
        b = np.array(model_info["b"], dtype=float)
        logits = x_std @ W + b
    elif model_info["model_type"] == "random_forest":
        tree_probs = []
        row = x_std[0]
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

    fault_raw = np.array([probs_all[c] for c in FAULT_CAUSES], dtype=float)
    fault_sum = float(fault_raw.sum())
    fault_norm = fault_raw / fault_sum if fault_sum > 1e-12 else np.full(5, 0.2)
    probs_fault = {c: float(fault_norm[i]) for i, c in enumerate(FAULT_CAUSES)}

    c00_mean = np.array(artifact["c00_baseline"]["mean"], dtype=float)
    c00_std = np.array(artifact["c00_baseline"]["std"], dtype=float)
    evidence = top_feature_deviations(x_raw, c00_mean, c00_std, BASE_FEATURE_COLS, top_k=3)

    return {
        "probs_all": probs_all,
        "probs_fault_only": probs_fault,
        "predicted_cause": classes[int(np.argmax(probs))],
        "entropy_bits": float(entropy_bits(probs.reshape(1, -1))[0]),
        "top_features": evidence,
    }


def predict_case_v2_multi(
    feature_dict: Dict[str, Any], artifact: Dict[str, Any], threshold: float = 0.5
) -> Dict[str, Any]:
    """Track 2 (`v2_multi_cause`) 단건 실시간 추론 (원인별 독립 확률 추정)."""
    imputer = SensorImputer.from_dict(artifact["imputer_medians"])
    x_raw = imputer.transform_dict(feature_dict)
    mean = np.array(artifact["standardizer"]["mean"], dtype=float)
    std = np.array(artifact["standardizer"]["std"], dtype=float)
    x_std = ((x_raw - mean) / std).reshape(1, -1)

    probs_fault: Dict[str, float] = {}
    ent_total = 0.0
    for fc in FAULT_CAUSES:
        m = artifact["models"][fc]
        w = np.array(m["w"], dtype=float)
        b = float(m["b"])
        temp = float(artifact["temperatures"][fc])
        logit = float((x_std @ w)[0] + b)
        p = float(sigmoid(np.array([logit / temp]))[0])
        probs_fault[fc] = p
        ent_total += float(binary_entropy_bits(np.array([p]))[0])

    p_c00_normal = float(np.prod([1.0 - probs_fault[fc] for fc in FAULT_CAUSES]))
    predicted = [fc for fc in FAULT_CAUSES if probs_fault[fc] >= threshold]
    predicted_label = "+".join(predicted) if predicted else "C00"

    c00_mean = np.array(artifact["c00_baseline"]["mean"], dtype=float)
    c00_std = np.array(artifact["c00_baseline"]["std"], dtype=float)
    evidence = top_feature_deviations(x_raw, c00_mean, c00_std, BASE_FEATURE_COLS, top_k=3)

    return {
        "p_C00_normal": p_c00_normal,
        "probs_fault": probs_fault,
        "predicted_causes": predicted_label,
        "total_entropy_bits": ent_total,
        "top_features": evidence,
    }


def _train_track_single(
    full_single: pd.DataFrame, data_dir: Path, seed: int = DEFAULT_SEED
) -> Dict[str, Any]:
    """Track 1 (`v2_noisy_single`): 단일 원인 1,440건, v1 16열 스키마 호환."""
    cause_to_idx = {c: i for i, c in enumerate(SINGLE_CAUSES)}
    df = full_single.copy().reset_index(drop=True)
    df["y"] = df["scenario_id"].map(cause_to_idx).astype(int)

    tr_raw = df[df["split"] == "train"].reset_index(drop=True)
    va_raw = df[df["split"] == "val"].reset_index(drop=True)
    te_raw = df[df["split"] == "test"].reset_index(drop=True)

    # train 분할에서만 결측 대치 중앙값 및 표준화 통계 추정
    imputer = SensorImputer().fit(tr_raw)
    tr = imputer.transform_df(tr_raw)
    va = imputer.transform_df(va_raw)
    te = imputer.transform_df(te_raw)
    all_imp = imputer.transform_df(df)

    X_tr_raw = tr[list(FEATURE_COLS_V2)].to_numpy(dtype=float)
    X_va_raw = va[list(FEATURE_COLS_V2)].to_numpy(dtype=float)
    X_te_raw = te[list(FEATURE_COLS_V2)].to_numpy(dtype=float)
    y_tr = tr["y"].to_numpy(dtype=int)
    y_va = va["y"].to_numpy(dtype=int)
    y_te = te["y"].to_numpy(dtype=int)

    scaler = Standardizer().fit(X_tr_raw)
    X_tr = scaler.transform(X_tr_raw)
    X_va = scaler.transform(X_va_raw)
    X_te = scaler.transform(X_te_raw)

    c00_mean, c00_std = _compute_c00_baseline(tr_raw, X_tr_raw, y_tr == 0)

    prior_p = np.bincount(y_tr, minlength=len(SINGLE_CAUSES)).astype(float) / len(y_tr)
    val_comp: Dict[str, Any] = {
        "prior_baseline": classification_metrics(y_va, np.tile(prior_p, (len(va), 1)))
    }

    # 식별자 누수 점검 (chamber + slot만 입력)
    ch_map = {ch: i for i, ch in enumerate(("A", "B", "C", "D"))}

    def _id_features(frame: pd.DataFrame) -> np.ndarray:
        oh = np.eye(4, dtype=float)[frame["chamber"].map(ch_map).to_numpy(dtype=int)]
        slot_norm = (frame["slot"].to_numpy(dtype=float).reshape(-1, 1) - 3.5) / 2.0
        return np.hstack([oh, slot_norm])

    id_model = MultinomialLogisticRegressionNP(n_classes=len(SINGLE_CAUSES), l2=0.1, max_iter=600)
    id_model.fit(_id_features(tr), y_tr)
    val_comp["id_only_leakage_check"] = classification_metrics(
        y_va, id_model.predict_proba(_id_features(va))
    )

    lr_model = MultinomialLogisticRegressionNP(
        n_classes=len(SINGLE_CAUSES), l2=0.05, lr=0.25, max_iter=1200
    )
    lr_model.fit(X_tr, y_tr)
    lr_va_logits = lr_model.predict_logits(X_va)
    lr_va_raw = classification_metrics(y_va, softmax(lr_va_logits))
    lr_temp = fit_temperature_multiclass(lr_va_logits, y_va)
    lr_va_cal = classification_metrics(y_va, softmax(lr_va_logits / lr_temp))

    rf_model = RandomForestClassifierNP(
        n_classes=len(SINGLE_CAUSES), n_estimators=60, max_depth=6, min_samples_leaf=4, seed=seed
    )
    rf_model.fit(X_tr, y_tr)
    rf_va_logits = rf_model.predict_logits(X_va)
    rf_va_raw = classification_metrics(y_va, softmax(rf_va_logits))
    rf_temp = fit_temperature_multiclass(rf_va_logits, y_va)
    rf_va_cal = classification_metrics(y_va, softmax(rf_va_logits / rf_temp))

    val_comp.update(
        {
            "logistic_regression_raw": lr_va_raw,
            "logistic_regression_calibrated": {"temperature": lr_temp, **lr_va_cal},
            "random_forest_raw": rf_va_raw,
            "random_forest_calibrated": {"temperature": rf_temp, **rf_va_cal},
        }
    )

    candidates = [
        ("logistic_regression", lr_model, lr_temp, lr_va_cal),
        ("random_forest", rf_model, rf_temp, rf_va_cal),
    ]
    candidates.sort(key=lambda item: (item[3]["log_loss"], -item[3]["macro_f1"]))
    selected_name, selected_model, selected_temp, selected_val_cal = candidates[0]

    te_logits = selected_model.predict_logits(X_te)
    test_raw = classification_metrics(y_te, softmax(te_logits))
    te_probs_cal = softmax(te_logits / selected_temp)
    test_cal = classification_metrics(y_te, te_probs_cal)

    te_ent = entropy_bits(te_probs_cal)
    te_preds = np.argmax(te_probs_cal, axis=1)
    by_severity: Dict[str, Dict[str, float]] = {}
    for sev_lvl in ("normal", "weak", "medium", "strong"):
        mask = (te["severity_level"] == sev_lvl).to_numpy()
        if np.any(mask):
            by_severity[sev_lvl] = {
                "count": int(np.sum(mask)),
                "accuracy": round(float(np.mean(te_preds[mask] == y_te[mask])), 4),
                "mean_entropy_bits": round(float(np.mean(te_ent[mask])), 4),
            }

    # v1과 동일한 16열 스키마 CSV 저장
    all_X_raw = all_imp[list(FEATURE_COLS_V2)].to_numpy(dtype=float)
    all_probs = softmax(selected_model.predict_logits(scaler.transform(all_X_raw)) / selected_temp)
    all_ent = entropy_bits(all_probs)

    prob_rows = []
    for idx in range(len(all_imp)):
        p_vec = all_probs[idx]
        fault_sub = p_vec[1:]
        fault_sum = float(fault_sub.sum())
        fault_norm = fault_sub / fault_sum if fault_sum > 1e-12 else np.full(5, 0.2)
        row_out: Dict[str, Any] = {
            "case_id": all_imp.loc[idx, "case_id"],
            "split": all_imp.loc[idx, "split"],
            "predicted_cause": SINGLE_CAUSES[int(np.argmax(p_vec))],
            "entropy_bits": round(float(all_ent[idx]), 6),
        }
        for ci, cname in enumerate(SINGLE_CAUSES):
            row_out[f"p_{cname}"] = round(float(p_vec[ci]), 6)
        for fi, fname in enumerate(FAULT_CAUSES):
            row_out[f"p_{fname}_fault"] = round(float(fault_norm[fi]), 6)
        row_out["top_features"] = top_feature_deviations(
            all_X_raw[idx], c00_mean, c00_std, BASE_FEATURE_COLS
        )
        prob_rows.append(row_out)

    pd.DataFrame(prob_rows).to_csv(
        data_dir / "initial_probabilities_v2_noisy_single.csv",
        index=False,
        encoding="utf-8-sig",
    )

    artifact = {
        "scenario": "v2_noisy_single",
        "model_name": selected_name,
        "seed": seed,
        "classes": list(SINGLE_CAUSES),
        "fault_classes": list(FAULT_CAUSES),
        "feature_cols": list(FEATURE_COLS_V2),
        "imputer_medians": imputer.to_dict(),
        "standardizer": scaler.to_dict(),
        "c00_baseline": {"mean": c00_mean.tolist(), "std": c00_std.tolist()},
        "temperature": selected_temp,
        "model": selected_model.to_dict(),
    }
    (data_dir / "model_artifact_v2_noisy_single.json").write_text(
        json.dumps(artifact, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    return {
        "scenario": "v2_noisy_single",
        "seed": seed,
        "n_features": len(FEATURE_COLS_V2),
        "split_sizes": {"train": len(tr), "val": len(va), "test": len(te)},
        "validation_comparison": val_comp,
        "selected_model": selected_name,
        "selected_temperature": selected_temp,
        "selected_val_calibrated": selected_val_cal,
        "test_raw": test_raw,
        "test_calibrated": test_cal,
        "test_by_severity": by_severity,
    }


def _evaluate_multilabel_split(
    frame: pd.DataFrame, probs_mat: np.ndarray, threshold: float = 0.5
) -> Dict[str, Any]:
    y_mat = frame[[f"is_{c}" for c in FAULT_CAUSES]].to_numpy(dtype=int)
    pred_mat = (probs_mat >= threshold).astype(int)

    per_cause: Dict[str, Any] = {}
    f1s = []
    aucs = []
    bces = []
    eces = []
    for i, fc in enumerate(FAULT_CAUSES):
        m = binary_metrics(y_mat[:, i], probs_mat[:, i], threshold=threshold)
        per_cause[fc] = m
        f1s.append(m["f1"])
        aucs.append(m["roc_auc"])
        bces.append(m["bce_loss"])
        eces.append(m["ece"])

    exact_match = np.all(pred_mat == y_mat, axis=1)
    is_comp = frame["is_compound"].to_numpy(dtype=bool)
    single_mask = ~is_comp

    # 복합 원인 사례에서 두 원인 모두 p >= threshold로 동시 탐지된 비율
    comp_both_detected = []
    for idx in np.where(is_comp)[0]:
        active_idx = np.where(y_mat[idx] == 1)[0]
        comp_both_detected.append(bool(np.all(pred_mat[idx, active_idx] == 1)))

    # 시나리오별 exact match (입력 DataFrame 인덱스에 무관하게 위치 마스크 사용)
    by_scenario: Dict[str, Dict[str, float]] = {}
    scenarios = frame["scenario_id"].to_numpy()
    for sid in sorted(pd.unique(scenarios)):
        mask = scenarios == sid
        by_scenario[str(sid)] = {
            "count": int(np.sum(mask)),
            "exact_match_rate": round(float(np.mean(exact_match[mask])), 4),
        }

    total_ent = np.sum(binary_entropy_bits(probs_mat), axis=1)
    return {
        "macro_f1": round(float(np.mean(f1s)), 4),
        "macro_roc_auc": round(float(np.mean(aucs)), 4),
        "mean_bce_loss": round(float(np.mean(bces)), 4),
        "mean_ece": round(float(np.mean(eces)), 4),
        "exact_match_accuracy": round(float(np.mean(exact_match)), 4),
        "single_exact_match_rate": round(
            float(np.mean(exact_match[single_mask])) if np.any(single_mask) else 0.0, 4
        ),
        "compound_exact_match_rate": round(
            float(np.mean(exact_match[is_comp])) if np.any(is_comp) else 0.0, 4
        ),
        "compound_both_detected_rate": round(
            float(np.mean(comp_both_detected)) if comp_both_detected else 0.0, 4
        ),
        "hamming_loss": round(float(np.mean(pred_mat != y_mat)), 4),
        "mean_total_entropy_bits": round(float(np.mean(total_ent)), 4),
        "per_cause": per_cause,
        "by_scenario": by_scenario,
    }


def _train_track_multi(
    full_all: pd.DataFrame, data_dir: Path, seed: int = DEFAULT_SEED
) -> Dict[str, Any]:
    """Track 2 (`v2_multi_cause`): 단일 6종 + 복합 3쌍 1,800건 독립 sigmoid 분류기."""
    df = full_all.copy().reset_index(drop=True)
    tr_raw = df[df["split"] == "train"].reset_index(drop=True)
    va_raw = df[df["split"] == "val"].reset_index(drop=True)
    te_raw = df[df["split"] == "test"].reset_index(drop=True)

    imputer = SensorImputer().fit(tr_raw)
    tr = imputer.transform_df(tr_raw)
    va = imputer.transform_df(va_raw)
    te = imputer.transform_df(te_raw)
    all_imp = imputer.transform_df(df)

    X_tr_raw = tr[list(FEATURE_COLS_V2)].to_numpy(dtype=float)
    X_va_raw = va[list(FEATURE_COLS_V2)].to_numpy(dtype=float)
    X_te_raw = te[list(FEATURE_COLS_V2)].to_numpy(dtype=float)

    scaler = Standardizer().fit(X_tr_raw)
    X_tr = scaler.transform(X_tr_raw)
    X_va = scaler.transform(X_va_raw)
    X_te = scaler.transform(X_te_raw)

    c00_mask = (tr["scenario_id"] == "C00").to_numpy()
    c00_mean, c00_std = _compute_c00_baseline(tr_raw, X_tr_raw, c00_mask)

    # Track 2 식별자 누수 점검 (chamber + slot만 입력)
    ch_map = {ch: i for i, ch in enumerate(("A", "B", "C", "D"))}

    def _id_features(frame: pd.DataFrame) -> np.ndarray:
        oh = np.eye(4, dtype=float)[frame["chamber"].map(ch_map).to_numpy(dtype=int)]
        slot_norm = (frame["slot"].to_numpy(dtype=float).reshape(-1, 1) - 3.5) / 2.0
        return np.hstack([oh, slot_norm])

    X_id_tr = _id_features(tr)
    X_id_va = _id_features(va)
    id_va_probs = np.zeros((len(va), len(FAULT_CAUSES)), dtype=float)
    for i, fc in enumerate(FAULT_CAUSES):
        y_tr_c = tr[f"is_{fc}"].to_numpy(dtype=int)
        id_clf = BinaryLogisticRegressionNP(l2=0.1, max_iter=600).fit(X_id_tr, y_tr_c)
        id_va_probs[:, i] = id_clf.predict_proba(X_id_va)
    id_only_val_metrics = _evaluate_multilabel_split(va, id_va_probs)

    models: Dict[str, BinaryLogisticRegressionNP] = {}
    temps: Dict[str, float] = {}
    va_probs_raw = np.zeros((len(va), len(FAULT_CAUSES)), dtype=float)
    va_probs_cal = np.zeros((len(va), len(FAULT_CAUSES)), dtype=float)
    te_probs_raw = np.zeros((len(te), len(FAULT_CAUSES)), dtype=float)
    te_probs_cal = np.zeros((len(te), len(FAULT_CAUSES)), dtype=float)

    for i, fc in enumerate(FAULT_CAUSES):
        y_tr_c = tr[f"is_{fc}"].to_numpy(dtype=int)
        y_va_c = va[f"is_{fc}"].to_numpy(dtype=int)
        clf = BinaryLogisticRegressionNP(l2=0.04, lr=0.25, max_iter=1200).fit(X_tr, y_tr_c)
        models[fc] = clf

        va_logits = clf.predict_logits(X_va)
        temp_c = fit_temperature_binary(va_logits, y_va_c)
        temps[fc] = temp_c

        va_probs_raw[:, i] = sigmoid(va_logits)
        va_probs_cal[:, i] = sigmoid(va_logits / temp_c)

        te_logits = clf.predict_logits(X_te)
        te_probs_raw[:, i] = sigmoid(te_logits)
        te_probs_cal[:, i] = sigmoid(te_logits / temp_c)

    val_raw_metrics = _evaluate_multilabel_split(va, va_probs_raw)
    val_cal_metrics = _evaluate_multilabel_split(va, va_probs_cal)
    test_raw_metrics = _evaluate_multilabel_split(te, te_probs_raw)
    test_cal_metrics = _evaluate_multilabel_split(te, te_probs_cal)

    # 전체 1,800건 초기 확률 CSV 저장
    all_X_raw = all_imp[list(FEATURE_COLS_V2)].to_numpy(dtype=float)
    all_X = scaler.transform(all_X_raw)
    all_probs = np.zeros((len(all_imp), len(FAULT_CAUSES)), dtype=float)
    for i, fc in enumerate(FAULT_CAUSES):
        all_probs[:, i] = sigmoid(models[fc].predict_logits(all_X) / temps[fc])
    all_ent = np.sum(binary_entropy_bits(all_probs), axis=1)

    prob_rows = []
    for idx in range(len(all_imp)):
        p_row = all_probs[idx]
        p_c00_norm = float(np.prod(1.0 - p_row))
        active_pred = [FAULT_CAUSES[i] for i in range(len(FAULT_CAUSES)) if p_row[i] >= 0.5]
        row_out: Dict[str, Any] = {
            "case_id": all_imp.loc[idx, "case_id"],
            "split": all_imp.loc[idx, "split"],
            "scenario_id": all_imp.loc[idx, "scenario_id"],
            "is_compound": bool(all_imp.loc[idx, "is_compound"]),
            "predicted_causes": "+".join(active_pred) if active_pred else "C00",
            "p_C00_normal": round(p_c00_norm, 6),
        }
        for i, fc in enumerate(FAULT_CAUSES):
            row_out[f"p_{fc}"] = round(float(p_row[i]), 6)
        row_out["total_entropy_bits"] = round(float(all_ent[idx]), 6)
        row_out["top_features"] = top_feature_deviations(
            all_X_raw[idx], c00_mean, c00_std, BASE_FEATURE_COLS
        )
        prob_rows.append(row_out)

    pd.DataFrame(prob_rows).to_csv(
        data_dir / "initial_probabilities_v2_multi_cause.csv",
        index=False,
        encoding="utf-8-sig",
    )

    artifact = {
        "scenario": "v2_multi_cause",
        "model_name": "independent_binary_logistic_regression",
        "seed": seed,
        "fault_classes": list(FAULT_CAUSES),
        "feature_cols": list(FEATURE_COLS_V2),
        "imputer_medians": imputer.to_dict(),
        "standardizer": scaler.to_dict(),
        "c00_baseline": {"mean": c00_mean.tolist(), "std": c00_std.tolist()},
        "temperatures": temps,
        "models": {fc: models[fc].to_dict() for fc in FAULT_CAUSES},
    }
    (data_dir / "model_artifact_v2_multi_cause.json").write_text(
        json.dumps(artifact, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    return {
        "scenario": "v2_multi_cause",
        "seed": seed,
        "n_features": len(FEATURE_COLS_V2),
        "split_sizes": {"train": len(tr), "val": len(va), "test": len(te)},
        "temperatures": temps,
        "id_only_leakage_check": id_only_val_metrics,
        "val_raw": val_raw_metrics,
        "val_calibrated": val_cal_metrics,
        "test_raw": test_raw_metrics,
        "test_calibrated": test_cal_metrics,
    }


def train_and_evaluate_v2(
    data_dir: Path, seed: int = DEFAULT_SEED
) -> Dict[str, Any]:
    """v2 두 트랙(`v2_noisy_single`, `v2_multi_cause`)을 일괄 학습·검증한다."""
    df = build_feature_table_v2(data_dir)
    truth = pd.read_csv(data_dir / "truth.csv")
    splits = pd.read_csv(data_dir / "splits.csv")
    full = (
        df.merge(
            truth[
                [
                    "case_id",
                    "scenario_id",
                    "is_compound",
                    "active_causes",
                    "is_C01",
                    "is_C02",
                    "is_C03",
                    "is_C04",
                    "is_C05",
                    "severity_level",
                    "severity",
                ]
            ],
            on="case_id",
            how="inner",
        )
        .merge(splits[["case_id", "split"]], on="case_id", how="inner")
    )

    full_single = full[~full["is_compound"]].reset_index(drop=True)
    report_single = _train_track_single(full_single, data_dir=data_dir, seed=seed)
    report_multi = _train_track_multi(full, data_dir=data_dir, seed=seed)

    report = {
        "v2_noisy_single": report_single,
        "v2_multi_cause": report_multi,
    }
    (data_dir / "model_validation_report_v2.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="FabCheck v2 현실화 원인 확률 모델 학습")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "generated" / "v2",
        help="v2 생성 데이터 디렉터리 (기본: data/generated/v2)",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    report = train_and_evaluate_v2(data_dir=args.data_dir, seed=args.seed)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
