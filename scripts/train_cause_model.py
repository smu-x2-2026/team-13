"""FabCheck 3단계: AI 불량 원인 초기 확률 예측 모델 학습·보정·검증 파이프라인.

검사 전 관측값(공정 기록, 49점 웨이퍼맵 파생 특성, 시계열 요약)만 사용하여
원인별 초기 확률(C00~C05 및 불량 5원인 C01~C05 조건부 확률)을 추정한다.
외부 ML 패키지 의존성 없이 numpy·pandas만으로 재현 가능하게 동작한다.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

CAUSES: Tuple[str, ...] = ("C00", "C01", "C02", "C03", "C04", "C05")
FAULT_CAUSES: Tuple[str, ...] = ("C01", "C02", "C03", "C04", "C05")
DEFAULT_SEED = 20260401

FEATURE_COLS: Tuple[str, ...] = (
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

# 보조 시나리오(wafermap_only): 공정 센서 없이 인라인 49점 웨이퍼맵 계측값만 사용
WAFERMAP_FEATURE_COLS: Tuple[str, ...] = (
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
)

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
        "cause_id",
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


def entropy_bits(probs: np.ndarray) -> np.ndarray:
    p = np.clip(probs, 1e-12, 1.0)
    return -np.sum(probs * np.log2(p), axis=1)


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
        if i == 0:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf > lo) & (conf <= hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(acc[mask])) - float(np.mean(conf[mask])))
    return float(ece)


def classification_metrics(
    y_true: np.ndarray, probs: np.ndarray, class_names: Tuple[str, ...] = CAUSES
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


def build_feature_table(data_dir: Path) -> pd.DataFrame:
    """검사 전 관측 테이블만으로 사례별 피처 테이블을 구성한다."""
    cases = pd.read_csv(data_dir / "cases.csv")
    wafers = pd.read_csv(data_dir / "wafers.csv")
    points = pd.read_csv(data_dir / "points.csv")
    proc = pd.read_csv(data_dir / "process_log_summary.csv")

    # 49점 웨이퍼맵에서 반경별 평균·표준편차 파생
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
    df["temp_diff_C"] = df["temp_center_C"] - df["temp_edge_C"]

    if not FORBIDDEN_INPUT_COLS.isdisjoint(set(FEATURE_COLS)):
        raise ValueError("FEATURE_COLS에 금지된 식별자 또는 정답 열이 포함되었습니다.")
    return df


class Standardizer:
    """train 분할에서만 통계치를 추정하는 표준화 변환기."""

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
        self,
        n_classes: int,
        l2: float = 0.05,
        lr: float = 0.25,
        max_iter: int = 1200,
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

        # 모멘텀 적용 배치 경사하강법 (볼록 목적함수)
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
        return {
            "model_type": "logistic_regression",
            "W": self.W.tolist(),
            "b": self.b.tolist(),
        }


class DecisionTreeClassifierNP:
    """순수 NumPy 기반 CART 결정트리 (확률 앙상블용)."""

    def __init__(
        self,
        n_classes: int,
        max_depth: int = 6,
        min_samples_leaf: int = 4,
        max_features: int = 5,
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
            # 후보 분할점 (최대 16개 분위수)
            if uniq.size > 16:
                thresholds = np.quantile(col, np.linspace(0.08, 0.92, 16))
            else:
                thresholds = 0.5 * (uniq[:-1] + uniq[1:])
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
        return {
            "model_type": "random_forest",
            "trees": [t.tree_ for t in self.trees_],
        }


def fit_temperature(logits_val: np.ndarray, y_val: np.ndarray) -> float:
    """검증 세트 NLL을 최소화하는 Temperature Scaling 계수 T를 찾는다."""
    grid = np.linspace(0.25, 4.0, 151)
    best_t = 1.0
    best_loss = float("inf")
    for t in grid:
        loss = log_loss_score(y_val, softmax(logits_val / t))
        if loss < best_loss:
            best_loss = loss
            best_t = float(t)
    # 미세 탐색
    fine = np.linspace(max(0.15, best_t - 0.1), best_t + 0.1, 81)
    for t in fine:
        loss = log_loss_score(y_val, softmax(logits_val / t))
        if loss < best_loss:
            best_loss = loss
            best_t = float(t)
    return round(best_t, 4)


def top_feature_deviations(
    x_raw: np.ndarray,
    c00_mean: np.ndarray,
    c00_std: np.ndarray,
    feature_cols: Tuple[str, ...] = FEATURE_COLS,
    top_k: int = 3,
) -> str:
    """정상군(train C00) 대비 z-score 이탈이 큰 상위 k개 변수를 문자열로 요약한다."""
    z = (x_raw - c00_mean) / c00_std
    order = np.argsort(np.abs(z))[::-1][:top_k]
    parts = [f"{feature_cols[i]} ({z[i]:+.1f}σ)" for i in order]
    return "; ".join(parts)


def predict_case(feature_dict: Dict[str, float], artifact: Dict[str, Any]) -> Dict[str, Any]:
    """저장된 model_artifact.json을 이용해 단건 사례를 실시간 추론한다."""
    fcols = tuple(artifact["feature_cols"])
    x_raw = np.array([float(feature_dict[c]) for c in fcols], dtype=float)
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

    # 불량 5원인(C01~C05) 조건부 정규화 확률 (4단계 추천 엔진 입력용)
    fault_raw = np.array([probs_all[c] for c in FAULT_CAUSES], dtype=float)
    fault_sum = float(fault_raw.sum())
    if fault_sum <= 1e-12:
        fault_norm = np.full(len(FAULT_CAUSES), 1.0 / len(FAULT_CAUSES))
    else:
        fault_norm = fault_raw / fault_sum
    probs_fault = {c: float(fault_norm[i]) for i, c in enumerate(FAULT_CAUSES)}

    c00_mean = np.array(artifact["c00_baseline"]["mean"], dtype=float)
    c00_std = np.array(artifact["c00_baseline"]["std"], dtype=float)
    evidence = top_feature_deviations(x_raw, c00_mean, c00_std, fcols, top_k=3)

    return {
        "probs_all": probs_all,
        "probs_fault_only": probs_fault,
        "predicted_cause": classes[int(np.argmax(probs))],
        "entropy_bits": float(entropy_bits(probs.reshape(1, -1))[0]),
        "top_features": evidence,
    }


def _train_scenario(
    full: pd.DataFrame,
    tr: pd.DataFrame,
    va: pd.DataFrame,
    te: pd.DataFrame,
    feature_cols: Tuple[str, ...],
    data_dir: Path,
    prob_filename: str,
    artifact_filename: str,
    scenario_name: str,
    seed: int = DEFAULT_SEED,
    include_id_check: bool = False,
) -> Dict[str, Any]:
    """단일 관측 시나리오에 대해 학습·검증·보정·최종 테스트 및 산출물 저장을 수행한다."""
    if not FORBIDDEN_INPUT_COLS.isdisjoint(set(feature_cols)):
        raise ValueError(f"{scenario_name}: 금지된 식별자 또는 정답 열이 포함되었습니다.")

    X_tr_raw = tr[list(feature_cols)].to_numpy(dtype=float)
    X_va_raw = va[list(feature_cols)].to_numpy(dtype=float)
    X_te_raw = te[list(feature_cols)].to_numpy(dtype=float)
    y_tr = tr["y"].to_numpy(dtype=int)
    y_va = va["y"].to_numpy(dtype=int)
    y_te = te["y"].to_numpy(dtype=int)

    # 전처리 기준은 train에서만 추정
    scaler = Standardizer().fit(X_tr_raw)
    X_tr = scaler.transform(X_tr_raw)
    X_va = scaler.transform(X_va_raw)
    X_te = scaler.transform(X_te_raw)

    # 정상군(train C00) 기준 통계치 (추정 근거 설명용)
    c00_tr = X_tr_raw[y_tr == 0]
    c00_mean = np.mean(c00_tr, axis=0)
    c00_std = np.std(c00_tr, axis=0)
    c00_std = np.where(c00_std < 1e-8, 1.0, c00_std)

    # 1) 빈도 기준 모델 (Prior Baseline)
    prior_p = np.bincount(y_tr, minlength=len(CAUSES)).astype(float) / len(y_tr)
    prior_va_probs = np.tile(prior_p, (len(va), 1))
    prior_val_metrics = classification_metrics(y_va, prior_va_probs)

    val_comp: Dict[str, Any] = {"prior_baseline": prior_val_metrics}

    # 2) 식별자 누수 점검 모델 (기본 시나리오에서 chamber + slot만 입력)
    if include_id_check:
        ch_map = {ch: i for i, ch in enumerate(("A", "B", "C", "D"))}

        def _id_features(frame: pd.DataFrame) -> np.ndarray:
            oh = np.eye(4, dtype=float)[frame["chamber"].map(ch_map).to_numpy(dtype=int)]
            slot_norm = (frame["slot"].to_numpy(dtype=float).reshape(-1, 1) - 3.5) / 2.0
            return np.hstack([oh, slot_norm])

        id_model = MultinomialLogisticRegressionNP(n_classes=len(CAUSES), l2=0.1, max_iter=600)
        id_model.fit(_id_features(tr), y_tr)
        val_comp["id_only_leakage_check"] = classification_metrics(
            y_va, id_model.predict_proba(_id_features(va))
        )

    # 3) 후보 모델 A: L2 다항 로지스틱 회귀
    lr_model = MultinomialLogisticRegressionNP(
        n_classes=len(CAUSES), l2=0.05, lr=0.25, max_iter=1200
    )
    lr_model.fit(X_tr, y_tr)
    lr_va_logits = lr_model.predict_logits(X_va)
    lr_va_raw = classification_metrics(y_va, softmax(lr_va_logits))
    lr_temp = fit_temperature(lr_va_logits, y_va)
    lr_va_cal = classification_metrics(y_va, softmax(lr_va_logits / lr_temp))

    # 4) 후보 모델 B: 랜덤 포레스트 (순수 NumPy)
    rf_model = RandomForestClassifierNP(
        n_classes=len(CAUSES), n_estimators=60, max_depth=6, min_samples_leaf=4, seed=seed
    )
    rf_model.fit(X_tr, y_tr)
    rf_va_logits = rf_model.predict_logits(X_va)
    rf_va_raw = classification_metrics(y_va, softmax(rf_va_logits))
    rf_temp = fit_temperature(rf_va_logits, y_va)
    rf_va_cal = classification_metrics(y_va, softmax(rf_va_logits / rf_temp))

    val_comp.update(
        {
            "logistic_regression_raw": lr_va_raw,
            "logistic_regression_calibrated": {"temperature": lr_temp, **lr_va_cal},
            "random_forest_raw": rf_va_raw,
            "random_forest_calibrated": {"temperature": rf_temp, **rf_va_cal},
        }
    )

    # 검증 세트 보정 Log-Loss 기준으로 최종 모델 선택 (테스트 세트 미참조)
    candidates = [
        ("logistic_regression", lr_model, lr_temp, lr_va_raw, lr_va_cal),
        ("random_forest", rf_model, rf_temp, rf_va_raw, rf_va_cal),
    ]
    candidates.sort(key=lambda item: (item[4]["log_loss"], -item[4]["macro_f1"]))
    selected_name, selected_model, selected_temp, _, selected_val_cal = candidates[0]

    # 최종 테스트 세트 단 1회 평가
    te_logits = selected_model.predict_logits(X_te)
    te_probs_raw = softmax(te_logits)
    te_probs_cal = softmax(te_logits / selected_temp)
    test_raw_metrics = classification_metrics(y_te, te_probs_raw)
    test_cal_metrics = classification_metrics(y_te, te_probs_cal)

    # 강도별(normal / weak / medium / strong) 테스트 정확도 및 평균 엔트로피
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

    # 전체 사례(train/val/test)에 대해 4·5단계 연동용 초기 확률 CSV 저장
    all_X_raw = full[list(feature_cols)].to_numpy(dtype=float)
    all_X = scaler.transform(all_X_raw)
    all_probs = softmax(selected_model.predict_logits(all_X) / selected_temp)
    all_ent = entropy_bits(all_probs)

    prob_rows = []
    for idx in range(len(full)):
        p_vec = all_probs[idx]
        fault_sub = p_vec[1:]
        fault_sum = float(fault_sub.sum())
        fault_norm = fault_sub / fault_sum if fault_sum > 1e-12 else np.full(5, 0.2)
        row_out: Dict[str, Any] = {
            "case_id": full.loc[idx, "case_id"],
            "split": full.loc[idx, "split"],
            "predicted_cause": CAUSES[int(np.argmax(p_vec))],
            "entropy_bits": round(float(all_ent[idx]), 6),
        }
        for ci, cname in enumerate(CAUSES):
            row_out[f"p_{cname}"] = round(float(p_vec[ci]), 6)
        for fi, fname in enumerate(FAULT_CAUSES):
            row_out[f"p_{fname}_fault"] = round(float(fault_norm[fi]), 6)
        row_out["top_features"] = top_feature_deviations(
            all_X_raw[idx], c00_mean, c00_std, feature_cols
        )
        prob_rows.append(row_out)

    prob_df = pd.DataFrame(prob_rows)
    prob_df.to_csv(data_dir / prob_filename, index=False, encoding="utf-8-sig")

    # 실시간 추론용 아티팩트 JSON 저장
    artifact = {
        "scenario": scenario_name,
        "model_name": selected_name,
        "seed": seed,
        "classes": list(CAUSES),
        "fault_classes": list(FAULT_CAUSES),
        "feature_cols": list(feature_cols),
        "standardizer": scaler.to_dict(),
        "c00_baseline": {"mean": c00_mean.tolist(), "std": c00_std.tolist()},
        "temperature": selected_temp,
        "model": selected_model.to_dict(),
    }
    (data_dir / artifact_filename).write_text(
        json.dumps(artifact, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    return {
        "scenario": scenario_name,
        "seed": seed,
        "n_features": len(feature_cols),
        "feature_cols": list(feature_cols),
        "split_sizes": {"train": len(tr), "val": len(va), "test": len(te)},
        "validation_comparison": val_comp,
        "selected_model": selected_name,
        "selected_temperature": selected_temp,
        "selected_val_calibrated": selected_val_cal,
        "test_raw": test_raw_metrics,
        "test_calibrated": test_cal_metrics,
        "test_by_severity": by_severity,
    }


def train_and_evaluate(
    data_dir: Path,
    seed: int = DEFAULT_SEED,
) -> Dict[str, Any]:
    """3단계 전체 학습·검증·보정·최종 테스트(기본 + 웨이퍼맵 전용) 및 산출물 저장을 수행한다."""
    df = build_feature_table(data_dir)
    truth = pd.read_csv(data_dir / "truth.csv")
    splits = pd.read_csv(data_dir / "splits.csv")
    full = (
        df.merge(
            truth[["case_id", "cause_id", "severity_level", "severity"]], on="case_id", how="inner"
        )
        .merge(splits[["case_id", "split"]], on="case_id", how="inner")
    )

    cause_to_idx = {c: i for i, c in enumerate(CAUSES)}
    full["y"] = full["cause_id"].map(cause_to_idx).astype(int)

    tr = full[full["split"] == "train"].reset_index(drop=True)
    va = full[full["split"] == "val"].reset_index(drop=True)
    te = full[full["split"] == "test"].reset_index(drop=True)

    # 기본 시나리오(full_sensor): 23개 검사 전 전체 피처
    full_report = _train_scenario(
        full=full,
        tr=tr,
        va=va,
        te=te,
        feature_cols=FEATURE_COLS,
        data_dir=data_dir,
        prob_filename="initial_probabilities.csv",
        artifact_filename="model_artifact.json",
        scenario_name="full_sensor",
        seed=seed,
        include_id_check=True,
    )

    # 보조 시나리오(wafermap_only): 12개 웨이퍼맵 계측 피처만 사용
    wafermap_report = _train_scenario(
        full=full,
        tr=tr,
        va=va,
        te=te,
        feature_cols=WAFERMAP_FEATURE_COLS,
        data_dir=data_dir,
        prob_filename="initial_probabilities_wafermap.csv",
        artifact_filename="model_artifact_wafermap.json",
        scenario_name="wafermap_only",
        seed=seed,
        include_id_check=False,
    )

    report = {**full_report, "wafermap_only": wafermap_report}
    (data_dir / "model_validation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="FabCheck 3단계 원인 확률 예측 모델 학습")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "generated",
        help="2단계 생성 데이터 디렉터리 (기본: data/generated)",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    report = train_and_evaluate(data_dir=args.data_dir, seed=args.seed)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
