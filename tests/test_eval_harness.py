"""2단계 자동 평가 하네스 단위 테스트 (`test` 차단 + 의도적 나쁜 로직 자동 탈락 검증)."""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import eval_harness as eh  # noqa: E402
from recommendation_engine import NINE_SCENARIOS, RecommendationItem  # noqa: E402


class TestEvalHarness(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data_dir = REPO_ROOT / "data" / "generated" / "v2"
        cls.baseline = eh.evaluate_candidate(data_dir=cls.data_dir, split="val")
        cls.prob_cols = [f"p_{s}" for s in NINE_SCENARIOS]
        full_prob = pd.read_csv(cls.data_dir / "initial_probabilities_v2_nine_scenario.csv")
        cls.val_prob = full_prob[full_prob["split"] == "val"].copy().reset_index(drop=True)
        cls.test_prob = full_prob[full_prob["split"] == "test"].copy().reset_index(drop=True)
        cls.truth_df = pd.read_csv(cls.data_dir / "truth.csv")

    def test_blocks_test_split_request_and_test_rows(self) -> None:
        # 1) split="test" 직접 요청 즉시 차단
        with self.assertRaises(PermissionError):
            eh.evaluate_candidate(data_dir=self.data_dir, split="test")

        # 2) DataFrame에 split=="test" 행 1건이라도 섞이면 즉시 차단
        mixed_df = pd.concat([self.val_prob, self.test_prob.head(1)], ignore_index=True)
        with self.assertRaises(PermissionError):
            eh.evaluate_candidate(data_dir=self.data_dir, candidate_probs_df=mixed_df)

        # 3) split 열을 'val'로 위조해도 test case_id가 섞이면 즉시 차단
        spoofed = self.val_prob.copy()
        spoofed.iloc[0] = self.test_prob.iloc[0]
        spoofed.loc[0, "split"] = "val"
        with self.assertRaises(PermissionError):
            eh.evaluate_candidate(data_dir=self.data_dir, candidate_probs_df=spoofed)

        # 4) CLI에서도 --split test 호출 시 0이 아닌 종료 코드로 실패
        proc = subprocess.run(
            [sys.executable, "-B", str(SCRIPTS_DIR / "eval_harness.py"), "--split", "test"],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("HARNESS BLOCKED", proc.stderr)

    def test_baseline_reproducible_and_passes_unchanged(self) -> None:
        r1 = eh.evaluate_candidate(data_dir=self.data_dir, split="val")
        r2 = eh.evaluate_candidate(data_dir=self.data_dir, split="val")
        self.assertEqual(r1, r2)
        self.assertFalse(r1["test_accessed"])
        self.assertEqual(r1["n_cases"], 360)

        verdict = eh.compare_against_baseline(r1, self.baseline)
        self.assertTrue(verdict["passed"])
        self.assertEqual(verdict["status"], "UNCHANGED")
        self.assertEqual(verdict["rejection_reasons"], [])

    def test_bad_logic_1_overconfident_calibration_rejected(self) -> None:
        bad_df = self.val_prob.copy()
        p_raw = np.clip(bad_df[self.prob_cols].to_numpy(dtype=float), 1e-12, 1.0)
        logits = np.log(p_raw) * 20.0
        logits -= logits.max(axis=1, keepdims=True)
        p_bad = np.exp(logits)
        p_bad /= p_bad.sum(axis=1, keepdims=True)
        bad_df[self.prob_cols] = p_bad

        cand = eh.evaluate_candidate(data_dir=self.data_dir, candidate_probs_df=bad_df)
        verdict = eh.compare_against_baseline(cand, self.baseline)
        self.assertFalse(verdict["passed"])
        self.assertEqual(verdict["status"], "REJECTED")
        self.assertTrue(any("LOG_LOSS_REGRESSION" in r for r in verdict["rejection_reasons"]))

    def test_bad_logic_2_single_cause_regression_rejected(self) -> None:
        bad_df = self.val_prob.copy()
        c02_ids = set(self.truth_df.loc[self.truth_df["scenario_id"] == "C02", "case_id"].astype(str))
        c02_indices = bad_df.index[bad_df["case_id"].astype(str).isin(c02_ids)][:5]
        for c in self.prob_cols:
            bad_df.loc[c02_indices, c] = 0.05 / 8.0
        bad_df.loc[c02_indices, "p_C01"] = 0.95

        cand = eh.evaluate_candidate(data_dir=self.data_dir, candidate_probs_df=bad_df)
        verdict = eh.compare_against_baseline(cand, self.baseline)
        self.assertFalse(verdict["passed"])
        self.assertEqual(verdict["status"], "REJECTED")
        reg_scs = {item["scenario"] for item in verdict["regressed_scenarios"]}
        self.assertIn("C02", reg_scs)

    def test_bad_logic_3_expensive_recommender_rejected(self) -> None:
        def _worst_cost(items: Sequence[RecommendationItem]) -> RecommendationItem:
            return max(items, key=lambda x: (x.total_cost_krw10k, x.test_id))

        cand = eh.evaluate_candidate(
            data_dir=self.data_dir, custom_fabcheck_selector=_worst_cost
        )
        verdict = eh.compare_against_baseline(cand, self.baseline)
        self.assertFalse(verdict["passed"])
        self.assertEqual(verdict["status"], "REJECTED")
        self.assertTrue(any("COST_REGRESSION" in r for r in verdict["rejection_reasons"]))

    def test_bad_logic_4_probability_axiom_violation_rejected(self) -> None:
        bad_df = self.val_prob.copy()
        bad_df.loc[0, "p_C00"] = 0.99  # 행 합계 > 1.0
        with self.assertRaises(ValueError):
            eh.evaluate_candidate(data_dir=self.data_dir, candidate_probs_df=bad_df)

    def test_improved_candidate_passes_as_improved(self) -> None:
        # val 즉시 종료 오답(V2CASE00228, 정답 C02) 1건이 정확히 보정된 가상 개선 후보
        imp_df = self.val_prob.copy()
        mask = imp_df["case_id"] == "V2CASE00228"
        for c in self.prob_cols:
            imp_df.loc[mask, c] = 0.01 / 8.0
        imp_df.loc[mask, "p_C02"] = 0.99

        cand = eh.evaluate_candidate(data_dir=self.data_dir, candidate_probs_df=imp_df)
        verdict = eh.compare_against_baseline(cand, self.baseline)
        self.assertTrue(verdict["passed"])
        self.assertEqual(verdict["status"], "IMPROVED")
        self.assertGreater(len(verdict["improved_metrics"]), 0)


if __name__ == "__main__":
    unittest.main()
