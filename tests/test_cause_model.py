"""FabCheck 3단계 AI 원인 확률 예측 모델 검증 테스트."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from generate_fabcheck_data import generate_dataset  # noqa: E402
from train_cause_model import (  # noqa: E402
    CAUSES,
    FAULT_CAUSES,
    FEATURE_COLS,
    FORBIDDEN_INPUT_COLS,
    WAFERMAP_FEATURE_COLS,
    build_feature_table,
    predict_case,
    train_and_evaluate,
)


class TestCauseProbabilityModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.data_dir = Path(cls._tmpdir.name)
        generate_dataset(
            output_dir=cls.data_dir,
            seed=20260401,
            n_run_groups_per_cause=20,
            wafers_per_group=4,
            n_repeats=2,
            hold_rate=0.03,
        )
        cls.report = train_and_evaluate(data_dir=cls.data_dir, seed=20260401)
        cls.probs_df = pd.read_csv(cls.data_dir / "initial_probabilities.csv")
        cls.artifact = json.loads(
            (cls.data_dir / "model_artifact.json").read_text(encoding="utf-8")
        )
        cls.wm_probs_df = pd.read_csv(cls.data_dir / "initial_probabilities_wafermap.csv")
        cls.wm_artifact = json.loads(
            (cls.data_dir / "model_artifact_wafermap.json").read_text(encoding="utf-8")
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def test_no_forbidden_features(self) -> None:
        self.assertTrue(FORBIDDEN_INPUT_COLS.isdisjoint(set(FEATURE_COLS)))
        self.assertTrue(FORBIDDEN_INPUT_COLS.isdisjoint(set(WAFERMAP_FEATURE_COLS)))
        self.assertTrue(set(WAFERMAP_FEATURE_COLS).issubset(set(FEATURE_COLS)))
        self.assertEqual(len(WAFERMAP_FEATURE_COLS), 12)

    def test_id_only_model_is_near_random(self) -> None:
        # 6개 클래스 균등 분포에서 chamber+slot 전용 모델은 무작위(~0.167) 수준이어야 함
        id_acc = self.report["validation_comparison"]["id_only_leakage_check"]["accuracy"]
        self.assertLess(id_acc, 0.30, f"식별자 모델 정확도가 비정상적으로 높음: {id_acc}")

    def test_probability_bounds_and_sum_to_one(self) -> None:
        p_all_cols = [f"p_{c}" for c in CAUSES]
        p_fault_cols = [f"p_{c}_fault" for c in FAULT_CAUSES]

        for df_prob in (self.probs_df, self.wm_probs_df):
            p_all = df_prob[p_all_cols].to_numpy(dtype=float)
            p_fault = df_prob[p_fault_cols].to_numpy(dtype=float)

            self.assertTrue(np.all((p_all >= 0.0) & (p_all <= 1.0)))
            self.assertTrue(np.all((p_fault >= 0.0) & (p_fault <= 1.0)))
            self.assertLess(np.max(np.abs(p_all.sum(axis=1) - 1.0)), 1e-5)
            self.assertLess(np.max(np.abs(p_fault.sum(axis=1) - 1.0)), 1e-5)
            self.assertTrue((df_prob["entropy_bits"] >= 0.0).all())
            self.assertEqual(int(df_prob["top_features"].isna().sum()), 0)

    def test_selected_model_outperforms_baseline(self) -> None:
        base_acc = self.report["validation_comparison"]["prior_baseline"]["accuracy"]
        test_acc = self.report["test_calibrated"]["accuracy"]
        self.assertGreater(test_acc, base_acc + 0.50)
        self.assertGreater(self.report["test_calibrated"]["macro_f1"], 0.80)

    def test_wafermap_only_preserves_realistic_uncertainty(self) -> None:
        wm_rep = self.report["wafermap_only"]
        full_ent = self.report["test_calibrated"]["mean_entropy_bits"]
        wm_ent = wm_rep["test_calibrated"]["mean_entropy_bits"]
        # 웨이퍼맵 전용 보조 시나리오는 기준선보다는 크게 높되, 전체 센서 모델보다 높은 불확실성을 유지해야 함
        self.assertGreater(wm_rep["test_calibrated"]["accuracy"], 0.45)
        self.assertGreater(wm_ent, full_ent + 0.25)

    def test_single_case_realtime_inference_matches_batch(self) -> None:
        feat_df = build_feature_table(self.data_dir)
        sample_row = feat_df.iloc[0]

        for fcols, art, df_prob in (
            (FEATURE_COLS, self.artifact, self.probs_df),
            (WAFERMAP_FEATURE_COLS, self.wm_artifact, self.wm_probs_df),
        ):
            feat_dict = {c: float(sample_row[c]) for c in fcols}
            pred = predict_case(feat_dict, art)

            batch_row = df_prob[df_prob["case_id"] == sample_row["case_id"]].iloc[0]
            for c in CAUSES:
                self.assertAlmostEqual(
                    pred["probs_all"][c], float(batch_row[f"p_{c}"]), places=5
                )
            for c in FAULT_CAUSES:
                self.assertAlmostEqual(
                    pred["probs_fault_only"][c], float(batch_row[f"p_{c}_fault"]), places=5
                )
            self.assertEqual(pred["top_features"], batch_row["top_features"])


if __name__ == "__main__":
    unittest.main()
