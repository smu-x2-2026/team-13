"""FabCheck v2 공식 9개 시나리오(C00~C05, M01~M03) 직접 분류 모델 단위 테스트."""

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

import generate_fabcheck_data_v2 as gen_v2  # noqa: E402
import train_cause_model_v2 as train_v2  # noqa: E402
import train_nine_scenario_model_v2 as train_9c  # noqa: E402


class TestNineScenarioModelV2(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.out_dir = Path(cls._tmpdir.name)
        gen_v2.generate_dataset_v2(
            output_dir=cls.out_dir,
            seed=20260402,
            n_single_groups_per_cause=20,
            n_compound_groups_per_pair=12,
            wafers_per_group=6,
            n_repeats=3,
            missing_rate=0.15,
        )
        cls.report = train_9c.train_and_evaluate_nine_scenario_v2(
            data_dir=cls.out_dir,
            seed=20260402,
        )
        cls.prob_df = pd.read_csv(cls.out_dir / "initial_probabilities_v2_nine_scenario.csv")
        cls.artifact = json.loads(
            (cls.out_dir / "model_artifact_v2_nine_scenario.json").read_text(encoding="utf-8")
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def test_nine_probabilities_sum_to_one_and_no_ground_truth_cols(self) -> None:
        expected_cols = [
            "case_id",
            "split",
            "predicted_scenario",
            "entropy_bits",
            "p_C00",
            "p_C01",
            "p_C02",
            "p_C03",
            "p_C04",
            "p_C05",
            "p_M01",
            "p_M02",
            "p_M03",
            "p_C01_fault",
            "p_C02_fault",
            "p_C03_fault",
            "p_C04_fault",
            "p_C05_fault",
            "p_M01_fault",
            "p_M02_fault",
            "p_M03_fault",
            "top_features",
        ]
        self.assertEqual(list(self.prob_df.columns), expected_cols)
        self.assertEqual(len(self.prob_df), 936)
        self.assertEqual(int(self.prob_df.isna().sum().sum()), 0)

        # 추론용 초기 확률 CSV에 정답 열이 섞이지 않았는지 확인
        self.assertNotIn("scenario_id", self.prob_df.columns)
        self.assertNotIn("is_compound", self.prob_df.columns)

        p_all = self.prob_df[[f"p_{c}" for c in train_9c.NINE_SCENARIOS]].to_numpy(dtype=float)
        p_fault = self.prob_df[[f"p_{c}_fault" for c in train_9c.EIGHT_FAULT_SCENARIOS]].to_numpy(
            dtype=float
        )
        self.assertTrue(np.all((p_all >= 0.0) & (p_all <= 1.0)))
        self.assertTrue(np.all((p_fault >= 0.0) & (p_fault <= 1.0)))
        self.assertTrue(np.allclose(p_all.sum(axis=1), 1.0, atol=1e-4))
        self.assertTrue(np.allclose(p_fault.sum(axis=1), 1.0, atol=1e-4))
        self.assertTrue((self.prob_df["entropy_bits"] >= 0.0).all())

    def test_test_split_preserved_and_val_calibration_improves_nll(self) -> None:
        self.assertFalse(self.report["test_evaluated"])
        self.assertTrue(self.report["test_preserved_for_final_evaluation"])
        self.assertNotIn("test_raw", self.report)
        self.assertNotIn("test_calibrated", self.report)

        raw_val = self.report["selected_val_raw"]
        cal_val = self.report["selected_val_calibrated"]
        self.assertLessEqual(cal_val["log_loss"], raw_val["log_loss"])
        self.assertLess(cal_val["ece"], raw_val["ece"])
        self.assertGreater(cal_val["accuracy"], 0.85)
        self.assertGreater(cal_val["macro_f1"], 0.85)
        self.assertLess(cal_val["classwise_ece"], 0.03)

        id_acc = self.report["validation_comparison"]["id_only_leakage_check"]["accuracy"]
        self.assertLess(id_acc, 0.25)

    def test_train_only_preprocessing_no_val_or_test_leakage(self) -> None:
        raw_df = train_v2.build_feature_table_v2(self.out_dir)
        splits = pd.read_csv(self.out_dir / "splits.csv")
        tr_raw = raw_df.merge(splits[["case_id", "split"]], on="case_id")
        tr_raw = tr_raw[tr_raw["split"] == "train"].reset_index(drop=True)

        for col in train_v2.NULLABLE_SENSOR_COLS:
            expected_med = float(np.nanmedian(tr_raw[col].to_numpy(dtype=float)))
            self.assertAlmostEqual(self.artifact["imputer_medians"][col], expected_med, places=10)

        imp = train_v2.SensorImputer().fit(tr_raw)
        X_tr = imp.transform_df(tr_raw)[list(train_v2.FEATURE_COLS_V2)].to_numpy(dtype=float)
        expected_mean = np.mean(X_tr, axis=0)
        self.assertTrue(
            np.allclose(self.artifact["standardizer"]["mean"], expected_mean, atol=1e-10)
        )

    def test_realtime_inference_matches_batch_and_handles_all_missing(self) -> None:
        raw_df = train_v2.build_feature_table_v2(self.out_dir)
        truth = pd.read_csv(self.out_dir / "truth.csv")
        merged = raw_df.merge(truth[["case_id", "scenario_id"]], on="case_id")

        # 1) 복합 원인(M02) 사례 단건 추론 vs 배치 CSV 일치
        m02_row = merged[merged["scenario_id"] == "M02"].iloc[0]
        pred = train_9c.predict_case_v2_nine_scenario(m02_row.to_dict(), self.artifact)
        batch = self.prob_df[self.prob_df["case_id"] == m02_row["case_id"]].iloc[0]
        for cname in train_9c.NINE_SCENARIOS:
            self.assertAlmostEqual(pred["probs_all"][cname], float(batch[f"p_{cname}"]), places=5)
        for fname in train_9c.EIGHT_FAULT_SCENARIOS:
            self.assertAlmostEqual(
                pred["probs_fault_only"][fname], float(batch[f"p_{fname}_fault"]), places=5
            )
        self.assertEqual(pred["predicted_scenario"], batch["predicted_scenario"])

        # 2) 9개 공정 센서 전부 None / NaN / 생략 엣지케이스
        preds_edge = []
        for mode in ("none", "nan", "omitted"):
            d = m02_row.to_dict()
            for col in train_v2.NULLABLE_SENSOR_COLS:
                if mode == "none":
                    d[col] = None
                elif mode == "nan":
                    d[col] = float("nan")
                else:
                    d.pop(col, None)
            p_edge = train_9c.predict_case_v2_nine_scenario(d, self.artifact)
            preds_edge.append(p_edge)
            self.assertAlmostEqual(sum(p_edge["probs_all"].values()), 1.0, places=6)
            self.assertAlmostEqual(sum(p_edge["probs_fault_only"].values()), 1.0, places=6)
            self.assertTrue(
                all(np.isfinite(v) and 0.0 <= v <= 1.0 for v in p_edge["probs_all"].values())
            )
            self.assertGreaterEqual(p_edge["entropy_bits"], 0.0)
            self.assertNotIn("nan", p_edge["top_features"].lower())

        self.assertEqual(preds_edge[0], preds_edge[1])
        self.assertEqual(preds_edge[0], preds_edge[2])


if __name__ == "__main__":
    unittest.main()
