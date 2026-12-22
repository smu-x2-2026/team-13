"""FabCheck v2 현실화 시나리오(noisy_fab + multi_cause 3쌍) 파이프라인 단위 테스트."""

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


class TestFabCheckV2Pipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.out_dir = Path(cls._tmpdir.name)
        cls.data_summary = gen_v2.generate_dataset_v2(
            output_dir=cls.out_dir,
            seed=20260402,
            n_single_groups_per_cause=20,
            n_compound_groups_per_pair=12,
            wafers_per_group=6,
            n_repeats=3,
            missing_rate=0.15,
        )
        cls.model_report = train_v2.train_and_evaluate_v2(
            data_dir=cls.out_dir,
            seed=20260402,
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def test_scenario_counts_and_chamber_balance(self) -> None:
        cases = pd.read_csv(self.out_dir / "cases.csv")
        truth = pd.read_csv(self.out_dir / "truth.csv")
        points = pd.read_csv(self.out_dir / "points.csv")
        # 6*20*6 = 720 single + 3*12*6 = 216 compound = 936
        self.assertEqual(len(cases), 936)
        self.assertEqual(len(points), 936 * 49)

        merged = cases.merge(truth[["case_id", "scenario_id"]], on="case_id")
        ct = pd.crosstab(merged["scenario_id"], merged["chamber"])
        for sid in gen_v2.SINGLE_CAUSES:
            for ch in gen_v2.CHAMBERS:
                self.assertEqual(int(ct.loc[sid, ch]), 30)
        for mid in gen_v2.COMPOUND_PAIRS:
            for ch in gen_v2.CHAMBERS:
                self.assertEqual(int(ct.loc[mid, ch]), 18)

    def test_no_split_leakage_across_lot_and_run_group(self) -> None:
        splits = pd.read_csv(self.out_dir / "splits.csv")
        for key in ("lot_id", "run_group_id"):
            per_key = splits.groupby(key)["split"].nunique()
            self.assertTrue((per_key == 1).all(), f"{key} 분할 누수 발생")

    def test_sensor_missingness_and_non_null_wafermap(self) -> None:
        wafers = pd.read_csv(self.out_dir / "wafers.csv")
        proc = pd.read_csv(self.out_dir / "process_log_summary.csv")
        points = pd.read_csv(self.out_dir / "points.csv")

        rates = [float(wafers[c].isna().mean()) for c in gen_v2.NULLABLE_WAFER_SENSORS]
        rates += [float(proc[c].isna().mean()) for c in gen_v2.NULLABLE_PROC_SENSORS]
        mean_rate = float(np.mean(rates))
        self.assertGreater(mean_rate, 0.10)
        self.assertLess(mean_rate, 0.22)

        # 인라인 계측 49점 및 요약 지표는 비결측 유지
        self.assertEqual(int(points["thickness_nm"].isna().sum()), 0)
        for col in ("mean_nm", "center_nm", "edge_mean_nm", "gap_nm", "NU_pct"):
            self.assertEqual(int(wafers[col].isna().sum()), 0)

    def test_m03_true_vs_observed_separation(self) -> None:
        """M03(C01+C05)은 참두께에 C01만, 관측두께에 C01+C05 외곽 편향이 반영되어야 한다."""
        cases = pd.read_csv(self.out_dir / "cases.csv")
        truth = pd.read_csv(self.out_dir / "truth.csv")
        points = pd.read_csv(self.out_dir / "points.csv")
        pt_truth = pd.read_csv(self.out_dir / "point_truth.csv")

        m03_ids = set(truth.loc[truth["scenario_id"] == "M03", "case_id"])
        m03_wafers = set(cases.loc[cases["case_id"].isin(m03_ids), "wafer_id"])
        merged = points[points["wafer_id"].isin(m03_wafers)].merge(
            pt_truth, on=["wafer_id", "point_id"]
        )
        edge = merged[merged["radius_mm"] == 140]
        # C05 외곽 음(-) 편향으로 인해 obs < true (평균 -2.0 nm 이상 차이)
        diff = (edge["thickness_nm"] - edge["true_thickness_nm"]).mean()
        self.assertLess(float(diff), -2.0)

    def test_noisy_or_compound_likelihoods(self) -> None:
        lik = pd.read_csv(self.out_dir / "likelihood.csv")
        piv = lik.pivot(index="scenario_id", columns="test_id", values="p_abnormal")
        for mid, (ca, cb) in gen_v2.COMPOUND_PAIRS.items():
            for tid in ("T01", "T02", "T03", "T04", "T05"):
                la = gen_v2.LIKELIHOOD_ABNORMAL_SINGLE[ca][tid]
                lb = gen_v2.LIKELIHOOD_ABNORMAL_SINGLE[cb][tid]
                expected = round(1.0 - (1.0 - la) * (1.0 - lb), 6)
                self.assertAlmostEqual(float(piv.loc[mid, tid]), expected, places=5)

    def test_v2_noisy_single_schema_and_metrics(self) -> None:
        rep = self.model_report["v2_noisy_single"]
        id_acc = rep["validation_comparison"]["id_only_leakage_check"]["accuracy"]
        self.assertLess(id_acc, 0.30)
        self.assertGreater(rep["test_calibrated"]["macro_f1"], 0.80)
        # noisy_fab로 인해 v1(0.0047 bits)보다 현실적인 불확실성(> 0.05 bits) 존재
        self.assertGreater(rep["test_calibrated"]["mean_entropy_bits"], 0.05)

        prob_df = pd.read_csv(self.out_dir / "initial_probabilities_v2_noisy_single.csv")
        expected_cols = [
            "case_id",
            "split",
            "predicted_cause",
            "entropy_bits",
            "p_C00",
            "p_C01",
            "p_C02",
            "p_C03",
            "p_C04",
            "p_C05",
            "p_C01_fault",
            "p_C02_fault",
            "p_C03_fault",
            "p_C04_fault",
            "p_C05_fault",
            "top_features",
        ]
        self.assertEqual(list(prob_df.columns), expected_cols)
        all_sum = prob_df[[f"p_{c}" for c in train_v2.SINGLE_CAUSES]].sum(axis=1)
        fault_sum = prob_df[[f"p_{c}_fault" for c in train_v2.FAULT_CAUSES]].sum(axis=1)
        self.assertTrue(np.allclose(all_sum, 1.0, atol=1e-4))
        self.assertTrue(np.allclose(fault_sum, 1.0, atol=1e-4))

    def test_v2_multi_cause_metrics_and_compound_detection(self) -> None:
        rep = self.model_report["v2_multi_cause"]["test_calibrated"]
        self.assertGreater(rep["macro_roc_auc"], 0.90)
        self.assertGreater(rep["macro_f1"], 0.78)
        self.assertGreater(rep["compound_both_detected_rate"], 0.65)

        prob_df = pd.read_csv(self.out_dir / "initial_probabilities_v2_multi_cause.csv")
        self.assertEqual(len(prob_df), 936)
        for c in train_v2.FAULT_CAUSES:
            self.assertTrue(((prob_df[f"p_{c}"] >= 0.0) & (prob_df[f"p_{c}"] <= 1.0)).all())

    def test_realtime_inference_matches_batch_csv(self) -> None:
        raw_feat = train_v2.build_feature_table_v2(self.out_dir)
        # Track 1 일치성 검증
        art_single = json.loads(
            (self.out_dir / "model_artifact_v2_noisy_single.json").read_text(encoding="utf-8")
        )
        csv_single = pd.read_csv(self.out_dir / "initial_probabilities_v2_noisy_single.csv")
        cid = csv_single.loc[0, "case_id"]
        row_dict = raw_feat[raw_feat["case_id"] == cid].iloc[0].to_dict()
        pred_s = train_v2.predict_case_v2_single(row_dict, art_single)
        for c in train_v2.SINGLE_CAUSES:
            self.assertAlmostEqual(
                pred_s["probs_all"][c], float(csv_single.loc[0, f"p_{c}"]), places=5
            )

        # Track 2 일치성 검증 (복합 원인 사례 포함)
        art_multi = json.loads(
            (self.out_dir / "model_artifact_v2_multi_cause.json").read_text(encoding="utf-8")
        )
        csv_multi = pd.read_csv(self.out_dir / "initial_probabilities_v2_multi_cause.csv")
        comp_row = csv_multi[csv_multi["is_compound"]].iloc[0]
        row_dict_m = raw_feat[raw_feat["case_id"] == comp_row["case_id"]].iloc[0].to_dict()
        pred_m = train_v2.predict_case_v2_multi(row_dict_m, art_multi)
        for c in train_v2.FAULT_CAUSES:
            self.assertAlmostEqual(
                pred_m["probs_fault"][c], float(comp_row[f"p_{c}"]), places=5
            )
        self.assertAlmostEqual(
            pred_m["p_C00_normal"], float(comp_row["p_C00_normal"]), places=5
        )


if __name__ == "__main__":
    unittest.main()
