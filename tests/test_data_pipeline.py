"""FabCheck 2단계 확장 합성 데이터 파이프라인 품질·누수 검증 테스트."""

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

from generate_fabcheck_data import CAUSES, CHAMBERS, generate_dataset  # noqa: E402


class TestFabCheckDataPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.out_dir = Path(cls._tmpdir.name)
        cls.summary = generate_dataset(
            output_dir=cls.out_dir,
            seed=20260401,
            n_run_groups_per_cause=20,
            wafers_per_group=4,
            n_repeats=2,
            hold_rate=0.03,
        )
        cls.cases = pd.read_csv(cls.out_dir / "cases.csv")
        cls.wafers = pd.read_csv(cls.out_dir / "wafers.csv")
        cls.points = pd.read_csv(cls.out_dir / "points.csv")
        cls.proc = pd.read_csv(cls.out_dir / "process_log_summary.csv")
        cls.truth = pd.read_csv(cls.out_dir / "truth.csv")
        cls.point_truth = pd.read_csv(cls.out_dir / "point_truth.csv")
        cls.catalog = pd.read_csv(cls.out_dir / "test_catalog.csv")
        cls.likelihood = pd.read_csv(cls.out_dir / "likelihood.csv")
        cls.outcomes = pd.read_csv(cls.out_dir / "test_outcomes.csv")
        cls.splits = pd.read_csv(cls.out_dir / "splits.csv")

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def test_no_nulls_and_unique_keys(self) -> None:
        for name, df in [
            ("cases", self.cases),
            ("wafers", self.wafers),
            ("points", self.points),
            ("proc", self.proc),
            ("truth", self.truth),
            ("point_truth", self.point_truth),
            ("catalog", self.catalog),
            ("likelihood", self.likelihood),
            ("outcomes", self.outcomes),
            ("splits", self.splits),
        ]:
            self.assertEqual(int(df.isna().sum().sum()), 0, f"{name}에 결측치 존재")

        self.assertTrue(self.cases["case_id"].is_unique)
        self.assertTrue(self.wafers["wafer_id"].is_unique)
        self.assertEqual(len(self.points), len(self.wafers) * 49)
        self.assertEqual(len(self.point_truth), len(self.wafers) * 49)

    def test_49_points_and_spec_recomputation(self) -> None:
        counts = self.points.groupby("wafer_id").size()
        self.assertTrue((counts == 49).all())

        grp = self.points.groupby("wafer_id")["thickness_nm"]
        re_mean = grp.mean()
        re_nu = 100.0 * (grp.max() - grp.min()) / (2.0 * re_mean)
        re_center = self.points[self.points["point_id"] == 1].set_index("wafer_id")["thickness_nm"]
        re_edge = (
            self.points[self.points["radius_mm"] == 140]
            .groupby("wafer_id")["thickness_nm"]
            .mean()
        )
        w = self.wafers.set_index("wafer_id")
        self.assertLess((w["mean_nm"] - re_mean).abs().max(), 1e-5)
        self.assertLess((w["center_nm"] - re_center).abs().max(), 1e-5)
        self.assertLess((w["edge_mean_nm"] - re_edge).abs().max(), 1e-5)
        self.assertLess((w["gap_nm"] - (re_center - re_edge)).abs().max(), 1e-5)
        self.assertLess((w["NU_pct"] - re_nu).abs().max(), 1e-5)

        re_fail = (re_mean < 97.0) | (re_mean > 103.0) | (re_nu > 3.0)
        re_res = np.where(re_fail, "FAIL", "PASS")
        self.assertTrue((w["result"].to_numpy() == re_res).all())

    def test_no_split_leakage_by_lot_or_run_group(self) -> None:
        splits = self.splits
        for col in ("lot_id", "run_group_id", "case_id"):
            split_sets = {
                s: set(splits.loc[splits["split"] == s, col])
                for s in ("train", "val", "test")
            }
            self.assertTrue(split_sets["train"].isdisjoint(split_sets["val"]), f"{col} train/val 중복")
            self.assertTrue(split_sets["train"].isdisjoint(split_sets["test"]), f"{col} train/test 중복")
            self.assertTrue(split_sets["val"].isdisjoint(split_sets["test"]), f"{col} val/test 중복")

        for s in ("train", "val", "test"):
            present_causes = set(splits.loc[splits["split"] == s, "cause_id"])
            self.assertEqual(present_causes, set(CAUSES), f"{s} 분할에 일부 원인 누락")

    def test_zero_chamber_bias_across_causes(self) -> None:
        merged = self.cases.merge(self.truth[["case_id", "cause_id"]], on="case_id")
        ct = pd.crosstab(merged["cause_id"], merged["chamber"])
        self.assertEqual(list(ct.columns), list(CHAMBERS))
        # 모든 원인에서 챔버 A~D 사례 수가 정확히 동일해야 함
        for cid in CAUSES:
            self.assertEqual(ct.loc[cid].nunique(), 1, f"{cid} 챔버 분포 불균형")

    def test_likelihood_and_catalog_bounds(self) -> None:
        lik = self.likelihood
        self.assertTrue(((lik["p_normal"] >= 0.0) & (lik["p_normal"] <= 1.0)).all())
        self.assertTrue(((lik["p_abnormal"] >= 0.0) & (lik["p_abnormal"] <= 1.0)).all())
        prob_sum = lik["p_normal"] + lik["p_abnormal"]
        self.assertLess((prob_sum - 1.0).abs().max(), 1e-6)

        cat = self.catalog.set_index("test_id")
        self.assertEqual(float(cat.loc["T05", "downtime_min"]), 0.0)
        self.assertEqual(float(cat.loc["T04", "downtime_min"]), 10.0)
        self.assertTrue((cat["downtime_min"] <= cat["duration_min"]).all())

    def test_c05_true_thickness_is_normal_while_observed_has_bias(self) -> None:
        c05_ids = set(self.truth.loc[self.truth["cause_id"] == "C05", "case_id"])
        pt_c05 = self.point_truth[self.point_truth["case_id"].isin(c05_ids)]
        obs_c05 = self.points[self.points["wafer_id"].isin(pt_c05["wafer_id"].unique())]
        merged = pt_c05.merge(obs_c05, on=["wafer_id", "point_id"])
        edge_bias = (merged.loc[merged["radius_mm"] == 140, "thickness_nm"]
                     - merged.loc[merged["radius_mm"] == 140, "true_thickness_nm"])
        self.assertLess(edge_bias.mean(), -2.5)

    def test_no_target_leakage_in_observable_tables(self) -> None:
        forbidden = {"cause_id", "severity", "severity_level", "true_thickness_nm", "outcome", "seed"}
        self.assertTrue(forbidden.isdisjoint(set(self.wafers.columns)))
        self.assertTrue(forbidden.isdisjoint(set(self.points.columns)))
        self.assertTrue(forbidden.isdisjoint(set(self.proc.columns)))

    def test_reproducibility_with_same_seed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp2:
            out2 = Path(tmp2)
            generate_dataset(
                output_dir=out2,
                seed=20260401,
                n_run_groups_per_cause=20,
                wafers_per_group=4,
                n_repeats=2,
                hold_rate=0.03,
            )
            meta1 = json.loads((self.out_dir / "metadata.json").read_text(encoding="utf-8"))
            meta2 = json.loads((out2 / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(meta1, meta2)


if __name__ == "__main__":
    unittest.main()
