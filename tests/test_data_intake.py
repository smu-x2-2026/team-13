"""3단계 새 데이터 수신·검증·격리 게이트 단위 테스트."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import ingest_new_data as intake  # noqa: E402
from train_cause_model_v2 import build_feature_table_v2  # noqa: E402


class TestDataIntakeGate(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ref_dir = REPO_ROOT / "data" / "generated" / "v2"
        raw = build_feature_table_v2(cls.ref_dir)
        splits = pd.read_csv(cls.ref_dir / "splits.csv")
        val_obs = (
            raw.merge(splits[["case_id", "split"]], on="case_id", how="inner")
            .query("split == 'val'")
            .head(24)
            .copy()
            .reset_index(drop=True)
        )
        # 신규 배치처럼 새 case_id / lot_id / run_group_id 부여 (기존 test와 무관)
        val_obs["case_id"] = [f"NEWCASE{i:04d}" for i in range(len(val_obs))]
        val_obs["lot_id"] = [f"NEWLOT{i // 6:03d}" for i in range(len(val_obs))]
        val_obs["run_group_id"] = [f"NEWRG{i // 6:03d}" for i in range(len(val_obs))]
        val_obs["split"] = ["train" if i < 12 else "val" for i in range(len(val_obs))]
        # 관측 입력 전용 열만 남김 (정답 열 배제)
        keep_cols = (
            ["case_id", "lot_id", "run_group_id", "split"]
            + list(intake.REQUIRED_WAFERMAP_COLS)
            + list(intake.NULLABLE_SENSOR_COLS)
        )
        cls.clean_batch = val_obs[keep_cols].copy()

    def test_clean_batch_accepted_and_scored(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            csv_path = tmp_dir / "clean_batch.csv"
            self.clean_batch.to_csv(csv_path, index=False)

            res = intake.ingest_new_data(
                input_csv=csv_path,
                batch_id="batch_clean_01",
                dataset_version="2.2.0-new-batch",
                source_method="synthetic_validation_sample",
                seed=20260499,
                reference_dir=self.ref_dir,
                intake_root=tmp_dir / "intake",
            )
            self.assertTrue(res["accepted"])
            self.assertEqual(res["status"], "ACCEPTED")
            self.assertEqual(res["provenance"]["dataset_version"], "2.2.0-new-batch")
            self.assertEqual(res["provenance"]["seed"], 20260499)
            self.assertEqual(res["step4_baseline_model_scoring"]["n_scored"], len(self.clean_batch))
            self.assertTrue(Path(res["manifest_path"]).exists())
            self.assertFalse((tmp_dir / "intake" / "quarantine" / "batch_clean_01").exists())

    def test_wrong_unit_kelvin_angstrom_pascal_quarantined(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)

            # 1) 온도 °C -> K (+273.15) 단위 실수
            kelvin_df = self.clean_batch.copy()
            kelvin_df["temp_center_C"] = kelvin_df["temp_center_C"] + 273.15
            k_csv = tmp_dir / "bad_kelvin.csv"
            kelvin_df.to_csv(k_csv, index=False)
            rk = intake.ingest_new_data(
                input_csv=k_csv,
                batch_id="batch_kelvin",
                dataset_version="bad-1",
                source_method="unit_test_kelvin",
                reference_dir=self.ref_dir,
                intake_root=tmp_dir / "intake",
            )
            self.assertFalse(rk["accepted"])
            self.assertEqual(rk["status"], "QUARANTINED")
            self.assertTrue(
                any("UNIT_ERROR_KELVIN_SUSPECTED" in e for e in rk["rejection_reasons"])
            )
            self.assertTrue(Path(rk["rejection_reason_path"]).exists())
            self.assertFalse((tmp_dir / "intake" / "accepted" / "batch_kelvin").exists())

            # 2) 두께 nm -> Å (×10) 단위 실수
            ang_df = self.clean_batch.copy()
            ang_df["mean_nm"] = ang_df["mean_nm"] * 10.0
            a_csv = tmp_dir / "bad_angstrom.csv"
            ang_df.to_csv(a_csv, index=False)
            ra = intake.ingest_new_data(
                input_csv=a_csv,
                batch_id="batch_angstrom",
                dataset_version="bad-2",
                source_method="unit_test_angstrom",
                reference_dir=self.ref_dir,
                intake_root=tmp_dir / "intake",
            )
            self.assertFalse(ra["accepted"])
            self.assertTrue(
                any("UNIT_ERROR_ANGSTROM_SUSPECTED" in e for e in ra["rejection_reasons"])
            )

            # 3) 압력 Torr -> Pa (×133.32) 단위 실수
            pa_df = self.clean_batch.copy()
            pa_df["pressure_Torr"] = pa_df["pressure_Torr"] * 133.32
            p_csv = tmp_dir / "bad_pascal.csv"
            pa_df.to_csv(p_csv, index=False)
            rp = intake.ingest_new_data(
                input_csv=p_csv,
                batch_id="batch_pascal",
                dataset_version="bad-3",
                source_method="unit_test_pascal",
                reference_dir=self.ref_dir,
                intake_root=tmp_dir / "intake",
            )
            self.assertFalse(rp["accepted"])
            self.assertTrue(
                any("UNIT_ERROR_PASCAL_SUSPECTED" in e for e in rp["rejection_reasons"])
            )

    def test_leaked_ground_truth_column_quarantined(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            leak_df = self.clean_batch.copy()
            leak_df["scenario_id"] = "C01"
            leak_df["true_thickness_nm"] = 100.0
            l_csv = tmp_dir / "bad_leak.csv"
            leak_df.to_csv(l_csv, index=False)

            res = intake.ingest_new_data(
                input_csv=l_csv,
                batch_id="batch_leak",
                dataset_version="bad-leak",
                source_method="unit_test_leak",
                reference_dir=self.ref_dir,
                intake_root=tmp_dir / "intake",
            )
            self.assertFalse(res["accepted"])
            self.assertEqual(res["status"], "QUARANTINED")
            self.assertTrue(
                any("LEAKAGE_FORBIDDEN_COLUMN" in e for e in res["rejection_reasons"])
            )
            saved_reason = json.loads(Path(res["rejection_reason_path"]).read_text(encoding="utf-8"))
            self.assertEqual(saved_reason["status"], "QUARANTINED")

    def test_lot_split_leakage_and_test_overlap_quarantined(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)

            # 1) 동일 lot_id가 train과 val에 동시에 걸친 경우 차단
            bad_lot = self.clean_batch.copy()
            bad_lot.loc[0, "split"] = "train"
            bad_lot.loc[1, "split"] = "val"  # 행 0과 행 1은 같은 NEWLOT000
            bl_csv = tmp_dir / "bad_lot_split.csv"
            bad_lot.to_csv(bl_csv, index=False)

            r_lot = intake.ingest_new_data(
                input_csv=bl_csv,
                batch_id="batch_bad_lot",
                dataset_version="bad-lot",
                source_method="unit_test_lot_split",
                reference_dir=self.ref_dir,
                intake_root=tmp_dir / "intake",
            )
            self.assertFalse(r_lot["accepted"])
            self.assertTrue(any("LOT_SPLIT_LEAKAGE" in e for e in r_lot["rejection_reasons"]))

            # 2) 기존 보존 test 분할 case_id와 겹치는 경우 차단
            ref_splits = pd.read_csv(self.ref_dir / "splits.csv")
            one_test_cid = str(ref_splits.loc[ref_splits["split"] == "test", "case_id"].iloc[0])
            bad_ov = self.clean_batch.copy()
            bad_ov.loc[0, "case_id"] = one_test_cid
            ov_csv = tmp_dir / "bad_test_overlap.csv"
            bad_ov.to_csv(ov_csv, index=False)

            r_ov = intake.ingest_new_data(
                input_csv=ov_csv,
                batch_id="batch_test_overlap",
                dataset_version="bad-overlap",
                source_method="unit_test_overlap",
                reference_dir=self.ref_dir,
                intake_root=tmp_dir / "intake",
            )
            self.assertFalse(r_ov["accepted"])
            self.assertTrue(
                any("TEST_CASE_OVERLAP_LEAKAGE" in e for e in r_ov["rejection_reasons"])
            )


if __name__ == "__main__":
    unittest.main()
