"""v2.2 신규 배치(+1,200건, 총 3,000건 규모) 유입·확장 실험 단위 테스트."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import evaluate_v22_data_expansion as exp  # noqa: E402


class TestV22DataExpansion(unittest.TestCase):
    def test_v22_batch_disjoint_from_v21_and_passes_intake_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            v22_tmp = Path(tmp) / "v22_small"
            res = exp.run_v22_data_expansion_experiment(
                v21_dir=REPO_ROOT / "data" / "generated" / "v2",
                v22_dir=v22_tmp,
                baseline_path=REPO_ROOT / "docs" / "5-spec" / "baseline_val_metrics.json",
                seed=20260501,
                n_bootstrap=100,
                n_single_groups_per_cause=8,
                n_compound_groups_per_pair=4,
                wafers_per_group=5,
                write_outputs=False,
            )

            # 1) v2.1 test 360건 미재사용 보장
            self.assertFalse(res["v21_test_reused"])
            self.assertTrue(res["intake_gate_result"]["accepted"])
            self.assertEqual(res["intake_gate_result"]["status"], "ACCEPTED")

            # 2) ID·로트·run_group_id가 기존 v2.1과 100% 무중복 및 내부 분할 누수 0건
            v21_cases = pd.read_csv(REPO_ROOT / "data" / "generated" / "v2" / "cases.csv")
            v22_cases = pd.read_csv(v22_tmp / "cases.csv")
            v22_splits = pd.read_csv(v22_tmp / "splits.csv")
            for col in ("case_id", "lot_id", "run_group_id"):
                self.assertTrue(
                    set(v21_cases[col].astype(str)).isdisjoint(set(v22_cases[col].astype(str)))
                )
            self.assertTrue((v22_splits.groupby("lot_id")["v22_role"].nunique() == 1).all())
            self.assertTrue((v22_splits.groupby("run_group_id")["v22_role"].nunique() == 1).all())

            # 3) 독립 holdout 비교 구조 완결성 확인
            hc = res["independent_holdout_comparison"]
            self.assertGreater(hc["n_holdout_cases"], 0)
            for mkey in ("v21_model_train_1080", "v22_model_train_1980"):
                fab = hc[mkey]["strategies"]["fabcheck"]
                self.assertGreaterEqual(fab["accuracy"], 0.85)
                self.assertGreaterEqual(fab["mean_total_cost_krw10k"], 0.0)


if __name__ == "__main__":
    unittest.main()
