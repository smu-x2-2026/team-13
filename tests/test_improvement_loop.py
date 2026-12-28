"""4단계 하네스 기반 개선 반복 루프 단위 테스트 (조기 중단·원복·실패 로그 기록 검증)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_improvement_loop as loop  # noqa: E402


class TestImprovementLoop(unittest.TestCase):
    def test_stops_after_two_consecutive_non_improvements_and_logs_failures(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_log = Path(tmp) / "run-log.md"
            res = loop.run_improvement_loop(
                data_dir=REPO_ROOT / "data" / "generated" / "v2",
                baseline_path=REPO_ROOT / "docs" / "5-spec" / "baseline_val_metrics.json",
                max_iterations=5,
                max_consecutive_no_improve=2,
                log_path=tmp_log,
            )
            self.assertFalse(res["test_accessed"])
            self.assertEqual(res["split"], "val")
            self.assertEqual(res["iterations_executed"], 2)
            self.assertIsNotNone(res["stopped_early_reason"])
            self.assertTrue(all(r["verdict"] != "IMPROVED" for r in res["records"]))
            self.assertTrue(tmp_log.exists())
            text = tmp_log.read_text(encoding="utf-8")
            self.assertIn("REJECTED", text)
            self.assertIn("REVERTED", text)
            self.assertIn("2회 연속 미개선", text)


if __name__ == "__main__":
    unittest.main()
