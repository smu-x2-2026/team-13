"""6단계 심층 벤치마크·대응 차이·실패/불리 사례 분석 스크립트 단위 테스트."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from evaluate_stage6_benchmark import (  # noqa: E402
    _extract_failure_and_adverse_cases,
    render_markdown_report,
    run_stage6_benchmark,
)
from recommendation_engine import (  # noqa: E402
    NINE_SCENARIOS,
    StoppingConfig,
    evaluate_strategies_on_split,
    load_likelihood_matrix,
    load_test_catalog,
)


class TestStage6Benchmark(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data_dir = REPO_ROOT / "data" / "generated" / "v2"

    def test_final_test_split_guard_blocks_without_confirm_flag(self) -> None:
        with self.assertRaises(PermissionError):
            run_stage6_benchmark(
                data_dir=self.data_dir,
                split="test",
                confirm_final_test=False,
                write_outputs=False,
            )

    def test_val_dry_run_reproducible_consistent_and_complete(self) -> None:
        r1 = run_stage6_benchmark(
            data_dir=self.data_dir,
            split="val",
            confirm_final_test=False,
            n_bootstrap=200,
            downtime_rates=(0.5, 1.0, 3.0),
            confidence_thresholds=(0.85, 0.90),
            write_outputs=False,
        )
        r2 = run_stage6_benchmark(
            data_dir=self.data_dir,
            split="val",
            confirm_final_test=False,
            n_bootstrap=200,
            downtime_rates=(0.5, 1.0, 3.0),
            confidence_thresholds=(0.85, 0.90),
            write_outputs=False,
        )

        # test 미평가 보장 및 동일 시드 완전 재현성 확인
        self.assertFalse(r1["test_evaluated"])
        self.assertEqual(r1["n_cases"], 360)
        self.assertEqual(r1["strategies"], r2["strategies"])
        self.assertEqual(r1["paired_comparisons"], r2["paired_comparisons"])
        self.assertEqual(r1["failure_and_adverse_analysis"], r2["failure_and_adverse_analysis"])

        # recommendation_engine.evaluate_strategies_on_split과 수치 100% 일치 확인
        prob_df = pd.read_csv(self.data_dir / "initial_probabilities_v2_nine_scenario.csv")
        outcomes_df = pd.read_csv(self.data_dir / "test_outcomes.csv")
        truth_df = pd.read_csv(self.data_dir / "truth.csv")
        catalog = load_test_catalog(self.data_dir / "test_catalog.csv")
        likelihood = load_likelihood_matrix(self.data_dir / "likelihood.csv", scenarios=NINE_SCENARIOS)
        ref = evaluate_strategies_on_split(
            prob_df=prob_df,
            outcomes_df=outcomes_df,
            truth_df=truth_df,
            catalog=catalog,
            likelihood=likelihood,
            split="val",
            config=StoppingConfig(),
            repeat_ids=(1, 2, 3),
            seed=20260402,
        )
        for strat in ("random", "min_cost", "max_ig", "fabcheck"):
            self.assertAlmostEqual(
                r1["strategies"][strat]["mean_total_cost_krw10k"],
                ref["strategies"][strat]["mean_total_cost_krw10k"],
                places=4,
            )
            self.assertAlmostEqual(
                r1["strategies"][strat]["accuracy"],
                ref["strategies"][strat]["accuracy"],
                places=4,
            )

        # 대응 비교 승/무/패 합 = 1.0, 신뢰구간 하한 <= 상한 검증
        for key in ("vs_random", "vs_min_cost", "vs_max_ig"):
            p = r1["paired_comparisons"][key]
            rates = p["cost_outcome_rates_all"]
            rate_sum = (
                rates["fabcheck_cheaper_rate"]
                + rates["tie_rate"]
                + rates["fabcheck_costlier_rate"]
            )
            self.assertAlmostEqual(rate_sum, 1.0, places=3)
            cs = p["cost_saving_krw10k_all"]
            self.assertLessEqual(cs["ci95_low"], cs["ci95_high"])
            self.assertGreater(cs["n_clusters"], 1)

        # 오답·미해결 건수가 전체 정확도·미해결률과 정확히 일치하는지 검증
        n_runs = r1["n_total_runs"]
        fab = r1["strategies"]["fabcheck"]
        inc_cnt = r1["failure_and_adverse_analysis"]["incorrect_summary"]["count_runs"]
        unr_cnt = r1["failure_and_adverse_analysis"]["unresolved_summary"]["count_runs"]
        self.assertAlmostEqual(1.0 - inc_cnt / n_runs, fab["accuracy"], places=4)
        self.assertAlmostEqual(unr_cnt / n_runs, fab["unresolved_rate"], places=4)

        # Markdown 리포트에 필수 섹션과 적용 한계 문구 포함 확인
        md = render_markdown_report(r1)
        self.assertIn("적용 한계", md)
        self.assertIn("사례별 대응 차이", md)
        self.assertIn("실패·미해결·불리 사례 심층 분석", md)

    def test_synthetic_failure_and_adverse_classification(self) -> None:
        # 의도적 오답(0회 과신 + HOLD 포함 오답), 미해결, 비용 불리 사례 검증
        rows = [
            # Case 1: FabCheck 0회 과신 오답
            {
                "case_id": "SYN1",
                "repeat_id": 1,
                "true_scenario": "M01",
                "initial_top_scenario": "C03",
                "initial_top_prob": 0.94,
                "predicted_scenario": "C03",
                "top_probability": 0.94,
                "is_correct": False,
                "resolved": True,
                "stop_reason": "CONFIDENCE_REACHED",
                "n_tests": 0,
                "n_holds": 0,
                "total_cost_krw10k": 0.0,
                "test_sequence": "",
                "strategy": "fabcheck",
            },
            # Case 2: FabCheck HOLD 후 미해결 & min_cost보다 비쌈
            {
                "case_id": "SYN2",
                "repeat_id": 1,
                "true_scenario": "C02",
                "initial_top_scenario": "C01",
                "initial_top_prob": 0.55,
                "predicted_scenario": "C01",
                "top_probability": 0.72,
                "is_correct": False,
                "resolved": False,
                "stop_reason": "MAX_TESTS_REACHED",
                "n_tests": 2,
                "n_holds": 1,
                "total_cost_krw10k": 210.0,
                "test_sequence": "T01:HOLD -> T02:NORMAL",
                "strategy": "fabcheck",
            },
        ]
        # 기준 전략 3종 추가 (SYN2에서 min_cost가 90만 원으로 FabCheck보다 저렴)
        for base, c2 in (("random", 250.0), ("min_cost", 90.0), ("max_ig", 210.0)):
            rows.append({**rows[0], "strategy": base})
            rows.append(
                {
                    **rows[1],
                    "strategy": base,
                    "total_cost_krw10k": c2,
                    "is_correct": True,
                    "resolved": True,
                    "test_sequence": "T02:ABNORMAL",
                }
            )

        out = _extract_failure_and_adverse_cases(pd.DataFrame(rows))
        self.assertEqual(out["incorrect_summary"]["count_runs"], 2)
        self.assertEqual(
            out["incorrect_summary"]["by_category"]["INITIAL_OVERCONFIDENT_MISCLASSIFICATION"], 1
        )
        self.assertEqual(
            out["incorrect_summary"]["by_category"]["UNRESOLVED_MISCLASSIFICATION"], 1
        )
        self.assertEqual(out["unresolved_summary"]["count_runs"], 1)
        adv_min = out["adverse_cost_cases"]["vs_min_cost"]
        self.assertEqual(adv_min["count_costlier_runs"], 1)
        self.assertAlmostEqual(adv_min["max_excess_cost_krw10k"], 120.0, places=4)


if __name__ == "__main__":
    unittest.main()
