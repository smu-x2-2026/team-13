"""6단계 확장 강건성·신뢰성 검증 및 Exact DP 오프라인 비교 단위 테스트."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from evaluate_stage6_robustness import (  # noqa: E402
    ExactDPSolver,
    assess_input_data_quality,
    build_perturbed_likelihood,
    compute_risk_coverage_curve,
    mask_sensor_dataframe,
    predict_batch_nine_scenario,
    render_robustness_markdown,
    run_stage6_robustness,
    simulate_case_exact_dp,
)
from generate_fabcheck_data_v2 import COMPOUND_PAIRS  # noqa: E402
from recommendation_engine import (  # noqa: E402
    NINE_SCENARIOS,
    StoppingConfig,
    expected_information_gain,
    load_likelihood_matrix,
    load_test_catalog,
    rank_candidate_tests,
)
from train_cause_model_v2 import build_feature_table_v2  # noqa: E402


class TestStage6Robustness(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data_dir = REPO_ROOT / "data" / "generated" / "v2"
        cls.artifact = json.loads(
            (cls.data_dir / "model_artifact_v2_nine_scenario.json").read_text(encoding="utf-8")
        )
        cls.catalog = load_test_catalog(cls.data_dir / "test_catalog.csv")
        cls.likelihood = load_likelihood_matrix(
            cls.data_dir / "likelihood.csv", scenarios=NINE_SCENARIOS
        )

    def test_final_test_split_guard_blocks_without_confirm_flag(self) -> None:
        with self.assertRaises(PermissionError):
            run_stage6_robustness(
                data_dir=self.data_dir,
                split="test",
                confirm_final_test=False,
                write_outputs=False,
            )

    def test_hold_rate_scaling_and_greedy_invariance(self) -> None:
        prior = {s: 1.0 / len(NINE_SCENARIOS) for s in NINE_SCENARIOS}
        ig0, qn0, qa0 = expected_information_gain(
            prior, self.likelihood["T01"], scenarios=NINE_SCENARIOS, hold_rate=0.0
        )
        ig3, qn3, qa3 = expected_information_gain(
            prior, self.likelihood["T01"], scenarios=NINE_SCENARIOS, hold_rate=0.03
        )
        self.assertAlmostEqual(ig3, 0.97 * ig0, places=12)
        self.assertAlmostEqual(qn3, qn0, places=12)
        self.assertAlmostEqual(qa3, qa0, places=12)

        # 경계값 예외 검증
        for bad_hr in (-0.01, 1.0, 1.2, float("nan")):
            with self.assertRaises(ValueError):
                expected_information_gain(
                    prior, self.likelihood["T01"], scenarios=NINE_SCENARIOS, hold_rate=bad_hr
                )

        # 균일 HOLD 3% 적용 시 Greedy 순위 100% 불변 확인
        all_tids = sorted(self.catalog.keys())
        r0 = rank_candidate_tests(prior, all_tids, self.catalog, self.likelihood, hold_rate=0.0)
        r3 = rank_candidate_tests(prior, all_tids, self.catalog, self.likelihood, hold_rate=0.03)
        self.assertEqual([x.test_id for x in r0], [x.test_id for x in r3])

    def test_derived_feature_no_leakage_under_masking(self) -> None:
        raw_df = build_feature_table_v2(self.data_dir).head(20).copy()
        mutated_df = raw_df.copy()
        # 원본 온도·압력 및 파생 피처를 극단값으로 오염시킴
        mutated_df["temp_center_C"] = 499.0
        mutated_df["temp_edge_C"] = 301.0
        mutated_df["temp_diff_C"] = 198.0
        mutated_df["pressure_Torr"] = 9.5
        mutated_df["pressure_mean_err_Torr"] = 7.5

        # 100% 마스킹 시 파생 피처 누수가 0이라면 두 추론 확률은 비트 수준으로 동일해야 함
        m1, rate1 = mask_sensor_dataframe(raw_df, mode="full_100")
        m2, rate2 = mask_sensor_dataframe(mutated_df, mode="full_100")
        self.assertAlmostEqual(rate1, 1.0, places=12)
        self.assertAlmostEqual(rate2, 1.0, places=12)
        p1 = predict_batch_nine_scenario(m1, self.artifact)
        p2 = predict_batch_nine_scenario(m2, self.artifact)
        self.assertTrue(np.allclose(p1, p2, atol=1e-12))

        # 온도 계통 마스킹 시 온도 원본/파생 오염이 완전히 차단되는지 확인
        mut_temp = raw_df.copy()
        mut_temp["temp_center_C"] = 490.0
        mut_temp["temp_edge_C"] = 310.0
        mut_temp["temp_diff_C"] = 180.0
        mt1, _ = mask_sensor_dataframe(raw_df, mode="subsystem_temperature")
        mt2, _ = mask_sensor_dataframe(mut_temp, mode="subsystem_temperature")
        pt1 = predict_batch_nine_scenario(mt1, self.artifact)
        pt2 = predict_batch_nine_scenario(mt2, self.artifact)
        self.assertTrue(np.allclose(pt1, pt2, atol=1e-12))

    def test_perturbed_likelihood_clipping_and_noisy_or(self) -> None:
        for delta in (0.05, -0.05, -0.10):
            lik = build_perturbed_likelihood(delta_pp=delta, clip_min=0.01, clip_max=0.99)
            for tid, smap in lik.items():
                for sid in NINE_SCENARIOS:
                    pn, pa = smap[sid]
                    self.assertGreaterEqual(pn, 0.01 - 1e-9)
                    self.assertLessEqual(pn, 0.99 + 1e-9)
                    self.assertGreaterEqual(pa, 0.01 - 1e-9)
                    self.assertLessEqual(pa, 0.99 + 1e-9)
                    self.assertAlmostEqual(pn + pa, 1.0, places=5)
                # 복합 원인 Noisy-OR 공식 정합성 확인
                for mid, (ca, cb) in COMPOUND_PAIRS.items():
                    la = smap[ca][1]
                    lb = smap[cb][1]
                    expected_pa = float(np.clip(1.0 - (1.0 - la) * (1.0 - lb), 0.01, 0.99))
                    self.assertAlmostEqual(smap[mid][1], expected_pa, places=5)

        # C05/T05(원래 0.98) + 5%p -> 0.99 클리핑, C00/T05(원래 0.02, 특이도 0.98) + 5%p -> 0.01 클리핑
        lik_plus5 = build_perturbed_likelihood(delta_pp=0.05)
        self.assertAlmostEqual(lik_plus5["T05"]["C05"][1], 0.99, places=6)
        self.assertAlmostEqual(lik_plus5["T05"]["C00"][1], 0.01, places=6)

    def test_exact_dp_bellman_optimality_and_simulation_rules(self) -> None:
        cfg = StoppingConfig(confidence_threshold=0.90, max_tests=5, downtime_rate_krw10k_per_min=1.0)
        prior = {
            "C00": 0.05,
            "C01": 0.30,
            "C02": 0.25,
            "C03": 0.15,
            "C04": 0.10,
            "C05": 0.05,
            "M01": 0.03,
            "M02": 0.05,
            "M03": 0.02,
        }
        solver = ExactDPSolver(
            initial_probs=prior,
            catalog=self.catalog,
            likelihood=self.likelihood,
            config=cfg,
            hold_rate=0.03,
            scenarios=NINE_SCENARIOS,
        ).solve(compute_greedy_expected=True)

        # Exact DP의 이론적 기대비용은 Greedy 정책 기대비용 이하이어야 한다
        self.assertLessEqual(
            solver.expected_dp_cost_krw10k, solver.expected_greedy_cost_krw10k + 1e-9
        )
        self.assertGreater(solver.n_states_visited, 1)

        # HOLD가 포함된 잠재 결과에서도 비용 누적 및 확률 합=1 규칙 확인
        outcomes = {"T01": "ABNORMAL", "T02": "HOLD", "T03": "NORMAL", "T04": "NORMAL", "T05": "NORMAL"}
        res = simulate_case_exact_dp(
            case_id="SYN_DP_1",
            initial_probs=prior,
            latent_outcomes=outcomes,
            catalog=self.catalog,
            likelihood=self.likelihood,
            config=cfg,
            true_scenario="C01",
            hold_rate=0.03,
            solver=solver,
        )
        self.assertAlmostEqual(sum(res.final_probs.values()), 1.0, places=6)
        self.assertAlmostEqual(
            res.direct_fee_krw10k + res.downtime_loss_krw10k, res.total_cost_krw10k, places=4
        )
        self.assertGreaterEqual(res.n_tests, 1)

    def test_input_data_quality_warnings_detection(self) -> None:
        base_row = {
            "temp_center_C": 400.0,
            "temp_edge_C": 399.0,
            "temp_diff_C": 1.0,
            "total_flow_sccm": 500.0,
            "edge_flow_pct": 45.0,
            "pressure_Torr": 2.0,
            "pressure_mean_err_Torr": 0.0,
            "time_s": 120.0,
            "pressure_osc_pp_Torr": 0.02,
            "pressure_std_Torr": 0.01,
            "repeat_meas_std_nm": 0.2,
            "mean_nm": 100.0,
            "center_nm": 100.5,
            "edge_mean_nm": 99.5,
            "gap_nm": 1.0,
            "NU_pct": 1.5,
        }
        # 1) 정상 행 -> 경고 0
        q_ok = assess_input_data_quality(pd.DataFrame([base_row]))
        self.assertEqual(q_ok["any_warning_count"], 0)

        # 2) 고결측 + 물리범위 이탈 + 파생값 모순 동시 탐지
        bad_row = dict(base_row)
        bad_row["temp_center_C"] = np.nan
        bad_row["temp_edge_C"] = np.nan
        bad_row["total_flow_sccm"] = np.nan
        bad_row["pressure_Torr"] = -1.5  # 물리범위 이탈
        bad_row["gap_nm"] = 9.0  # center_nm - edge_mean_nm = 1.0과 모순
        q_bad = assess_input_data_quality(pd.DataFrame([bad_row]))
        self.assertEqual(q_bad["any_warning_count"], 1)
        self.assertEqual(q_bad["warning_counts"]["HIGH_SENSOR_MISSINGNESS"], 1)
        self.assertEqual(q_bad["warning_counts"]["SUBSYSTEM_TEMP_ALL_MISSING"], 1)
        self.assertEqual(q_bad["warning_counts"]["PHYSICAL_RANGE_OUTLIER"], 1)
        self.assertEqual(q_bad["warning_counts"]["DERIVED_VALUE_INCONSISTENCY"], 1)

    def test_risk_coverage_curve_properties(self) -> None:
        y = np.array([0, 1, 2, 0])
        probs = np.array(
            [
                [0.95, 0.05, 0.00],
                [0.10, 0.85, 0.05],
                [0.60, 0.30, 0.10],  # 오답 (conf=0.60)
                [0.92, 0.04, 0.04],
            ]
        )
        rc = compute_risk_coverage_curve(y, probs, thresholds=(0.50, 0.80, 0.90))
        self.assertGreaterEqual(rc["aurc"], 0.0)
        self.assertLessEqual(rc["aurc"], 1.0)
        # 임계값이 올라갈수록 coverage는 단조 비증가
        covs = [pt["coverage"] for pt in rc["points"]]
        self.assertEqual(covs, sorted(covs, reverse=True))
        # tau=0.80 이상에서는 오답(0.60)이 제외되어 selective_risk = 0.0
        self.assertAlmostEqual(rc["points"][1]["selective_risk"], 0.0, places=6)

    def test_end_to_end_val_robustness_pipeline_reproducible(self) -> None:
        r1 = run_stage6_robustness(
            data_dir=self.data_dir,
            split="val",
            confirm_final_test=False,
            n_missing_seeds=2,
            n_bootstrap=100,
            include_exact_dp=True,
            write_outputs=False,
        )
        r2 = run_stage6_robustness(
            data_dir=self.data_dir,
            split="val",
            confirm_final_test=False,
            n_missing_seeds=2,
            n_bootstrap=100,
            include_exact_dp=True,
            write_outputs=False,
        )
        self.assertFalse(r1["test_evaluated"])
        self.assertEqual(r1["n_cases"], 360)
        self.assertLess(r1["baseline_prob_repro_max_abs_diff"], 1e-5)

        # 동일 시드 재현성 (풀이 시간 ms 제외하고 수치 동일)
        self.assertEqual(
            r1["ai_only_and_strategy_comparison"], r2["ai_only_and_strategy_comparison"]
        )
        self.assertEqual(r1["high_missingness_stress"], r2["high_missingness_stress"])
        self.assertEqual(r1["likelihood_error_sensitivity"], r2["likelihood_error_sensitivity"])

        # HOLD 3% 순위 100% 일치 확인
        hv = r1["ai_only_and_strategy_comparison"]["hold_scaling_verification"]
        self.assertEqual(hv["ranking_identical_rate"], 1.0)
        self.assertLess(hv["max_scale_ratio_error"], 1e-9)

        # 우도 교란 시 클리핑 덕분에 LIKELIHOOD_ZERO_ERROR 0건 보장
        for ldata in r1["likelihood_error_sensitivity"].values():
            self.assertEqual(ldata["likelihood_zero_error_runs"], 0)

        # Markdown 렌더링 필수 섹션 및 한계 문구 확인
        md = render_robustness_markdown(r1)
        self.assertIn("AI Only 기준선", md)
        self.assertIn("고결측 스트레스 벤치마크", md)
        self.assertIn("검사 우도표 오차 민감도", md)
        self.assertIn("Risk-Coverage Curve", md)
        self.assertIn("적용 한계 및 주의사항", md)


if __name__ == "__main__":
    unittest.main()
