"""멀티라벨→9시나리오 변환, 4단계 검사 추천·베이즈 갱신, val 비교 모듈 단위 테스트."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import compare_nine_scenario_models_val as cmp_val  # noqa: E402
import generate_fabcheck_data_v2 as gen_v2  # noqa: E402
import multilabel_to_nine_converter as conv9  # noqa: E402
import recommendation_engine as rec  # noqa: E402
import train_cause_model_v2 as train_v2  # noqa: E402
import train_nine_scenario_model_v2 as train_9c  # noqa: E402


class TestMultilabelConverterAndRecommendation(unittest.TestCase):
    def test_converter_exact_math_and_boundary_cases(self) -> None:
        # 1) M02 (C01+C02) 지배 사례: 수식 직접 검산
        p_in = {"C01": 0.8, "C02": 0.9, "C03": 0.1, "C04": 0.05, "C05": 0.02}
        res = conv9.convert_multilabel_probs_to_nine(p_in, temperature=1.0)
        probs = res["probs_all"]
        self.assertAlmostEqual(sum(probs.values()), 1.0, places=10)
        self.assertAlmostEqual(sum(res["probs_fault_only"].values()), 1.0, places=10)
        self.assertEqual(res["predicted_scenario"], "M02")

        # unnormalized ratio M02 / C01 = (p1*p2*(1-p3)*(1-p4)*(1-p5)) / (p1*(1-p2)*(1-p3)*(1-p4)*(1-p5)) = p2 / (1-p2) = 9.0
        self.assertAlmostEqual(probs["M02"] / probs["C01"], 9.0, places=10)
        self.assertGreaterEqual(res["out_of_scope_residual_mass"], 0.0)
        self.assertLessEqual(res["out_of_scope_residual_mass"], 1.0)

        # 2) 경계값: 모두 0.0 -> C00 = 1.0
        res_zero = conv9.convert_multilabel_probs_to_nine(
            {"C01": 0.0, "C02": 0.0, "C03": 0.0, "C04": 0.0, "C05": 0.0}
        )
        self.assertAlmostEqual(res_zero["probs_all"]["C00"], 1.0, places=10)
        self.assertEqual(res_zero["predicted_scenario"], "C00")
        self.assertAlmostEqual(res_zero["entropy_bits"], 0.0, places=10)

        # 3) 극단 경계값: 5원인 모두 1.0 (공식 9개 시나리오 unnorm 합 = 0) -> 안전 균등분포 폴백
        res_ones = conv9.convert_multilabel_probs_to_nine(
            {"C01": 1.0, "C02": 1.0, "C03": 1.0, "C04": 1.0, "C05": 1.0}
        )
        self.assertAlmostEqual(sum(res_ones["probs_all"].values()), 1.0, places=10)
        self.assertAlmostEqual(res_ones["out_of_scope_residual_mass"], 1.0, places=10)
        for s in train_9c.NINE_SCENARIOS:
            self.assertAlmostEqual(res_ones["probs_all"][s], 1.0 / 9.0, places=10)

    def test_information_gain_and_bayesian_update_edge_cases(self) -> None:
        scenarios = ("C00", "C01", "C02")
        prior = {"C00": 0.2, "C01": 0.5, "C02": 0.3}

        # 1) 정보 없는 균일 우도(모든 원인 p_abn=0.5) -> IG = 0.0
        uninf_lik = {s: (0.5, 0.5) for s in scenarios}
        ig0, qn0, qa0 = rec.expected_information_gain(prior, uninf_lik, scenarios=scenarios)
        self.assertAlmostEqual(ig0, 0.0, places=12)
        self.assertAlmostEqual(qn0, 0.5, places=12)
        self.assertAlmostEqual(qa0, 0.5, places=12)

        # 2) 확신된 원-핫 분포 -> H(p) = 0 -> IG = 0.0
        det_prior = {"C00": 0.0, "C01": 1.0, "C02": 0.0}
        inf_lik = {"C00": (0.97, 0.03), "C01": (0.05, 0.95), "C02": (0.96, 0.04)}
        ig_det, _, _ = rec.expected_information_gain(det_prior, inf_lik, scenarios=scenarios)
        self.assertAlmostEqual(ig_det, 0.0, places=12)

        # 3) 일반 베이즈 갱신 정확도 검증 (ABNORMAL 관찰)
        ig_inf, _, _ = rec.expected_information_gain(prior, inf_lik, scenarios=scenarios)
        self.assertGreater(ig_inf, 0.4)
        upd = rec.bayesian_update(prior, inf_lik, "ABNORMAL", scenarios=scenarios)
        self.assertEqual(upd.status, "UPDATED")
        expected_q = 0.2 * 0.03 + 0.5 * 0.95 + 0.3 * 0.04
        self.assertAlmostEqual(upd.observed_prob, expected_q, places=10)
        self.assertAlmostEqual(upd.posterior["C01"], (0.5 * 0.95) / expected_q, places=10)
        self.assertAlmostEqual(sum(upd.posterior.values()), 1.0, places=10)

        # 4) HOLD 처리 -> 확률 불변
        upd_hold = rec.bayesian_update(prior, inf_lik, "HOLD", scenarios=scenarios)
        self.assertEqual(upd_hold.status, "HELD")
        for s in scenarios:
            self.assertAlmostEqual(upd_hold.posterior[s], prior[s], places=10)

        # 5) 관찰 확률 q_j(y) = 0 모순 입력 -> 에러 상태 반환 및 0 나눗셈 없음
        zero_lik = {"C00": (1.0, 0.0), "C01": (1.0, 0.0), "C02": (1.0, 0.0)}
        upd_zero = rec.bayesian_update(prior, zero_lik, "ABNORMAL", scenarios=scenarios)
        self.assertEqual(upd_zero.status, "LIKELIHOOD_ZERO_ERROR")
        self.assertEqual(upd_zero.observed_prob, 0.0)
        for s in scenarios:
            self.assertAlmostEqual(upd_zero.posterior[s], prior[s], places=10)

    def test_cost_downtime_separation_and_budget_unresolved(self) -> None:
        cat = {
            "T01": rec.TestSpec("T01", "C01", "TC", fee_krw10k=100.0, duration_min=90.0, downtime_min=90.0),
            "T04": rec.TestSpec("T04", "C04", "APC", fee_krw10k=10.0, duration_min=20.0, downtime_min=10.0),
            "T05": rec.TestSpec("T05", "C05", "SE", fee_krw10k=5.0, duration_min=5.0, downtime_min=0.0),
        }
        # 직접비와 정지 손실 분리 확인 (T04: r=1 -> 20, r=5 -> 60; T05: r=5에도 정지 0분이므로 5)
        self.assertAlmostEqual(cat["T04"].total_cost_krw10k(1.0), 20.0)
        self.assertAlmostEqual(cat["T04"].total_cost_krw10k(5.0), 60.0)
        self.assertAlmostEqual(cat["T05"].total_cost_krw10k(5.0), 5.0)
        self.assertAlmostEqual(cat["T05"].downtime_loss_krw10k(5.0), 0.0)

        # 예산 한도 초과 시 미해결(UNRESOLVED) 및 HOLD 누적 비용·시간 반영 확인
        scenarios = ("C00", "C01", "C04", "C05")
        prior = {"C00": 0.25, "C01": 0.25, "C04": 0.25, "C05": 0.25}
        lik = {
            "T01": {"C00": (0.97, 0.03), "C01": (0.05, 0.95), "C04": (0.95, 0.05), "C05": (0.97, 0.03)},
            "T04": {"C00": (0.97, 0.03), "C01": (0.95, 0.05), "C04": (0.05, 0.95), "C05": (0.98, 0.02)},
            "T05": {"C00": (0.98, 0.02), "C01": (0.98, 0.02), "C04": (0.97, 0.03), "C05": (0.02, 0.98)},
        }
        outcomes = {"T01": "NORMAL", "T04": "HOLD", "T05": "HOLD"}
        res = rec.simulate_case(
            case_id="TEST1",
            initial_probs=prior,
            latent_outcomes=outcomes,
            catalog=cat,
            likelihood=lik,
            strategy="fabcheck",
            config=rec.StoppingConfig(
                confidence_threshold=0.95, max_tests=5, downtime_rate_krw10k_per_min=1.0, max_budget_krw10k=30.0
            ),
            true_scenario="C01",
            scenarios=scenarios,
        )
        self.assertFalse(res.resolved)
        self.assertEqual(res.stop_reason, "BUDGET_EXCEEDED")
        self.assertEqual(res.n_holds, 2)
        self.assertAlmostEqual(res.direct_fee_krw10k, 15.0)  # T05(5) + T04(10)
        self.assertAlmostEqual(res.downtime_loss_krw10k, 10.0)  # T05(0) + T04(10)
        self.assertAlmostEqual(res.total_cost_krw10k, 25.0)
        self.assertAlmostEqual(res.total_duration_min, 25.0)  # 5 + 20
        self.assertAlmostEqual(res.total_downtime_min, 10.0)  # 0 + 10
        # HOLD 2회만 발생했으므로 최종 확률은 초기 확률과 동일해야 함
        for s in scenarios:
            self.assertAlmostEqual(res.final_probs[s], prior[s], places=10)


class TestEndToEndValComparisonPipeline(unittest.TestCase):
    def test_val_comparison_preserves_test_and_compares_four_strategies(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            gen_v2.generate_dataset_v2(
                output_dir=out_dir,
                seed=20260402,
                n_single_groups_per_cause=16,
                n_compound_groups_per_pair=8,
                wafers_per_group=4,
                n_repeats=2,
                missing_rate=0.15,
            )
            train_v2.train_and_evaluate_v2(data_dir=out_dir, seed=20260402)
            train_9c.train_and_evaluate_nine_scenario_v2(data_dir=out_dir, seed=20260402)
            conv_rep = conv9.convert_v2_multilabel_dataset(data_dir=out_dir, calibrate_on_val=True)
            cmp_rep = cmp_val.compare_models_on_val(data_dir=out_dir, seed=20260402)

            # test 분할 절대 미평가 보존 확인
            self.assertFalse(conv_rep["test_evaluated"])
            self.assertTrue(conv_rep["test_preserved_for_final_evaluation"])
            self.assertFalse(cmp_rep["test_evaluated"])
            self.assertTrue(cmp_rep["test_preserved_for_final_evaluation"])
            self.assertEqual(cmp_rep["evaluation_split"], "val")

            # 변환 CSV 스키마 및 합=1 확인
            conv_df = pd.read_csv(out_dir / "initial_probabilities_v2_multilabel_converted9.csv")
            direct_df = pd.read_csv(out_dir / "initial_probabilities_v2_nine_scenario.csv")
            self.assertEqual(list(conv_df.columns), list(direct_df.columns))
            p9 = conv_df[[f"p_{s}" for s in train_9c.NINE_SCENARIOS]].to_numpy(dtype=float)
            self.assertTrue(np.allclose(p9.sum(axis=1), 1.0, atol=1e-4))

            # 4대 전략(random, min_cost, max_ig, fabcheck) 모두 결과 산출 확인
            winner = cmp_rep["selected_final_model"]
            self.assertIn(winner, cmp_rep["stage4_simulation_val"])
            strats = cmp_rep["stage4_simulation_val"][winner]["strategies"]
            self.assertEqual(set(strats.keys()), {"random", "min_cost", "max_ig", "fabcheck"})
            for sname, sdata in strats.items():
                self.assertGreaterEqual(sdata["mean_total_cost_krw10k"], 0.0)
                self.assertAlmostEqual(
                    sdata["mean_direct_fee_krw10k"] + sdata["mean_downtime_loss_krw10k"],
                    sdata["mean_total_cost_krw10k"],
                    places=3,
                )
                self.assertAlmostEqual(
                    sdata["resolved_rate"] + sdata["unresolved_rate"], 1.0, places=4
                )


if __name__ == "__main__":
    unittest.main()
