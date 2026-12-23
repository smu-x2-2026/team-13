"""FabCheck B안 확장 합성 데이터 생성 및 분할 파이프라인.

docs/5-spec/01-process.md (2차 확정안) 7~8절 명세에 따라
300 mm 매엽식 SiO2 PECVD (SiH4 + N2O) 합성 데이터와
학습/검증/테스트 분할표를 data/generated/에 재현 가능하게 생성한다.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

DATASET_VERSION = "2.0.0"
DEFAULT_SEED = 20260401
CHAMBERS = ("A", "B", "C", "D")
CAUSES = ("C00", "C01", "C02", "C03", "C04", "C05")
SEVERITY_LEVELS = ("weak", "medium", "strong")

# docs/5-spec/01-process.md 5.2절 확정안 (직접비 만 원, 소요/정지 시간 분)
TEST_CATALOG: List[Dict[str, object]] = [
    {
        "test_id": "T01",
        "target_cause_id": "C01",
        "test_name": "독립 온도 분포 측정 (TC 웨이퍼)",
        "fee_krw10k": 100.0,
        "duration_min": 90.0,
        "downtime_min": 90.0,
        "evidence_id": "R1/R6",
    },
    {
        "test_id": "T02",
        "target_cause_id": "C02",
        "test_name": "분기별 MFC 유량 검증 (RoR/MFV)",
        "fee_krw10k": 20.0,
        "duration_min": 15.0,
        "downtime_min": 15.0,
        "evidence_id": "R2/R6",
    },
    {
        "test_id": "T03",
        "target_cause_id": "C03",
        "test_name": "샤워헤드 분사 분포·홀 막힘 점검",
        "fee_krw10k": 150.0,
        "duration_min": 120.0,
        "downtime_min": 120.0,
        "evidence_id": "R3/R6",
    },
    {
        "test_id": "T04",
        "target_cause_id": "C04",
        "test_name": "독립 압력계 대조 및 APC 응답 확인",
        "fee_krw10k": 10.0,
        "duration_min": 20.0,
        "downtime_min": 10.0,
        "evidence_id": "R4/R6",
    },
    {
        "test_id": "T05",
        "target_cause_id": "C05",
        "test_name": "기준 시편·타 광학 계측기 교차 측정",
        "fee_krw10k": 5.0,
        "duration_min": 5.0,
        "downtime_min": 0.0,
        "evidence_id": "R5/R6",
    },
]

# docs/5-spec/01-process.md 6절 시나리오 기준 가정값 (P(ABNORMAL | cause, test))
LIKELIHOOD_ABNORMAL: Dict[str, Dict[str, float]] = {
    "C00": {"T01": 0.03, "T02": 0.03, "T03": 0.02, "T04": 0.03, "T05": 0.02},
    "C01": {"T01": 0.95, "T02": 0.05, "T03": 0.03, "T04": 0.05, "T05": 0.02},
    "C02": {"T01": 0.04, "T02": 0.90, "T03": 0.15, "T04": 0.10, "T05": 0.03},
    "C03": {"T01": 0.03, "T02": 0.12, "T03": 0.92, "T04": 0.08, "T05": 0.02},
    "C04": {"T01": 0.05, "T02": 0.08, "T03": 0.05, "T04": 0.95, "T05": 0.03},
    "C05": {"T01": 0.03, "T02": 0.03, "T03": 0.02, "T04": 0.02, "T05": 0.98},
}


def build_49_points() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """기존 scripts/gen.py 및 data/README.md와 동일한 49점 좌표를 생성한다."""
    coords = [(0.0, 0.0, 0.0, 0.0)]
    for radius, count in [(35.0, 8), (70.0, 8), (105.0, 16), (140.0, 16)]:
        for theta in np.arange(count) * 2.0 * np.pi / count:
            coords.append(
                (radius, radius * np.cos(theta), radius * np.sin(theta), float(theta))
            )
    arr = np.array(coords, dtype=float)
    return arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]


def _severity_value(level: str, rng: np.random.Generator) -> float:
    if level == "normal":
        return 0.0
    bounds = {
        "weak": (0.30, 0.50),
        "medium": (0.55, 0.78),
        "strong": (0.82, 1.00),
    }
    lo, hi = bounds[level]
    return float(rng.uniform(lo, hi))


def _assign_splits(
    run_groups: pd.DataFrame,
    rng: np.random.Generator,
    train_ratio: float = 0.60,
    val_ratio: float = 0.20,
) -> Dict[str, str]:
    """(cause_id, chamber)별로 층화하여 run_group_id 단위 train/val/test를 배정한다."""
    split_map: Dict[str, str] = {}
    for (_, _), grp in run_groups.groupby(["cause_id", "chamber"]):
        ids = grp["run_group_id"].to_numpy().copy()
        rng.shuffle(ids)
        n = len(ids)
        n_train = max(1, int(round(n * train_ratio)))
        n_val = max(1, int(round(n * val_ratio)))
        if n_train + n_val >= n:
            n_train = max(1, n - 2)
            n_val = 1
        for idx, rg_id in enumerate(ids):
            if idx < n_train:
                split_map[rg_id] = "train"
            elif idx < n_train + n_val:
                split_map[rg_id] = "val"
            else:
                split_map[rg_id] = "test"
    return split_map


def generate_dataset(
    output_dir: Path,
    seed: int = DEFAULT_SEED,
    n_run_groups_per_cause: int = 40,
    wafers_per_group: int = 6,
    n_repeats: int = 3,
    hold_rate: float = 0.03,
) -> Dict[str, object]:
    """FabCheck 2차 확정안 기반 전체 합성 데이터 테이블을 생성하고 저장한다."""
    if n_run_groups_per_cause % len(CHAMBERS) != 0:
        raise ValueError("n_run_groups_per_cause는 챔버 수(4)의 배수여야 합니다.")
    if not (0.0 <= hold_rate < 0.25):
        raise ValueError("hold_rate는 [0.0, 0.25) 범위여야 합니다.")

    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    rad, x_mm, y_mm, theta_pt = build_49_points()
    edge_mask = rad == 140.0

    # 1) 독립 run_group_id(=lot_id) 설계: 모든 원인이 챔버 A~D에 정확히 균등 분포
    rg_rows = []
    rg_idx = 0
    for cause_id in CAUSES:
        for k in range(n_run_groups_per_cause):
            rg_idx += 1
            chamber = CHAMBERS[k % len(CHAMBERS)]
            sev_level = "normal" if cause_id == "C00" else SEVERITY_LEVELS[k % 3]
            sev_val = _severity_value(sev_level, rng)
            rg_rows.append(
                {
                    "run_group_id": f"RG{rg_idx:04d}",
                    "lot_id": f"L{rg_idx:03d}",
                    "chamber": chamber,
                    "cause_id": cause_id,
                    "severity_level": sev_level,
                    "severity": round(sev_val, 4),
                    "sector_angle_rad": float(rng.uniform(0.0, 2.0 * np.pi)),
                }
            )
    rg_df = pd.DataFrame(rg_rows)
    # 생성 순서를 섞어 lot_id/시간 순서에 따른 원인 편향을 차단
    perm = rng.permutation(len(rg_df))
    rg_df = rg_df.iloc[perm].reset_index(drop=True)
    rg_df["lot_id"] = [f"L{i + 1:03d}" for i in range(len(rg_df))]

    split_map = _assign_splits(rg_df, rng)
    rg_df["split"] = rg_df["run_group_id"].map(split_map)

    total_wafers = len(rg_df) * wafers_per_group
    start_times = pd.date_range("2026-01-01", periods=total_wafers, freq="3min")

    case_rows = []
    wafer_rows = []
    proc_summary_rows = []
    truth_rows = []
    split_rows = []
    point_chunks = []
    point_truth_chunks = []
    outcome_rows = []

    wafer_counter = 0
    for _, rg in rg_df.iterrows():
        # 로트 단위 배경 드리프트 (기존 gen.py 노이즈 스케일 연계)
        lot_tc_drift = rng.normal(0.0, 0.42)
        lot_te_drift = rng.normal(0.0, 0.55)
        lot_flow_drift = rng.normal(0.0, 1.2)
        lot_edge_drift = rng.normal(0.0, 0.65)
        lot_p_drift = rng.normal(0.0, 0.016)
        lot_m_drift = rng.normal(0.0, 0.36)
        lot_g_drift = rng.normal(0.0, 0.48)

        cause = str(rg["cause_id"])
        sev = float(rg["severity"])
        sector_angle = float(rg["sector_angle_rad"])

        for slot in range(1, wafers_per_group + 1):
            wafer_counter += 1
            wafer_id = f"W{wafer_counter:05d}"
            case_id = f"CASE{wafer_counter:05d}"

            # 2) 공정 상태 생성 (400 °C, 200 sccm, 50%, 2 Torr, 60 s 기준)
            tc = 400.0 + lot_tc_drift + rng.normal(0.0, 0.22)
            te_base = tc - 0.3 + lot_te_drift + rng.normal(0.0, 0.25)
            flow = 200.0 + lot_flow_drift + rng.normal(0.0, 0.7)
            edge_pct = 50.0 + lot_edge_drift + rng.normal(0.0, 0.32)
            pressure = 2.0 + lot_p_drift + rng.normal(0.0, 0.009)
            dep_time = 60.0 + rng.normal(0.0, 0.1)

            # 10 Hz 압력 시계열 요약 특성 (기본 정상 잡음)
            p_osc_pp = abs(rng.normal(0.025, 0.006))
            p_std = p_osc_pp / 4.0
            repeat_meas_std = abs(rng.normal(0.18, 0.04))

            # 원인별 물리/계측 이상 주입
            c01_temp_drop = 0.0
            c02_edge_drop = 0.0
            c03_local_drop = np.zeros(49, dtype=float)
            c04_p_radial = 0.0
            c05_meas_bias = np.zeros(49, dtype=float)

            if cause == "C01":
                # 외곽 온도 저하 2.0 ~ 7.0 °C (기존 gen.py 최대 6.8 °C 연계)
                c01_temp_drop = 2.0 + 5.0 * sev + rng.normal(0.0, 0.20)
                c01_temp_drop = max(1.5, c01_temp_drop)
            elif cause == "C02":
                # 외곽 공급 비율 저하 3.0 ~ 8.0 %p (50% -> 42~47%)
                c02_edge_drop = 3.0 + 5.0 * sev + rng.normal(0.0, 0.25)
                c02_edge_drop = max(2.0, c02_edge_drop)
                # 유량 변동에 따른 소폭 간접 압력 흔들림(조건부)
                p_osc_pp += abs(rng.normal(0.03 * sev, 0.01))
                p_std = p_osc_pp / 4.0
            elif cause == "C03":
                # 특정 방위각 섹터 분사 저하 (-5% ~ -15% 국부 저하)
                ang_diff = np.angle(np.exp(1j * (theta_pt - sector_angle)))
                sector_profile = np.exp(-0.5 * (ang_diff / 0.70) ** 2)
                radial_weight = (rad / 140.0) ** 1.1
                drop_amp_nm = (5.0 + 10.0 * sev) * 0.85
                c03_local_drop = drop_amp_nm * sector_profile * radial_weight
                c03_local_drop[0] = 0.0
            elif cause == "C04":
                # 설정 2.0 Torr 대비 편차·진동 폭 ±0.15 ~ ±0.40 Torr
                p_amp = 0.15 + 0.25 * sev + rng.normal(0.0, 0.015)
                p_amp = max(0.11, p_amp)
                p_sign = rng.choice([-1.0, 1.0])
                pressure = 2.0 + p_sign * p_amp * rng.uniform(0.6, 1.0)
                p_osc_pp = 2.0 * p_amp
                p_std = p_amp / 1.8
                c04_p_radial = 3.5 + 5.0 * sev
            elif cause == "C05":
                # 공정·참두께 정상, 광학 계측 외곽 편향 -3.0 ~ -8.0 nm + 반복 편차 증가
                bias_amp = 3.0 + 5.0 * sev + rng.normal(0.0, 0.25)
                c05_meas_bias = -bias_amp * (rad / 140.0) ** 2
                repeat_meas_std = 0.65 + 0.95 * sev + abs(rng.normal(0.0, 0.08))

            te = te_base - c01_temp_drop
            edge_pct = edge_pct - c02_edge_drop

            # 3) 49점 참두께 생성 (기존 gen.py 중심-외곽 모델 확장)
            mean_true_base = (
                100.0
                + 0.42 * (tc - 400.0)
                + 0.11 * (flow - 200.0)
                + 3.0 * (pressure - 2.0)
                + 1.6 * (dep_time - 60.0)
                + lot_m_drift
                + rng.normal(0.0, 0.26)
            )
            gap_true_base = (
                1.0
                + 0.99 * (tc - te - 0.3)
                + 0.86 * (50.0 - edge_pct)
                + c04_p_radial
                + lot_g_drift
                + rng.normal(0.0, 0.32)
            )
            tilt_x = rng.normal(0.0, 0.36) * (x_mm / 140.0)
            tilt_y = rng.normal(0.0, 0.36) * (y_mm / 140.0)
            true_h = np.round(
                mean_true_base
                + gap_true_base * (0.45 - (rad / 140.0) ** 2)
                - c03_local_drop
                + tilt_x
                + tilt_y
                + rng.normal(0.0, 0.20, 49),
                3,
            )

            # 4) 계측 잡음·편향 반영 -> 관측 두께 및 규격 재계산
            meas_noise = rng.normal(0.0, 0.12 if cause != "C05" else 0.30, 49)
            obs_h = np.round(true_h + c05_meas_bias + meas_noise, 3)

            avg_nm = float(obs_h.mean())
            center_nm = float(obs_h[0])
            edge_mean_nm = float(obs_h[edge_mask].mean())
            gap_nm = center_nm - edge_mean_nm
            nu_pct = float(100.0 * np.ptp(obs_h) / (2.0 * avg_nm))
            is_fail = (avg_nm < 97.0) or (avg_nm > 103.0) or (nu_pct > 3.0)
            result = "FAIL" if is_fail else "PASS"
            edge_azimuthal_std = float(obs_h[edge_mask].std(ddof=1))

            case_rows.append(
                {
                    "case_id": case_id,
                    "wafer_id": wafer_id,
                    "lot_id": rg["lot_id"],
                    "run_group_id": rg["run_group_id"],
                    "chamber": rg["chamber"],
                }
            )
            wafer_rows.append(
                {
                    "wafer_id": wafer_id,
                    "lot_id": rg["lot_id"],
                    "slot": slot,
                    "start_time": start_times[wafer_counter - 1],
                    "chamber": rg["chamber"],
                    "temp_center_C": round(tc, 6),
                    "temp_edge_C": round(te, 6),
                    "total_flow_sccm": round(flow, 6),
                    "edge_flow_pct": round(edge_pct, 6),
                    "pressure_Torr": round(pressure, 6),
                    "time_s": round(dep_time, 6),
                    "mean_nm": round(avg_nm, 6),
                    "center_nm": round(center_nm, 6),
                    "edge_mean_nm": round(edge_mean_nm, 6),
                    "gap_nm": round(gap_nm, 6),
                    "NU_pct": round(nu_pct, 6),
                    "result": result,
                }
            )
            proc_summary_rows.append(
                {
                    "case_id": case_id,
                    "sampling_hz": 10.0,
                    "pressure_set_Torr": 2.0,
                    "pressure_mean_err_Torr": round(pressure - 2.0, 6),
                    "pressure_osc_pp_Torr": round(p_osc_pp, 6),
                    "pressure_std_Torr": round(p_std, 6),
                    "edge_flow_set_pct": 50.0,
                    "edge_azimuthal_std_nm": round(edge_azimuthal_std, 6),
                    "repeat_meas_std_nm": round(repeat_meas_std, 6),
                }
            )
            truth_rows.append(
                {
                    "case_id": case_id,
                    "cause_id": cause,
                    "severity_level": rg["severity_level"],
                    "severity": rg["severity"],
                    "seed": seed,
                }
            )
            split_rows.append(
                {
                    "case_id": case_id,
                    "lot_id": rg["lot_id"],
                    "run_group_id": rg["run_group_id"],
                    "cause_id": cause,
                    "split": rg["split"],
                }
            )
            point_chunks.append(
                pd.DataFrame(
                    {
                        "wafer_id": wafer_id,
                        "point_id": np.arange(1, 50, dtype=int),
                        "radius_mm": rad.astype(int),
                        "x_mm": np.round(x_mm, 3),
                        "y_mm": np.round(y_mm, 3),
                        "thickness_nm": obs_h,
                    }
                )
            )
            point_truth_chunks.append(
                pd.DataFrame(
                    {
                        "case_id": case_id,
                        "wafer_id": wafer_id,
                        "point_id": np.arange(1, 50, dtype=int),
                        "true_thickness_nm": true_h,
                    }
                )
            )

            # 5) 잠재 검사 결과 생성 (전략 A~D 공통 비교용)
            for test_info in TEST_CATALOG:
                tid = str(test_info["test_id"])
                p_abn = LIKELIHOOD_ABNORMAL[cause][tid]
                for rep in range(1, n_repeats + 1):
                    u_hold = rng.random()
                    if u_hold < hold_rate:
                        outcome = "HOLD"
                    else:
                        outcome = "ABNORMAL" if rng.random() < p_abn else "NORMAL"
                    outcome_rows.append(
                        {
                            "case_id": case_id,
                            "test_id": tid,
                            "repeat_id": rep,
                            "outcome": outcome,
                        }
                    )

    cases_df = pd.DataFrame(case_rows)
    wafers_df = pd.DataFrame(wafer_rows)
    points_df = pd.concat(point_chunks, ignore_index=True)
    proc_summary_df = pd.DataFrame(proc_summary_rows)
    truth_df = pd.DataFrame(truth_rows)
    point_truth_df = pd.concat(point_truth_chunks, ignore_index=True)
    test_catalog_df = pd.DataFrame(TEST_CATALOG)
    likelihood_rows = []
    for cid in CAUSES:
        for tinfo in TEST_CATALOG:
            tid = str(tinfo["test_id"])
            p_abn = LIKELIHOOD_ABNORMAL[cid][tid]
            likelihood_rows.append(
                {
                    "cause_id": cid,
                    "test_id": tid,
                    "p_normal": round(1.0 - p_abn, 6),
                    "p_abnormal": round(p_abn, 6),
                    "evidence_id": "R6_baseline_assumption",
                }
            )
    likelihood_df = pd.DataFrame(likelihood_rows)
    outcomes_df = pd.DataFrame(outcome_rows)
    splits_df = pd.DataFrame(split_rows)

    tables = {
        "cases.csv": cases_df,
        "wafers.csv": wafers_df,
        "points.csv": points_df,
        "process_log_summary.csv": proc_summary_df,
        "truth.csv": truth_df,
        "point_truth.csv": point_truth_df,
        "test_catalog.csv": test_catalog_df,
        "likelihood.csv": likelihood_df,
        "test_outcomes.csv": outcomes_df,
        "splits.csv": splits_df,
    }
    for filename, df in tables.items():
        df.to_csv(output_dir / filename, index=False, encoding="utf-8-sig")

    summary = {
        "dataset_version": DATASET_VERSION,
        "seed": seed,
        "n_run_groups_per_cause": n_run_groups_per_cause,
        "wafers_per_group": wafers_per_group,
        "n_cases": int(len(cases_df)),
        "n_points": int(len(points_df)),
        "n_repeats": n_repeats,
        "hold_rate": hold_rate,
        "cause_counts": truth_df["cause_id"].value_counts().sort_index().to_dict(),
        "split_counts": splits_df["split"].value_counts().sort_index().to_dict(),
        "result_counts": wafers_df["result"].value_counts().sort_index().to_dict(),
        "chamber_by_cause": (
            cases_df.merge(truth_df[["case_id", "cause_id"]], on="case_id")
            .groupby(["cause_id", "chamber"])
            .size()
            .unstack(fill_value=0)
            .to_dict()
        ),
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="FabCheck 확장 합성 데이터 생성기")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "generated",
        help="출력 디렉터리 (기본: data/generated)",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--groups-per-cause", type=int, default=40)
    parser.add_argument("--wafers-per-group", type=int, default=6)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()

    summary = generate_dataset(
        output_dir=args.output_dir,
        seed=args.seed,
        n_run_groups_per_cause=args.groups_per_cause,
        wafers_per_group=args.wafers_per_group,
        n_repeats=args.repeats,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
