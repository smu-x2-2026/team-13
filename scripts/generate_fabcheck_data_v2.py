"""FabCheck v2 현실화 시나리오 합성 데이터 생성 파이프라인.

v1 확정본(data/generated/)을 전혀 수정하지 않고,
별도 디렉터리(data/generated/v2/)에 두 가지 현실화 요소를 반영한 통합 데이터셋을 생성한다.

1) noisy_fab: 문헌(R1/R2/R5) 범위 내 센서 드리프트/관측 잡음 + 공정 센서 약 15% 결측(NaN)
2) multi_cause: 물리적으로 동시 발생 가능한 3개 복합 원인 쌍 추가
   - M01: C03 + C04 (샤워헤드 국부 막힘 + 챔버 압력/APC 이상)
   - M02: C01 + C02 (히터 외곽 온도 저하 + 외곽 가스 유량 분배 저하)
   - M03: C01 + C05 (히터 외곽 온도 저하 + 광학 계측기 외곽 편향)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

DATASET_VERSION = "2.1.0-realistic-v2"
DEFAULT_SEED = 20260402
CHAMBERS: Tuple[str, ...] = ("A", "B", "C", "D")
SINGLE_CAUSES: Tuple[str, ...] = ("C00", "C01", "C02", "C03", "C04", "C05")
FAULT_CAUSES: Tuple[str, ...] = ("C01", "C02", "C03", "C04", "C05")
COMPOUND_PAIRS: Dict[str, Tuple[str, str]] = {
    "M01": ("C03", "C04"),
    "M02": ("C01", "C02"),
    "M03": ("C01", "C05"),
}
ALL_SCENARIOS: Tuple[str, ...] = SINGLE_CAUSES + tuple(COMPOUND_PAIRS.keys())
SEVERITY_LEVELS: Tuple[str, ...] = ("weak", "medium", "strong")

# v1과 동일한 검사 카탈로그 (docs/5-spec/01-process.md 5.2절)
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

# 단일 원인 우도표 (v1 6절과 동일)
LIKELIHOOD_ABNORMAL_SINGLE: Dict[str, Dict[str, float]] = {
    "C00": {"T01": 0.03, "T02": 0.03, "T03": 0.02, "T04": 0.03, "T05": 0.02},
    "C01": {"T01": 0.95, "T02": 0.05, "T03": 0.03, "T04": 0.05, "T05": 0.02},
    "C02": {"T01": 0.04, "T02": 0.90, "T03": 0.15, "T04": 0.10, "T05": 0.03},
    "C03": {"T01": 0.03, "T02": 0.12, "T03": 0.92, "T04": 0.08, "T05": 0.02},
    "C04": {"T01": 0.05, "T02": 0.08, "T03": 0.05, "T04": 0.95, "T05": 0.03},
    "C05": {"T01": 0.03, "T02": 0.03, "T03": 0.02, "T04": 0.02, "T05": 0.98},
}

# 결측이 주입되는 9개 공정/로그 센서 열 (49점 웨이퍼맵 계측값은 트리거이므로 비결측 유지)
NULLABLE_WAFER_SENSORS: Tuple[str, ...] = (
    "temp_center_C",
    "temp_edge_C",
    "total_flow_sccm",
    "edge_flow_pct",
    "pressure_Torr",
    "time_s",
)
NULLABLE_PROC_SENSORS: Tuple[str, ...] = (
    "pressure_osc_pp_Torr",
    "pressure_std_Torr",
    "repeat_meas_std_nm",
)
ALL_NULLABLE_SENSORS: Tuple[str, ...] = NULLABLE_WAFER_SENSORS + NULLABLE_PROC_SENSORS


def build_likelihood_table() -> Dict[str, Dict[str, float]]:
    """단일 원인 우도표 + Noisy-OR 복합 원인 우도표를 구성한다."""
    table: Dict[str, Dict[str, float]] = {
        cid: dict(vals) for cid, vals in LIKELIHOOD_ABNORMAL_SINGLE.items()
    }
    for mid, (ca, cb) in COMPOUND_PAIRS.items():
        table[mid] = {}
        for tinfo in TEST_CATALOG:
            tid = str(tinfo["test_id"])
            la = LIKELIHOOD_ABNORMAL_SINGLE[ca][tid]
            lb = LIKELIHOOD_ABNORMAL_SINGLE[cb][tid]
            # Noisy-OR: 1 - (1 - L_Aj) * (1 - L_Bj)
            table[mid][tid] = round(1.0 - (1.0 - la) * (1.0 - lb), 6)
    return table


def build_49_points() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """기존 v1과 동일한 300 mm 49점 좌표를 생성한다."""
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
    """(scenario_id, chamber)별로 층화하여 run_group_id 단위 train/val/test를 배정한다."""
    split_map: Dict[str, str] = {}
    for (_, _), grp in run_groups.groupby(["scenario_id", "chamber"]):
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


def _active_causes_for_scenario(scenario_id: str) -> Tuple[str, ...]:
    if scenario_id == "C00":
        return ()
    if scenario_id in COMPOUND_PAIRS:
        return COMPOUND_PAIRS[scenario_id]
    return (scenario_id,)


def generate_dataset_v2(
    output_dir: Path,
    seed: int = DEFAULT_SEED,
    n_single_groups_per_cause: int = 40,
    n_compound_groups_per_pair: int = 20,
    wafers_per_group: int = 6,
    n_repeats: int = 3,
    hold_rate: float = 0.03,
    missing_rate: float = 0.15,
) -> Dict[str, object]:
    """v2 현실화 시나리오(noisy_fab + multi_cause 3쌍) 데이터 테이블을 생성한다."""
    if n_single_groups_per_cause % len(CHAMBERS) != 0:
        raise ValueError("n_single_groups_per_cause는 챔버 수(4)의 배수여야 합니다.")
    if n_compound_groups_per_pair % len(CHAMBERS) != 0:
        raise ValueError("n_compound_groups_per_pair는 챔버 수(4)의 배수여야 합니다.")
    if not (0.0 <= hold_rate < 0.25):
        raise ValueError("hold_rate는 [0.0, 0.25) 범위여야 합니다.")
    if not (0.0 <= missing_rate < 0.50):
        raise ValueError("missing_rate는 [0.0, 0.50) 범위여야 합니다.")

    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    rad, x_mm, y_mm, theta_pt = build_49_points()
    edge_mask = rad == 140.0
    likelihood_table = build_likelihood_table()

    # 1) 독립 run_group_id 설계: 단일 6종(각 40그룹) + 복합 3쌍(각 20그룹), 챔버 완전 균등
    rg_rows = []
    rg_idx = 0
    for scenario_id in ALL_SCENARIOS:
        is_compound = scenario_id in COMPOUND_PAIRS
        n_groups = n_compound_groups_per_pair if is_compound else n_single_groups_per_cause
        for k in range(n_groups):
            rg_idx += 1
            chamber = CHAMBERS[k % len(CHAMBERS)]
            sev_level = "normal" if scenario_id == "C00" else SEVERITY_LEVELS[k % 3]
            sev_val = _severity_value(sev_level, rng)
            rg_rows.append(
                {
                    "run_group_id": f"V2RG{rg_idx:04d}",
                    "lot_id": f"V2L{rg_idx:03d}",
                    "chamber": chamber,
                    "scenario_id": scenario_id,
                    "is_compound": is_compound,
                    "severity_level": sev_level,
                    "severity": round(sev_val, 4),
                    "sector_angle_rad": float(rng.uniform(0.0, 2.0 * np.pi)),
                }
            )
    rg_df = pd.DataFrame(rg_rows)
    perm = rng.permutation(len(rg_df))
    rg_df = rg_df.iloc[perm].reset_index(drop=True)
    rg_df["lot_id"] = [f"V2L{i + 1:03d}" for i in range(len(rg_df))]

    split_map = _assign_splits(rg_df, rng)
    rg_df["split"] = rg_df["run_group_id"].map(split_map)

    total_wafers = len(rg_df) * wafers_per_group
    start_times = pd.date_range("2026-02-01", periods=total_wafers, freq="3min")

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
        # 공정 배경 드리프트 (물리 상태)
        lot_tc_drift = rng.normal(0.0, 0.42)
        lot_te_drift = rng.normal(0.0, 0.55)
        lot_flow_drift = rng.normal(0.0, 1.2)
        lot_edge_drift = rng.normal(0.0, 0.65)
        lot_p_drift = rng.normal(0.0, 0.016)
        lot_m_drift = rng.normal(0.0, 0.36)
        lot_g_drift = rng.normal(0.0, 0.48)

        # noisy_fab: 로트 단위 센서 계측 오프셋 (문헌 R1/R2/R5 근거)
        # 실제 공정 두께에는 영향을 주지 않고 센서 관측 로그에만 오차를 유발
        lot_sensor_tc_off = rng.normal(0.0, 0.90)
        lot_sensor_te_off = rng.normal(0.0, 1.05)
        lot_sensor_flow_off = rng.normal(0.0, 1.60)
        lot_sensor_edge_off = rng.normal(0.0, 1.15)
        lot_sensor_p_off = rng.normal(0.0, 0.040)
        lot_sensor_rep_off = rng.normal(0.0, 0.12)

        scenario_id = str(rg["scenario_id"])
        is_compound = bool(rg["is_compound"])
        active_causes = _active_causes_for_scenario(scenario_id)
        sev = float(rg["severity"])
        sector_angle = float(rg["sector_angle_rad"])

        for slot in range(1, wafers_per_group + 1):
            wafer_counter += 1
            wafer_id = f"V2W{wafer_counter:05d}"
            case_id = f"V2CASE{wafer_counter:05d}"

            # 2) 참 공정 상태 생성
            tc_true = 400.0 + lot_tc_drift + rng.normal(0.0, 0.22)
            te_base_true = tc_true - 0.3 + lot_te_drift + rng.normal(0.0, 0.25)
            flow_true = 200.0 + lot_flow_drift + rng.normal(0.0, 0.7)
            edge_pct_true = 50.0 + lot_edge_drift + rng.normal(0.0, 0.32)
            pressure_true = 2.0 + lot_p_drift + rng.normal(0.0, 0.009)
            dep_time_true = 60.0 + rng.normal(0.0, 0.1)

            p_osc_pp_true = abs(rng.normal(0.025, 0.006))
            p_std_true = p_osc_pp_true / 4.0
            repeat_meas_std_true = abs(rng.normal(0.18, 0.04))

            c01_temp_drop = 0.0
            c02_edge_drop = 0.0
            c03_local_drop = np.zeros(49, dtype=float)
            c04_p_radial = 0.0
            c05_meas_bias = np.zeros(49, dtype=float)

            # 복합 원인의 경우 개별 원인이 물리적으로 중첩되도록 독립 주입
            # (강도는 단일 대비 약 0.85~1.0배로 조절해 현실적 중첩 분포 유지)
            comp_scale = 0.90 if is_compound else 1.0

            if "C01" in active_causes:
                c01_temp_drop = (2.0 + 5.0 * sev) * comp_scale + rng.normal(0.0, 0.20)
                c01_temp_drop = max(1.5, c01_temp_drop)

            if "C02" in active_causes:
                c02_edge_drop = (3.0 + 5.0 * sev) * comp_scale + rng.normal(0.0, 0.25)
                c02_edge_drop = max(2.0, c02_edge_drop)
                p_osc_pp_true += abs(rng.normal(0.03 * sev, 0.01))
                p_std_true = p_osc_pp_true / 4.0

            if "C03" in active_causes:
                ang_diff = np.angle(np.exp(1j * (theta_pt - sector_angle)))
                sector_profile = np.exp(-0.5 * (ang_diff / 0.70) ** 2)
                radial_weight = (rad / 140.0) ** 1.1
                drop_amp_nm = (5.0 + 10.0 * sev) * 0.85 * comp_scale
                c03_local_drop = drop_amp_nm * sector_profile * radial_weight
                c03_local_drop[0] = 0.0

            if "C04" in active_causes:
                p_amp = (0.15 + 0.25 * sev) * comp_scale + rng.normal(0.0, 0.015)
                p_amp = max(0.11, p_amp)
                p_sign = rng.choice([-1.0, 1.0])
                pressure_true = 2.0 + p_sign * p_amp * rng.uniform(0.6, 1.0)
                p_osc_pp_true = max(p_osc_pp_true, 2.0 * p_amp)
                p_std_true = max(p_std_true, p_amp / 1.8)
                c04_p_radial = (3.5 + 5.0 * sev) * comp_scale

            if "C05" in active_causes:
                bias_amp = (3.0 + 5.0 * sev) * comp_scale + rng.normal(0.0, 0.25)
                c05_meas_bias = -bias_amp * (rad / 140.0) ** 2
                repeat_meas_std_true = (
                    (0.65 + 0.95 * sev) * comp_scale + abs(rng.normal(0.0, 0.08))
                )

            te_true = te_base_true - c01_temp_drop
            edge_pct_true = edge_pct_true - c02_edge_drop

            # 3) 49점 참두께 생성 (M03에서는 C01 물리 효과만 반영되고 C05는 제외)
            mean_true_base = (
                100.0
                + 0.42 * (tc_true - 400.0)
                + 0.11 * (flow_true - 200.0)
                + 3.0 * (pressure_true - 2.0)
                + 1.6 * (dep_time_true - 60.0)
                + lot_m_drift
                + rng.normal(0.0, 0.26)
            )
            gap_true_base = (
                1.0
                + 0.99 * (tc_true - te_true - 0.3)
                + 0.86 * (50.0 - edge_pct_true)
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

            # 4) 계측 관측 두께 (C05 광학 편향 + 계측 잡음 반영; 비결측 유지)
            meas_sigma = 0.30 if "C05" in active_causes else 0.14
            meas_noise = rng.normal(0.0, meas_sigma, 49)
            obs_h = np.round(true_h + c05_meas_bias + meas_noise, 3)

            avg_nm = float(obs_h.mean())
            center_nm = float(obs_h[0])
            edge_mean_nm = float(obs_h[edge_mask].mean())
            gap_nm = center_nm - edge_mean_nm
            nu_pct = float(100.0 * np.ptp(obs_h) / (2.0 * avg_nm))
            is_fail = (avg_nm < 97.0) or (avg_nm > 103.0) or (nu_pct > 3.0)
            result = "FAIL" if is_fail else "PASS"
            edge_azimuthal_std = float(obs_h[edge_mask].std(ddof=1))

            # 5) noisy_fab 센서 관측값 생성 (로트 오프셋 + 웨이퍼별 센서 잡음)
            obs_sensors: Dict[str, float | None] = {
                "temp_center_C": round(
                    tc_true + lot_sensor_tc_off + rng.normal(0.0, 0.75), 6
                ),
                "temp_edge_C": round(
                    te_true + lot_sensor_te_off + rng.normal(0.0, 0.85), 6
                ),
                "total_flow_sccm": round(
                    flow_true + lot_sensor_flow_off + rng.normal(0.0, 1.10), 6
                ),
                "edge_flow_pct": round(
                    edge_pct_true + lot_sensor_edge_off + rng.normal(0.0, 0.90), 6
                ),
                "pressure_Torr": round(
                    pressure_true + lot_sensor_p_off + rng.normal(0.0, 0.035), 6
                ),
                "time_s": round(dep_time_true + rng.normal(0.0, 0.15), 6),
                "pressure_osc_pp_Torr": round(
                    max(
                        0.005,
                        p_osc_pp_true * (1.0 + rng.normal(0.0, 0.15))
                        + rng.normal(0.0, 0.025),
                    ),
                    6,
                ),
                "pressure_std_Torr": round(
                    max(
                        0.002,
                        p_std_true * (1.0 + rng.normal(0.0, 0.15))
                        + rng.normal(0.0, 0.012),
                    ),
                    6,
                ),
                "repeat_meas_std_nm": round(
                    max(
                        0.04,
                        repeat_meas_std_true
                        + lot_sensor_rep_off
                        + rng.normal(0.0, 0.14),
                    ),
                    6,
                ),
            }

            # 독립 15% 결측(NaN) 주입 (9개 공정/로그 센서 열)
            for scol in ALL_NULLABLE_SENSORS:
                if rng.random() < missing_rate:
                    obs_sensors[scol] = np.nan

            p_obs = obs_sensors["pressure_Torr"]
            p_mean_err = np.nan if pd.isna(p_obs) else round(float(p_obs) - 2.0, 6)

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
                    "temp_center_C": obs_sensors["temp_center_C"],
                    "temp_edge_C": obs_sensors["temp_edge_C"],
                    "total_flow_sccm": obs_sensors["total_flow_sccm"],
                    "edge_flow_pct": obs_sensors["edge_flow_pct"],
                    "pressure_Torr": obs_sensors["pressure_Torr"],
                    "time_s": obs_sensors["time_s"],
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
                    "pressure_mean_err_Torr": p_mean_err,
                    "pressure_osc_pp_Torr": obs_sensors["pressure_osc_pp_Torr"],
                    "pressure_std_Torr": obs_sensors["pressure_std_Torr"],
                    "edge_flow_set_pct": 50.0,
                    "edge_azimuthal_std_nm": round(edge_azimuthal_std, 6),
                    "repeat_meas_std_nm": obs_sensors["repeat_meas_std_nm"],
                }
            )
            truth_row: Dict[str, object] = {
                "case_id": case_id,
                "scenario_id": scenario_id,
                "cause_id": scenario_id,
                "is_compound": is_compound,
                "active_causes": "+".join(active_causes) if active_causes else "NONE",
                "severity_level": rg["severity_level"],
                "severity": rg["severity"],
                "seed": seed,
            }
            for fc in FAULT_CAUSES:
                truth_row[f"is_{fc}"] = 1 if fc in active_causes else 0
            truth_rows.append(truth_row)

            split_rows.append(
                {
                    "case_id": case_id,
                    "lot_id": rg["lot_id"],
                    "run_group_id": rg["run_group_id"],
                    "scenario_id": scenario_id,
                    "cause_id": scenario_id,
                    "is_compound": is_compound,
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

            # 6) 잠재 검사 결과 생성 (Noisy-OR 결합 우도 반영)
            for test_info in TEST_CATALOG:
                tid = str(test_info["test_id"])
                p_abn = likelihood_table[scenario_id][tid]
                for rep in range(1, n_repeats + 1):
                    if rng.random() < hold_rate:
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
    for sid in ALL_SCENARIOS:
        ev = "Noisy-OR_compound" if sid in COMPOUND_PAIRS else "R6_baseline_assumption"
        for tinfo in TEST_CATALOG:
            tid = str(tinfo["test_id"])
            p_abn = likelihood_table[sid][tid]
            likelihood_rows.append(
                {
                    "scenario_id": sid,
                    "cause_id": sid,
                    "is_compound": sid in COMPOUND_PAIRS,
                    "test_id": tid,
                    "p_normal": round(1.0 - p_abn, 6),
                    "p_abnormal": round(p_abn, 6),
                    "evidence_id": ev,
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

    # 실측 결측률 집계
    missing_rates: Dict[str, float] = {}
    for col in NULLABLE_WAFER_SENSORS:
        missing_rates[col] = round(float(wafers_df[col].isna().mean()), 4)
    for col in NULLABLE_PROC_SENSORS:
        missing_rates[col] = round(float(proc_summary_df[col].isna().mean()), 4)

    summary = {
        "dataset_version": DATASET_VERSION,
        "seed": seed,
        "n_single_groups_per_cause": n_single_groups_per_cause,
        "n_compound_groups_per_pair": n_compound_groups_per_pair,
        "wafers_per_group": wafers_per_group,
        "n_cases_total": int(len(cases_df)),
        "n_cases_single": int((~truth_df["is_compound"]).sum()),
        "n_cases_compound": int(truth_df["is_compound"].sum()),
        "n_points": int(len(points_df)),
        "n_repeats": n_repeats,
        "hold_rate": hold_rate,
        "target_missing_rate": missing_rate,
        "actual_sensor_missing_rates": missing_rates,
        "mean_sensor_missing_rate": round(float(np.mean(list(missing_rates.values()))), 4),
        "scenario_counts": truth_df["scenario_id"].value_counts().sort_index().to_dict(),
        "split_counts_total": splits_df["split"].value_counts().sort_index().to_dict(),
        "split_counts_single": (
            splits_df[~splits_df["is_compound"]]["split"]
            .value_counts()
            .sort_index()
            .to_dict()
        ),
        "split_counts_compound": (
            splits_df[splits_df["is_compound"]]["split"]
            .value_counts()
            .sort_index()
            .to_dict()
        ),
        "result_counts": wafers_df["result"].value_counts().sort_index().to_dict(),
        "chamber_by_scenario": (
            cases_df.merge(truth_df[["case_id", "scenario_id"]], on="case_id")
            .groupby(["scenario_id", "chamber"])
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
    parser = argparse.ArgumentParser(description="FabCheck v2 현실화 합성 데이터 생성기")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "generated" / "v2",
        help="출력 디렉터리 (기본: data/generated/v2)",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--single-groups-per-cause", type=int, default=40)
    parser.add_argument("--compound-groups-per-pair", type=int, default=20)
    parser.add_argument("--wafers-per-group", type=int, default=6)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--missing-rate", type=float, default=0.15)
    args = parser.parse_args()

    summary = generate_dataset_v2(
        output_dir=args.output_dir,
        seed=args.seed,
        n_single_groups_per_cause=args.single_groups_per_cause,
        n_compound_groups_per_pair=args.compound_groups_per_pair,
        wafers_per_group=args.wafers_per_group,
        n_repeats=args.repeats,
        missing_rate=args.missing_rate,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
