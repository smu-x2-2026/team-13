"""FabCheck FastAPI 백엔드 엔드포인트 통합 테스트.

정상·경계·오류(400/403/404/422)·정답 누수 차단·SQLite 재기동 영속성·9개 센서 결측 추론을 검증한다.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.config import BackendSettings
from backend.main import create_app


class TestFabCheckBackendAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.db_path = Path(cls._tmpdir.name) / "test_fabcheck.db"
        cls.db_url = f"sqlite:///{cls.db_path}"
        cls.app = create_app(settings=BackendSettings(database_url=cls.db_url))
        cls.client_cm = TestClient(cls.app)
        cls.client = cls.client_cm.__enter__()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.client_cm.__exit__(None, None, None)
        cls._tmpdir.cleanup()

    def test_health_cors_and_openapi_contract(self) -> None:
        r = self.client.get("/api/health")
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["n_cases_loaded"], 1800)
        self.assertEqual(body["db_backend"], "sqlite")
        self.assertFalse(body["allow_test_eval"])
        self.assertFalse(body["demo_mode"])
        self.assertIn("X-Process-Time-Ms", r.headers)
        self.assertIn("X-Request-ID", r.headers)

        r_echo = self.client.get("/api/health", headers={"X-Request-ID": "req-demo-001"})
        self.assertEqual(r_echo.headers.get("X-Request-ID"), "req-demo-001")

        for origin in (
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:3000",
            "http://127.0.0.1:3000",
        ):
            rc = self.client.options(
                "/api/health",
                headers={"Origin": origin, "Access-Control-Request-Method": "GET"},
            )
            self.assertEqual(rc.status_code, 200)
            self.assertEqual(rc.headers.get("access-control-allow-origin"), origin)

        ro = self.client.get("/openapi.json")
        self.assertEqual(ro.status_code, 200)
        ops = sum(len(v) for v in ro.json()["paths"].values())
        self.assertEqual(ops, 17)

    def test_dashboard_and_cases_filtering(self) -> None:
        rd_all = self.client.get("/api/dashboard?split=all")
        self.assertEqual(rd_all.status_code, 200)
        self.assertEqual(rd_all.json()["summary"]["total_wafers"], 1800)
        self.assertEqual(len(rd_all.json()["by_chamber"]), 4)
        self.assertEqual(len(rd_all.json()["by_predicted_scenario"]), 9)

        rd_val = self.client.get("/api/dashboard?split=val")
        self.assertEqual(rd_val.status_code, 200)
        self.assertEqual(rd_val.json()["summary"]["total_wafers"], 360)

        rc = self.client.get(
            "/api/cases?chamber=B&result=FAIL&split=val&sort_by=entropy_bits&sort_order=desc&page=1&page_size=5"
        )
        self.assertEqual(rc.status_code, 200)
        data = rc.json()
        self.assertEqual(len(data["items"]), 5)
        entropies = [it["entropy_bits"] for it in data["items"]]
        self.assertEqual(entropies, sorted(entropies, reverse=True))
        for item in data["items"]:
            self.assertEqual(item["chamber"], "B")
            self.assertEqual(item["result"], "FAIL")
            self.assertEqual(item["split"], "val")

        rc_bad = self.client.get("/api/cases?predicted_scenario=C99")
        self.assertEqual(rc_bad.status_code, 422)
        self.assertEqual(rc_bad.json()["error_code"], "VALIDATION_ERROR")

    def test_case_detail_no_truth_leak_and_404(self) -> None:
        r = self.client.get("/api/cases/V2CASE00031")
        self.assertEqual(r.status_code, 200)
        det = r.json()
        self.assertEqual(len(det["points"]), 49)
        self.assertAlmostEqual(sum(det["initial_inference"]["probs_all"].values()), 1.0, places=4)
        self.assertAlmostEqual(
            sum(det["initial_inference"]["probs_fault_only"].values()), 1.0, places=4
        )

        # 진단 응답 JSON에 실제 정답 필드가 절대 노출되지 않아야 함
        raw_json = json.dumps(det)
        for forbidden in (
            '"scenario_id"',
            '"is_compound"',
            '"is_C01"',
            '"true_thickness_nm"',
            '"active_causes"',
        ):
            self.assertNotIn(forbidden, raw_json)

        r404 = self.client.get("/api/cases/V2CASE99999")
        self.assertEqual(r404.status_code, 404)
        self.assertEqual(r404.json()["error_code"], "CASE_NOT_FOUND")

    def test_realtime_predict_normal_all_null_and_validation(self) -> None:
        base_payload = {
            "mean_nm": 99.6,
            "center_nm": 103.5,
            "edge_mean_nm": 95.8,
            "gap_nm": 7.7,
            "NU_pct": 4.3,
            "r35_mean_nm": 102.8,
            "r70_mean_nm": 101.5,
            "r105_mean_nm": 98.9,
            "r140_mean_nm": 95.8,
            "r70_std_nm": 0.35,
            "r105_std_nm": 0.42,
            "r140_std_nm": 0.48,
        }
        # 9개 공정 센서 전원 생략(null)
        r_null = self.client.post("/api/predict", json=base_payload)
        self.assertEqual(r_null.status_code, 200)
        pn = r_null.json()
        self.assertEqual(len(pn["missing_sensors"]), 9)
        self.assertAlmostEqual(sum(pn["probs_all"].values()), 1.0, places=4)
        self.assertIsNotNone(pn["top_recommendation"])
        self.assertNotIn("nan", pn["top_features"].lower())

        # 비교 모델(multilabel_converted9) 지원 확인
        r_mc = self.client.post(
            "/api/predict",
            json={
                **base_payload,
                "model_key": "multilabel_converted9",
                "temp_center_C": 400.0,
                "temp_edge_C": 395.0,
                "edge_flow_pct": 44.5,
            },
        )
        self.assertEqual(r_mc.status_code, 200)
        self.assertAlmostEqual(sum(r_mc.json()["probs_all"].values()), 1.0, places=4)

        # 음수 NU_pct 입력 -> 422 VALIDATION_ERROR
        r_bad = self.client.post("/api/predict", json={**base_payload, "NU_pct": -0.5})
        self.assertEqual(r_bad.status_code, 422)
        self.assertEqual(r_bad.json()["error_code"], "VALIDATION_ERROR")

    def test_troubleshooting_session_hold_persistence_and_export(self) -> None:
        # 불확실한 val 사례 탐색
        rc = self.client.get("/api/cases?split=val&page_size=100")
        uncertain = [it for it in rc.json()["items"] if it["top_probability"] < 0.90]
        self.assertTrue(len(uncertain) > 0)
        cid = uncertain[0]["case_id"]

        rs = self.client.post("/api/sessions", json={"case_id": cid, "confidence_threshold": 0.95})
        self.assertEqual(rs.status_code, 200)
        s0 = rs.json()
        sid = s0["session_id"]
        self.assertEqual(s0["status"], "IN_PROGRESS")
        self.assertEqual(len(s0["recommendations"]), 5)

        first_test = s0["recommendations"][0]["test_id"]
        # HOLD 입력 -> 확률 불변, 비용 누적, 후보 제거
        r_hold = self.client.post(
            f"/api/sessions/{sid}/step", json={"test_id": first_test, "outcome": "HOLD"}
        )
        self.assertEqual(r_hold.status_code, 200)
        s1 = r_hold.json()
        self.assertEqual(s1["current_probs"], s0["current_probs"])
        self.assertGreater(s1["costs"]["total_cost_krw10k"], 0.0)
        self.assertNotIn(first_test, s1["remaining_tests"])

        # 중복 검사 입력 -> 400 TEST_ALREADY_USED
        r_dup = self.client.post(
            f"/api/sessions/{sid}/step", json={"test_id": first_test, "outcome": "NORMAL"}
        )
        self.assertEqual(r_dup.status_code, 400)
        self.assertEqual(r_dup.json()["error_code"], "TEST_ALREADY_USED")

        # 시연용 simulate-step 1회 수행
        next_test = s1["recommendations"][0]["test_id"]
        preview = self.client.post(
            f"/api/sessions/{sid}/preview-step", json={"test_id": next_test, "repeat_id": 1}
        )
        self.assertEqual(preview.status_code, 200)
        unchanged = self.client.get(f"/api/sessions/{sid}").json()
        for key in ("current_probs", "costs", "history", "remaining_tests"):
            self.assertEqual(unchanged[key], s1[key])
        r_sim = self.client.post(
            f"/api/sessions/{sid}/simulate-step", json={"test_id": next_test, "repeat_id": 1}
        )
        self.assertEqual(r_sim.status_code, 200)
        s2 = r_sim.json()
        self.assertEqual(len(s2["history"]), 2)
        self.assertEqual(s2["history"][-1]["outcome"], preview.json())

        # 새 앱 인스턴스 재기동 후 SQLite 영속 복원 및 리포트 다운로드 검증
        restarted_app = create_app(settings=BackendSettings(database_url=self.db_url))
        with TestClient(restarted_app) as c2:
            r_get = c2.get(f"/api/sessions/{sid}")
            self.assertEqual(r_get.status_code, 200)
            self.assertEqual(len(r_get.json()["history"]), 2)
            self.assertEqual(r_get.json()["costs"], s2["costs"])

            r_md = c2.get(f"/api/sessions/{sid}/export?format=markdown")
            self.assertEqual(r_md.status_code, 200)
            self.assertIn("FabCheck 트러블슈팅 점검 리포트", r_md.text)

            r_csv = c2.get(f"/api/sessions/{sid}/export?format=csv")
            self.assertEqual(r_csv.status_code, 200)
            self.assertIn("session_id,case_id,step_no", r_csv.text)

        # 존재하지 않는 세션 -> 404 SESSION_NOT_FOUND
        r404 = self.client.get("/api/sessions/SES-NON-EXISTENT")
        self.assertEqual(r404.status_code, 404)
        self.assertEqual(r404.json()["error_code"], "SESSION_NOT_FOUND")

    def test_settings_persistence_validation_and_reset(self) -> None:
        gs = self.client.get("/api/settings")
        self.assertEqual(gs.status_code, 200)
        cur = gs.json()
        self.assertEqual(cur["downtime_rate_krw10k_per_min"], 1.0)

        # 잘못된 정지시간 > 소요시간 -> 422 VALIDATION_ERROR
        bad = dict(cur)
        bad_cat = [dict(x) for x in cur["test_catalog"]]
        bad_cat[0]["downtime_min"] = 500.0
        bad["test_catalog"] = bad_cat
        r_bad = self.client.put("/api/settings", json=bad)
        self.assertEqual(r_bad.status_code, 422)
        self.assertEqual(r_bad.json()["error_code"], "VALIDATION_ERROR")

        # 0원 검사(fee=0 & downtime=0) -> 422 VALIDATION_ERROR
        zero_cost = dict(cur)
        zero_cat = [dict(x) for x in cur["test_catalog"]]
        zero_cat[0]["fee_krw10k"] = 0.0
        zero_cat[0]["downtime_min"] = 0.0
        zero_cost["test_catalog"] = zero_cat
        r_zero = self.client.put("/api/settings", json=zero_cost)
        self.assertEqual(r_zero.status_code, 422)
        self.assertEqual(r_zero.json()["error_code"], "VALIDATION_ERROR")

        # 정상 수정 -> 영속 저장 -> reset으로 원복
        updated = dict(cur)
        updated["downtime_rate_krw10k_per_min"] = 3.0
        r_put = self.client.put("/api/settings", json=updated)
        self.assertEqual(r_put.status_code, 200)
        self.assertEqual(self.client.get("/api/settings").json()["downtime_rate_krw10k_per_min"], 3.0)

        r_reset = self.client.post("/api/settings/reset")
        self.assertEqual(r_reset.status_code, 200)
        self.assertEqual(r_reset.json()["downtime_rate_krw10k_per_min"], 1.0)

    def test_demo_mode_blocks_settings_changes_only(self) -> None:
        with patch.dict(os.environ, {"DEMO_MODE": "true"}):
            self.assertTrue(BackendSettings.from_env().demo_mode)
        cfg = BackendSettings(database_url="sqlite:///:memory:", demo_mode=True)
        with TestClient(create_app(settings=cfg)) as client:
            self.assertTrue(client.get("/api/health").json()["demo_mode"])
            before = client.get("/api/settings").json()
            changed = {**before, "downtime_rate_krw10k_per_min": 3.0}
            for r in (
                client.put("/api/settings", json=changed),
                client.post("/api/settings/reset"),
            ):
                self.assertEqual(r.status_code, 403)
                self.assertEqual(r.json()["error_code"], "DEMO_READ_ONLY")
            self.assertEqual(client.get("/api/settings").json(), before)
            started = client.post("/api/sessions", json={"case_id": "V2CASE00223"})
            self.assertEqual(started.status_code, 200)

    def test_demo_mode_replays_session_without_storing_it(self) -> None:
        def replay_of(session: dict) -> dict:
            steps = [
                {"test_id": h["test_id"], "outcome": h["outcome"], "at": h["created_at"]}
                for h in session["history"]
            ]
            saved = {
                "session_id": session["session_id"],
                "created_at": session["created_at"],
                "request": body,
                "steps": steps,
            }
            return {"headers": {"X-Session-Replay": json.dumps(saved)}}

        body = {"case_id": "V2CASE00223", "confidence_threshold": 0.95}
        cfg = BackendSettings(database_url="sqlite:///:memory:", demo_mode=True)
        # 서버 인스턴스가 바뀌는 상황: 만든 서버와 이어 가는 서버가 다르다.
        with TestClient(create_app(settings=cfg)) as first:
            started = first.post("/api/sessions", json=body).json()
            url = f"/api/sessions/{started['session_id']}"
            self.assertEqual(first.get("/api/sessions").json(), [])
            self.assertEqual(first.get(url).json()["error_code"], "SESSION_NOT_FOUND")
        with TestClient(create_app(settings=cfg)) as client:
            self.assertEqual(client.get(url, **replay_of(started)).json(), started)
            session = started
            for test_id, outcome in (("T02", "HOLD"), ("T01", "ABNORMAL")):
                step = {"test_id": test_id, "outcome": outcome}
                session = client.post(f"{url}/step", json=step, **replay_of(session)).json()
            self.assertEqual(client.get(url, **replay_of(session)).json(), session)
            again = client.post(f"{url}/step", json=step, **replay_of(session))
            self.assertEqual(again.status_code, 400)
            report = client.get(f"{url}/export", **replay_of(session))
            self.assertIn("ABNORMAL", report.text)

            broken = replay_of(session)
            broken["headers"]["X-Session-Replay"] = "{}"
            self.assertEqual(client.get(url, **broken).status_code, 422)
            client.post("/api/simulate", json={"split": "val", "repeat_ids": [1]})
            conn = client.app.state.db._connect()
            for table in ("troubleshooting_sessions", "session_steps", "simulation_runs"):
                self.assertEqual(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0], 0)

        # 저장되는 일반 모드의 계산 결과와 같다.
        sid = self.client.post("/api/sessions", json=body).json()["session_id"]
        for test_id, outcome in (("T02", "HOLD"), ("T01", "ABNORMAL")):
            step = {"test_id": test_id, "outcome": outcome}
            stored = self.client.post(f"/api/sessions/{sid}/step", json=step).json()
        for key in ("status", "current_probs", "costs", "recommendations"):
            self.assertEqual(session[key], stored[key])

    def test_simulation_val_sensitivity_and_test_split_lock(self) -> None:
        # val 시뮬레이션 정상 동작
        r_sim = self.client.post(
            "/api/simulate",
            json={"split": "val", "model_key": "direct_nine_scenario", "repeat_ids": [1, 2, 3]},
        )
        self.assertEqual(r_sim.status_code, 200)
        sim = r_sim.json()
        self.assertEqual(set(sim["strategies"].keys()), {"random", "min_cost", "max_ig", "fabcheck"})
        fab = sim["strategies"]["fabcheck"]
        self.assertAlmostEqual(fab["mean_total_cost_krw10k"], 8.3981, places=3)
        self.assertGreater(sim["fabcheck_cost_savings_pct"]["vs_random"], 40.0)

        # test 분할 잠금 보호 확인 (403 TEST_SPLIT_LOCKED)
        r_lock = self.client.post("/api/simulate", json={"split": "test"})
        self.assertEqual(r_lock.status_code, 403)
        self.assertEqual(r_lock.json()["error_code"], "TEST_SPLIT_LOCKED")

        # 민감도 분석 정상 동작
        r_sens = self.client.post(
            "/api/simulate/sensitivity",
            json={
                "split": "val",
                "model_key": "direct_nine_scenario",
                "downtime_rates": [0.5, 1.0, 3.0],
                "repeat_ids": [1],
            },
        )
        self.assertEqual(r_sens.status_code, 200)
        self.assertEqual(len(r_sens.json()["points"]), 3)

        # 잘못된 repeat_ids 범위 -> 422 VALIDATION_ERROR
        r_bad_rep = self.client.post("/api/simulate", json={"split": "val", "repeat_ids": [99]})
        self.assertEqual(r_bad_rep.status_code, 422)
        self.assertEqual(r_bad_rep.json()["error_code"], "VALIDATION_ERROR")

        # 과도한 downtime_rates 개수/범위 -> 422 VALIDATION_ERROR
        r_bad_rate = self.client.post(
            "/api/simulate/sensitivity", json={"split": "val", "downtime_rates": [150.0]}
        )
        self.assertEqual(r_bad_rate.status_code, 422)
        self.assertEqual(r_bad_rate.json()["error_code"], "VALIDATION_ERROR")


if __name__ == "__main__":
    unittest.main()
