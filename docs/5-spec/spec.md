# FabCheck 백엔드 API 및 아키텍처 명세서 (`spec.md`)

> **문서 성격**: React 프론트엔드(랜딩페이지 + 워크스페이스 5화면)와 Python FastAPI 백엔드(`backend/`) 간의 **공식 API 계약서(Contract)** 및 DB·계층 설계서입니다.
>
> **대상 시나리오**: `v2_nine_scenario` (공식 9개 시나리오 `C00~C05`, `M01~M03`, 확률 합 = `1.0` 기본 채택; 비교용 `v2_multilabel_converted9` 선택 지원)
>
> **기반 문서**: [PRD](../2-prd/PRD.md), [v2 통합 시나리오 명세서](FabCheck_v2_통합_시나리오_명세서.md), [기술 선택 기록](tech-choice.md)

---

## 1. 시스템 아키텍처 및 핵심 원칙

```mermaid
flowchart LR
    React["React 프론트엔드<br/>localhost:5173 / 3000"] -->|HTTP JSON REST| Router["FastAPI Routers<br/>Pydantic v2 입력 검증"]
    Router --> Service["Services<br/>추천 엔진 · AI 추론 · 시뮬레이션"]
    Service --> Store["In-Memory DataStore<br/>CSV · 모델 아티팩트 캐시"]
    Service --> DB["Repository / DB<br/>DATABASE_URL (기본 SQLite / PostgreSQL 호환)"]
```

### 1.1 백엔드 폴더 구조 (실무 3계층 모듈러 모놀리스)

```text
backend/
├── main.py                     # FastAPI 앱, lifespan 캐싱, CORS, 전역 에러 핸들러
├── demo.py                     # 공개 데모(Vercel) 진입점
├── config.py                   # 환경변수 설정 (DATA_DIR, DATABASE_URL, CORS_ORIGINS 등)
├── errors.py                   # 도메인 예외 및 표준 에러 응답 변환
├── schemas.py                  # Pydantic v2 요청·응답 스키마
├── db.py                       # DATABASE_URL 추상화 영속 계층 (기본 SQLite)
├── services/
│   ├── data_store.py           # 서버 기동 시 v2 CSV·모델·우도표 무결성 검증 및 캐싱
│   ├── session_service.py      # 트러블슈팅 세션 생명주기, 추천 근거 생성, 리포트 내보내기
│   └── simulation_service.py   # 전략 A~D 비교 및 민감도 분석 서비스
└── routers/
    ├── health.py               # GET /api/health
    ├── dashboard.py            # GET /api/dashboard
    ├── cases.py                # GET /api/cases, GET /api/cases/{case_id}
    ├── sessions.py             # /api/sessions/* (생성·조회·단계 진행·내보내기)
    ├── simulation.py           # POST /api/simulate, POST /api/simulate/sensitivity
    ├── settings.py             # GET/PUT /api/settings, POST /api/settings/reset
    └── predict.py              # POST /api/predict (단건 실시간 추론)
```

### 1.2 필수 설계 계약 (누수·무결성 보호)
1. **기본 주소 및 문서**: 로컬 개발 주소 `http://localhost:8000`, 자동 대화형 API 문서 `http://localhost:8000/docs`, OpenAPI 스키마 `http://localhost:8000/openapi.json`.
2. **CORS 정책**: 기본 허용 Origin은 `http://localhost:5173`, `http://localhost:3000` (환경변수 `CORS_ORIGINS`로 추가 가능).
3. **진단 중 정답 누수 원천 차단**: `GET /api/cases*`, `POST /api/sessions*`, `POST /api/predict` 응답에는 **`truth.csv`의 실제 원인(`scenario_id`, `is_C01`~`is_C05`)과 미실시 잠재 검사 결과를 절대 포함하지 않습니다.**
4. **`test` 분할(360건) 보호 가드**: `POST /api/simulate` 및 `POST /api/simulate/sensitivity`의 기본 분할은 `split = "val"`이며, 6단계 최종 평가 전 실수 호출을 막기 위해 `split = "test"` 요청은 서버 설정 `ALLOW_TEST_EVAL=true`일 때만 허용합니다(미허용 시 `403 TEST_SPLIT_LOCKED`).
5. **확률·비용 공리**: 모든 9-시나리오 확률 응답은 각 원소 `[0, 1]`, 합 `1.0 ± 1e-5`를 보장하며, 직접비(`direct_fee_krw10k`)와 정지 손실(`downtime_loss_krw10k`), 총 소요 시간(`duration_min`)과 실제 장비 정지 시간(`downtime_min`)을 항상 분리 표기합니다.
6. **공개 데모의 세션**: `DEMO_MODE=true`에서는 서버가 세션을 저장하지 않습니다. 브라우저가 입력 기록을 `X-Session-Replay` 헤더(JSON)로 보내면 서버가 처음부터 다시 계산해 응답합니다. 헤더에는 `session_id`, `created_at`, `request`(`POST /api/sessions` 요청 본문), `steps`(`test_id`, `outcome`, `at` 목록, 최대 5개)만 담고 확률과 비용은 받지 않습니다. 시뮬레이션 실행 기록도 저장하지 않습니다.

---

## 2. 공통 규약 및 에러 응답 포맷

- **인코딩·포맷**: 모든 API 입출력은 `application/json; charset=utf-8` (리포트 다운로드 제외).
- **시각 포맷**: ISO 8601 UTC (`YYYY-MM-DDTHH:MM:SSZ`).
- **표준 에러 JSON (모든 4xx / 5xx 통일)**:

```json
{
  "error_code": "CASE_NOT_FOUND",
  "message": "요청한 사례(V2CASE99999)를 찾을 수 없습니다.",
  "detail": {
    "case_id": "V2CASE99999"
  }
}
```

| HTTP 상태 | `error_code` | 발생 조건 |
| :---: | :--- | :--- |
| `400` | `SESSION_ALREADY_CLOSED` | 이미 종료(`RESOLVED`/`UNRESOLVED`/`ERROR`)된 세션에 검사 결과 입력 시도 |
| `400` | `TEST_ALREADY_USED` | 해당 세션에서 이미 수행한 검사(`T01`~`T05`)를 중복 입력 시도 |
| `403` | `TEST_SPLIT_LOCKED` | `ALLOW_TEST_EVAL=false` 상태에서 `split="test"` 시뮬레이션 요청 |
| `403` | `DEMO_READ_ONLY` | `DEMO_MODE=true` 상태에서 설정 저장 또는 초기화 요청 |
| `404` | `CASE_NOT_FOUND` | 존재하지 않는 `case_id` 조회 또는 세션 생성 |
| `404` | `SESSION_NOT_FOUND` | 존재하지 않는 `session_id` 조회·진행·내보내기. `DEMO_MODE=true`에서는 `X-Session-Replay` 헤더가 없는 요청도 포함 |
| `422` | `VALIDATION_ERROR` | 음수 비용, `downtime_min > duration_min`, 잘못된 `outcome` 등 입력 검증 실패 |
| `500` | `INTERNAL_SERVER_ERROR` | 예기치 못한 서버 내부 오류 (내부 스택트레이스 비노출) |

---

## 3. 엔드포인트 전체 목록 (17개)

| 화면 / 영역 | Method | 경로 | 설명 |
| :--- | :---: | :--- | :--- |
| 시스템 | `GET` | `/api/health` | 서버·데이터·모델·DB 상태 점검 |
| Dashboard | `GET` | `/api/dashboard` | 전체·챔버별·로트별 불량 현황 요약 |
| Wafer Analysis | `GET` | `/api/cases` | 사례 목록 조회 (필터·정렬·검색·페이지네이션) |
| Wafer Analysis | `GET` | `/api/cases/{case_id}` | 49점 웨이퍼맵·센서·초기 9시나리오 확률 상세 |
| Troubleshooting | `POST` | `/api/sessions` | 웨이퍼 점검 세션 시작 및 1차 추천 순위 반환 |
| Troubleshooting | `GET` | `/api/sessions` | DB에 영구 저장된 과거 점검 세션 목록 |
| Troubleshooting | `GET` | `/api/sessions/{session_id}` | 특정 세션 현재 상태 및 단계별 감사 로그 복원 |
| Troubleshooting | `POST` | `/api/sessions/{session_id}/step` | 검사 결과(`NORMAL`/`ABNORMAL`/`HOLD`) 입력 및 베이즈 갱신 |
| Troubleshooting | `POST` | `/api/sessions/{session_id}/preview-step` | 시연용: 선택한 검사와 회차의 예시 결과만 조회 (세션 상태 변경 없음) |
| Troubleshooting | `POST` | `/api/sessions/{session_id}/simulate-step` | 시연용: 선택한 검사 1건의 잠재 결과를 꺼내어 즉시 단계 진행 |
| Troubleshooting | `GET` | `/api/sessions/{session_id}/export` | 점검 이력 리포트 다운로드 (`?format=markdown\|csv`) |
| Performance | `POST` | `/api/simulate` | 4대 전략(A~D) 비용·시간·정확도·절감률 비교 실행 |
| Performance | `POST` | `/api/simulate/sensitivity` | 정지 손실 단가($r$) 변화에 따른 4대 전략 민감도 분석 |
| Settings | `GET` | `/api/settings` | 현재 검사 단가·시간, 정지 단가($r$), 종료 기준 조회 |
| Settings | `PUT` | `/api/settings` | 검사 단가·시간, 정지 단가($r$), 종료 기준 영구 저장 |
| Settings | `POST` | `/api/settings/reset` | 명세서 확정 기본값으로 설정 초기화 |
| 실시간 추론 | `POST` | `/api/predict` | 신규 웨이퍼 수치 입력 → 9-시나리오 확률 + 1순위 추천 검사 |

---

## 4. 화면별 상세 API 계약 (JSON 예시)

### 4.1 시스템 상태 — `GET /api/health`

```json
{
  "status": "ok",
  "dataset_version": "2.1.0-realistic-v2",
  "default_model": "direct_nine_scenario",
  "n_cases_loaded": 1800,
  "db_backend": "sqlite",
  "allow_test_eval": false,
  "demo_mode": false
}
```

### 4.2 Dashboard — `GET /api/dashboard?split=all`
- 쿼리 파라미터: `split` (`all` | `train` | `val` | `test`, 기본 `all`)

```json
{
  "split": "all",
  "summary": {
    "total_wafers": 1800,
    "fail_wafers": 1401,
    "pass_wafers": 399,
    "fail_rate_pct": 77.83,
    "mean_nu_pct": 4.82,
    "mean_entropy_bits": 0.0812,
    "sensor_missing_rate_pct": 14.96
  },
  "by_chamber": [
    { "chamber": "A", "total": 450, "fail": 351, "pass": 99, "fail_rate_pct": 78.0, "mean_nu_pct": 4.81 }
  ],
  "by_predicted_scenario": [
    { "scenario": "C00", "count": 244 },
    { "scenario": "M02", "count": 122 }
  ],
  "lot_trend": [
    { "lot_id": "V2L001", "chamber": "A", "total": 6, "fail": 6, "mean_nu_pct": 5.42, "mean_gap_nm": 6.18 }
  ]
}
```

### 4.3 Wafer Analysis — `GET /api/cases` 및 `GET /api/cases/{case_id}`

- **`GET /api/cases`**: 쿼리 파라미터 `chamber`(`A~D`), `result`(`FAIL`|`PASS`), `split`(`train`|`val`|`test`), `predicted_scenario`(`C00~M03`), `search`(`case_id`/`wafer_id`/`lot_id`), `sort_by`(`case_id`|`NU_pct`|`entropy_bits`|`top_probability`|`gap_nm`), `sort_order`(`asc`|`desc`), `page`(기본 `1`), `page_size`(기본 `20`, 최대 `100`).
- **`GET /api/cases/{case_id}` 응답 (정답 미포함)**:

```json
{
  "case_id": "V2CASE00031",
  "wafer_id": "V2W00031",
  "lot_id": "V2L006",
  "chamber": "B",
  "slot": 1,
  "split": "test",
  "result": "FAIL",
  "wafer_summary": {
    "mean_nm": 99.64,
    "center_nm": 103.52,
    "edge_mean_nm": 95.81,
    "gap_nm": 7.71,
    "NU_pct": 4.28
  },
  "sensors": {
    "temp_center_C": 400.12,
    "temp_edge_C": 396.45,
    "total_flow_sccm": 200.41,
    "edge_flow_pct": 45.22,
    "pressure_Torr": 2.01,
    "time_s": 60.03,
    "pressure_osc_pp_Torr": 0.041,
    "pressure_std_Torr": 0.011,
    "repeat_meas_std_nm": 0.19
  },
  "missing_sensors": [],
  "points": [
    { "point_id": 1, "radius_mm": 0, "x_mm": 0.0, "y_mm": 0.0, "thickness_nm": 103.52 }
  ],
  "initial_inference": {
    "model_key": "direct_nine_scenario",
    "predicted_scenario": "M02",
    "entropy_bits": 0.1297,
    "probs_all": {
      "C00": 0.0001, "C01": 0.0124, "C02": 0.0041, "C03": 0.0,
      "C04": 0.0002, "C05": 0.0, "M01": 0.0, "M02": 0.9832, "M03": 0.0
    },
    "probs_fault_only": {
      "C01": 0.0124, "C02": 0.0041, "C03": 0.0, "C04": 0.0002,
      "C05": 0.0, "M01": 0.0, "M02": 0.9833, "M03": 0.0
    },
    "top_features": "NU_pct (+10.6σ); gap_nm (+8.7σ); center_nm (+6.1σ)"
  }
}
```

### 4.4 Troubleshooting — 세션 시작 · 단계 진행 · 내보내기

- **`POST /api/sessions` 요청**:
```json
{
  "case_id": "V2CASE00031",
  "model_key": "direct_nine_scenario",
  "confidence_threshold": 0.90,
  "downtime_rate_krw10k_per_min": 1.0,
  "max_tests": 5,
  "max_budget_krw10k": null,
  "max_time_min": null
}
```
- **`POST /api/sessions/{session_id}/step` 요청**:
```json
{
  "test_id": "T02",
  "outcome": "ABNORMAL"
}
```
- **`POST /api/sessions` / `GET /api/sessions/{session_id}` / `POST .../step` 공통 세션 응답**:
```json
{
  "session_id": "SES-20261223-0001",
  "case_id": "V2CASE00031",
  "model_key": "direct_nine_scenario",
  "status": "IN_PROGRESS",
  "stop_reason": null,
  "predicted_scenario": "M02",
  "top_probability": 0.7214,
  "entropy_bits": 1.0421,
  "current_probs": {
    "C00": 0.001, "C01": 0.145, "C02": 0.128, "C03": 0.0,
    "C04": 0.0046, "C05": 0.0, "M01": 0.0, "M02": 0.7214, "M03": 0.0
  },
  "costs": {
    "direct_fee_krw10k": 20.0,
    "downtime_loss_krw10k": 15.0,
    "total_cost_krw10k": 35.0,
    "total_duration_min": 15.0,
    "total_downtime_min": 15.0
  },
  "remaining_tests": ["T01", "T03", "T04", "T05"],
  "recommendations": [
    {
      "rank": 1,
      "test_id": "T04",
      "test_name": "독립 압력계 대조 및 APC 응답 확인",
      "expected_ig_bits": 0.1842,
      "direct_fee_krw10k": 10.0,
      "downtime_loss_krw10k": 10.0,
      "total_cost_krw10k": 20.0,
      "duration_min": 20.0,
      "downtime_min": 10.0,
      "score_bits_per_krw10k": 0.00921,
      "p_abnormal_pred": 0.142,
      "p_normal_pred": 0.858,
      "rationale": "총비용 20만 원(직접비 10 + 정지손실 10) 대비 기대 정보이득 0.1842 bits로 효율(0.00921 bit/만 원)이 가장 높습니다."
    }
  ],
  "history": [],
  "created_at": "2026-12-23T02:30:00Z",
  "updated_at": "2026-12-23T02:30:10Z"
}
```
- **`POST /api/sessions/{session_id}/simulate-step` 요청**: `{ "test_id": "T02", "repeat_id": 1 }` → `test_outcomes.csv`에서 해당 검사 1건의 잠재 결과만 조회해 `/step`과 동일하게 갱신(미선택 검사 비공개 유지).
- **`GET /api/sessions/{session_id}/export?format=markdown|csv`**: `Content-Disposition: attachment`로 점검 이력 리포트 파일 반환.

### 4.5 Performance — `POST /api/simulate` 및 `POST /api/simulate/sensitivity`

- **`POST /api/simulate` 요청**:
```json
{
  "split": "val",
  "model_key": "direct_nine_scenario",
  "confidence_threshold": 0.90,
  "downtime_rate_krw10k_per_min": 1.0,
  "max_tests": 5,
  "max_budget_krw10k": null,
  "max_time_min": null,
  "repeat_ids": [1, 2, 3],
  "seed": 20260402
}
```
- **응답**: `run_id`, `split`, `model_key`, `strategies` (`random`, `min_cost`, `max_ig`, `fabcheck` 각각의 `mean_total_cost_krw10k`, `mean_direct_fee_krw10k`, `mean_downtime_loss_krw10k`, `mean_duration_min`, `mean_downtime_min`, `mean_tests`, `accuracy`, `resolved_rate`, `unresolved_rate`, `stop_reason_counts`, `cases_requiring_tests`), `fabcheck_cost_savings_pct`.
- **`POST /api/simulate/sensitivity` 요청**:
```json
{
  "split": "val",
  "model_key": "direct_nine_scenario",
  "downtime_rates": [0.5, 1.0, 2.0, 3.0, 5.0],
  "confidence_threshold": 0.90
}
```
- **응답**: `downtime_rate`별 4대 전략 평균 총비용·소요시간·정확도·미해결률·FabCheck 절감률 배열.

### 4.6 Settings — `GET /api/settings`, `PUT /api/settings`, `POST /api/settings/reset`

```json
{
  "downtime_rate_krw10k_per_min": 1.0,
  "confidence_threshold": 0.90,
  "max_tests": 5,
  "max_budget_krw10k": null,
  "max_time_min": null,
  "default_model_key": "direct_nine_scenario",
  "test_catalog": [
    {
      "test_id": "T01",
      "target_cause_id": "C01",
      "test_name": "독립 온도 분포 측정 (TC 웨이퍼)",
      "fee_krw10k": 100.0,
      "duration_min": 90.0,
      "downtime_min": 90.0
    }
  ]
}
```

### 4.7 단건 실시간 AI 추론 — `POST /api/predict`
- 요청: 12개 웨이퍼맵 요약·반경 통계(필수) + 9개 공정 센서(`null` 또는 생략 허용) + `model_key`(기본 `"direct_nine_scenario"`).
- 응답: `probs_all`(9시나리오 합=1.0), `probs_fault_only`(8불량 합=1.0), `predicted_scenario`, `entropy_bits`, `top_features`, `missing_sensors`, `top_recommendation`(현재 설정 기준 1순위 추천 검사).

---

## 5. 영속 DB 스키마 (`DATABASE_URL` 추상화)

로컬 기본값은 `sqlite:///data/fabcheck_backend.db`(gitignore 등록 대상)이며, Repository 계층을 통해 배포 시 `postgresql://...`로 교체 가능하게 설계합니다.

| 테이블 | 핵심 컬럼 | 역할 |
| :--- | :--- | :--- |
| `troubleshooting_sessions` | `session_id` (PK), `case_id`, `model_key`, `status`, `stop_reason`, `config_json`, `initial_probs_json`, `current_probs_json`, `predicted_scenario`, `top_probability`, `direct_fee_krw10k`, `downtime_loss_krw10k`, `total_cost_krw10k`, `total_duration_min`, `total_downtime_min`, `n_tests`, `n_holds`, `created_at`, `updated_at` | 웨이퍼 점검 세션 현재 상태 영구 저장 |
| `session_steps` | `id` (PK), `session_id` (FK), `step_no`, `test_id`, `outcome`, `update_status`, `expected_ig_bits`, `score_bits_per_krw10k`, `direct_fee_krw10k`, `downtime_loss_krw10k`, `total_cost_krw10k`, `duration_min`, `downtime_min`, `entropy_before_bits`, `entropy_after_bits`, `probs_after_json`, `created_at` | 단계별 베이즈 갱신·비용 감사 로그(타임라인 재현·내보내기) |
| `app_settings` | `setting_key` (PK), `value_json`, `updated_at` | 검사 단가·정지 손실 단가($r$)·종료 조건 영구 저장 |
| `simulation_runs` | `run_id` (PK), `split`, `model_key`, `config_json`, `summary_json`, `created_at` | 4대 전략 시뮬레이션 비교 이력 저장 |
