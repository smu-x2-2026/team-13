# FabCheck FastAPI 백엔드 실행 및 React 연동 가이드

React 프론트엔드(랜딩페이지 + 워크스페이스 5화면)와 Python AI/추천 엔진을 연결하는 FastAPI 백엔드 서버입니다.

전체 API 입출력 계약과 DB 스키마는 [docs/5-spec/spec.md](../docs/5-spec/spec.md)를 참고하세요.

---

## 1. 로컬 실행 방법 (3단계)

저장소 최상위 폴더(`team-13`)에서 실행합니다. (Python 3.13 권장)

```bash
# 1) 의존성 설치
pip install -r requirements.txt

# 2) v2 데이터·모델 산출물이 없다면 1회 생성 (약 3초)
python3 scripts/generate_fabcheck_data_v2.py
python3 scripts/train_cause_model_v2.py
python3 scripts/train_nine_scenario_model_v2.py
python3 scripts/multilabel_to_nine_converter.py

# 3) FastAPI 서버 실행
uvicorn backend.main:app --reload --port 8000
```

서버가 켜지면 브라우저에서 아래 주소를 바로 열어 테스트할 수 있습니다:
- **자동 대화형 API 문서 (Swagger UI)**: http://localhost:8000/docs
- **서버 상태 확인**: http://localhost:8000/api/health
- **OpenAPI JSON (TypeScript 타입 생성용)**: http://localhost:8000/openapi.json

### Docker로 한 번에 실행하기 (환경 통일용)

```bash
docker build -t fabcheck-backend .
docker run -p 8000:8000 fabcheck-backend
```

---

## 2. React 프론트엔드 연동 예시

기본 CORS는 `http://localhost:5173`(Vite)과 `http://localhost:3000`(Next.js/CRA)을 모두 허용합니다.

```ts
const API_BASE = import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000";

// 1) Dashboard 요약 조회
export async function fetchDashboard(split: "all" | "val" | "test" = "all") {
  const res = await fetch(`${API_BASE}/api/dashboard?split=${split}`);
  if (!res.ok) throw await res.json(); // { error_code, message, detail }
  return res.json();
}

// 2) Wafer Analysis: 불량 사례 목록 & 49점 상세 조회 (정답 비노출)
export async function fetchCases(params: Record<string, string | number>) {
  const qs = new URLSearchParams(
    Object.entries(params).map(([k, v]) => [k, String(v)])
  );
  const res = await fetch(`${API_BASE}/api/cases?${qs}`);
  if (!res.ok) throw await res.json();
  return res.json();
}

export async function fetchCaseDetail(caseId: string) {
  const res = await fetch(`${API_BASE}/api/cases/${caseId}`);
  if (!res.ok) throw await res.json();
  return res.json();
}

// 3) Troubleshooting: 세션 시작 -> 검사 결과 입력 -> 리포트 다운로드
export async function startSession(caseId: string) {
  const res = await fetch(`${API_BASE}/api/sessions`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ case_id: caseId }),
  });
  if (!res.ok) throw await res.json();
  return res.json();
}

export async function submitTestStep(
  sessionId: string,
  testId: "T01" | "T02" | "T03" | "T04" | "T05",
  outcome: "NORMAL" | "ABNORMAL" | "HOLD"
) {
  const res = await fetch(`${API_BASE}/api/sessions/${sessionId}/step`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ test_id: testId, outcome }),
  });
  if (!res.ok) throw await res.json();
  return res.json();
}

// 4) Performance: 4대 전략 시뮬레이션 (기본 val 360건)
export async function runSimulation(downtimeRate = 1.0, threshold = 0.9) {
  const res = await fetch(`${API_BASE}/api/simulate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      split: "val",
      model_key: "direct_nine_scenario",
      downtime_rate_krw10k_per_min: downtimeRate,
      confidence_threshold: threshold,
    }),
  });
  if (!res.ok) throw await res.json();
  return res.json();
}
```

---

## 3. 환경변수 설정

| 환경변수 | 기본값 | 설명 |
| :--- | :--- | :--- |
| `FABCHECK_DATA_DIR` | `data/generated/v2` | v2 데이터·모델 아티팩트 폴더 경로 |
| `DATABASE_URL` | `sqlite:///data/fabcheck_backend.db` | 영속 DB 주소 (배포 시 PostgreSQL 확장 가능) |
| `CORS_ORIGINS` | `http://localhost:5173,http://localhost:3000` | React 프론트엔드 허용 Origin (쉼표 구분) |
| `ALLOW_TEST_EVAL` | `false` | `test`(360건) 시뮬레이션 허용 여부 (6단계 최종 평가 시에만 `true`) |
| `DEMO_MODE` | `false` | 공개 데모 여부. `true`면 설정 저장·초기화를 막고 화면에 데모 안내를 표시하며, 점검 세션과 시뮬레이션 기록을 서버에 저장하지 않음 |
| `DEFAULT_MODEL_KEY` | `direct_nine_scenario` | 기본 9-시나리오 모델 (`direct_nine_scenario` / `multilabel_converted9`) |

---

## 4. 자동 테스트 실행

```bash
python3 -m unittest discover -s tests -v
```
