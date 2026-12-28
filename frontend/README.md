# FabCheck React

첫 화면(`/`)은 랜딩페이지이고, "분석 시작하기"를 누르면 Dashboard(`/dashboard`)로 이동합니다. 랜딩페이지의 구성과 수치 출처는 [랜딩페이지 시안](../docs/4-ui/mockups/landing/README.md)에 있습니다. 합성 PECVD 웨이퍼의 규격 판정과 모델 예측을 구분해 표시합니다. 진단, 비용 계산, 추천 순위, 종료 여부는 FastAPI 응답을 사용합니다.

## 실행

Python 3.13과 Node.js 24 환경에서 확인했습니다. 저장소 루트에서 `backend/README.md`의 의존성 설치와 데이터 생성 절차를 따릅니다. 생성된 데이터가 있으면 다시 생성하지 않습니다.

첫 번째 PowerShell에서 저장소 루트 기준으로 실행합니다.

```powershell
python -m uvicorn backend.main:app --reload --port 8000
```

두 번째 PowerShell에서 실행합니다.

```powershell
Set-Location frontend
npm ci
npm run dev
```

http://127.0.0.1:5173/ 에 접속합니다. API 기본 주소는 http://127.0.0.1:8000 입니다. 변경하려면 frontend/.env.local에 VITE_API_BASE_URL을 지정한 뒤 Vite를 재시작합니다.

## 시연

예시 실험 회차를 고르고 예시 결과 적용을 누르면 해당 검사 결과만 선택됩니다. 직접 선택한 경우와 마찬가지로 결과 반영을 눌러야 비용과 이력이 저장됩니다. 예시 조회에는 서버의 POST /api/sessions/{session_id}/preview-step이 필요합니다.

1. Wafer Analysis에서 시연 사례를 선택합니다. V2CASE00223의 49점 측정값과 결측 센서를 확인합니다.
2. 트러블슈팅 시작을 누르고 새 세션을 생성합니다.
3. 기본 설정에서 T02를 선택해 판독 보류를 누르고 결과 반영을 클릭합니다. 확률이 유지되고 비용·시간이 누적됩니다. 사용한 검사는 다시 선택할 수 없습니다.
4. T01을 선택해 이상을 누르고 결과 반영 후 확률과 종료 사유를 확인합니다. 하단에서 Markdown과 CSV를 받습니다.
5. Performance에서 검증 데이터 4대 전략 실행과 단가 민감도 분석을 진행합니다. test 평가는 실행하지 않습니다.

신규 추론은 12개 필수값과 선택 센서 9개를 받습니다. 현재 predict 응답에는 세션 생성용 case_id가 없으므로 신규 추론은 1순위 추천까지 제공합니다.

## 검증

- `npm run types`는 실행 중인 로컬 서버의 OpenAPI로 src/api/types.ts를 재생성합니다. 공통 에러는 OpenAPI에 포함되지 않아 client.ts의 ErrorResponse가 담당합니다.
- `npm test`로 컴포넌트와 클라이언트 검사를 실행합니다.
- `npm run build`로 타입 검사 후 정적 파일을 dist에 빌드합니다.
- `npm run e2e:landing`은 랜딩페이지를 1920·1366·모바일·동작 줄이기 화면에서 확인합니다. Vite만 실행 중이면 되고 백엔드는 필요 없습니다.
- `npm run e2e`는 세션을 생성하고 설정 저장과 초기화를 수행합니다. 반드시 기본 설정의 별도 검증 DB로 서버를 실행하세요. 실행 중인 일반 서버와 같은 포트에서 동시에 실행하지 않습니다.

검증용 서버를 저장소 루트에서 실행하는 예시입니다.

```powershell
New-Item -ItemType Directory -Force frontend/.local
$env:DATABASE_URL='sqlite:///frontend/.local/verify.db'
$env:ALLOW_TEST_EVAL='false'
python -m uvicorn backend.main:app --reload --port 8000
```

Vite가 실행 중인 상태에서 별도 PowerShell의 frontend 폴더에서 다음을 실행합니다. 기본 브라우저는 Microsoft Edge입니다. CHANNEL 환경변수로 설치된 다른 Chromium 채널을 선택할 수 있습니다.

```powershell
$env:FABCHECK_ISOLATED_DB='yes'
npm run e2e
```

테스트 결과 화면과 검증용 DB는 Git에서 제외되는 .local에 저장됩니다.
