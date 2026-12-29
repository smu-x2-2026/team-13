# FabCheck React

첫 화면(`/`)은 랜딩페이지이고, "웨이퍼 진단 시작하기"를 누르면 Dashboard(`/dashboard`)로 이동합니다. 랜딩페이지의 구성과 수치 출처는 [랜딩페이지 시안](../docs/4-ui/mockups/landing/README.md)에 있습니다. 합성 PECVD 웨이퍼의 규격 판정과 모델 예측을 구분해 표시합니다. 진단, 비용 계산, 추천 순위, 종료 여부는 FastAPI 응답을 사용합니다.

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

## 사용법 안내

Dashboard에 처음 들어오면 예시 웨이퍼(V2CASE01484)로 사용 순서를 따라 해보는 안내가 열립니다. 현황, 선택, 두께, 원인, 검사, 결론의 여섯 단계이며, 단계마다 필요한 버튼만 사용할 수 있습니다. `그만하기`나 Esc로 언제든 끝낼 수 있고, Dashboard의 `사용법 보기`로 다시 엽니다. 폭 768px 미만 화면에서는 제공하지 않습니다.

- 안내에 나오는 수치와 검사 이름은 서버 응답에서 가져옵니다. 처음 두 검사는 예시 1회차 결과를 불러오고, 세 번째부터는 결과를 직접 고릅니다. 고른 결과에 따라 결론과 검사 횟수가 달라집니다.
- 안내를 따라 하면 일반 점검과 같은 세션이 하나 저장됩니다(공개 데모에서는 브라우저에 저장).
- 시작과 마무리 모달의 그림은 실제 화면을 캡처한 `src/assets/guide/`의 이미지입니다. 3D 표면, 확률 막대, 종료 카드의 디자인이나 예시 웨이퍼 결과가 바뀌면 다시 캡처합니다.
- 진행 단계는 탭의 sessionStorage에, 안내를 본 기록은 localStorage에 저장합니다.

## 공개 데모

백엔드를 `DEMO_MODE=true`로 실행하면 데모 안내가 표시되고 Settings는 읽기 전용이 됩니다. 점검 이력은 서버가 아니라 이 브라우저의 localStorage(`fabcheck-sessions`)에 최근 50건까지 저장됩니다. 화면이 입력 기록을 요청마다 보내고 서버가 다시 계산하므로, 서버가 바뀌거나 다시 시작돼도 점검을 이어 갈 수 있습니다.

빌드한 화면은 랜딩페이지가 열릴 때 `/api/health`를 호출해 잠든 서버를 미리 깨웁니다. 서버가 준비되지 않았으면 첫 연결을 최대 20번 다시 시도하며 대기 안내를 표시합니다. 개발 서버에서는 미리 깨우지 않고 한 번만 다시 시도합니다.

### Vercel 배포

`vercel.json`이 화면(`frontend/`)과 API(`backend/demo.py`)를 한 주소에 함께 올립니다. `backend/demo.py`는 항상 데모 모드로 실행되므로 환경변수가 필요 없습니다. 서버 위치는 서울(`icn1`)입니다.

`data/generated/v2`는 Git에 없으므로 이 폴더가 생성된 PC에서 저장소 루트를 기준으로 배포합니다. 올릴 파일은 `.vercelignore`가 정합니다. 새 최상위 파일이나 폴더가 배포에 필요하면 여기에 추가합니다. 새 프로젝트의 첫 배포는 `--prod`가 없어도 정식 주소로 공개됩니다.

```powershell
vercel deploy --dry
```

```powershell
vercel deploy
```

## 시연

예시 실험 회차를 고르고 예시 결과 적용을 누르면 해당 검사 결과만 선택됩니다. 직접 선택한 경우와 마찬가지로 결과 반영을 눌러야 비용과 이력이 저장됩니다. 예시 조회에는 서버의 POST /api/sessions/{session_id}/preview-step이 필요합니다.

1. Wafer Analysis에서 시연 사례를 선택합니다. V2CASE00223의 49점 측정값과 결측 센서를 확인합니다.
2. 트러블슈팅 시작을 누르고 새 세션을 생성합니다.
3. 기본 설정에서 T02를 선택해 판독 보류를 누르고 결과 반영을 클릭합니다. 확률이 유지되고 비용·시간이 누적됩니다. 사용한 검사는 다시 선택할 수 없습니다.
4. T01을 선택해 이상을 누르고 결과 반영 후 확률과 종료 사유를 확인합니다. 하단에서 Markdown과 CSV를 받습니다.
5. Performance를 열면 검증 데이터로 네 전략의 비교와 단가 민감도 분석이 자동으로 실행됩니다. 단가를 고친 뒤에는 다시 계산을 누릅니다. test 평가는 실행하지 않습니다.

신규 추론은 12개 필수값과 선택 센서 9개를 받습니다. 현재 predict 응답에는 세션 생성용 case_id가 없으므로 신규 추론은 1순위 추천까지 제공합니다.

## 검증

- `npm run types`는 실행 중인 로컬 서버의 OpenAPI로 src/api/types.ts를 재생성합니다. 공통 에러는 OpenAPI에 포함되지 않아 client.ts의 ErrorResponse가 담당합니다.
- `npm test`로 컴포넌트와 클라이언트 검사를 실행합니다.
- `npm run build`로 타입 검사 후 정적 파일을 dist에 빌드합니다.
- `npm run e2e:landing`은 랜딩페이지를 1920·1366·모바일·동작 줄이기 화면에서 확인합니다. Vite만 실행 중이면 되고 백엔드는 필요 없습니다.
- `npm run e2e:guide`는 사용법 안내를 1366·1920 화면에서 끝까지 따라 하고, 중단·새로고침·서버 오류를 확인합니다. 세션을 생성하므로 `npm run e2e`와 같은 별도 검증 DB가 필요하고, 설정을 바꾸는 `npm run e2e`와 동시에 실행하지 않습니다.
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
