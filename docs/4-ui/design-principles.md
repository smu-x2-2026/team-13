# FabCheck 디자인 원칙 및 브랜드 가이드

## 1. 브랜드 로고 콘셉트 (B-2C · 300mm V-노치 · 2단계 화살표 체크)

FabCheck 로고는 반도체 PECVD 박막 분석과 비용 최적 순차 진단 흐름을 3가지 기하학 요소로 압축한다.

1. **300 mm 실리콘 웨이퍼 링 + 6시 방향 V-노치**: SEMI M1 300 mm 웨이퍼 정렬 노치(약 90° 내향 V-노치)를 반영해 반도체 공정 도메인을 즉각 전달한다.
2. **웨이퍼 계측 격자(점 배열)**: 49점 웨이퍼 두께 분포 계측 맵을 상징한다. 일반 로고는 9점, `36px` 이하 소형 아이콘·파비콘은 5점으로 단순화한다.
3. **2개의 연결 화살표(`↘` + `↗`) = 1개의 체크마크(`✓`)**:
   - **Arrow 1 (`↘`, Coral-Orange)**: 박막 불균일·이상 감지에서 최적 검사 단계로 진입
   - **Arrow 2 (`↗`, Cobalt Blue → Emerald Teal)**: 비용 대비 정보이득(`IG / Cost`) 기반 검사를 거쳐 웨이퍼 외곽 돌파와 함께 원인 규명 확정

## 2. 컬러 시스템

### 브랜드 로고 컬러 (라이트 / 다크)

| 역할 | 라이트 배경 | 다크 배경 / 배지 | 의미 |
|---|---|---|---|
| **웨이퍼 링 · `Fab`** | `#0F172A` | `#FFFFFF` (배경 `#0F172A`) | 300 mm 웨이퍼 · 엔지니어링 신뢰 |
| **계측 격자 점** | `#CBD5E1` | `#475569` | 49점 웨이퍼맵 배경 |
| **Arrow 1 (`↘`)** | `#FB923C` → `#EA580C` | `#FDBA74` → `#F97316` | 이상·불균일 감지 |
| **Arrow 2 시작 · `Check` 시작** | `#2563EB` | `#3B82F6` / `#60A5FA` | AI 최적 검사 선택 |
| **Arrow 2 완료 · `Check` 끝** | `#0D9488` | `#2DD4BF` | 원인 규명 확정 |

### 웹 앱 UI 토큰 ([style.css](../../frontend/src/style.css))

- 배경: `#F5F7FB` (표면 `#FFFFFF`, 경계 `#E3E7F0`)
- 본문 잉크: `#1B2339` (보조 `#647189`)
- 강조 액션(`--purple`): `#594BEA` (활성 네비게이션 `#F0EEFF`)
- 로고는 다크 배지(`#0F172A`)와 중립 잉크 기반으로 구성해 현재 웹 앱 UI와 발표 자료(슬레이트·코발트·틸) 양쪽에서 충돌 없이 어우러진다.

## 3. 글꼴 및 타이포그래피

- **UI 기본 글꼴**: `Pretendard`, sans-serif (`14px/1.55`)
- **수치 정렬**: `font-variant-numeric: tabular-nums` (확률·두께·비용·시간 표와 지표 필수)
- **워드마크**: `Fab`(딥 슬레이트 `#0F172A`, ExtraBold) + `Check`(코발트→틸 그라데이션 `#2563EB → #0D9488`, ExtraBold, 자간 `-0.03em`)

## 4. 간격 및 사용 규칙

- **사이드바 폭**: `222px`, 브랜드 영역 패딩 `0 8px`, 아이콘-텍스트 간격 `10px`
- **최소 크기**: 가로형 락업 최소 높이 `28px`, 단독 심볼 최소 `16×16px` (`36px` 이하에서는 단순화 5점 배지 버전 사용)
- **안전 여백**: 심볼 외곽 사방으로 심볼 크기의 최소 `10%` 여백 유지
- **금지 사항**: V-노치를 임의로 제거하거나 비율을 왜곡하지 않으며, 두 화살표의 순차 방향(`↘` → `↗`)을 반전하지 않는다.

## 5. 배포 에셋 인벤토리

| 파일 | 규격 / 형식 | 용도 |
|---|---|---|
| [`frontend/public/favicon.svg`](../../frontend/public/favicon.svg) | Vector SVG (다크 배지 · 5점) | 모던 브라우저 기본 파비콘 |
| [`frontend/public/favicon-32x32.png`](../../frontend/public/favicon-32x32.png) | `32×32` PNG | 브라우저 탭 PNG 폴백 |
| [`frontend/public/favicon-16x16.png`](../../frontend/public/favicon-16x16.png) | `16×16` PNG | 초소형 탭/북마크 폴백 |
| [`frontend/public/apple-touch-icon.png`](../../frontend/public/apple-touch-icon.png) | `180×180` PNG (풀블리드) | iOS 홈 화면 · Safari |
| [`frontend/public/icon-192.png`](../../frontend/public/icon-192.png) | `192×192` PNG | Web App Manifest |
| [`frontend/public/icon-512.png`](../../frontend/public/icon-512.png) | `512×512` PNG | PWA 스플래시 · 스토어 |
| [`frontend/public/site.webmanifest`](../../frontend/public/site.webmanifest) | JSON | 웹 앱 매니페스트 (`theme_color: #0F172A`) |
| [`frontend/public/og-image.png`](../../frontend/public/og-image.png) | `1200×630` PNG | Open Graph / Twitter 링크 미리보기 |
| [`frontend/public/logo-mark.svg`](../../frontend/public/logo-mark.svg) / [`.png`](../../frontend/public/logo-mark.png) | Vector SVG / `1024×1024` 투명 PNG | 문서·발표·슬라이드 단독 심볼 |
| [`frontend/public/logo-horizontal.svg`](../../frontend/public/logo-horizontal.svg) / [`.png`](../../frontend/public/logo-horizontal.png) | Vector SVG / `2000×600` 투명 PNG | 발표 표지·README·헤더 가로형 로고 |
| [`frontend/src/components/BrandLogo.tsx`](../../frontend/src/components/BrandLogo.tsx) | React 컴포넌트 (`BrandMark`, `BrandLockup`) | React 웹 앱 사이드바 및 내부 UI |
