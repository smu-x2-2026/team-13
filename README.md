<div align="center">

# <img src="frontend/public/icon-192.png" alt="FabCheck 로고" width="36" align="absmiddle" /> FabCheck

**CVD 박막 불균일 원인 추정 및 비용 최적 검사 추천 시스템**

상명대 청년취업사관학교 X2 · 프롬프트엔지니어링 13조

`CVD SiO₂` · `합성 데이터 v2.1` · `Python 65 + UI 26 테스트 통과`

[**라이브 데모**](https://fabcheck-demo.vercel.app/) · [최종 `test` 성적표](docs/5-spec/final-test-report.md) · [공개 문헌 비교](docs/5-spec/public-literature-comparison.md) · [시연 PDF](docs/6-present/FabCheck_서비스_시연_V2CASE00730.pdf) · [데이터](data/README.md) · [협업 가이드](CONTRIBUTING.md)

</div>

[![FabCheck 웹 서비스 실행 화면 — 클릭 시 라이브 데모로 이동](docs/4-ui/screenshots/landing.png)](https://fabcheck-demo.vercel.app/)

<p align="center"><sub>합성 데이터(v2.1) 기반 공개 데모 — <a href="https://fabcheck-demo.vercel.app/">fabcheck-demo.vercel.app</a>에서 설치 없이 바로 체험할 수 있습니다.</sub></p>

> [!NOTE]
> **v2.1 최종 공식 `test` (360건, 단 1회 평가) 핵심 결과** — 교육용 합성 데이터 기준이며, 실제 생산라인 성능·절감 실적이 아닙니다.

| 최종 정확도 (`test` 360건) | 추가 검사 대상 개선 | 무작위 대비 비용 절감 | 최저비용 · 최대IG 대비 |
|:---:|:---:|:---:|:---:|
| **`98.24%`**<br><sub>초기 AI `95.56%`</sub> | **`64.52% → 95.70%`**<br><sub>`+31.18%p` (93회)</sub> | **`38.93%`**<br><sub>평균 `18.39만 원`</sub> | **`18.84%` · `8.65%`**<br><sub>`vs 최대IG` 목표 `10%` 미달</sub> |

<p align="center">
  <strong>목차</strong> &nbsp;|&nbsp;
  <a href="#intro">01 소개</a> · <a href="#flow">02 작동 원리</a> · <a href="#roadmap">03 로드맵</a> · <a href="#architecture">04 시스템 구조</a> · <a href="#algorithm">05 알고리즘</a><br>
  <a href="#screens">06 화면과 API</a> · <a href="#validation">07 검증 결과</a> · <a href="#roles">08 역할</a> · <a href="#status">09 진행 현황</a> · <a href="#start">10 자료와 실행</a>
</p>

---

<a id="intro"></a>

## 01. 프로젝트 소개

공정 엔지니어가 SiO₂ 증착 후 웨이퍼 가장자리에서 얇은 막을 발견했다고 가정하자. 히터와 가스 공급 계통 모두 의심되는데, 두 검사의 소요 시간과 장비 정지 비용이 다르다. 원인 후보를 가능성 순으로 나열해도 **어느 검사를 먼저 해야 하는가**라는 질문은 남는다.

FabCheck는 검사 전 관측값(공정 기록 + 49점 웨이퍼맵)으로 9개 공식 시나리오의 초기 확률을 추정하고, 각 추가 검사가 불확실성을 얼마나 줄이는지(기대 정보이득)와 직접비·장비 정지 손실을 함께 고려해 다음 검사를 추천한다.

| 구분 | 검증 완료된 구현 범위 |
|---|---|
| 공정·시나리오 설계 | 300 mm 매엽식 PECVD `SiH₄ + N₂O` 기반 문헌·장비 사양서(`R0~R5`) 반영, 단일 6종(`C00~C05`) + 복합 3쌍(`M01~M03`) 확정 ([01-process.md](docs/5-spec/01-process.md)) |
| 합성 데이터 (v2.1) | 1,800건(독립 `run_group_id` 300개, `train 1,080 / val 360 / test 360`), 센서 15% 결측·드리프트·`HOLD 3%` 반영 ([v2 명세서](docs/5-spec/FabCheck_v2_통합_시나리오_명세서.md)) |
| AI 초기 확률 모델 | 68피처(32 관측·결측 + 36 물리 교호작용) L2 다항 로지스틱 회귀 + `val` Temperature Scaling(`T=0.25`), 9개 확률 합 `= 1.0` |
| 검사 추천·베이즈 엔진 | `IG_j / C_j` 순차 추천, Noisy-OR 복합 우도표, 직접비·정지손실 분리, `HOLD` 확률 유지 및 비용 누적, `q_j(y)=0` 모순 차단 |
| 웹 서비스 통합 | FastAPI(17개 REST API + SQLite WAL + Vercel 공개 데모 모드) + React/TypeScript(랜딩페이지·워크스페이스 5화면·2D RBF/3D 웨이퍼 표면·방문자 안내) |
| 품질·검증 체계 | 자동 평가 하네스(`val` 전용, `test` 하드 차단), 새 데이터 검증·격리 게이트, 개선 반복 루프, 공개 논문 8편 대조, 자동 테스트 **Python 65/65 · Frontend 26/26 통과** |

**기술 스택** — `Python 3.13` · `NumPy` · `pandas` · `FastAPI` · `SQLite` · `React 19` · `TypeScript` · `Vite` · `Three.js` · `Recharts` · `Vitest` · `Playwright` · `Vercel`

> [!IMPORTANT]
> **적용 한계**: 본 시스템은 문헌·장비 사양서(`R0~R5`) 범위를 반영해 생성한 **교육용 합성 데이터**로 개발·검증했다. 실제 반도체 양산 장비의 진단 성능이나 비용 절감 실적으로 해석할 수 없으며, RF 정재파·음의 온도 민감도 등 모델 범위 밖 원인의 한계는 [공개 문헌 비교](docs/5-spec/public-literature-comparison.md)에 별도 기록했다.

---

<a id="flow"></a>

## 02. 서비스 작동 원리

```mermaid
flowchart TD
    A["불량 웨이퍼 선택"] --> B["공정 기록과 49점 두께 분포로 9개 시나리오 초기 확률 추정"]
    B --> C{"종료 기준 충족(p >= 0.90) 또는 검사 한도(5회) 도달?"}
    C -->|아니요| D["남은 검사별 기대 정보이득(IG)과 총비용(C) 비교"]
    D --> E["추천 근거 확인 후 검사 결과(NORMAL / ABNORMAL / HOLD) 입력"]
    E --> F["Noisy-OR 우도 기반 베이즈 갱신과 누적 비용·정지시간 계산"]
    F --> C
    C -->|예| G["유력 원인 또는 미해결 상태와 검사 이력 표시"]
```

예를 들어 외곽 온도 센서가 낮게 기록됐더라도 외곽 가스 유량 편차나 복합 원인(`M02 = C01 + C02`)과 웨이퍼맵이 겹칠 수 있다. FabCheck는 고비용·장시간 온도 측정(`T01`, 190만 원)을 바로 수행하기 전에 저비용·단시간 검사(`T05` 5만 원, `T04` 20만 원, `T02` 35만 원)의 비용 대비 정보이득을 먼저 비교해 불필요한 장비 정지를 줄인다. `HOLD` 판정 시에는 확률을 유지하고 실제 소요 비용·시간만 누적한 뒤 잔여 후보에서 제외한다.

---

<a id="roadmap"></a>

## 03. 개발 로드맵

6단계 개발과 추가 로직 검증(강건성·하네스·새 데이터 게이트·공개 문헌 비교·최종 `test` 1회 평가)을 모두 완료했다. 세부 이력은 [진행 현황](#status)에서 확인한다.

| 단계 | 주요 산출물 | 비중 | 상태 |
|---|---|---:|---|
| ① 공정 및 불량 시나리오 설계 | [01-process.md](docs/5-spec/01-process.md) (문헌 `R0~R6`, 5원인·5검사 설계) | 15% | 완료 |
| ② 데이터 구축 및 전처리 | [generate_fabcheck_data_v2.py](scripts/generate_fabcheck_data_v2.py) (`1,800건`, 누수 차단 분할) | 25% | 완료 |
| ③ AI 불량 원인 분석 | [train_nine_scenario_model_v2.py](scripts/train_nine_scenario_model_v2.py) (9-시나리오 보정 모델) | 15% | 완료 |
| ④ 추가 검사 비용 최적화 | [recommendation_engine.py](scripts/recommendation_engine.py) (`IG_j / C_j` 추천·베이즈 갱신) | 20% | 완료 |
| ⑤ 웹 프로그램 구현 및 통합 | `backend/` (FastAPI 17 API · 공개 데모) · `frontend/` (랜딩 + 5화면 · 2D/3D 웨이퍼 · 방문자 안내) | 15% | 완료 |
| ⑥ 시뮬레이션 · 강건성 · 최종 검증 | [final-test-report.md](docs/5-spec/final-test-report.md) · [public-literature-comparison.md](docs/5-spec/public-literature-comparison.md) · [시연 PDF](docs/6-present/FabCheck_서비스_시연_V2CASE00730.pdf) | 10% | 완료 |

<a id="phase-one"></a>

### ① 확정된 불량 원인 후보 및 추가 검사 관계표

단일 원인 5종(`C01`~`C05`) + 정상 대조군(`C00`)에 더해, 물리적으로 동시 발생 가능한 **복합 3쌍(`M01: C03+C04`, `M02: C01+C02`, `M03: C01+C05`)**을 포함한 공식 9개 시나리오를 다룬다.

| 원인 ID | 원인 분류 | 주요 관측 단서 | 추가 검사 (`ID`) | 직접비 / 정지시간 / 기준 총비용(`r=1`) |
|---|---|---|---|---:|
| `C01` | 히터 외곽 온도 저하 | 외곽 온도 하락(`-2~-7 °C`), 동심원 외곽 박막화 | 독립 온도 분포 측정 · TC 웨이퍼 (`T01`) | `100만 원` / `90분` / **`190만 원`** |
| `C02` | 외곽 가스 유량 분배 저하 | 외곽 공급 비율 하락(`-3~-8 %p`), 동심원 외곽 박막화 | 분기별 MFC 유량 검증 · RoR/MFV (`T02`) | `20만 원` / `15분` / **`35만 원`** |
| `C03` | 샤워헤드 국부 막힘 | 상류 유량 정상, 동일 반경 방위각 편차(`r140_std_nm`) 증가 | 샤워헤드 분사 분포·홀 막힘 점검 (`T03`) | `150만 원` / `120분` / **`270만 원`** |
| `C04` | 챔버 압력/APC 진동 | 설정(`2.0 Torr`) 대비 편차·진동, 평균·NU 동시 악화 | 독립 압력계 대조·APC 응답 확인 (`T04`) | `10만 원` / `10분` / **`20만 원`** |
| `C05` | 광학 계측기 외곽 편향 | 공정 기록 정상, 겉보기 외곽 저측정 + 반복 편차 증가 | 기준 시편·타 광학 계측기 교차 측정 (`T05`) | `5만 원` / `0분` / **`5만 원`** |

<details>
<summary>②~⑥ 단계별 확정 구현 요약</summary>

- **② 데이터 구축**: `run_group_id`·`lot_id` 단위로 `train(1,080) / val(360) / test(360)` 무중복 분할, 챔버 A~D 균등 배정(ID-only 누수 점검 정확도 `0.1333` = 무작위), 공정 센서 9종 15% 결측·드리프트 및 `HOLD 3%` 반영.
- **③ AI 모델**: `train` 전용 전처리(`SensorImputer`, `Standardizer`, 68피처 물리 교호작용) + `val` 모델 비교로 직접 9-시나리오 L2 로지스틱 회귀(`T=0.25`)를 최종 선정(멀티라벨 변환 방식 대비 `val` Log-Loss `0.2032 -> 0.0529`).
- **④ 검사 추천 엔진**: `IG_j / C_j` 순차 추천, Noisy-OR 복합 우도표, 직접비·정지손실·소요시간·정지시간 분리 집계, `HOLD` 선택 인자(`hold_rate`) 지원.
- **⑤ 웹 통합**: FastAPI 3계층(17개 REST API, SQLite WAL 세션 영속화, `test` 분할 API 잠금, Vercel 공개 데모 모드) + React 프론트엔드(랜딩페이지, 워크스페이스 5화면, 2D RBF·3D 웨이퍼 표면, 방문자 안내, Performance 자동 계산·결론 요약).
- **⑥ 심층 검증**: 6단계 벤치마크 + 20-시드 고결측/우도 오차 강건성 + Exact DP 오프라인 비교 + 자동 평가 하네스 + 새 데이터 검증·격리 게이트 + 개선 반복 루프 + 공개 논문 8편 대조 + 최종 `test` 360건 1회 공식 평가 마감.

</details>

---

<a id="architecture"></a>

## 04. 시스템 구조

![FabCheck AI 시스템 및 알고리즘 흐름도 (요약본)](docs/5-spec/images/fabcheck_system_flow_simple.png)

<details>
<summary>상세 알고리즘 순서도 보기 (26개 연산 노드 · 6개 분기 게이트 · 클릭 시 원본 확대)</summary>

![FabCheck AI 상세 알고리즘 순서도](docs/5-spec/images/fabcheck_system_flow_detailed.png)

</details>

원인 정답은 학습과 평가에만 사용한다. 시뮬레이터가 미리 생성한 잠재 검사 결과(`test_outcomes.csv`)는 해당 검사를 선택한 뒤에만 분석 엔진에 전달한다.

---

<a id="algorithm"></a>

## 05. 핵심 알고리즘

진단 한 건은 [02의 순서도](#flow)와 같은 순서로 진행한다. 검사 전 관측값으로 초기 확률을 추정하고(5.1), 남은 검사 중 비용 대비 정보이득이 가장 큰 검사를 추천하며(5.2), 입력된 검사 결과로 확률을 갱신한 뒤(5.3), 종료 조건을 확인한다(5.4). 5.5는 이 과정을 실제 사례 한 건의 숫자로 따라간다.

공식 9개 시나리오 $\mathcal{S} = \{\mathrm{C00}, \mathrm{C01}, \dots, \mathrm{C05}, \mathrm{M01}, \mathrm{M02}, \mathrm{M03}\}$에 대해 현재 확률을 $p_i$(무차원, 합 1), 검사 $j$에서 시나리오 $i$일 때 결과 $y \in \{\mathrm{NORMAL}, \mathrm{ABNORMAL}\}$가 나올 우도를 $L_{ij}(y)$(무차원)로 둔다.

### 5.1 초기 확률 추정

검사 전에 얻은 관측값(공정 센서 요약과 49점 두께 분포 요약)만 입력으로 쓴다. 원인 정답, 심각도, 추가 검사 결과, 식별자는 입력에서 제외한다.

| 단계 | 내용 |
|---|---|
| 전처리 | `train`에서 구한 중앙값으로 센서 결측을 채우고 표준화한다. |
| 피처 | 기본 32개에 물리 교호작용 항을 더한 68개를 쓴다. |
| 모델 | 9개 시나리오를 직접 분류하는 L2 다항 로지스틱 회귀다. |
| 확률 보정 | 모델 출력 $z$를 온도 $T$로 나눠 $p_i = \mathrm{softmax}(z / T)_i$로 바꾼다. `val`에서 맞춘 값은 `T = 0.25`다. |

구현은 [train_nine_scenario_model_v2.py](scripts/train_nine_scenario_model_v2.py)에 있다. 초기 확률의 최댓값이 이미 종료 기준 이상이면 검사 없이 종료한다.

### 5.2 다음 검사 추천

**기대 정보이득** — 검사 $j$를 했을 때 결과 $y$가 나올 예측 확률 $q_j(y)$와 그때의 사후 확률 $p^{(j,y)}$로, 검사 전후 불확실성이 평균 얼마나 줄어드는지를 비트(bit)로 계산한다.

$$
q_j(y)=\sum_{i \in \mathcal{S}} p_i L_{ij}(y), \qquad
p_i^{(j,y)}=\frac{p_i L_{ij}(y)}{q_j(y)}
$$

$$
H(p)=-\sum_{i:p_i>0}p_i\log_2 p_i,\qquad
IG_j^{\mathrm{readable}}=H(p)-\sum_{y:q_j(y)>0}q_j(y)H(p^{(j,y)})
$$

**HOLD 정합성** — 원인 시나리오와 독립인 균일 `HOLD` 확률 $h = 0.03$을 반영하면 $IG_j^{\mathrm{actual}} = (1 - h) IG_j^{\mathrm{readable}} = 0.97 \cdot IG_j^{\mathrm{readable}}$이다. 모든 검사에 같은 양수 상수가 곱해지므로 추천 순위·비용·정확도는 바뀌지 않는다(`360/360건` 일치 검증 완료).

**비용 대비 추천** — 직접비 $F_j$ (만 원), 분당 정지 손실 $r$ (만 원/분, 기본 `1.0`), 실제 장비 정지 시간 $t_j$ (분)로 총비용 $C_j$ (만 원)를 구하고, 점수(bit/만 원)가 가장 높은 검사를 추천한다.

$$
C_j=F_j+r t_j,\qquad j^*=\arg\max_{j:C_j>0}\frac{IG_j}{C_j}
$$

- 점수가 같으면 총비용이 낮은 검사, 그다음 검사 ID 순으로 정한다.
- 한 번 수행한 검사는 결과와 관계없이 후보에서 빠진다.
- 예산·시간 상한을 설정하면 누적값이 한도를 넘지 않는 검사만 후보로 둔다.
- 검사 소요 시간과 장비 정지 시간은 따로 집계한다. 예를 들어 `T04`는 소요 `20분`, 정지 `10분`이다.

### 5.3 검사 결과 반영 (베이즈 갱신)

입력된 결과 $y$에 대해 5.2의 사후 확률 식을 그대로 적용해 $p_i \leftarrow p_i^{(j,y)}$로 갱신한다.

| 입력 | 처리 |
|---|---|
| `NORMAL` / `ABNORMAL` | 9개 시나리오 확률을 갱신하고 비용·시간을 누적한다. |
| `HOLD` | 확률은 유지하고 실제 소요 비용·시간만 누적한 뒤 해당 검사를 후보에서 뺀다. |
| 관찰 확률 $q_j(y) = 0$ | 모든 후보에서 나올 수 없는 결과이므로 자동 갱신을 멈추고 `LIKELIHOOD_ZERO_ERROR`로 기록한다. |

복합 시나리오 $(A, B)$의 이상 우도는 두 원인 중 하나라도 검사에 걸릴 확률인 Noisy-OR 식으로 결합한다.

$$
L_{(A,B),j}(\mathrm{ABNORMAL}) = 1 - (1 - L_{A,j})(1 - L_{B,j})
$$

### 5.4 종료 조건

매 단계 시작 전에 아래 순서로 확인한다. 진단 완료가 아닌 종료는 모두 미해결(`UNRESOLVED`)로 기록하고 비용·시간·정확도 집계에 포함한다.

| 종료 사유 | 조건 | 판정 |
|---|---|---|
| `CONFIDENCE_REACHED` | 최고 원인 확률이 $\theta = 0.90$ 이상 | 진단 완료 |
| `MAX_TESTS_REACHED` | 검사 `5회` 수행 | 미해결 |
| `NO_TESTS_REMAINING` | 남은 검사 없음 | 미해결 |
| `BUDGET_EXCEEDED` / `TIME_EXCEEDED` | 설정한 예산·시간 한도 안에서 할 수 있는 검사가 없음 | 미해결 |
| `LIKELIHOOD_ZERO_ERROR` | 관찰 확률이 0인 결과 입력 | 오류 |

<details>
<summary><strong>5.5 계산 예시 펼쳐 보기 — <code>V2CASE00730</code> 단계별 수치 추적</strong></summary>

`val` 분할의 합성 사례 한 건을 기본 설정(`r = 1.0`, `θ = 0.90`)으로 따라간 결과다. 실제 원인은 `C02`(외곽 가스 유량 분배 저하)이며, 이 정답은 채점에만 쓰고 엔진에는 전달하지 않는다. 정보이득은 $IG^{\mathrm{readable}}$ 기준이다.

**초기 확률** — `C02` `39.2%`, `C01` `27.9%`, `M02` `25.9%`, `M03` `4.4%`, `C04` `1.7%`, `C05` `0.8%`, 나머지는 `0.1%` 미만이다. 외곽 온도 저하와 외곽 유량 저하, 둘의 복합이 섞여 있어 불확실성은 $H = 1.907$ bit다.

**1단계 추천 점수**

| 검사 | $IG_j$ (bit) | $C_j$ (만 원) | $IG_j / C_j$ (bit/만 원) | 순위 |
|---|---:|---:|---:|---:|
| `T05` 교차 측정 | `0.210` | `5` | `0.0420` | 1 |
| `T02` 유량 검증 | `0.560` | `35` | `0.0160` | 2 |
| `T01` 온도 분포 측정 | `0.720` | `190` | `0.0038` | 3 |
| `T04` 압력계 대조 | `0.060` | `20` | `0.0030` | 4 |
| `T03` 샤워헤드 점검 | `0.032` | `270` | `0.0001` | 5 |

정보이득만 보면 `T01`이 가장 크지만 비용이 `T05`의 38배다. 그래서 `T05`를 먼저 추천한다.

**단계별 진행**

| 단계 | 추천 검사 (점수) | 결과 | $q_j(y)$ | 갱신 후 상위 확률 | $H$ (bit) | 누적 총비용 |
|---:|---|---|---:|---|---:|---:|
| 1 | `T05` (`0.0420`) | `NORMAL` | `0.918` | `C02` `41.5%` · `C01` `29.8%` · `M02` `26.8%` | `1.675` | `5만 원` |
| 2 | `T02` (`0.0154`) | `ABNORMAL` | `0.632` | `C02` `59.0%` · `M02` `38.4%` · `C01` `2.4%` | `1.129` | `40만 원` |
| 3 | `T01` (`0.0038`) | `NORMAL` | `0.589` | `C02` `96.3%` · `M02` `3.1%` | `0.258` | `230만 원` |

2단계를 손으로 확인하면 `C02`는 $0.4146 \times 0.90 / 0.6322 = 0.590$이다. 유량 검사가 이상으로 나오면서 `C01` 단독은 사실상 배제되고, 남은 쟁점은 "유량만 문제인가(`C02`), 온도도 함께 문제인가(`M02`)"가 된다. 이를 가르는 검사가 `T01`이며, 정상으로 나와 `C02`가 `96.3%`로 종료 기준을 넘는다. 총비용 `230만 원`은 직접비 `125만 원`과 정지 손실 `105만 원`(정지 `105분`)의 합이다.

**같은 사례의 다른 전략** — 세 전략 모두 `C02`로 정답에 도달했다.

| 전략 | 검사 순서 | 총비용 |
|---|---|---:|
| B · 최저 비용 | `T05` → `T04` → `T02` → `T01` | `250만 원` |
| C · 최대 정보이득 | `T01` → `T02` | `225만 원` |
| D · FabCheck | `T05` → `T02` → `T01` | `230만 원` |

이 사례에서는 D가 C보다 `5만 원` 더 들었다. 결국 `T01`이 필요했기 때문에 먼저 한 `T05`가 추가 비용이 됐다. 한 건의 결과는 전략의 우열을 뜻하지 않으며, 평균 성능은 [07. 성능 검증](#validation)에서 확인한다.

</details>

### 5.6 비교 전략

모든 전략에 같은 사례, 같은 잠재 검사 결과, 같은 비용과 종료 조건을 적용하고 다음 검사를 고르는 규칙만 다르게 둔다.

| 전략 | 다음 검사 선택 규칙 |
|---|---|
| 0 · AI Only | 검사하지 않고 초기 확률의 최상위 시나리오로 판정한다. |
| A · 무작위 | 남은 검사 중 하나를 균등 확률로 고른다(고정 시드). |
| B · 최저 비용 | $C_j$가 가장 낮은 검사를 고른다. |
| C · 최대 정보이득 | $IG_j$가 가장 큰 검사를 고른다. |
| D · FabCheck | $IG_j / C_j$가 가장 큰 검사를 고른다. |
| E · Exact DP | 가능한 검사 순서와 결과를 모두 탐색해 기대 총비용이 가장 낮은 정책을 따른다. 오프라인 비교 전용이며 서비스에는 쓰지 않는다. |

<details>
<summary>우도표 (검사가 이상으로 판정될 확률, 설계 가정값)</summary>

각 칸은 $L_{ij}(\mathrm{ABNORMAL})$이고 $L_{ij}(\mathrm{NORMAL}) = 1 - L_{ij}(\mathrm{ABNORMAL})$이다. 하드웨어 점검별 민감도·특이도의 공개 표준이 없어 문헌값이 아닌 설계 가정값으로 두었다([공정 설계 6절](docs/5-spec/01-process.md)). 원본은 `data/generated/v2/likelihood.csv`다.

| 시나리오 | `T01` | `T02` | `T03` | `T04` | `T05` |
|---|---:|---:|---:|---:|---:|
| `C00` 정상 | `3%` | `3%` | `2%` | `3%` | `2%` |
| `C01` 히터 외곽 온도 | **`95%`** | `5%` | `3%` | `5%` | `2%` |
| `C02` 외곽 가스 유량 | `4%` | **`90%`** | `15%` | `10%` | `3%` |
| `C03` 샤워헤드 막힘 | `3%` | `12%` | **`92%`** | `8%` | `2%` |
| `C04` 압력/APC | `5%` | `8%` | `5%` | **`95%`** | `3%` |
| `C05` 계측기 편향 | `3%` | `3%` | `2%` | `2%` | **`98%`** |
| `M01` (`C03+C04`) | `7.85%` | `19.04%` | **`92.40%`** | **`95.40%`** | `4.94%` |
| `M02` (`C01+C02`) | **`95.20%`** | **`90.50%`** | `17.55%` | `14.50%` | `4.94%` |
| `M03` (`C01+C05`) | **`95.15%`** | `7.85%` | `4.94%` | `6.90%` | **`98.04%`** |

복합 행은 Noisy-OR로 계산한 값이다. 예를 들어 `M02`의 `T01`은 $1 - (1 - 0.95)(1 - 0.04) = 0.952$다.

</details>

<details>
<summary>가정과 적용 한계</summary>

- **조건부 독립**: 실제 원인이 주어지면 서로 다른 검사 결과는 독립이라고 가정한다. 같은 검사를 다시 고르지 못하게 해 중복 갱신을 막는다.
- **한 단계 앞만 보는 추천**: 다음 검사 하나의 점수만 비교하므로 전체 순서의 최적을 보장하지 않는다. 최종 `test`에서 Exact DP와의 평균 비용 차이는 `0.81%`였고, 5.5처럼 개별 사례에서는 다른 전략보다 비용이 더 들 수 있다.
- **우도표 의존**: 우도는 가정값이다. 민감도·특이도를 `+5%p / -5%p / -10%p` 바꾼 결과는 [07. 성능 검증](#validation)에 있다.
- **초기 확률 의존**: 초기 확률이 종료 기준 이상이면 검사 없이 끝나므로, 모델이 높은 확신으로 틀린 사례는 검사로 바로잡지 못한다.
- **합성 데이터**: 모든 수치는 합성 사례 기준이며 실제 장비 성능이나 비용 절감 실적이 아니다.

</details>

<details>
<summary>수식과 코드 대응</summary>

추천·갱신 로직은 [recommendation_engine.py](scripts/recommendation_engine.py)에 있다.

| 내용 | 함수 |
|---|---|
| 확률 범위와 합 검증 | `validate_prob_dict` |
| 엔트로피 $H(p)$ | `shannon_entropy_bits` |
| 기대 정보이득 $IG_j$, 예측 확률 $q_j(y)$ | `expected_information_gain` |
| 총비용 $C_j$ | `TestSpec.total_cost_krw10k` |
| 점수 계산과 순위 | `rank_candidate_tests` |
| 전략별 다음 검사 선택 | `select_next_test` |
| 베이즈 갱신, `HOLD`, 우도 0 처리 | `bayesian_update` |
| 종료 조건과 비용·시간 누적 | `simulate_case` |
| Exact DP (오프라인) | [evaluate_stage6_robustness.py](scripts/evaluate_stage6_robustness.py)의 `ExactDPSolver` |

</details>

---

<a id="screens"></a>

## 06. 웹 화면 및 백엔드 구현

FastAPI 백엔드([spec.md](docs/5-spec/spec.md), 17개 REST API + SQLite WAL, [Vercel 공개 데모](https://fabcheck-demo.vercel.app/) 지원)와 React + TypeScript 프론트엔드(랜딩페이지 + 워크스페이스 5화면 + 예시 웨이퍼 방문자 안내)를 구현·연동했다. 실제 사용 흐름 시연 캡처는 [FabCheck_서비스_시연_V2CASE00730.pdf](docs/6-present/FabCheck_서비스_시연_V2CASE00730.pdf)에서 확인할 수 있다.

| 화면 | 구현된 주요 기능 |
|---|---|
| **Landing (`/`)** | 3D 웨이퍼 표면 히어로, 동일 분포·상이 원인 비교, `V2CASE00730` 단계별 작동 체험 및 전략 비용 비교 |
| **Dashboard** | 전체 웨이퍼·불량률·평균 불균일도(`NU 기준 ≤ 3%`)·센서 결측률 요약, 챔버별 불량률, AI 예측 분포, 로트 추이, 분할 필터링, 예시 웨이퍼 방문자 안내 진입 |
| **Wafer Analysis** | 49점 웨이퍼맵, **RBF 보간 2D 연속 두께 분포도 및 3D 두께 표면**, 반경별 평균·방위각 편차 확인, 신규 웨이퍼 직접 추론 |
| **Troubleshooting** | 9-시나리오 초기 확률, `IG_j / C_j` 추천 순위, 결과(`NORMAL`/`ABNORMAL`/`HOLD`) 입력 및 사전 프리뷰(`preview-step`), 베이즈 갱신·세션 저장(공개 데모에서는 브라우저 `localStorage` 최근 50건)·CSV/Markdown 내보내기 |
| **Performance** | `val` 360건 4대 전략(A~D) **자동 계산 및 결론 요약**(추가 검사 대상 비용·전체 상세 수치), 정지 손실 단가(`r`) 민감도 차트 |
| **Settings** | 검사 직접비·소요시간·정지시간, 정지 손실 단가(`r`), 종료 신뢰도(`θ`), 예산/시간 상한 설정 및 영속화 (공개 데모 모드에서는 읽기 전용) |

### 6.1 주요 실행 화면

> 아래 캡처는 로컬 실행 및 [공개 데모](https://fabcheck-demo.vercel.app/) 화면이다(`v2.1` 합성 데이터, `V2CASE00730` 및 `val` 360건 기준). **Landing (`/`)** 화면은 문서 최상단 대표 배너에 배치했다.

![FabCheck Troubleshooting 실행 화면 — V2CASE00730 1단계 검사 후 베이즈 갱신 및 T02 추천](docs/4-ui/screenshots/troubleshooting.png)

<details>
<summary>나머지 실행 화면 더 보기 (Wafer 2D/3D · Dashboard · Performance · Settings)</summary>

| Wafer Analysis — 2D RBF 분포도 (`V2CASE00730`) | Wafer Analysis — 3D 두께 표면 (`V2CASE00730`) |
|---|---|
| ![FabCheck Wafer Analysis 2D 실행 화면](docs/4-ui/screenshots/wafer-analysis-2d.png) | ![FabCheck Wafer Analysis 3D 실행 화면](docs/4-ui/screenshots/wafer-analysis-3d.png) |

**Dashboard (`/dashboard`) — 전체 1,800장 요약 · 챔버별 불량률 · 로트 추이**

![FabCheck Dashboard 실행 화면](docs/4-ui/screenshots/dashboard.png)

**Performance (`/performance`) — `val` 360건 4대 전략 비교 및 정지 손실 단가(`r`) 민감도**

![FabCheck Performance 실행 화면](docs/4-ui/screenshots/performance.png)

**Settings (`/settings`) — 검사 단가·정지시간 및 진단 종료 기준 (공개 데모 읽기 전용)**

![FabCheck Settings 실행 화면](docs/4-ui/screenshots/settings.png)

</details>

---

<a id="validation"></a>

## 07. 성능 검증 및 강건성 결과

### 7.1 v2.1 최종 공식 `test`(360건 × 3회 = 1,080 runs, 단 1회 실행)

모든 설계·모델·하네스 검증을 마친 뒤 `origin/main`(`bdf63b6`) 상태에서 잠겨 있던 `test` 360건을 **단 1회** 평가했다([전체 성적표](docs/5-spec/final-test-report.md)). 결과 확인 후 사후 튜닝은 일절 수행하지 않았다.

| 전략 | 평균 총비용 (직접비 / 정지손실) | 평균 검사 | 전체 정확도 | 진단완료·정답률 | 미해결률 | 추가검사대상(93회) 정확도 | FabCheck 대비 |
|---|---:|---:|---:|---:|---:|---:|---|
| **0 · AI Only (무검사)** | `0.00만 원` | `0.00회` | `95.56%` | `90.00%` | `8.61%` | `64.52%` | 무검사 기준선 |
| **A · 무작위** | `30.12만 원` (`16.44 / 13.69`) | `0.28회` | `98.24%` | `96.48%` | `2.04%` | `95.70%` | D가 **`38.93%`** 절감 |
| **B · 최저 비용** | `22.66만 원` (`12.40 / 10.26`) | `0.33회` | `98.24%` | `96.39%` | `2.13%` | `95.70%` | D가 **`18.84%`** 절감 |
| **C · 최대 정보이득** | `20.13만 원` (`10.85 / 9.28`) | `0.17회` | `98.24%` | `96.76%` | `1.76%` | `95.70%` | D가 `8.65%` 절감 |
| **D · FabCheck (공식)** | **`18.39만 원`** (`9.98 / 8.42`) | `0.18회` | **`98.24%`** | **`96.67%`** | `1.85%` | **`95.70%`** | 기준(D) |
| **E · Exact DP (오프라인)** | `18.25만 원` | `0.17회` | `98.24%` | `96.67%` | `1.85%` | `95.70%` | 추가 절감 `0.81%` (85/93 동일) |

- **사전 등록 3대 기준 판정 (`2 PASS / 1 FAIL`)** *(아래 목표치는 외부 문헌 기준이 아닌 실험 전 팀 내부 설정 합격선)*:
  - 최대 IG(C) 대비 정확도 저하폭 `≤ 1.0%p` → **`+0.00%p` (PASS)**
  - 무작위(A) 대비 비용 절감률 `≥ 30.0%` → **`38.93%` (PASS, 95% CI `+5.50~+18.21만 원`)**
  - 최대 IG(C) 대비 비용 절감률 `≥ 10.0%` → **`8.65%` (FAIL, `1.35%p` 미달)** — `V2CASE00271`(`+310만 원`, 저비용 선확인 중 `T05:HOLD` 중첩) 등 단일 극단 사례 영향. 단, `r ∈ [0.5, 5.0]`·`θ ∈ [0.85, 0.95]` 전 구간에서 순위 역전은 `0건`이었으며, 최저비용(B) 대비 검사 발생 93회 중 패배는 `0.0%`였다.
- **확률 보정 일반화**: `Top-label ECE` `val 0.0149 -> test 0.0162`, `Classwise ECE` `0.0062 -> 0.0084`. 오답 `19 runs` 중 `15 runs`(고유 5건)가 초기 AI 고확신 즉시 종료 오답으로 확인되었다.

### 7.2 강건성 · 하네스 · 확장 실험 · 공개 문헌 비교 요약

| 검증 영역 | 핵심 결과 | 상세 문서 |
|---|---|---|
| **고결측 스트레스 (`test`)** | `30%/50%`(20시드) 정확도 `97.17% / 95.69%`; **`100%` 센서 결측(웨이퍼맵 단독)에서도 `69.44% -> 93.33%` (`+23.89%p`) 복원** | [final-test-report.md](docs/5-spec/final-test-report.md) |
| **우도 오차 민감도 (`test`)** | 민감도·특이도 `+5%p / -5%p / -10%p` 교란(클리핑 `[0.01, 0.99]` + Noisy-OR 재계산) 전 구간 우도=0 에러 `0건`, 정확도 `98.24~98.33%` 유지 | [final-test-report.md](docs/5-spec/final-test-report.md) |
| **자동 평가 하네스 & 개선 루프** | `val` 전용 채점(`test` 3중 차단), 의도적 나쁜 로직 3종 100% 자동 탈락; 가설 H1·H2 회귀 감지 후 원복 및 2연속 미개선 조기 중단 | [run-log.md](logs/run-log.md) |
| **새 데이터 게이트 & v2.2 3,000건 확장** | 신규 합성 `+1,200건`(`seed=20260501`, `v2.1 test` 미재사용) 게이트 `ACCEPTED` → `train 1,980건` 확장 시 하네스 `REJECTED`(`C05/M01` 회귀) → 독립 Holdout 300건에서도 v2.1 우세 확인(표본 포화 및 하네스 방어 입증) | [v22-data-expansion-report.md](docs/5-spec/v22-data-expansion-report.md) |
| **실제 공개 논문 8편 비교** | 일치 3건(샤워헤드 불화물층·압력 `1.3–2.2 Torr`·광학 SE 외곽 편향), **불일치·오진 2건**(RF 정재파·음의 온도 민감도, 공식 모델 직접 프로브 확인), 부분 일치 1건, 비교 불가 2건(배치 LPCVD·대면적 열처짐). 합성 수치와 미합산 | [public-literature-comparison.md](docs/5-spec/public-literature-comparison.md) |

---

<a id="roles"></a>

## 08. 역할 분담

| 담당 | 주 업무 | 주요 산출물 |
|---|---|---|
| 공정·데이터·AI·검증 | 문헌 조사(`R0~R6`), v2 합성 파이프라인, 9-시나리오 모델, `IG_j / C_j` 추천 엔진, FastAPI 백엔드, 6단계 벤치마크·강건성·하네스·문헌 비교 | `scripts/`, `backend/`, `tests/`, `docs/5-spec/` |
| UI·프론트엔드 통합 | React 랜딩페이지·워크스페이스 5화면·방문자 안내 구현, 2D RBF·3D 웨이퍼 표면, 공개 데모·Vercel 배포 설정, UI 검증 | `frontend/`, `backend/demo.py`, `backend/routers/sessions.py`, `vercel.json` |
| 공통 | `AGENTS.md` 기반 GitHub Flow 리뷰·병합, 최종 `test` 동결 검증 및 발표 | `docs/6-present/`, `README.md`, `logs/run-log.md` |

---

<a id="status"></a>

## 09. 진행 현황

- [x] 초기 합성 데이터(v1 10,000장 / 1,440건) 및 HTML 시제품 구축
- [x] 문헌·장비 사양서(`R0~R5`) 및 비용·우도 가정(`R6`) 기반 공정·원인·검사 설계 확정 ([01-process.md](docs/5-spec/01-process.md))
- [x] 현실화 v2.1 합성 데이터(`1,800건`, 단일 6종 + 복합 3쌍, 15% 결측, `HOLD 3%`) 구축
- [x] 9-시나리오 직접 분류·확률 보정 모델 및 `IG_j / C_j` 추천·베이즈 갱신 엔진 구현
- [x] FastAPI 백엔드(17개 API + SQLite WAL + 공개 데모 모드) 및 React 프론트엔드(랜딩 + 5화면 · 2D/3D 웨이퍼 · 방문자 안내 · Performance 자동 분석) 통합
- [x] 6단계 심층 벤치마크 · 20-시드 고결측/우도 오차 강건성 · Exact DP 오프라인 비교 구현
- [x] 자동 평가 하네스 · 새 데이터 검증/격리 게이트 · 개선 반복 루프 · 공개 논문 8편 비교 완료
- [x] v2.1 최종 공식 `test`(360건) 단 1회 평가 마감 및 v2.2 `+1,200건`(총 3,000건) 확장 검증 완료
- [x] Vercel 공개 데모 배포([fabcheck-demo.vercel.app](https://fabcheck-demo.vercel.app/)) 및 브라우저 로컬 세션 저장 구현

---

<a id="start"></a>

## 10. 자료와 실행 방법

| 위치 | 주요 자료 |
|---|---|
| `docs/5-spec/` | [공정 설계](docs/5-spec/01-process.md) · [v2 시나리오 명세](docs/5-spec/FabCheck_v2_통합_시나리오_명세서.md) · [API 명세](docs/5-spec/spec.md) · [최종 `test` 성적표](docs/5-spec/final-test-report.md) · [v2.2 3,000건 확장 리포트](docs/5-spec/v22-data-expansion-report.md) · [공개 문헌 비교](docs/5-spec/public-literature-comparison.md) · [기준선 JSON](docs/5-spec/baseline_val_metrics.json) · [진행 프롬프트](docs/5-spec/prompts.md) |
| `docs/6-present/` | [서비스 시연 발표 PDF (`V2CASE00730`)](docs/6-present/FabCheck_서비스_시연_V2CASE00730.pdf) |
| `logs/` | [하네스 개선 반복 및 실패 기록](logs/run-log.md) |
| `scripts/` | [v2 데이터 생성](scripts/generate_fabcheck_data_v2.py) · [9-시나리오 모델 학습](scripts/train_nine_scenario_model_v2.py) · [검사 추천 엔진](scripts/recommendation_engine.py) · [6단계 벤치마크](scripts/evaluate_stage6_benchmark.py) · [강건성·Exact DP 검증](scripts/evaluate_stage6_robustness.py) · [평가 하네스](scripts/eval_harness.py) · [새 데이터 검증 게이트](scripts/ingest_new_data.py) · [개선 반복 루프](scripts/run_improvement_loop.py) · [v2.2 확장 실험](scripts/evaluate_v22_data_expansion.py) |
| `backend/` · `frontend/` | [백엔드 가이드](backend/README.md) · [프론트엔드 가이드](frontend/README.md) |
| `prototype/` · `data/` | [초기 HTML 시제품](prototype/FabCheck.html) · [기획안 모아보기](prototype/FabCheck_기획안.html) · [변수와 판정 기준](data/README.md) · [샘플 200장](data/sample/wafers.csv) |

### 10.1 v2 파이프라인 재현 및 전체 테스트 (Python 65개 · Frontend 26개)

> Windows(PowerShell) 환경에서는 아래 `python3` 대신 `python`을 사용한다.

```sh
# 0) Python 의존성 설치 (Python 3.13 검증, 가상환경 권장)
pip install -r requirements.txt

# 1) v2 합성 데이터 생성 및 9-시나리오 모델 학습 (data/generated/v2/ 로컬 생성)
python3 scripts/generate_fabcheck_data_v2.py
python3 scripts/train_nine_scenario_model_v2.py

# 2) 전체 자동 단위·통합 테스트 (Python 65/65, Frontend 26/26 통과)
python3 -m unittest discover -s tests -v
npm --prefix frontend test

# 3) val 기준 평가 하네스 및 의도적 나쁜 로직 탈락 검증 (test 접근 자동 차단)
python3 scripts/eval_harness.py
python3 scripts/eval_harness.py --run-bad-logic-demo

# 4) 6단계 벤치마크 및 강건성·Exact DP 검증 (기본값: val 드라이런)
python3 scripts/evaluate_stage6_benchmark.py --split val
python3 scripts/evaluate_stage6_robustness.py --split val --n-missing-seeds 20
```

### 10.2 웹 서비스 실행 (공개 데모 · 로컬 실행)

설치 없이 바로 체험하려면 [공개 데모(fabcheck-demo.vercel.app)](https://fabcheck-demo.vercel.app/)를 이용할 수 있다. 로컬 실행 시 기본 SQLite를 사용하므로 별도 환경변수 없이 바로 기동할 수 있으며, 외부 키나 DB 주소(`DATABASE_URL`)가 필요한 경우 [.env.example](.env.example)을 `.env.local`로 복사해 직접 입력한다(`.env.local`은 `.gitignore` 대상).

```sh
# 백엔드 실행 (http://127.0.0.1:8000, Swagger: /docs)
uvicorn backend.main:app --host 127.0.0.1 --port 8000

# 프론트엔드 실행 (별도 터미널, http://127.0.0.1:5173)
cd frontend && npm install && npm run dev
```

<details>
<summary>초기 HTML 시제품 및 v1 실습 데이터 다시 만들기</summary>

저장소 최상위 폴더에서 Python 3로 실행한다. 아래 명령은 초기 기획안 DOCX와 화면 템플릿을 읽어 `prototype/` HTML 두 파일을 재생성하거나, v1 실습 데이터(`data/generated/`)를 생성한다.

```sh
python3 -B scripts/build.py
python3 -B scripts/extract.py
python3 scripts/gen.py
```

</details>
