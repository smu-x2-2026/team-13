<div align="center">

# ◉ FabCheck

**CVD 박막 두께 불균일의 원인을 좁히고 비용 대비 정보이득으로 다음 검사를 추천하는 시스템**

![팀](https://img.shields.io/badge/X2-Team_13-594BEA) ![공정](https://img.shields.io/badge/CVD-SiO2-116C76) ![데이터](https://img.shields.io/badge/Data-Synthetic_v2.1-43546A) ![단계](https://img.shields.io/badge/Stage-v2.1_Verified-1F7A54) ![테스트](https://img.shields.io/badge/Tests-63_Passing-2B6CB0)

상명대 청년취업사관학교 X2 · 프롬프트엔지니어링 13조 · B안

[최종 `test` 성적표](docs/5-spec/final-test-report.md) · [공개 문헌 비교](docs/5-spec/public-literature-comparison.md) · [시연 PDF](docs/6-present/FabCheck_서비스_시연_V2CASE00730.pdf) · [데이터 설명](data/README.md) · [협업 가이드](CONTRIBUTING.md)

</div>

> **v2.1 최종 공식 `test`(360건, 1회 실행) 요약**
> 9개 공식 시나리오(단일 6종 `C00`~`C05` + 복합 3쌍 `M01`~`M03`)에서 초기 AI(`95.56%`)에 비용 대비 정보이득(`IG_j / C_j`) 기반 순차 검사를 결합해 **최종 정확도 `98.24%`**(추가 검사 대상 `64.52% -> 95.70%`, `+31.18%p`), **무작위 대비 `38.93%` · 최저비용 대비 `18.84%` 비용 절감**(평균 `18.39만 원`)을 달성했다. 단, `vs 최대IG` 절감률은 `8.65%`로 사전 목표(`10%`) 대비 `1.35%p` 미달했으며, 모든 결과는 교육용 합성 데이터 기반이다.

**목차**
[01 소개](#intro) · [02 작동 원리](#flow) · [03 로드맵](#roadmap) · [04 시스템 구조](#architecture) · [05 알고리즘](#algorithm)
[06 화면과 API](#screens) · [07 검증 결과](#validation) · [08 역할](#roles) · [09 진행 현황](#status) · [10 자료와 실행](#start)

<a id="intro"></a>

## 01. 프로젝트 소개

공정 엔지니어가 SiO₂ 증착 후 웨이퍼 가장자리에서 얇은 막을 발견했다고 가정하자. 히터와 가스 공급 계통 모두 의심되는데, 두 검사의 소요 시간과 장비 정지 비용이 다르다. 원인 후보를 가능성 순으로 나열해도 **어느 검사를 먼저 해야 하는가**라는 질문은 남는다.

FabCheck는 검사 전 관측값(공정 기록 + 49점 웨이퍼맵)으로 9개 공식 시나리오의 초기 확률을 추정하고, 각 추가 검사가 불확실성을 얼마나 줄이는지(기대 정보이득)와 직접비·장비 정지 손실을 함께 고려해 다음 검사를 추천한다.

| 구분 | 검증 완료된 구현 범위 |
|---|---|
| 공정·시나리오 설계 | 300 mm 매엽식 PECVD `SiH₄ + N₂O` 기반 문헌·장비 사양서(`R0~R5`) 반영, 단일 6종(`C00`~`C05`) + 복합 3쌍(`M01`~`M03`) 확정 ([01-process.md](docs/5-spec/01-process.md)) |
| 합성 데이터 (v2.1) | 1,800건(독립 `run_group_id` 300개, `train 1,080 / val 360 / test 360`), 센서 15% 결측·드리프트·`HOLD 3%` 반영 ([v2 명세서](docs/5-spec/FabCheck_v2_통합_시나리오_명세서.md)) |
| AI 초기 확률 모델 | 68피처(32 관측·결측 + 36 물리 교호작용) L2 다항 로지스틱 회귀 + `val` Temperature Scaling(`T=0.25`), 9개 확률 합 `= 1.0` |
| 검사 추천·베이즈 엔진 | `IG_j / C_j` 순차 추천, Noisy-OR 복합 우도표, 직접비·정지손실 분리, `HOLD` 확률 유지 및 비용 누적, `q_j(y)=0` 모순 차단 |
| 웹 서비스 통합 | FastAPI(17개 REST API + SQLite WAL 영속 계층) + React/TypeScript 5화면(RBF 보간 웨이퍼 분포도 포함) |
| 품질·검증 체계 | 자동 평가 하네스(`val` 전용, `test` 하드 차단), 새 데이터 검증·격리 게이트, 개선 반복 루프, 공개 논문 8편 대조, 자동 테스트 **63/63 통과** |

> **적용 한계**: 본 시스템은 문헌·장비 사양서(`R0~R5`) 범위를 반영해 생성한 **교육용 합성 데이터**로 개발·검증했다. 실제 반도체 양산 장비의 진단 성능이나 비용 절감 실적으로 해석할 수 없으며, RF 정재파·음의 온도 민감도 등 모델 범위 밖 원인의 한계는 [공개 문헌 비교](docs/5-spec/public-literature-comparison.md)에 별도 기록했다.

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

<a id="roadmap"></a>

## 03. 개발 로드맵

6단계 개발과 추가 로직 검증(강건성·하네스·새 데이터 게이트·공개 문헌 비교·최종 `test` 1회 평가)을 모두 완료했다. 세부 이력은 [진행 현황](#status)에서 확인한다.

| 단계 | 주요 산출물 | 비중 | 상태 |
|---|---|---:|---|
| ① 공정 및 불량 시나리오 설계 | [01-process.md](docs/5-spec/01-process.md) (문헌 `R0~R6`, 5원인·5검사 설계) | 15% | 완료 |
| ② 데이터 구축 및 전처리 | [generate_fabcheck_data_v2.py](scripts/generate_fabcheck_data_v2.py) (`1,800건`, 누수 차단 분할) | 25% | 완료 |
| ③ AI 불량 원인 분석 | [train_nine_scenario_model_v2.py](scripts/train_nine_scenario_model_v2.py) (9-시나리오 보정 모델) | 15% | 완료 |
| ④ 추가 검사 비용 최적화 | [recommendation_engine.py](scripts/recommendation_engine.py) (`IG_j / C_j` 추천·베이즈 갱신) | 20% | 완료 |
| ⑤ 웹 프로그램 구현 및 통합 | `backend/` (FastAPI 17 API) · `frontend/` (React 5화면 + RBF 웨이퍼맵) | 15% | 완료 |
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
- **⑤ 웹 통합**: FastAPI 3계층(17개 REST API, SQLite WAL 세션 영속화, `test` 분할 API 잠금) + React 5화면(실시간 시뮬레이션, 세션 프리뷰, RBF 웨이퍼 분포도).
- **⑥ 심층 검증**: 6단계 벤치마크 + 20-시드 고결측/우도 오차 강건성 + Exact DP 오프라인 비교 + 자동 평가 하네스 + 새 데이터 검증·격리 게이트 + 개선 반복 루프 + 공개 논문 8편 대조 + 최종 `test` 360건 1회 공식 평가 마감.

</details>

<a id="architecture"></a>

## 04. 시스템 구조

![FabCheck AI 시스템 및 알고리즘 흐름도 (요약본)](docs/5-spec/images/fabcheck_system_flow_simple.png)

<details>
<summary>상세 알고리즘 순서도 보기 (26개 연산 노드 · 6개 분기 게이트 · 클릭 시 원본 확대)</summary>

![FabCheck AI 상세 알고리즘 순서도](docs/5-spec/images/fabcheck_system_flow_detailed.png)

</details>

원인 정답은 학습과 평가에만 사용한다. 시뮬레이터가 미리 생성한 잠재 검사 결과(`test_outcomes.csv`)는 해당 검사를 선택한 뒤에만 분석 엔진에 전달한다.

<a id="algorithm"></a>

## 05. 핵심 알고리즘

공식 9개 시나리오($\mathcal{S} = \{\mathrm{C00}, \mathrm{C01}, \dots, \mathrm{C05}, \mathrm{M01}, \mathrm{M02}, \mathrm{M03}\}$)에 대해 현재 확률을 $p_i$, 검사 $j$에서 시나리오 $i$일 때 결과 $y \in \{\mathrm{NORMAL}, \mathrm{ABNORMAL}\}$가 나올 우도를 $L_{ij}(y)$로 둔다. 복합 시나리오 $(A, B)$의 이상 우도는 Noisy-OR 식 $L_{(A,B),j}(\mathrm{ABNORMAL}) = 1 - (1 - L_{A,j})(1 - L_{B,j})$로 결합한다.

**검사 후 확률 (베이즈 갱신)** — 결과의 예측 확률 $q_j(y)$와 결과를 관찰한 뒤의 사후 확률은 다음과 같다.

$$
q_j(y)=\sum_{i \in \mathcal{S}} p_i L_{ij}(y), \qquad
p_i^{(j,y)}=\frac{p_i L_{ij}(y)}{q_j(y)}
$$

모든 후보에서 관찰 확률이 0이면(`LIKELIHOOD_ZERO_ERROR`) 자동 갱신을 중단한다. `HOLD` 시에는 원인 확률을 유지하고 실제 소요 비용·시간만 기록한 뒤 잔여 후보에서 제외한다.

**기대 정보이득과 HOLD 정합성** — 검사 전후 예상 불확실성 감소를 비트(bit)로 계산한다.

$$
H(p)=-\sum_{i:p_i>0}p_i\log_2 p_i,\qquad
IG_j^{\mathrm{readable}}=H(p)-\sum_{y:q_j(y)>0}q_j(y)H(p^{(j,y)})
$$

원인 시나리오와 독립인 균일 `HOLD` 확률 $h = 0.03$을 반영하면 $IG_j^{\mathrm{actual}} = (1 - h) IG_j^{\mathrm{readable}} = 0.97 \cdot IG_j^{\mathrm{readable}}$이며, 모든 검사에 동일한 양수 상수가 곱해지므로 Greedy 추천 순위·비용·정확도는 100% 불변이다(`360/360건` 일치 검증 완료).

**검사 추천** — 직접비 $F_j$ (만 원), 분당 정지 손실 $r$ (만 원/분, 기본 `1.0`), 실제 장비 정지 시간 $t_j$ (분)을 사용한다.

$$
C_j=F_j+r t_j,\qquad j^*=\arg\max_{j:C_j>0}\frac{IG_j}{C_j}
$$

**확정 종료 조건** — 최고 원인 확률이 $\theta = 0.90$ 이상이면 진단 완료(`CONFIDENCE_REACHED`), 도달 전에 최대 검사 수(`5회`)·예산·시간 한도를 소진하거나 남은 검사가 없으면 미해결(`UNRESOLVED`)로 기록하고 모든 비용·시간 집계에 포함한다.

<a id="screens"></a>

## 06. 웹 화면 및 백엔드 구현

FastAPI 백엔드([spec.md](docs/5-spec/spec.md), 17개 REST API + SQLite WAL)와 React + TypeScript 프론트엔드 5개 화면을 구현·연동했다. 실제 사용 흐름 시연 캡처는 [FabCheck_서비스_시연_V2CASE00730.pdf](docs/6-present/FabCheck_서비스_시연_V2CASE00730.pdf)에서 확인할 수 있다.

| 화면 | 구현된 주요 기능 |
|---|---|
| **Dashboard** | 챔버·로트별 불량 추이, 규격(평균 `97~103 nm`, `NU ≤ 3%`) 이탈 요약, 필터링 |
| **Wafer Analysis** | 49점 웨이퍼맵 및 **RBF 보간 연속 두께 분포도**, 반경별 평균·방위각 편차 확인 |
| **Troubleshooting** | 9-시나리오 초기 확률, `IG_j / C_j` 추천 순위, 결과(`NORMAL`/`ABNORMAL`/`HOLD`) 입력 및 사전 프리뷰(`preview-step`), 베이즈 갱신·세션 저장·CSV 내보내기 |
| **Performance** | 동일 사례 기반 4대 전략(A~D) 비용·시간·정확도 비교, 분당 정지 손실(`r`)·신뢰도(`θ`) 민감도 차트 |
| **Settings** | 검사 직접비·소요시간·정지시간, 정지 손실 단가(`r`), 종료 신뢰도(`θ`), 예산/시간 상한 설정 및 영속화 |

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

- **사전 등록 3대 기준 판정 (`2 PASS / 1 FAIL`)**:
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

<a id="roles"></a>

## 08. 역할 분담

| 담당 | 주 업무 | 주요 산출물 |
|---|---|---|
| 공정·데이터·AI·검증 | 문헌 조사(`R0~R6`), v2 합성 파이프라인, 9-시나리오 모델, `IG_j / C_j` 추천 엔진, FastAPI 백엔드, 6단계 벤치마크·강건성·하네스·문헌 비교 | `scripts/`, `backend/`, `tests/`, `docs/5-spec/` |
| UI·프론트엔드 통합 | React 5화면 구현, 세션 프리뷰 워크플로우, RBF 보간 웨이퍼 분포도, UI 검증 | `frontend/`, `backend/routers/sessions.py` |
| 공통 | `AGENTS.md` 기반 GitHub Flow 리뷰·병합, 최종 `test` 동결 검증 및 발표 | `docs/6-present/`, `README.md`, `logs/run-log.md` |

<a id="status"></a>

## 09. 진행 현황

- [x] 초기 합성 데이터(v1 10,000장 / 1,440건) 및 HTML 시제품 구축
- [x] 문헌·장비 사양서(`R0~R6`) 기반 공정·원인·검사 설계 확정 ([01-process.md](docs/5-spec/01-process.md))
- [x] 현실화 v2.1 합성 데이터(`1,800건`, 단일 6종 + 복합 3쌍, 15% 결측, `HOLD 3%`) 구축
- [x] 9-시나리오 직접 분류·확률 보정 모델 및 `IG_j / C_j` 추천·베이즈 갱신 엔진 구현
- [x] FastAPI 백엔드(17개 API + SQLite WAL) 및 React 프론트엔드 5화면(RBF 웨이퍼맵 포함) 통합
- [x] 6단계 심층 벤치마크 · 20-시드 고결측/우도 오차 강건성 · Exact DP 오프라인 비교 구현
- [x] 자동 평가 하네스 · 새 데이터 검증/격리 게이트 · 개선 반복 루프 · 공개 논문 8편 비교 완료
- [x] v2.1 최종 공식 `test`(360건) 단 1회 평가 마감 및 v2.2 `+1,200건`(총 3,000건) 확장 검증 완료
- [ ] (선택 · 클라우드 상시 배포 시) `backend/db.py` PostgreSQL(`DATABASE_URL`) 연결

<a id="start"></a>

## 10. 자료와 실행 방법

| 위치 | 주요 자료 |
|---|---|
| `docs/5-spec/` | [공정 설계](docs/5-spec/01-process.md) · [v2 시나리오 명세](docs/5-spec/FabCheck_v2_통합_시나리오_명세서.md) · [API 명세](docs/5-spec/spec.md) · [최종 `test` 성적표](docs/5-spec/final-test-report.md) · [v2.2 3,000건 확장 리포트](docs/5-spec/v22-data-expansion-report.md) · [공개 문헌 비교](docs/5-spec/public-literature-comparison.md) · [기준선 JSON](docs/5-spec/baseline_val_metrics.json) · [진행 프롬프트](docs/5-spec/prompts.md) |
| `docs/6-present/` | [서비스 시연 발표 PDF (`V2CASE00730`)](docs/6-present/FabCheck_서비스_시연_V2CASE00730.pdf) |
| `logs/` | [하네스 개선 반복 및 실패 기록](logs/run-log.md) |
| `scripts/` | [v2 데이터 생성](scripts/generate_fabcheck_data_v2.py) · [9-시나리오 모델 학습](scripts/train_nine_scenario_model_v2.py) · [검사 추천 엔진](scripts/recommendation_engine.py) · [6단계 벤치마크](scripts/evaluate_stage6_benchmark.py) · [강건성·Exact DP 검증](scripts/evaluate_stage6_robustness.py) · [평가 하네스](scripts/eval_harness.py) · [새 데이터 검증 게이트](scripts/ingest_new_data.py) · [개선 반복 루프](scripts/run_improvement_loop.py) · [v2.2 확장 실험](scripts/evaluate_v22_data_expansion.py) |
| `backend/` · `frontend/` | [백엔드 가이드](backend/README.md) · React + Vite 프론트엔드(`frontend/`) |
| `prototype/` · `data/` | [초기 HTML 시제품](prototype/FabCheck.html) · [기획안 모아보기](prototype/FabCheck_기획안.html) · [변수와 판정 기준](data/README.md) · [샘플 200장](data/sample/wafers.csv) |

### 10.1 v2 파이프라인 재현 및 전체 테스트 (63개)

```sh
# 0) Python 의존성 설치 (Python 3.13 검증, 가상환경 권장)
pip install -r requirements.txt

# 1) v2 합성 데이터 생성 및 9-시나리오 모델 학습 (data/generated/v2/ 로컬 생성)
python3 scripts/generate_fabcheck_data_v2.py
python3 scripts/train_nine_scenario_model_v2.py

# 2) 전체 자동 단위·통합 테스트 (63/63 통과)
python3 -m unittest discover -s tests -v

# 3) val 기준 평가 하네스 및 의도적 나쁜 로직 탈락 검증 (test 접근 자동 차단)
python3 scripts/eval_harness.py
python3 scripts/eval_harness.py --run-bad-logic-demo

# 4) 6단계 벤치마크 및 강건성·Exact DP 검증 (기본값: val 드라이런)
python3 scripts/evaluate_stage6_benchmark.py --split val
python3 scripts/evaluate_stage6_robustness.py --split val --n-missing-seeds 20
```

### 10.2 웹 서비스 로컬 실행 (FastAPI + React)

로컬 실행 시 기본 SQLite를 사용하므로 별도 환경변수 없이 바로 기동할 수 있다. 외부 키나 DB 주소(`DATABASE_URL`)가 필요한 경우 [.env.example](.env.example)을 `.env.local`로 복사해 직접 입력한다(`.env.local`은 `.gitignore` 대상).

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
