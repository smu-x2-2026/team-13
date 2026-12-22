# 13조 · 조 이름

> 상명대 청년취업사관학교 X2 「프롬프트엔지니어링」 조별 프로젝트 저장소
> 첫 수업 날 이 README의 빈칸부터 채우세요.



# 기획서 링크

[https://daboyeo.oqoq.ai/v/k69bpAmd](https://daboyeo.oqoq.ai/v/k69bpAmd)



## 한 줄 소개

\_\_\_(누구)의 \_\_\_ 문제를 \_\_\_로 푼다

## 조원과 역할

| GitHub 아이디 | 역할    | 맡은 기능 |
| ---------- | ----- | ----- |
|            | 팀장·기획 |       |
|            | 기획    |       |
|            | UI    |       |
|            | 로직    |       |
|            | 로직    |       |

> 실명·연락처는 적지 않습니다(GitHub 아이디만).

## 링크

- 첫 화면(Day1, AI 앱 빌더):
- 배포 URL:
- 공유 시트 조 탭:

## 문서 (날마다 여기에 올립니다)

| 단계         | 폴더                | 올릴 것                                | 올리는 날       |
| ---------- | ----------------- | ----------------------------------- | ----------- |
| 기획         | `docs/1-plan/`    | 프로젝트 카드, 시장조사 비교표, 문제 정의서           | Day1        |
| 요구사항       | `docs/2-prd/`     | PRD, 제품 컨텍스트 문서                     | Day2        |
| UX (UI 담당) | `docs/3-ux/`      | 사용자 흐름, 화면 목록, 와이어프레임               | Day2        |
| UI (UI 담당) | `docs/4-ui/`      | 레퍼런스 보드, 디자인 원칙, 시안 이미지             | Day2        |
| 설계         | `docs/5-spec/`    | 기술 선택 기록, spec, plan, tasks(기능별 담당) | Day3        |
| 발표         | `docs/6-present/` | 중간점검·최종점검 슬라이드 PDF                  | Day2 · Day5 |
| 실행 기록      | `logs/`           | 에이전트 실행 기록, 실패→수정 사례                | Day4\~      |

### 올리는 방법

- **웹에서(코딩 몰라도 됨):** 폴더 열기 → `Add file` → `Upload files` 또는 `Create new file` → 아래 `Commit changes`
- **터미널에서:** `git add docs/ && git commit -m "docs: 문제 정의서" && git push`
- Google Docs·Slides로 만든 문서는 PDF나 Markdown으로 내려받아 올립니다.

## 규칙

- API 키, 비밀번호는 절대 올리지 않습니다. `.env`에만 쓰고, `.env`는 `.gitignore`에 들어 있습니다.
- 기능 하나 = 브랜치 하나 = PR 하나. `main`에 바로 올리지 않고 PR로 합칩니다(Day4부터).

## FabCheck 시제품

- 저장소를 내려받고 [FabCheck.html](prototype/FabCheck.html)을 브라우저로 열면 점검 순서와 비용을 비교할 수 있습니다. 화면은 자체 예시로 작동하며 CSV를 자동으로 불러오지 않습니다.
- [기획안 HTML](prototype/FabCheck_기획안.html) · [요약 원본](docs/1-plan/FabCheck_요약기획안.docx) · [상세 원본](docs/1-plan/FabCheck_상세기획안.docx)
- [CVD 합성 데이터 설명](data/README.md) · [샘플 CSV](data/sample/) · [전체 데이터 ZIP](data/CVD.zip)

### HTML 다시 만들기

저장소 최상위 폴더에서 Python 3로 아래 명령을 순서대로 실행합니다. 기획안 두 문서와 화면 템플릿을 읽어 기존 HTML 두 파일을 덮어씁니다. 화면 수정은 `scripts/page.txt`에서 합니다. 문서의 표나 문단 순서를 바꾸면 `scripts/build.py`의 참조 위치도 확인하세요.

```sh
python -B scripts/build.py
python -B scripts/extract.py
```

