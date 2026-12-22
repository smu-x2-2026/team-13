# FabCheck 팀 협업 가이드

[프로젝트 소개](README_FabCheck.md) · [AI 작업 지침](AGENTS.md) · [Issues](https://github.com/smu-x2-2026/team-13/issues) · [Pull requests](https://github.com/smu-x2-2026/team-13/pulls)

**Issue 하나 → 작업 브랜치 하나 → PR 하나 → 팀원 1명 이상 승인 → 병합 → 브랜치 정리**

별도 `develop` 없이 GitHub Flow를 사용합니다. `main`에는 검토가 끝난 변경만 병합합니다. 직접 수정·커밋·푸시와 강제 푸시는 금지합니다. GitHub에서 버튼이 활성화되어 있어도 리뷰가 끝날 때까지 기다립니다.

## 1. Issue에 작업 범위 남기기

1. 저장소의 **Issues → New issue**에서 작업 목적, 수정할 파일, 완료 기준을 적습니다.
2. **Assignees**에서 담당자를 지정합니다. 지정할 수 없으면 담당자의 GitHub 아이디를 본문에 적고 팀에 요청합니다.
3. 관련 Issue와 진행 중인 PR을 확인합니다. 같은 파일을 수정한다면 먼저 범위를 나눕니다.

예를 들어 ‘공정 설계에 T01 판정 근거 추가’라는 Issue는 `docs/5-spec/01-process.md`에 출처와 적용 한계를 기록하고 링크를 확인하면 완료됩니다.

## 2. 작업 브랜치 선택하기

저장소 최상위 폴더에서 실행합니다. GitHub Desktop을 사용한다면 상단 **Current branch**에서도 현재 브랜치를 확인할 수 있습니다.

```sh
git status -sb
git branch --show-current
git remote -v
git fetch origin
git branch -avv
```

- 현재 브랜치가 해당 작업용이라면 그대로 사용하고 3단계로 갑니다.
- 다른 작업의 수정 파일이나 `??`로 표시된 새 파일이 있으면 전환을 멈추고 소유자와 보관 방법부터 확인합니다. 임의로 버리거나 덮어쓰지 않습니다.
- 원격에만 기존 작업 브랜치가 있다면 `git switch --track origin/docs/process-design`처럼 연결합니다. 로컬에도 있으면 `git switch docs/process-design`으로 이동합니다.

**새 작업**이고 작업 폴더가 깨끗할 때만 아래 예시를 실행합니다. `--ff-only`가 실패하면 강제로 맞추지 말고 팀에 확인합니다.

```sh
git switch main
git pull --ff-only origin main
git switch --no-track -c docs/process-design origin/main
git branch --show-current
```

| 종류 | 접두사 | 예시 |
|---|---|---|
| 신규 기능 | `feature/` | `feature/wafer-map` |
| 오류 수정 | `fix/` | `fix/cost-calculation` |
| 문서 | `docs/` | `docs/process-design` |
| 구조 개선 | `refactor/` | `refactor/analysis-engine` |
| 테스트 | `test/` | `test/bayesian-update` |

접두사 뒤에는 영문 소문자와 하이픈을 사용합니다. 아래 명령의 브랜치명·파일명·Issue 번호는 실제 작업에 맞게 바꿉니다.

## 3. 변경 확인, 커밋과 푸시

기능은 관련 테스트를 실행하고 문서는 링크와 표를 확인합니다. `git diff`에는 아직 추적하지 않는 파일이 표시되지 않으므로 `git status`도 함께 봅니다.

```sh
git status -sb
git diff --check
git add -- docs/5-spec/01-process.md
git diff --cached --stat
git diff --cached --check
git diff --cached
```

현재 브랜치가 작업 브랜치이고 커밋 목록에 의도한 파일만 있는지 확인합니다. 다른 파일까지 추가되었다면 커밋을 멈추고 담당자에게 확인합니다.

```sh
git commit -m "docs: T01 온도 검사 판정 근거 추가"
git push -u origin docs/process-design
```

처음 푸시한 뒤 같은 브랜치에서는 `git push`를 사용합니다. AI가 작업한 경우에도 팀원이 직접 검토하고 커밋·푸시합니다.

## 4. PR과 리뷰

1. **Pull requests → New pull request**에서 base는 `main`, compare는 작업 브랜치로 선택합니다.
2. [PR 양식](.github/pull_request_template.md)에 변경 목적·검사 결과·남은 한계를 적습니다. 화면 변경이 있으면 민감정보를 가린 스크린샷을 첨부합니다.
3. 본문에 `Closes #12`처럼 완료할 Issue를 연결합니다. 참고만 할 Issue는 `Refs #12`로 표시합니다.
4. **Reviewers**에서 작성자 외 팀원을 요청합니다. 리뷰어는 **Files changed**에서 범위·정확성·테스트·비밀값 노출을 확인하고 **Approve** 또는 **Request changes**를 선택합니다.
5. 수정 요청은 같은 브랜치에서 반영하고 다시 검토받습니다. 미해결 의견이 없고 최신 변경에 팀원 1명 이상이 승인하면 병합합니다.

## 5. 충돌이 생겼을 때

작업 브랜치에서 본인 변경을 커밋해 작업 폴더가 깨끗한지 확인한 뒤 최신 `main`을 반영합니다.

```sh
git fetch origin
git merge origin/main
```

충돌이 발생하면 `git status`로 파일을 찾고 양쪽 작성자와 최종 내용을 합의합니다. 충돌 표시를 제거하고 해당 파일만 `git add -- 파일경로`로 추가합니다. 검증 후 `git merge --continue`로 마치고 작업 브랜치에 푸시합니다. 해결이 어렵다면 병합 진행 중에만 `git merge --abort`로 중단하고 팀에 요청합니다. 상대 변경을 통째로 버리거나 강제 푸시하지 않습니다.

## 6. 병합 후 정리

PR이 **Merged** 상태인지 확인하고 GitHub의 **Delete branch**로 해당 원격 작업 브랜치만 삭제합니다. 자동 삭제됐다면 건너뜁니다. 로컬에 남은 수정이 없는지 확인한 뒤 실행합니다.

```sh
git switch main
git pull --ff-only origin main
git fetch --prune origin
git branch -d docs/process-design
```

병합 방식에 따라 `-d`가 거절될 수 있습니다. 강제 삭제하지 말고 PR과 남은 커밋을 확인합니다. `main`은 삭제하지 않습니다.

## 7. 환경변수와 인증정보

- API 키·토큰·비밀번호는 로컬 환경변수나 `.env`에만 둡니다. `git check-ignore .env`로 제외 여부를 확인합니다.
- 공유 예시에는 변수명과 빈 값만 적습니다. 커밋 전 코드, 로그와 스크린샷을 확인합니다.
- 비밀값이 올라갔다면 즉시 폐기·재발급하고 관리자에게 알립니다. 임의로 공유 이력을 다시 쓰지 않습니다.

## 8. 관리자용 브랜치 보호 설정안

저장소 권한과 요금제가 허용하고 팀이 변경을 승인한 경우에만 적용합니다. 적용 전에도 PR과 리뷰 절차는 팀에서 직접 확인합니다.

1. **Settings → Rules → Rulesets → New ruleset → New branch ruleset**을 엽니다.
2. 대상은 `main`만 포함하고 적용 상태는 **Active**로 설정합니다. 우회 목록은 비워 둡니다.
3. **Require a pull request before merging**을 켜고 승인 인원을 1명으로 지정합니다.
4. **Block force pushes**와 **Restrict deletions**를 켭니다. 대상을 다시 확인하고 저장합니다.

메뉴가 보이지 않으면 조직 관리자에게 권한과 비공개 저장소의 요금제 지원 여부를 확인합니다. 보호 규칙을 위해 저장소 공개 범위를 임의로 변경하지 않습니다. [GitHub 공식 Ruleset 설정 안내](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-rulesets/creating-rulesets-for-a-repository)
