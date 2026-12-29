import { useState, useRef } from "react";
import { useSearchParams } from "react-router-dom";
import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import {
  LineChart,
  Line,
  ResponsiveContainer,
  CartesianGrid,
  XAxis,
  YAxis,
  Tooltip,
} from "recharts";
import { api, direct, type S, type Session } from "../api/client";
import {
  demo,
  Models,
  Notice,
  fmt,
  pct,
  Probs,
  names,
  TestName,
  tests,
} from "../components/UI";
const reasons: Record<string, string> = {
  CONFIDENCE_REACHED: "종료 신뢰도 도달",
  MAX_TESTS_REACHED: "최대 검사 횟수 도달",
  NO_TESTS_REMAINING: "남은 검사 없음",
  BUDGET_EXCEEDED: "잔여 예산 부족",
  TIME_EXCEEDED: "잔여 시간 부족",
  LIKELIHOOD_ZERO_ERROR: "관측 결과의 우도가 0입니다",
};
const status = {
  IN_PROGRESS: "점검 진행 중",
  RESOLVED: "진단 완료",
  UNRESOLVED: "미해결 종료",
  ERROR: "오류 종료",
};
const labels = {
  NORMAL: "정상",
  ABNORMAL: "이상",
  HOLD: "판독 보류",
};
type Action = keyof typeof labels;
function Outcome({ value }: { value: Action }) {
  return value === "NORMAL" ? (
    labels[value]
  ) : (
    <strong className={value === "HOLD" ? "text-hold" : "text-abnormal"}>
      {labels[value]}
    </strong>
  );
}
export default function Sessions() {
  const [params, set] = useSearchParams(),
    id = params.get("id") || "";
  const cache = useQueryClient();
  const [model, choose] = useState(
    params.has("model")
      ? params.get("model") === "multilabel_converted9"
        ? "multilabel_converted9"
        : direct
      : "",
  );
  const list = useQuery({ queryKey: ["sessions"], queryFn: api.sessions });
  const q = useQuery({
    queryKey: ["session", id],
    queryFn: () => api.session(id),
    enabled: !!id,
  });
  function sync(s: Session) {
    cache.setQueryData(["session", s.session_id], s);
    cache.invalidateQueries({ queryKey: ["sessions"] });
  }
  const start = useMutation({
    mutationFn: api.start,
    onSuccess: (s) => {
      sync(s);
      set({ id: s.session_id });
    },
  });
  return (
    <>
      <article data-guide="start">
        <div className="row">
          <form
            className="actions"
            onSubmit={(e) => {
              e.preventDefault();
              start.mutate({
                case_id: String(
                  new FormData(e.currentTarget).get("case"),
                ).trim(),
                model_key:
                  model === "multilabel_converted9" || model === direct
                    ? model
                    : null,
              });
            }}
          >
            <input
              aria-label="사례 ID"
              required
              name="case"
              key={params.get("case") || q.data?.case_id || id}
              defaultValue={params.get("case") || q.data?.case_id || demo}
            />
            {model ? (
              <Models
                value={model === "multilabel_converted9" ? model : direct}
                onChange={choose}
              />
            ) : (
              <label className="model">
                원인 추정 모델
                <select onChange={(e) => choose(e.target.value)}>
                  <option value="">설정된 기본 모델</option>
                  <option value={direct}>9개 시나리오 직접 분류</option>
                  <option value="multilabel_converted9">멀티라벨 변환</option>
                </select>
              </label>
            )}
            <button
              className="primary"
              data-guide="start-button"
              disabled={start.isPending}
            >
              새 세션 시작
            </button>
          </form>
          <select
            aria-label="과거 세션"
            value={id}
            onChange={(e) => {
              start.reset();
              set({ id: e.target.value });
            }}
          >
            <option value="">과거 세션 불러오기</option>
            {list.data?.map((s) => (
              <option key={s.session_id} value={s.session_id}>
                {s.case_id} · {s.n_tests}회 · {status[s.status]} ·{" "}
                {new Date(s.updated_at).toLocaleString()}
              </option>
            ))}
          </select>
        </div>
        <Notice
          error={start.error || list.error || q.error}
          loading={!!id && q.isPending}
        />
      </article>
      {id && q.data && <Board key={id} s={q.data} sync={sync} />}
    </>
  );
}
function Board({ s, sync }: { s: Session; sync: (s: Session) => void }) {
  const id = s.session_id,
    c = s.costs,
    history = s.history,
    last = history.at(-1);
  const [test, select] = useState(""),
    [repeat, setRepeat] = useState(1),
    [index, inspect] = useState(-1);
  const rec =
    s.recommendations.find((r) => r.test_id === test) ?? s.recommendations[0];
  const original = useQuery({
    queryKey: ["case", s.case_id, s.model_key],
    queryFn: () => api.detail(s.case_id, s.model_key),
  });
  const [choice, setChoice] = useState<{
    outcome: Action;
    test: string;
    stage: number;
    example?: number;
  }>();
  const selected =
    choice?.test === rec?.test_id && choice?.stage === history.length
      ? choice
      : undefined;
  const testId = rec?.test_id as S["SessionStepRequest"]["test_id"];
  const preview = useMutation({
    mutationFn: () => api.preview(id, { test_id: testId, repeat_id: repeat }),
    onMutate: () => setChoice(undefined),
    onSuccess: (outcome) =>
      setChoice({
        outcome,
        test: testId,
        stage: history.length,
        example: repeat,
      }),
  });
  const lock = useRef(false);
  const [uncertain, block] = useState(false);
  const restore = useMutation({
    mutationFn: () => api.session(id),
    onSuccess: (v) => {
      sync(v);
      block(false);
      inspect(-1);
      select("");
    },
  });
  const step = useMutation({
    mutationFn: (outcome: Action) => api.step(id, { test_id: testId, outcome }),
    onMutate: () => setChoice(undefined),
    onSuccess: (v) => {
      sync(v);
      inspect(-1);
      select("");
    },
    onError: () => {
      block(true);
      restore.mutate();
    },
    onSettled: () => {
      lock.current = false;
    },
  });
  const download = useMutation({
    mutationFn: (f: "markdown" | "csv") => api.export(id, f),
  });
  const busy =
    preview.isPending || step.isPending || uncertain || restore.isPending;
  const i = index < 0 ? history.length - 1 : index;
  const before =
    i > 0
      ? history[i - 1]?.probs_after
      : i === 0
        ? original.data?.initial_inference.probs_all
        : undefined;
  const chart = history.length
    ? [
        { n: 0, h: history[0].entropy_before_bits },
        ...history.map((t) => ({ n: t.step_no, h: t.entropy_after_bits })),
      ]
    : [{ n: 0, h: s.entropy_bits }];
  return (
    <>
      <h2>
        {s.case_id} · {s.predicted_scenario} {pct(s.top_probability)}
      </h2>
      <section className="stats">
        {[
          [
            "누적 총비용",
            fmt(c.total_cost_krw10k) + "만 원",
            "직접비 " +
              fmt(c.direct_fee_krw10k) +
              " · 정지손실 " +
              fmt(c.downtime_loss_krw10k) +
              "만 원",
          ],
          [
            "총 소요시간",
            fmt(c.total_duration_min) + "분",
            "장비 정지 " + fmt(c.total_downtime_min) + "분",
          ],
          ["엔트로피", fmt(s.entropy_bits, 4) + " bit", "9개 시나리오"],
          [
            "검사 횟수",
            history.length + "회",
            "보류 " + history.filter((h) => h.outcome === "HOLD").length + "회",
          ],
        ].map(([k, v, n]) => (
          <article key={k}>
            {k}
            <strong>{v}</strong>
            <small>{n}</small>
          </article>
        ))}
      </section>
      {last?.outcome === "HOLD" && (
        <div className="alert HOLD">
          판독 보류 · 확률은 유지되고 비용과 시간이 누적됐습니다. 해당 검사는
          사용 처리됐습니다.
        </div>
      )}
      <Notice error={step.error || original.error} />
      <Notice error={restore.error} />
      {uncertain && (
        <button disabled={restore.isPending} onClick={() => restore.mutate()}>
          세션 상태 다시 확인
        </button>
      )}
      <div className="grid">
        <article data-guide="probs">
          <div className="row">
            <h2>시나리오 확률</h2>
            <select
              aria-label="단계"
              value={index}
              onChange={(e) => inspect(+e.target.value)}
            >
              <option value={-1}>현재</option>
              {history.map((h, j) => (
                <option key={j} value={j}>
                  {h.step_no}단계 · {tests[h.test_id].short}
                </option>
              ))}
            </select>
          </div>
          <Probs
            p={history[i]?.probs_after ?? s.current_probs}
            before={before}
          />
        </article>
        {rec && s.status === "IN_PROGRESS" ? (
          <article className="recommend" data-guide="recommend">
            <h2>추천 검사 {rec.rank}순위</h2>
            <TestName id={rec.test_id} official={rec.test_name} />
            <p>{rec.rationale}</p>
            <p className="recommend-cost">
              직접비 {rec.direct_fee_krw10k}만 원 + 정지손실{" "}
              {rec.downtime_loss_krw10k}만 원
            </p>
            <p className="recommend-cost">
              소요 {rec.duration_min}분 · 정지 {rec.downtime_min}분
            </p>
            <fieldset className="result-input" disabled={busy}>
              <legend>검사 결과 입력</legend>
              <div className="outcome-buttons">
                {(Object.keys(labels) as Action[]).map((outcome) => (
                  <button
                    key={outcome}
                    className={outcome}
                    aria-pressed={selected?.outcome === outcome}
                    onClick={() => {
                      preview.reset();
                      setChoice({
                        outcome,
                        test: testId,
                        stage: history.length,
                      });
                    }}
                  >
                    {labels[outcome]}
                  </button>
                ))}
              </div>
              <div className="actions example-row">
                <label>
                  예시 실험 회차
                  <select
                    value={repeat}
                    onChange={(e) => {
                      setRepeat(+e.target.value);
                      preview.reset();
                      if (selected?.example) setChoice(undefined);
                    }}
                  >
                    {[1, 2, 3].map((n) => (
                      <option key={n} value={n}>
                        {n}회차
                      </option>
                    ))}
                  </select>
                </label>
                <button
                  className="example"
                  data-guide="example"
                  onClick={() => preview.mutate()}
                >
                  {preview.isPending ? "조회 중…" : "예시 결과 적용"}
                </button>
              </div>
              <Notice error={preview.error} />
              <div className="row confirmation">
                <span role="status">
                  {selected
                    ? (selected.example
                        ? "예시 " + selected.example + "회차"
                        : "직접 선택") +
                      " · " +
                      labels[selected.outcome]
                    : "검사 결과를 선택하세요."}
                </span>
                <button
                  className="primary"
                  data-guide="apply"
                  disabled={!selected || busy}
                  onClick={() => {
                    if (!selected || lock.current || busy) return;
                    lock.current = true;
                    step.mutate(selected.outcome);
                  }}
                >
                  결과 반영
                </button>
              </div>
            </fieldset>
          </article>
        ) : (
          <article className="recommend" data-guide="recommend">
            <h2>
              {status[s.status]} ·{" "}
              {reasons[s.stop_reason ?? ""] ?? s.stop_reason}
            </h2>
            <h3>
              최종 예측 · {s.predicted_scenario} {names[s.predicted_scenario]}
            </h3>
            <p>
              가장 높은 시나리오 확률은 {pct(s.top_probability)}입니다.{" "}
              {s.status !== "RESOLVED" && "진단이 확정되지 않았습니다."}
            </p>
            {history.map((t) => (
              <p key={t.step_no}>
                {t.step_no}단계 · {tests[t.test_id].short}{" "}
                <Outcome value={t.outcome} /> · {fmt(t.total_cost_krw10k)}만 원
              </p>
            ))}
            <p>
              엔트로피 {fmt(chart[0].h, 4)} → {fmt(s.entropy_bits, 4)} bit
            </p>
            <a className="text" href="#report">
              점검 이력 보기 ↓
            </a>
          </article>
        )}
      </div>
      {s.status === "IN_PROGRESS" && (
        <article>
          <h2>검사 추천 순위</h2>
          <div className="scroll">
            <table>
              <thead>
                <tr>
                  {[
                    "순위",
                    "검사",
                    "정보이득 bit",
                    "총비용 만 원",
                    "효율 bit/만 원",
                    "선택",
                  ].map((x) => (
                    <th key={x}>{x}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {s.recommendations.map((r) => (
                  <tr key={r.test_id} className={r === rec ? "chosen" : ""}>
                    <td>{r.rank}</td>
                    <td>
                      {tests[r.test_id].name} <small>{r.test_id}</small>
                    </td>
                    <td>{fmt(r.expected_ig_bits, 5)}</td>
                    <td>{fmt(r.total_cost_krw10k)}</td>
                    <td>{fmt(r.score_bits_per_krw10k, 7)}</td>
                    <td>
                      <button
                        disabled={busy}
                        onClick={() => {
                          preview.reset();
                          setChoice(undefined);
                          select(r.test_id);
                        }}
                      >
                        {r === rec ? "선택됨" : "선택"}
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </article>
      )}
      <article>
        <h2>단계별 엔트로피 · bit</h2>
        <ResponsiveContainer width="100%" height={155}>
          <LineChart data={chart}>
            <CartesianGrid vertical={false} />
            <XAxis dataKey="n" />
            <YAxis width={42} />
            <Tooltip />
            <Line
              type="linear"
              stroke="#594bea"
              strokeWidth={3}
              name="엔트로피"
              dataKey="h"
              isAnimationActive={false}
            />
          </LineChart>
        </ResponsiveContainer>
      </article>
      <article data-guide="report">
        <div className="row">
          <h2 id="report">점검 이력</h2>
          <div className="actions">
            <button
              disabled={download.isPending}
              onClick={() => download.mutate("markdown")}
            >
              Markdown
            </button>
            <button
              disabled={download.isPending}
              onClick={() => download.mutate("csv")}
            >
              CSV
            </button>
          </div>
        </div>
        <Notice error={download.error} />
        {history.length === 0 && "아직 수행한 검사가 없습니다."}
        {history.map((h, j) => (
          <div className="row" key={j}>
            <button onClick={() => inspect(j)}>
              <span>
                {h.step_no}. {tests[h.test_id].short} <small>{h.test_id}</small>{" "}
                · <Outcome value={h.outcome} />
              </span>
            </button>
            <span>
              {fmt(h.entropy_before_bits, 5)} → {fmt(h.entropy_after_bits, 5)}{" "}
              bit
            </span>
            <span>
              직접비 {h.direct_fee_krw10k} + 정지손실 {h.downtime_loss_krw10k}만
              원
            </span>
            <span>
              소요 {h.duration_min}분 · 정지 {h.downtime_min}분
            </span>
          </div>
        ))}
      </article>
    </>
  );
}
