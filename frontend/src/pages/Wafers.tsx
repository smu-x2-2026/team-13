import { lazy, Suspense, useState, type ReactNode } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import { Link, useSearchParams } from "react-router-dom";
import { api, direct, type S, type Model, type Cases } from "../api/client";
import {
  demo,
  fmt,
  ids,
  Models,
  names,
  Notice,
  pct,
  Probs,
  TestName,
} from "../components/UI";
import {
  Distribution,
  DistributionScale,
} from "../components/WaferDistribution";
const Surface = lazy(() => import("../components/WaferSurface3D"));
const sensors: Record<string, string> = {
  temp_center_C: "중앙 온도 (°C)",
  temp_edge_C: "외곽 온도 (°C)",
  total_flow_sccm: "총 유량 (sccm)",
  edge_flow_pct: "외곽 유량 (%)",
  pressure_Torr: "압력 (Torr)",
  time_s: "공정 시간 (s)",
  pressure_osc_pp_Torr: "압력 진폭 (Torr)",
  pressure_std_Torr: "압력 표준편차 (Torr)",
  repeat_meas_std_nm: "반복 계측 표준편차 (nm)",
};
const fields: Record<string, string> = {
  mean_nm: "평균 두께",
  center_nm: "중앙 두께",
  edge_mean_nm: "외곽 평균",
  gap_nm: "두께 편차",
  NU_pct: "불균일도",
  r35_mean_nm: "35 mm 평균",
  r70_mean_nm: "70 mm 평균",
  r105_mean_nm: "105 mm 평균",
  r140_mean_nm: "140 mm 평균",
  r70_std_nm: "70 mm 표준편차",
  r105_std_nm: "105 mm 표준편차",
  r140_std_nm: "140 mm 표준편차",
};
const featureNames: Record<string, string> = {
  ...fields,
  ...Object.fromEntries(
    Object.entries(sensors).map(([k, v]) => [k, v.split(" (")[0]]),
  ),
  NU_pct: "박막 두께 불균일도",
  gap_nm: "중심·외곽 두께 차이",
  center_nm: "중심부 두께",
  temp_diff_C: "중심·외곽 온도 차이",
  pressure_mean_err_Torr: "평균 압력 오차",
};
function Deviations({ text }: { text: string }) {
  return (
    <dl className="deviations">
      {text.split(";").map((item) => {
        const match = item.trim().match(/^(\w+)\s*\(([+-]?\d+(?:\.\d+)?)σ\)$/);
        if (!match) return null;
        const [, key, z] = match;
        return (
          <div key={key}>
            <dt>{featureNames[key] ?? key}</dt>
            <dd>
              {Number(z) > 0 ? "↑ " : Number(z) < 0 ? "↓ " : ""}
              {z.replace(/^[+-]/, "")}σ
            </dd>
          </div>
        );
      })}
    </dl>
  );
}
function Inference({
  data: d,
  action,
}: {
  data: S["InitialInferenceSchema"];
  action?: ReactNode;
}) {
  return (
    <article className="inference-card" data-guide="cause">
      <h2>초기 시나리오 확률</h2>
      <p className="inference-summary">
        예측{" "}
        <strong>
          {d.predicted_scenario} {names[d.predicted_scenario]}
        </strong>{" "}
        ·{" "}
        <span className="tooltip-anchor">
          <span className="help" tabIndex={0} aria-describedby="entropy-help">
            불확실성(엔트로피) <strong>{fmt(d.entropy_bits, 4)} bit</strong>
          </span>
          <span className="tooltip" role="tooltip" id="entropy-help">
            0에 가까울수록 예측이 한 시나리오에 몰려 있습니다.
            <br />
            예측이 맞다는 뜻은 아닙니다.
          </span>
        </span>
      </p>
      <Probs p={d.probs_all} />
      <h3>정상 대비 주요 이탈 항목</h3>
      {d.top_features ? <Deviations text={d.top_features} /> : "없음"}
      {action}
    </article>
  );
}
function Predict({ model }: { model: Model }) {
  const m = useMutation({ mutationFn: api.predict });
  const r = m.data?.top_recommendation;
  return (
    <>
      <form
        onChange={() => m.reset()}
        onSubmit={(e) => {
          e.preventDefault();
          const vals = Object.fromEntries(
            Array.from(new FormData(e.currentTarget), ([k, v]) => [
              k,
              v === "" ? null : Number(v),
            ]),
          );
          m.mutate({ ...vals, model_key: model } as S["PredictRequest"]);
        }}
      >
        <article>
          <h2>웨이퍼 계측값 · 필수 12개</h2>
          <div className="inputs">
            {Object.entries(fields).map(([k, v]) => (
              <label key={k}>
                {v} ({k === "NU_pct" ? "%" : "nm"})
                <input
                  required
                  name={k}
                  type="number"
                  step="any"
                  min={k.includes("std") || k === "NU_pct" ? 0 : undefined}
                />
              </label>
            ))}
          </div>
        </article>
        <article>
          <h2>공정 센서 · 빈칸은 결측으로 처리</h2>
          <div className="inputs">
            {Object.entries(sensors).map(([k, v]) => (
              <label key={k}>
                {v}
                <input name={k} type="number" step="any" />
              </label>
            ))}
          </div>
        </article>
        <button className="primary" disabled={m.isPending}>
          {m.isPending ? "추론 중…" : "실시간 추론 실행"}
        </button>
      </form>
      <Notice error={m.error} />
      {m.data && (
        <div className="grid">
          <Inference data={m.data} />
          <article>
            <h2>추천 검사 1순위</h2>
            {r ? (
              <>
                <TestName id={r.test_id} official={r.test_name} />
                <p>{r.rationale}</p>
              </>
            ) : (
              "추천 검사 없음"
            )}
            <p>결측 센서 {m.data.missing_sensors.length}개</p>
          </article>
        </div>
      )}
    </>
  );
}
function Detail({ id, model }: { id: string; model: Model }) {
  const [view, setView] = useState<"distribution" | "surface" | "points">(
    "distribution",
  );
  const [showPoints, setShowPoints] = useState(false);
  const isDistribution = view === "distribution";
  const isSurface = view === "surface";
  const isPoints = view === "points";
  const q = useQuery({
    queryKey: ["case", id, model],
    queryFn: () => api.detail(id, model),
    placeholderData: (previous) =>
      previous?.case_id === id ? previous : undefined,
  });
  const d = q.data;
  if (!d) return <Notice error={q.error} loading />;
  const action = (
    <div className="inference-action">
      <Link
        className="primary"
        to={"/sessions?case=" + encodeURIComponent(id) + "&model=" + model}
      >
        트러블슈팅 시작 →
      </Link>
    </div>
  );
  const values = d.points.map((p) => p.thickness_nm),
    lo = Math.min(...values),
    hi = Math.max(...values);
  return (
    <>
      <div className="row">
        <h2>
          {id} · 챔버 {d.chamber}{" "}
          <span className={"badge " + d.result}>{d.result}</span>
        </h2>
      </div>
      <div className="grid">
        <article data-guide="thickness">
          <div className="row">
            <h2>웨이퍼 두께 분포</h2>
            <span className="wafer-size">{values.length}점 · 300 mm</span>
          </div>
          <div
            className="row wafer-controls"
            role="group"
            aria-label="웨이퍼맵 보기"
          >
            <div className="actions">
              <button
                aria-pressed={isDistribution}
                onClick={() => setView("distribution")}
              >
                2D 분포도
              </button>
              <button
                data-guide="surface-button"
                aria-pressed={isSurface}
                onClick={() => setView("surface")}
              >
                3D 표면
              </button>
              <button aria-pressed={isPoints} onClick={() => setView("points")}>
                {values.length}점 보기
              </button>
            </div>
            {!isPoints && (
              <label className="wafer-points-toggle">
                <input
                  type="checkbox"
                  checked={showPoints}
                  onChange={(e) => setShowPoints(e.target.checked)}
                />
                측정점 표시
              </label>
            )}
          </div>
          {isSurface && (
            <div className="wafer-distribution" data-guide="surface">
              <Suspense
                fallback={
                  <p
                    className="wafer-map-error"
                    role="status"
                    data-guide="surface-loading"
                  >
                    3D 표면을 불러오는 중…
                  </p>
                }
              >
                <Surface points={d.points} showPoints={showPoints} />
              </Suspense>
              <DistributionScale pale />
            </div>
          )}
          {!isSurface && (
            <div className={isDistribution ? "wafer-distribution" : undefined}>
              <div className={isDistribution ? "wafer-map wafer" : undefined}>
                {isDistribution && <Distribution points={d.points} />}
                <svg
                  className={isDistribution ? "wafer-overlay" : "wafer"}
                  viewBox="-156 -156 312 312"
                  aria-label="웨이퍼 측정점"
                >
                  <circle
                    r="150"
                    fill={isDistribution ? "none" : "#f3f5fc"}
                    stroke="#cad1e3"
                  />
                  {!isDistribution &&
                    [35, 70, 105, 140].map((r) => (
                      <circle
                        key={r}
                        r={r}
                        stroke="#ced5e8"
                        strokeDasharray="3 3"
                        fill="none"
                      />
                    ))}
                  {(!isDistribution || showPoints) &&
                    d.points.map((p) => (
                      <g
                        key={p.point_id}
                        transform={"translate(" + p.x_mm + " " + -p.y_mm + ")"}
                      >
                        <title>
                          #{p.point_id} ({p.x_mm}, {p.y_mm}) mm ·{" "}
                          {p.thickness_nm} nm
                        </title>
                        {isDistribution ? (
                          <circle
                            r={3}
                            fill="#ffffff80"
                            stroke="#253554"
                            strokeWidth={0.9}
                          />
                        ) : (
                          <>
                            <circle
                              r={12}
                              fill={
                                "hsl(" +
                                (215 -
                                  (199 * (p.thickness_nm - lo)) /
                                    (hi - lo || 1)) +
                                " 67% 37%)"
                              }
                            />
                            <text
                              textAnchor="middle"
                              y="2.5"
                              fontSize="7.4"
                              fill="white"
                            >
                              {p.thickness_nm.toFixed(1)}
                            </text>
                          </>
                        )}
                      </g>
                    ))}
                </svg>
              </div>
              {isDistribution && <DistributionScale />}
            </div>
          )}
          {isPoints && (
            <div className="actions scale">
              {fmt(lo)} nm
              <i />
              {fmt(hi)} nm
            </div>
          )}
          <p>
            평균 {fmt(d.wafer_summary.mean_nm)} nm · NU{" "}
            {fmt(d.wafer_summary.NU_pct)}% · 편차 {fmt(d.wafer_summary.gap_nm)}{" "}
            nm
          </p>
        </article>
        {q.isPlaceholderData ? (
          <article className="inference-card">
            <h2>초기 시나리오 확률</h2>
            <p role="status">선택한 모델의 결과를 불러오는 중…</p>
            {action}
          </article>
        ) : (
          <Inference data={d.initial_inference} action={action} />
        )}
      </div>
      <article>
        <h2>공정 센서 · 결측 {d.missing_sensors.length}개</h2>
        <div className="inputs">
          {Object.entries(sensors).map(([k, label]) => (
            <div key={k}>
              {label}
              <br />
              {d.sensors[k] == null ? (
                <strong className="text-hold">결측</strong>
              ) : (
                <strong>{d.sensors[k]}</strong>
              )}
            </div>
          ))}
        </div>
      </article>
    </>
  );
}
const filters: Record<string, string[]> = {
  chamber: ["챔버", "A", "B", "C", "D"],
  result: ["판정", "FAIL", "PASS"],
  split: ["분할", "train", "val", "test"],
  predicted_scenario: ["예측", ...ids],
};
export default function Wafers() {
  const [params, set] = useSearchParams();
  const [newInput, toggle] = useState(false);
  const data = Object.fromEntries(params);
  const model = data.model === "multilabel_converted9" ? data.model : direct;
  const {
    chamber,
    result,
    split,
    predicted_scenario,
    search,
    sort_by = "case_id",
    sort_order = "asc",
  } = data;
  const page = Number(data.page) || 1,
    page_size = Number(data.page_size) || 10;
  const filtersQuery = {
    chamber,
    result,
    split,
    predicted_scenario,
    search,
    sort_by,
    sort_order,
    page,
    page_size,
    model_key: model,
  } as Cases;
  const q = useQuery({
    queryKey: ["cases", filtersQuery],
    queryFn: () => api.cases(filtersQuery),
    enabled: !newInput,
  });
  function update(k: string, v: string) {
    const p = new URLSearchParams(params);
    if (k !== "id") {
      if (k !== "model") p.delete("id");
      p.delete("page");
    }
    if (v) p.set(k, v);
    else p.delete(k);
    set(p);
  }
  return (
    <>
      <div className="row">
        <Models value={model} onChange={(v) => update("model", v)} />
        <div className="actions">
          {!newInput && (
            <button onClick={() => set({ search: demo, id: demo, model })}>
              시연 사례
            </button>
          )}
          <button className="primary" onClick={() => toggle(!newInput)}>
            {newInput ? "목록으로" : "+ 신규 웨이퍼 추론"}
          </button>
        </div>
      </div>
      {newInput ? (
        <Predict key={model} model={model} />
      ) : (
        <>
          {data.id && <Detail id={data.id} model={model} />}
          <article>
            <div className="actions">
              <form
                className="actions"
                key={search}
                onSubmit={(e) => {
                  e.preventDefault();
                  update(
                    "search",
                    String(new FormData(e.currentTarget).get("q")).trim(),
                  );
                }}
              >
                <input
                  aria-label="사례 검색"
                  placeholder="사례 · 웨이퍼 · 로트 ID"
                  name="q"
                  defaultValue={search}
                />
                <button>검색</button>
              </form>
              {Object.entries(filters).map(([k, [label, ...values]]) => (
                <select
                  aria-label={label}
                  key={k}
                  value={data[k] || ""}
                  onChange={(e) => update(k, e.target.value)}
                >
                  <option value="">{label} 전체</option>
                  {values.map((v) => (
                    <option key={v}>{v}</option>
                  ))}
                </select>
              ))}
              <button onClick={() => set({ model })}>필터 해제</button>
            </div>
            <div className="actions">
              <select
                aria-label="정렬"
                value={sort_by}
                onChange={(e) => update("sort_by", e.target.value)}
              >
                {Object.entries({
                  case_id: "사례 ID",
                  NU_pct: "NU",
                  entropy_bits: "엔트로피",
                  top_probability: "최고 확률",
                  gap_nm: "두께 편차",
                }).map(([k, v]) => (
                  <option key={k} value={k}>
                    {v}
                  </option>
                ))}
              </select>
              <button
                onClick={() =>
                  update("sort_order", sort_order === "asc" ? "desc" : "asc")
                }
              >
                {sort_order === "asc" ? "오름차순 ↑" : "내림차순 ↓"}
              </button>
            </div>
            <Notice loading={q.isPending} error={q.error} />
            {q.data && (
              <div data-guide="cases">
                <div className="scroll">
                  <table>
                    <thead>
                      <tr>
                        {[
                          "사례 ID",
                          "로트 / 웨이퍼",
                          "챔버",
                          "평균 nm",
                          "편차 nm",
                          "NU %",
                          "예측",
                          "엔트로피 bit",
                          "판정",
                        ].map((k) => (
                          <th key={k}>{k}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {q.data.items.map((c) => (
                        <tr
                          key={c.case_id}
                          data-case={c.case_id}
                          className={data.id === c.case_id ? "chosen" : ""}
                        >
                          <td>
                            <button
                              className="text"
                              onClick={() => {
                                update("id", c.case_id);
                                window.scrollTo(0, 0);
                              }}
                            >
                              {c.case_id}
                            </button>
                          </td>
                          <td>
                            {c.lot_id} / {c.wafer_id}
                          </td>
                          <td>{c.chamber}</td>
                          <td>{fmt(c.mean_nm)}</td>
                          <td>{fmt(c.gap_nm)}</td>
                          <td>{fmt(c.NU_pct)}</td>
                          <td>
                            {c.predicted_scenario} · {pct(c.top_probability)}
                          </td>
                          <td>{fmt(c.entropy_bits, 4)}</td>
                          <td>
                            <span className={"badge " + c.result}>
                              {c.result}
                            </span>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                <div className="row">
                  총 {q.data.total}건
                  <div className="actions">
                    <select
                      aria-label="페이지 크기"
                      value={page_size}
                      onChange={(e) => update("page_size", e.target.value)}
                    >
                      {[10, 20, 50, 100].map((n) => (
                        <option key={n} value={n}>
                          {n}건
                        </option>
                      ))}
                    </select>
                    <button
                      disabled={page <= 1}
                      onClick={() => update("page", String(page - 1))}
                    >
                      이전
                    </button>
                    {page}
                    <button
                      disabled={page * page_size >= q.data.total}
                      onClick={() => update("page", String(page + 1))}
                    >
                      다음
                    </button>
                  </div>
                </div>
              </div>
            )}
          </article>
        </>
      )}
    </>
  );
}
