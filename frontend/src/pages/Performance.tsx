import { useState } from "react";
import { useMutation } from "@tanstack/react-query";
import {
  LineChart,
  Line,
  BarChart,
  Bar,
  ResponsiveContainer,
  CartesianGrid,
  XAxis,
  YAxis,
  Tooltip,
  Legend,
} from "recharts";
import { api, direct, type Model } from "../api/client";
import { Models, Notice, fmt, pct } from "../components/UI";
const strategies = [
  ["random", "무작위", "#8c99b1"],
  ["min_cost", "최소비용", "#119187"],
  ["max_ig", "최대 정보이득", "#ed934a"],
  ["fabcheck", "FabCheck", "#594bea"],
];
export default function Performance() {
  const [model, select] = useState<Model>(direct),
    [rates, update] = useState("0.5, 1, 2, 3, 5");
  const values = rates.split(",").map((x) => (x.trim() ? Number(x) : NaN));
  const invalid =
    values.some((x) => !Number.isFinite(x) || x < 0 || x > 100) ||
    values.length > 20;
  const params = { split: "val", model_key: model, seed: 20260402 } as const;
  const run = useMutation({ mutationFn: api.simulate }),
    sensitivity = useMutation({ mutationFn: api.sensitivity });
  const busy = run.isPending || sensitivity.isPending;
  const d = run.data;
  return (
    <>
      <article>
        <div className="row">
          <span className="badge">검증 데이터 · val</span>
          <fieldset disabled={busy}>
            <Models
              value={model}
              onChange={(m) => {
                select(m);
                run.reset();
                sensitivity.reset();
              }}
            />
          </fieldset>
          <button
            className="primary"
            disabled={busy}
            onClick={() => run.mutate({ ...params, repeat_ids: [1, 2, 3] })}
          >
            {run.isPending ? "계산 중…" : "4대 전략 실행"}
          </button>
        </div>
        <p>
          저장된 검사 설정으로 같은 사례를 3회씩 비교합니다. 최종 평가용 test는
          실행하지 않습니다.
        </p>
        <Notice error={run.error} />
      </article>
      {d && (
        <>
          <article>
            <h2>전략별 평균 성과 · {d.n_cases}건</h2>
            <p>
              정지 손실 {d.config.downtime_rate_krw10k_per_min}만 원/분 · 신뢰도{" "}
              {pct(d.config.confidence_threshold)} · 최대 {d.config.max_tests}회
            </p>
            <div className="scroll">
              <table>
                <thead>
                  <tr>
                    {[
                      "전략",
                      "총비용 (만 원)",
                      "소요 (분)",
                      "정지 (분)",
                      "검사 (회)",
                      "정확도",
                      "미해결률",
                      "FabCheck 절감률",
                    ].map((x) => (
                      <th key={x}>{x}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {strategies.map(([k, n]) => {
                    const r = d.strategies[k],
                      saving = d.fabcheck_cost_savings_pct["vs_" + k];
                    return (
                      <tr key={k} className={k === "fabcheck" ? "chosen" : ""}>
                        <td>{n}</td>
                        <td>{fmt(r.mean_total_cost_krw10k)}</td>
                        <td>{fmt(r.mean_duration_min)}</td>
                        <td>{fmt(r.mean_downtime_min)}</td>
                        <td>{fmt(r.mean_tests)}</td>
                        <td>{pct(r.accuracy)}</td>
                        <td>{pct(r.unresolved_rate)}</td>
                        <td>{saving == null ? "—" : fmt(saving) + "%"}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
            <details>
              <summary>추가 검사가 필요했던 경우</summary>
              {strategies.map(([k, n]) => {
                const r = d.strategies[k].cases_requiring_tests;
                return (
                  <p key={k}>
                    {n} · {r.count_runs}회 실행 · 평균{" "}
                    {fmt(r.mean_total_cost_krw10k)}만 원 · 정확도{" "}
                    {pct(r.accuracy)} · 미해결 {pct(r.unresolved_rate)}
                  </p>
                );
              })}
            </details>
          </article>
          <div className="grid">
            {[true, false].map((cost) => (
              <article key={String(cost)}>
                <h2>
                  {cost ? "평균 비용 구성 · 만 원" : "정확도 및 미해결률 · %"}
                </h2>
                <ResponsiveContainer width="100%" height={240}>
                  <BarChart
                    data={strategies.map(([k, n]) => {
                      const s = d.strategies[k];
                      return {
                        name: n,
                        a: cost ? s.mean_direct_fee_krw10k : s.accuracy * 100,
                        b: cost
                          ? s.mean_downtime_loss_krw10k
                          : s.unresolved_rate * 100,
                      };
                    })}
                  >
                    <XAxis dataKey="name" />
                    <YAxis />
                    <Tooltip />
                    <Legend />
                    <Bar
                      stackId={cost ? "fee" : undefined}
                      dataKey="a"
                      name={cost ? "직접비" : "정확도"}
                      fill="#594bea"
                    />
                    <Bar
                      stackId={cost ? "fee" : undefined}
                      dataKey="b"
                      name={cost ? "정지손실" : "미해결률"}
                      fill="#40b9ae"
                    />
                  </BarChart>
                </ResponsiveContainer>
              </article>
            ))}
          </div>
        </>
      )}
      <article>
        <h2>정지 손실 단가 민감도</h2>
        <div className="actions">
          <label>
            단가 r (만 원/분)
            <input
              value={rates}
              onChange={(e) => {
                update(e.target.value);
                sensitivity.reset();
              }}
              disabled={busy}
            />
          </label>
          <button
            disabled={busy || invalid}
            onClick={() =>
              sensitivity.mutate({
                ...params,
                repeat_ids: [1, 2, 3],
                downtime_rates: [...new Set(values)].sort((a, b) => a - b),
              })
            }
          >
            {sensitivity.isPending ? "분석 중…" : "민감도 분석 실행"}
          </button>
        </div>
        {invalid && (
          <p role="alert">
            0~100 사이의 단가를 쉼표로 구분해 최대 20개 입력하세요.
          </p>
        )}
        <Notice error={sensitivity.error} />
        {sensitivity.data && (
          <>
            <p>단가별 평균 총비용 (만 원)</p>
            <ResponsiveContainer width="100%" height={290}>
              <LineChart data={sensitivity.data.points}>
                <CartesianGrid vertical={false} />
                <XAxis
                  type="number"
                  domain={["dataMin", "dataMax"]}
                  dataKey="downtime_rate_krw10k_per_min"
                  ticks={sensitivity.data.points.map(
                    (point) => point.downtime_rate_krw10k_per_min,
                  )}
                  interval={0}
                />
                <YAxis />
                <Tooltip />
                <Legend />
                {strategies.map(([k, n, color]) => (
                  <Line
                    key={k}
                    stroke={color}
                    strokeWidth={2.5}
                    dataKey={"strategies." + k + ".mean_total_cost_krw10k"}
                    name={n}
                  />
                ))}
              </LineChart>
            </ResponsiveContainer>
          </>
        )}
      </article>
    </>
  );
}
