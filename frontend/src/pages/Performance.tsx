import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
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
type Simulation = Awaited<ReturnType<typeof api.simulate>>;
type Sensitivity = Awaited<ReturnType<typeof api.sensitivity>>;
const strategies = [
  ["fabcheck", "FabCheck", "#594bea"],
  ["min_cost", "최소비용", "#119187"],
  ["max_ig", "최대 정보이득", "#ed934a"],
  ["random", "무작위", "#8c99b1"],
];
const descriptions: Record<Model, string> = {
  direct_nine_scenario:
    "정상·단일 원인·복합 원인 9개 중 하나로 바로 추정합니다. (기본)",
  multilabel_converted9: "원인별로 따로 추정한 뒤 9개 시나리오로 바꿉니다.",
};
const repeat_ids = [1, 2, 3];
const fixed = (x: number) =>
  x.toLocaleString("ko-KR", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  });
const parse = (text: string) =>
  text.split(",").map((x) => (x.trim() ? Number(x) : NaN));
// FabCheck comes first in the list, so it is the one named on a tie.
const lowest = (cost: (key: string) => number) =>
  strategies.reduce((a, b) => (cost(b[0]) < cost(a[0]) ? b : a));

export function costSummary(d: Simulation) {
  const cost = (k: string) => d.strategies[k].mean_total_cost_krw10k;
  if (!cost("random")) return "추가 검사가 필요한 사례가 없었습니다";
  const saving = Math.round(d.fabcheck_cost_savings_pct.vs_random ?? 0);
  const compared = saving
    ? `FabCheck의 평균 총비용이 무작위보다 ${Math.abs(saving)}% ${saving > 0 ? "낮습니다" : "높습니다"}`
    : "FabCheck의 평균 총비용이 무작위와 비슷합니다";
  const [best, name] = lowest(cost);
  return best === "fabcheck"
    ? compared
    : `${compared}. 가장 낮은 전략은 ${name}입니다`;
}
export function accuracySummary(d: Simulation) {
  const accuracy = (k: string) => d.strategies[k].accuracy;
  const own = pct(accuracy("fabcheck"));
  if (strategies.every(([k]) => pct(accuracy(k)) === own))
    return `정확도는 네 전략 모두 ${own}로 같습니다.`;
  const [best, name] = lowest((k) => -accuracy(k));
  return best === "fabcheck"
    ? `정확도는 FabCheck가 ${own}로 가장 높습니다.`
    : `정확도는 ${name} 전략이 ${pct(accuracy(best))}로 가장 높고, FabCheck는 ${own}입니다.`;
}
export function sensitivitySummary(points: Sensitivity["points"]) {
  const order = (p: (typeof points)[number]) =>
    strategies
      .map(([k]) => k)
      .sort(
        (a, b) =>
          p.strategies[a].mean_total_cost_krw10k -
          p.strategies[b].mean_total_cost_krw10k,
      )
      .join();
  const others = points.flatMap((p) => {
    const [best, name] = lowest((k) => p.strategies[k].mean_total_cost_krw10k);
    return best === "fabcheck"
      ? []
      : [`${fmt(p.downtime_rate_krw10k_per_min)}만 원/분에서는 ${name}`];
  });
  if (others.length)
    return `단가에 따라 가장 낮은 전략이 다릅니다. ${others.join(", ")} 전략의 평균 총비용이 가장 낮습니다.`;
  if (points.length === 1)
    return "이 단가에서 FabCheck의 평균 총비용이 가장 낮습니다.";
  const same = points.every((p) => order(p) === order(points[0]));
  return `${same ? "단가를 바꿔도 순위는 같습니다. " : ""}${points.length}가지 경우 모두 FabCheck의 평균 총비용이 가장 낮습니다.`;
}

function Result({ d }: { d: Simulation }) {
  const needed = (k: string) => d.strategies[k].cases_requiring_tests;
  const cost = (k: string) => needed(k).mean_total_cost_krw10k;
  const largest = Math.max(...strategies.map(([k]) => cost(k)));
  const cases = needed("fabcheck").count_runs / d.repeat_ids.length;
  return (
    <article>
      <h2>{costSummary(d)}</h2>
      <p className="text-strong">{accuracySummary(d)}</p>
      <p>
        추가 검사가 필요했던 {fmt(cases)}건의 평균 총비용 (직접비 + 정지 손실)
      </p>
      <div className="costs">
        {[...strategies]
          .sort(([a], [b]) => cost(a) - cost(b))
          .map(([k, name]) => (
            <div key={k} className={k === "fabcheck" ? "own" : ""}>
              <span>{name}</span>
              <div className="track">
                <i
                  style={{ width: (largest && cost(k) / largest) * 100 + "%" }}
                />
              </div>
              <strong>{fmt(cost(k), 0)}만 원</strong>
            </div>
          ))}
      </div>
      <p>
        정지 손실 {d.config.downtime_rate_krw10k_per_min}만 원/분 · 신뢰도{" "}
        {pct(d.config.confidence_threshold)} · 최대 {d.config.max_tests}회
      </p>
      <details>
        <summary>자세한 수치 보기</summary>
        <p>
          검사가 필요 없던 사례까지 합친 {d.n_cases}건 전체 평균이라 위 비용보다
          작습니다.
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
                  "정확도 (%)",
                  "미해결률 (%)",
                ].map((x) => (
                  <th key={x}>{x}</th>
                ))}
                <th className="wrap">
                  FabCheck 사용 시 줄어드는 평균 비용 (%)
                </th>
              </tr>
            </thead>
            <tbody>
              {strategies.map(([k, name]) => {
                const r = d.strategies[k],
                  saving = d.fabcheck_cost_savings_pct["vs_" + k];
                return (
                  <tr key={k} className={k === "fabcheck" ? "chosen" : ""}>
                    <td>{name}</td>
                    <td>{fixed(r.mean_total_cost_krw10k)}</td>
                    <td>{fixed(r.mean_duration_min)}</td>
                    <td>{fixed(r.mean_downtime_min)}</td>
                    <td>{fixed(r.mean_tests)}</td>
                    <td>{fixed(r.accuracy * 100)}</td>
                    <td>{fixed(r.unresolved_rate * 100)}</td>
                    <td>{saving == null ? "—" : fixed(saving)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <h3>평균 비용 구성 · 만 원</h3>
        <ResponsiveContainer width="100%" height={240}>
          <BarChart
            data={strategies.map(([k, name]) => ({
              name,
              fee: d.strategies[k].mean_direct_fee_krw10k,
              loss: d.strategies[k].mean_downtime_loss_krw10k,
            }))}
          >
            <XAxis dataKey="name" />
            <YAxis />
            <Tooltip />
            <Legend />
            <Bar stackId="cost" dataKey="fee" name="직접비" fill="#594bea" />
            <Bar
              stackId="cost"
              dataKey="loss"
              name="정지 손실"
              fill="#40b9ae"
            />
          </BarChart>
        </ResponsiveContainer>
      </details>
    </article>
  );
}
export default function Performance() {
  const [model, select] = useState<Model>(direct),
    [rates, update] = useState("0.5, 1, 2, 3, 5"),
    [applied, apply] = useState(() => parse(rates));
  const values = parse(rates);
  const invalid =
    values.some((x) => !Number.isFinite(x) || x < 0 || x > 100) ||
    values.length > 20;
  const params = {
    split: "val",
    model_key: model,
    seed: 20260402,
    repeat_ids,
  } as const;
  // Saved settings change the result, so each visit calculates it again.
  const run = useQuery({
    queryKey: ["simulate", model],
    queryFn: () => api.simulate(params),
    gcTime: 0,
  });
  const sensitivity = useQuery({
    queryKey: ["sensitivity", model, applied],
    queryFn: () => api.sensitivity({ ...params, downtime_rates: applied }),
    enabled: !run.isPending,
    gcTime: 0,
  });
  return (
    <>
      <article className="intro">
        <p className="text-strong">
          합성 데이터 중 검증용 360건을 네 가지 검사 순서로 3회씩 가상 검사해
          비교합니다. 최종 평가용 데이터는 쓰지 않습니다.
        </p>
        <Models value={model} onChange={select} />
        <p>{descriptions[model]}</p>
        <Notice error={run.error} />
        {run.isPending && <p role="status">계산 중…</p>}
      </article>
      {run.data && <Result d={run.data} />}
      <article>
        <h2>정지 손실 단가 민감도</h2>
        <form
          className="actions rates"
          onSubmit={(e) => {
            e.preventDefault();
            const next = [...new Set(values)].sort((a, b) => a - b);
            if (next.join() === applied.join()) sensitivity.refetch();
            else apply(next);
          }}
        >
          <label>
            정지 손실 단가 (만 원/분)
            <input value={rates} onChange={(e) => update(e.target.value)} />
          </label>
          <button disabled={invalid || sensitivity.isFetching}>
            다시 계산
          </button>
        </form>
        {invalid && (
          <p role="alert">
            0~100 사이의 단가를 쉼표로 구분해 최대 20개 입력하세요.
          </p>
        )}
        <Notice error={sensitivity.error} />
        {sensitivity.isPending && <p role="status">계산 중…</p>}
        {sensitivity.data && (
          <>
            <p className="text-strong">
              {sensitivitySummary(sensitivity.data.points)}
            </p>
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
