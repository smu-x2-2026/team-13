import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Link, useSearchParams } from "react-router-dom";
import {
  CircleDot,
  ScanLine,
  TriangleAlert,
  Radio,
  ArrowUpRight,
} from "lucide-react";
import {
  AreaChart,
  Area,
  ResponsiveContainer,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
} from "recharts";
import { api, type S } from "../api/client";
import { fmt, Notice, names } from "../components/UI";
const colors = [
  "#8996ac",
  "#594bea",
  "#8274f7",
  "#aa9af7",
  "#247fc6",
  "#50a7eb",
  "#108781",
  "#43bcb0",
  "#efad47",
];
const metrics = {
  mean_nu_pct: "평균 NU (%)",
  mean_gap_nm: "두께 편차 (nm)",
  failRate: "불량률 (%)",
};
export default function Dashboard() {
  const [params, set] = useSearchParams();
  const split = (["all", "train", "val", "test"].find(
    (x) => x === params.get("split"),
  ) ?? "all") as S["DashboardResponse"]["split"];
  const [metric, change] = useState<keyof typeof metrics>("mean_nu_pct");
  const [range, limit] = useState(30);
  const q = useQuery({
    queryKey: ["dashboard", split],
    queryFn: () => api.dashboard(split),
  });
  const d = q.data;
  if (!d) return <Notice error={q.error} loading />;
  const s = d.summary;
  const path = "/wafers?" + (split === "all" ? "" : "split=" + split + "&");
  const cards = [
    [
      CircleDot,
      "전체 웨이퍼",
      fmt(s.total_wafers),
      "장",
      "정상 " + fmt(s.pass_wafers) + "장",
      "#594bea",
    ],
    [
      TriangleAlert,
      "불량률",
      fmt(s.fail_rate_pct),
      "%",
      "불량 " + fmt(s.fail_wafers) + "장",
      "#de544f",
    ],
    [
      ScanLine,
      "평균 불균일도",
      fmt(s.mean_nu_pct),
      "%",
      "NU 기준 ≤ 3%",
      "#137f83",
    ],
    [
      Radio,
      "센서 결측률",
      fmt(s.sensor_missing_rate_pct),
      "%",
      "공정 센서 9종",
      "#347bce",
    ],
  ] as const;
  let end = 0;
  const ring = d.by_predicted_scenario
    .map(({ count }, i) => {
      const start = end;
      end += (count / s.total_wafers) * 100;
      return colors[i] + " " + start + "% " + end + "%";
    })
    .join(",");
  return (
    <>
      <div className="row">
        <span className="sub">9개 시나리오 직접 분류 · 합성 데이터</span>
        <div className="actions">
          <select
            aria-label="데이터 분할"
            value={split}
            onChange={(e) => set({ split: e.target.value })}
          >
            <option value="all">전체 데이터</option>
            <option value="train">학습 데이터</option>
            <option value="val">검증 데이터</option>
            <option value="test">테스트 데이터</option>
          </select>
          <Link className="primary" to={path}>
            웨이퍼 분석 <ArrowUpRight size={16} />
          </Link>
        </div>
      </div>
      <section className="stats">
        {cards.map(([Icon, title, n, unit, note, color]) => (
          <article key={title}>
            <div className="row">
              {title}
              <b className="ico" style={{ color, background: color + "12" }}>
                <Icon size={19} />
              </b>
            </div>
            <strong>
              {n} <small>{unit}</small>
            </strong>
            <small>{note}</small>
          </article>
        ))}
      </section>
      <div className="grid">
        <article>
          <div className="row">
            <h2>챔버별 불량률</h2>
            <small>단위 %</small>
          </div>
          <div className="chambers">
            {d.by_chamber.map((c) => (
              <Link
                key={c.chamber}
                to={path + "chamber=" + c.chamber + "&result=FAIL"}
              >
                <b>챔버 {c.chamber}</b>
                <div className="track">
                  <i style={{ width: c.fail_rate_pct + "%" }} />
                </div>
                <strong>{fmt(c.fail_rate_pct)}%</strong>
                <small>
                  {c.fail} / {c.total}장
                </small>
              </Link>
            ))}
          </div>
          <small>챔버를 선택하면 불량 웨이퍼 목록으로 이동합니다.</small>
        </article>
        <article>
          <div className="row">
            <h2>AI 예측 분포</h2>
            <small>시나리오별 · 장</small>
          </div>
          <div className="distribution">
            <div
              className="ring"
              style={{ background: "conic-gradient(" + ring + ")" }}
            >
              <div>
                <small>전체 웨이퍼</small>
                <strong>{fmt(s.total_wafers)}</strong>
              </div>
            </div>
            <div>
              {d.by_predicted_scenario.map(({ scenario: k, count }, i) => (
                <Link
                  className="legend"
                  key={k}
                  to={path + "predicted_scenario=" + k}
                >
                  <i style={{ background: colors[i] }} />
                  {k} {names[k]}
                  <b>{count}</b>
                </Link>
              ))}
            </div>
          </div>
        </article>
      </div>
      <article>
        <div className="row">
          <h2>로트별 공정 추이</h2>
          <div className="actions">
            <select
              aria-label="추이 지표"
              value={metric}
              onChange={(e) => change(e.target.value as typeof metric)}
            >
              {Object.entries(metrics).map(([k, v]) => (
                <option key={k} value={k}>
                  {v}
                </option>
              ))}
            </select>
            <select
              aria-label="표시 로트"
              value={range}
              onChange={(e) => limit(+e.target.value)}
            >
              <option value={30}>마지막 30개</option>
              <option value={0}>전체 로트</option>
            </select>
          </div>
        </div>
        <ResponsiveContainer width="100%" height={225}>
          <AreaChart
            data={d.lot_trend
              .slice(-range)
              .map((t) => ({
                ...t,
                failRate: +((t.fail / t.total) * 100).toFixed(2),
              }))}
            margin={{ top: 22, right: 28, left: -15 }}
          >
            <defs>
              <linearGradient id="trend" x1="0" y1="0" x2="0" y2="1">
                <stop stopColor="#6557ef" stopOpacity=".22" />
                <stop offset="1" stopColor="#6557ef" stopOpacity=".01" />
              </linearGradient>
            </defs>
            <CartesianGrid vertical={false} strokeDasharray="4 4" />
            <XAxis dataKey="lot_id" minTickGap={22} />
            <YAxis />
            <Tooltip />
            <Area
              type="linear"
              dataKey={metric}
              name={metrics[metric]}
              stroke="#594bea"
              strokeWidth={2.5}
              fill="url(#trend)"
              isAnimationActive={false}
            />
          </AreaChart>
        </ResponsiveContainer>
      </article>
    </>
  );
}
