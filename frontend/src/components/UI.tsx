import { ApiError, type Model } from "../api/client";
import { AlertCircle } from "lucide-react";
export const names: Record<string, string> = {
  C00: "정상",
  C01: "히터 온도",
  C02: "가스 공급",
  C03: "샤워헤드",
  C04: "압력 제어",
  C05: "두께 계측",
  M01: "샤워헤드 + 압력",
  M02: "히터 + 가스",
  M03: "히터 + 계측",
};
export const tests: Record<
  string,
  { name: string; short: string; cause: string }
> = {
  T01: { name: "웨이퍼 온도 분포 측정", short: "온도 측정", cause: "C01" },
  T02: { name: "가스 유량 검증", short: "유량 검증", cause: "C02" },
  T03: {
    name: "샤워헤드 분사 · 막힘 점검",
    short: "샤워헤드 점검",
    cause: "C03",
  },
  T04: {
    name: "압력계 대조 · 밸브 응답 확인",
    short: "압력계 대조",
    cause: "C04",
  },
  T05: {
    name: "다른 계측기로 두께 교차 측정",
    short: "두께 교차 측정",
    cause: "C05",
  },
};
export const ids = Object.keys(names);
export const fmt = (x: number, d = 2) =>
  x.toLocaleString("ko-KR", { maximumFractionDigits: d });
export const pct = (x: number) => fmt(100 * x) + "%";
export function Notice({
  error,
  loading = false,
}: {
  error?: Error | null;
  loading?: boolean;
}) {
  if (error)
    return (
      <div role="alert" className="alert">
        <AlertCircle size={17} />
        {error.message} {error instanceof ApiError && error.response.error_code}
      </div>
    );
  return loading ? <p role="status">데이터를 불러오는 중…</p> : null;
}
export function Models({
  value,
  onChange,
}: {
  value: Model;
  onChange: (v: Model) => void;
}) {
  return (
    <label className="model">
      원인 추정 모델
      <select value={value} onChange={(e) => onChange(e.target.value as Model)}>
        <option value="direct_nine_scenario">9개 시나리오 직접 분류</option>
        <option value="multilabel_converted9">멀티라벨 변환</option>
      </select>
    </label>
  );
}
export function Probs({
  p,
  before,
}: {
  p: Record<string, number>;
  before?: Record<string, number>;
}) {
  return (
    <div>
      {ids.map((k) => (
        <div key={k} className="prob" data-scenario={k}>
          <span>
            {k} · {names[k]}
          </span>
          <div className="track">
            <i style={{ width: p[k] * 100 + "%" }} />
            {before && <em style={{ left: before[k] * 100 + "%" }} />}
          </div>
          <strong>{pct(p[k])}</strong>
          {before && <small>{fmt((p[k] - before[k]) * 100)}%p</small>}
        </div>
      ))}
      {before && (
        <small>검은 선은 직전 단계 확률, 오른쪽은 변동 폭입니다.</small>
      )}
    </div>
  );
}
export function TestName({ id, official }: { id: string; official: string }) {
  const { name, cause } = tests[id];
  return (
    <>
      <h3 className="test-name">
        <span className="help" tabIndex={0} aria-describedby="test-help">
          {name}
        </span>
        <span className="tooltip" role="tooltip" id="test-help">
          정식 이름: {official}
        </span>{" "}
        <small>{id}</small>
      </h3>
      <p>
        <strong>
          {cause} {names[cause]}
        </strong>{" "}
        문제가 맞는지 확인하는 검사입니다.
      </p>
    </>
  );
}
export const demo = "V2CASE00223";
