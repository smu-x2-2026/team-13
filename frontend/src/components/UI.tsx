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
    <select
      aria-label="추론 모델"
      value={value}
      onChange={(e) => onChange(e.target.value as Model)}
    >
      <option value="direct_nine_scenario">9개 시나리오 직접 분류</option>
      <option value="multilabel_converted9">멀티라벨 변환</option>
    </select>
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
        <div key={k} className="prob">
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
export const demo = "V2CASE00223";
