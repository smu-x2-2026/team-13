import { useState } from "react";
import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import { api, type Settings as Config } from "../api/client";
import { Notice } from "../components/UI";
export function validate(c: Config) {
  for (const t of c.test_catalog) {
    if (t.downtime_min > t.duration_min)
      return t.test_id + " 정지시간은 소요시간을 초과할 수 없습니다.";
    if (!t.downtime_min && !t.fee_krw10k)
      return (
        t.test_id + " 직접비와 정지시간을 동시에 0으로 설정할 수 없습니다."
      );
  }
  return "";
}
export default function Settings({ readOnly = false }: { readOnly?: boolean }) {
  const cache = useQueryClient();
  const q = useQuery({
    queryKey: ["settings"],
    queryFn: api.settings,
    staleTime: Infinity,
  });
  const [message, notify] = useState("");
  const m = useMutation({
    mutationFn: (v: Config | null) => (v ? api.save(v) : api.reset()),
    onSuccess: (v, body) => {
      cache.setQueryData(["settings"], v);
      notify(body ? "설정을 저장했습니다." : "기본값으로 초기화했습니다.");
    },
  });
  const d = q.data;
  if (!d) return <Notice error={q.error} loading />;
  const columns = ["fee_krw10k", "duration_min", "downtime_min"] as const;
  return (
    <form
      key={q.dataUpdatedAt}
      onChange={() => {
        notify("");
        m.reset();
      }}
      onSubmit={(e) => {
        e.preventDefault();
        const f = new FormData(e.currentTarget);
        const optional = (key: string) =>
          f.get(key) === "" ? null : Number(f.get(key));
        const v = {
          ...d,
          default_model_key: f.get("model") as Config["default_model_key"],
          max_tests: Number(f.get("tests")),
          confidence_threshold: Number(f.get("threshold")) / 100,
          downtime_rate_krw10k_per_min: Number(f.get("rate")),
          max_budget_krw10k: optional("budget"),
          max_time_min: optional("time"),
          test_catalog: d.test_catalog.map((t) => {
            const item = { ...t };
            for (const k of columns) item[k] = Number(f.get(t.test_id + k));
            return item;
          }),
        };
        const err = validate(v);
        if (err) {
          notify(err);
          return;
        }
        m.mutate(v);
      }}
    >
      <fieldset disabled={readOnly || m.isPending}>
        <article>
          <h2>검사 비용 및 시간</h2>
          <p>
            정지시간은 소요시간 이하여야 하며 직접비와 정지시간을 모두 0으로
            지정할 수 없습니다.
          </p>
          <div className="scroll">
            <table>
              <thead>
                <tr>
                  <th>검사</th>
                  <th>직접비 (만 원)</th>
                  <th>소요시간 (분)</th>
                  <th>정지시간 (분)</th>
                </tr>
              </thead>
              <tbody>
                {d.test_catalog.map((t) => (
                  <tr key={t.test_id}>
                    <td>
                      {t.test_id} · {t.test_name}
                    </td>
                    {columns.map((k) => (
                      <td key={k}>
                        <input
                          aria-label={t.test_id + " " + k}
                          type="number"
                          required
                          min="0"
                          step="any"
                          name={t.test_id + k}
                          defaultValue={t[k]}
                        />
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </article>
        <article>
          <h2>진단 기본값</h2>
          <div className="inputs">
            <label>
              정지 손실 (만 원/분)
              <input
                type="number"
                name="rate"
                required
                min="0"
                max="100"
                step="any"
                defaultValue={d.downtime_rate_krw10k_per_min}
              />
            </label>
            <label>
              종료 신뢰도 (50% 이상 100% 미만)
              <input
                type="number"
                name="threshold"
                required
                min="50"
                max="99.99999999999999"
                step="any"
                defaultValue={d.confidence_threshold * 100}
              />
            </label>
            <label>
              최대 검사 횟수 (1~5)
              <input
                type="number"
                name="tests"
                required
                min="1"
                max="5"
                defaultValue={d.max_tests}
              />
            </label>
            <label>
              최대 예산 (만 원)
              <input
                type="number"
                name="budget"
                min="1e-300"
                step="any"
                placeholder="제한 없음"
                defaultValue={d.max_budget_krw10k ?? ""}
              />
            </label>
            <label>
              최대 시간 (분)
              <input
                type="number"
                name="time"
                min="1e-300"
                step="any"
                placeholder="제한 없음"
                defaultValue={d.max_time_min ?? ""}
              />
            </label>
            <label>
              기본 모델
              <select name="model" defaultValue={d.default_model_key}>
                <option value="direct_nine_scenario">
                  9개 시나리오 직접 분류
                </option>
                <option value="multilabel_converted9">멀티라벨 변환</option>
              </select>
            </label>
          </div>
        </article>
        <Notice error={m.error} />
        {message && (
          <p className={m.isSuccess ? "badge PASS" : "alert"} role="status">
            {message}
          </p>
        )}
        {readOnly ? (
          <p>공개 데모에서는 설정을 바꿀 수 없습니다.</p>
        ) : (
          <div className="actions">
            <button className="primary">설정 저장</button>
            <button
              type="button"
              onClick={() => {
                if (confirm("저장된 전체 검사 설정을 기본값으로 초기화할까요?"))
                  m.mutate(null);
              }}
            >
              기본값 초기화
            </button>
          </div>
        )}
      </fieldset>
    </form>
  );
}
