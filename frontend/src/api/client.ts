import type { components, paths } from "./types";
export type S = components["schemas"];
export type Model = S["InitialInferenceSchema"]["model_key"];
export type Session = S["SessionResponse"];
// GET and PUT responses include the defaults materialized by Pydantic.
export type Settings = Required<S["AppSettingsSchema"]>;
export type Cases = NonNullable<
  paths["/api/cases"]["get"]["parameters"]["query"]
>;
export interface ErrorResponse {
  error_code: string;
  message: string;
  detail: Record<string, unknown>;
}
export class ApiError extends Error {
  constructor(
    public status: number,
    public response: ErrorResponse,
  ) {
    super(response.message);
  }
}
const base = (
  import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000"
).replace(/\/+$/, "");
async function response(
  path: string,
  body?: unknown,
  method = body === undefined ? "GET" : "POST",
) {
  let res: Response;
  try {
    res = await fetch(base + "/api" + path, {
      method,
      headers: body === undefined ? {} : { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
  } catch {
    throw new ApiError(0, {
      error_code: "NETWORK",
      message: "서버에 연결하지 못했습니다. 백엔드 실행 상태를 확인하세요.",
      detail: {},
    });
  }
  if (!res.ok) {
    const e = await res.json().catch(() => null);
    throw new ApiError(res.status, {
      error_code: e?.error_code ?? "HTTP_ERROR",
      message: e?.message ?? "요청을 처리하지 못했습니다.",
      detail: e?.detail ?? {},
    });
  }
  return res;
}
async function request<T>(
  path: string,
  body?: unknown,
  method?: string,
): Promise<T> {
  return (await response(path, body, method)).json();
}
export const direct: Model = "direct_nine_scenario";
const session = (id: string) => "/sessions/" + encodeURIComponent(id);
export const api = {
  health: () => request<S["HealthResponse"]>("/health"),
  dashboard: (split: S["DashboardResponse"]["split"]) =>
    request<S["DashboardResponse"]>(
      "/dashboard?split=" + split + "&model_key=" + direct,
    ),
  cases: (q: Cases) =>
    request<S["CaseListResponse"]>(
      "/cases?" +
        new URLSearchParams(
          Object.entries(q)
            .filter(([, v]) => v != null && v !== "")
            .map(([k, v]) => [k, String(v)]),
        ),
    ),
  detail: (id: string, model: Model) =>
    request<S["CaseDetailResponse"]>(
      "/cases/" + encodeURIComponent(id) + "?model_key=" + model,
    ),
  predict: (body: S["PredictRequest"]) =>
    request<S["PredictResponse"]>("/predict", body),
  sessions: () => request<S["SessionListItemSchema"][]>("/sessions?limit=200"),
  session: (id: string) => request<Session>(session(id)),
  start: (body: S["CreateSessionRequest"]) =>
    request<Session>("/sessions", body),
  step: (id: string, body: S["SessionStepRequest"]) =>
    request<Session>(session(id) + "/step", body),
  preview: (id: string, body: S["SimulateStepRequest"]) =>
    request<S["SessionStepRequest"]["outcome"]>(session(id) + "/preview-step", body),
  async export(id: string, format: "markdown" | "csv") {
    const file = await (
      await response(session(id) + "/export?format=" + format)
    ).blob();
    const link = document.createElement("a");
    link.href = URL.createObjectURL(file);
    link.download = id + (format === "csv" ? ".csv" : ".md");
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 30000);
  },
  simulate: (body: S["SimulateRequest"]) =>
    request<S["SimulateResponse"]>("/simulate", { ...body, split: "val" }),
  sensitivity: (body: S["SensitivityRequest"]) =>
    request<S["SensitivityResponse"]>("/simulate/sensitivity", {
      ...body,
      split: "val",
    }),
  settings: () => request<Settings>("/settings"),
  save: (body: S["AppSettingsSchema"]) =>
    request<Settings>("/settings", body, "PUT"),
  reset: () => request<Settings>("/settings/reset", undefined, "POST"),
};
