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
// The public demo server keeps no sessions. This browser stores what was entered
// and sends it with each request, and the server calculates the session again.
interface SavedSession {
  replay: {
    session_id: string;
    created_at: string;
    request: S["CreateSessionRequest"];
    steps: { test_id: string; outcome: string; at: string }[];
  };
  item: S["SessionListItemSchema"];
}
const storageKey = "fabcheck-sessions";
let demo = false;
let unsaved: SavedSession[] = [];
function savedSessions(): SavedSession[] {
  try {
    return JSON.parse(localStorage.getItem(storageKey) ?? "null") ?? unsaved;
  } catch {
    // Storage may be blocked; sessions then last until the page reloads.
    return unsaved;
  }
}
function save(s: Session, request?: S["CreateSessionRequest"]) {
  if (!demo) return s;
  const all = savedSessions();
  const known = all.find((v) => v.replay.session_id === s.session_id);
  const start = request ?? known?.replay.request;
  if (!start) return s;
  const { session_id, created_at } = s;
  unsaved = [
    {
      replay: {
        session_id,
        created_at,
        request: start,
        steps: s.history.map((h) => ({
          test_id: h.test_id,
          outcome: h.outcome,
          at: h.created_at,
        })),
      },
      item: {
        session_id,
        created_at,
        case_id: s.case_id,
        model_key: s.model_key,
        status: s.status,
        stop_reason: s.stop_reason,
        predicted_scenario: s.predicted_scenario,
        top_probability: s.top_probability,
        total_cost_krw10k: s.costs.total_cost_krw10k,
        n_tests: s.history.length,
        updated_at: s.updated_at,
      },
    },
    ...all.filter((v) => v !== known),
  ].slice(0, 50);
  try {
    localStorage.setItem(storageKey, JSON.stringify(unsaved));
  } catch {
    // See above.
  }
  return s;
}
function replayHeader(id: string): Record<string, string> {
  if (!demo) return {};
  const saved = savedSessions().find((v) => v.replay.session_id === id);
  if (!saved)
    throw new ApiError(404, {
      error_code: "SESSION_NOT_FOUND",
      message: "이 브라우저에 저장된 점검 이력이 없습니다.",
      detail: { session_id: id },
    });
  return { "X-Session-Replay": JSON.stringify(saved.replay) };
}
async function response(
  path: string,
  body?: unknown,
  method = body === undefined ? "GET" : "POST",
  headers: Record<string, string> = {},
) {
  let res: Response;
  try {
    res = await fetch(base + "/api" + path, {
      method,
      headers: {
        ...(body !== undefined && { "Content-Type": "application/json" }),
        ...headers,
      },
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
async function session<T>(id: string, path = "", body?: unknown): Promise<T> {
  return (await sessionResponse(id, path, body)).json();
}
const sessionResponse = async (id: string, path: string, body?: unknown) =>
  response(
    "/sessions/" + encodeURIComponent(id) + path,
    body,
    undefined,
    replayHeader(id),
  );
export const api = {
  async health() {
    const health = await request<S["HealthResponse"]>("/health");
    demo = health.demo_mode;
    return health;
  },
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
  sessions: async () =>
    demo
      ? savedSessions().map((v) => v.item)
      : request<S["SessionListItemSchema"][]>("/sessions?limit=200"),
  session: (id: string) => session<Session>(id),
  start: async (body: S["CreateSessionRequest"]) =>
    save(await request<Session>("/sessions", body), body),
  step: async (id: string, body: S["SessionStepRequest"]) =>
    save(await session<Session>(id, "/step", body)),
  preview: (id: string, body: S["SimulateStepRequest"]) =>
    session<S["SessionStepRequest"]["outcome"]>(id, "/preview-step", body),
  async export(id: string, format: "markdown" | "csv") {
    const file = await (
      await sessionResponse(id, "/export?format=" + format)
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
