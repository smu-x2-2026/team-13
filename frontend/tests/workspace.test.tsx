// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { act, cleanup, fireEvent, render } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { MemoryRouter } from "react-router-dom";
import Workspace from "../src/Workspace";

const settings = {
  downtime_rate_krw10k_per_min: 1,
  confidence_threshold: 0.9,
  max_tests: 5,
  max_budget_krw10k: null,
  max_time_min: null,
  default_model_key: "direct_nine_scenario",
  test_catalog: [],
};
let health: () => Promise<Response>;
const ok = (demo_mode: boolean) => async () =>
  new Response(JSON.stringify({ dataset_version: "v2", demo_mode }));
const down = async () => new Response("", { status: 503 });
const wait = (ms: number) => act(() => vi.advanceTimersByTimeAsync(ms));

beforeEach(() => {
  vi.useFakeTimers();
  vi.stubGlobal("scrollTo", () => {});
  vi.stubGlobal("fetch", (url: string) =>
    url.endsWith("/health")
      ? health()
      : Promise.resolve(new Response(JSON.stringify(settings))),
  );
});
afterEach(() => {
  cleanup();
  vi.useRealTimers();
  vi.unstubAllGlobals();
  vi.unstubAllEnvs();
});
async function open() {
  const view = render(
    <QueryClientProvider client={new QueryClient()}>
      <MemoryRouter initialEntries={["/settings"]}>
        <Workspace />
      </MemoryRouter>
    </QueryClientProvider>,
  );
  await wait(100);
  return view;
}

it("makes settings read-only and shows the notice in a public demo", async () => {
  health = ok(true);
  const view = await open();
  view.getByText(/공개 데모입니다/);
  view.getByText("공개 데모에서는 설정을 바꿀 수 없습니다.");
  expect(view.container.querySelector("fieldset")!.disabled).toBe(true);
  expect(view.queryByRole("button", { name: "설정 저장" })).toBeNull();
});
it("keeps settings editable outside the demo", async () => {
  health = ok(false);
  const view = await open();
  expect(view.queryByText(/공개 데모/)).toBeNull();
  expect(view.container.querySelector("fieldset")!.disabled).toBe(false);
  view.getByRole("button", { name: "설정 저장" });
});
it("waits for a sleeping deployed server and then opens the page", async () => {
  vi.stubEnv("PROD", true);
  health = down;
  const view = await open();
  view.getByText("서버에 연결하는 중…");
  await wait(9000);
  view.getByText(/서버를 시작하는 중입니다/);
  health = ok(false);
  await wait(3100);
  view.getByRole("button", { name: "설정 저장" });
});
it("reports a failed connection and connects again on request", async () => {
  health = down;
  const view = await open();
  await wait(3100);
  expect(view.getByRole("alert").textContent).toContain("연결하지 못했습니다");
  health = ok(false);
  fireEvent.click(view.getByRole("button", { name: "다시 시도" }));
  await wait(100);
  view.getByRole("button", { name: "설정 저장" });
});
