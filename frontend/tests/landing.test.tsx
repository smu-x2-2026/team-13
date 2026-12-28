// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { act, cleanup, fireEvent, render } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import Landing from "../src/pages/Landing";
import { steps } from "../src/landing/steps";
import { wafers } from "../src/landing/wafers";

vi.mock("../src/landing/HeroSurface", () => ({ default: () => null }));

let reduced = false;
beforeEach(() => {
  vi.stubGlobal("matchMedia", (query: string) => ({
    matches: query.includes("reduced-motion") && reduced,
  }));
  vi.stubGlobal(
    "IntersectionObserver",
    class {
      observe() {}
      disconnect() {}
    },
  );
  vi.stubGlobal("scrollTo", () => {});
});
afterEach(() => {
  cleanup();
  vi.useRealTimers();
  vi.unstubAllGlobals();
  vi.unstubAllEnvs();
});
async function open(reduce: boolean) {
  reduced = reduce;
  const view = render(
    <MemoryRouter>
      <Landing />
    </MemoryRouter>,
  );
  await act(async () => {});
  return view;
}

it("keeps 49 synthetic points per wafer and valid probabilities", () => {
  for (const points of Object.values(wafers)) expect(points).toHaveLength(49);
  for (const step of steps)
    for (const p of [step.actual, step.test?.other]) {
      if (!p) continue;
      const sum = Object.values(p).reduce((a, b) => a + b, 0);
      expect(Math.min(...Object.values(p))).toBeGreaterThanOrEqual(0);
      expect(sum).toBeGreaterThan(85);
      expect(sum).toBeLessThanOrEqual(100.1);
    }
});
it("links into the app and marks the page only while it is shown", async () => {
  const view = await open(false);
  const links = view.getAllByRole("link", { name: "웨이퍼 진단 시작하기" });
  expect(links.map((a) => a.getAttribute("href"))).toEqual(
    Array(3).fill("/dashboard"),
  );
  expect(document.documentElement.className).toBe("landing-page");
  view.unmount();
  expect(document.documentElement.className).toBe("");
});
it("reveals the causes only after the extra test has run", async () => {
  const view = await open(false);
  vi.useFakeTimers();
  const result = view.container.querySelector(".result")!;
  const button = view.getByRole("button", { name: "추가 검사로 원인 확인" });
  fireEvent.click(button);
  expect(button.textContent).toBe("추가 검사 중…");
  expect(result.getAttribute("aria-hidden")).toBe("true");
  act(() => vi.advanceTimersByTime(1400));
  expect(result.getAttribute("aria-hidden")).toBe("false");
  act(() => vi.advanceTimersByTime(1100));
  expect(button.textContent).toBe("다시 보기");
  fireEvent.click(button);
  expect(result.getAttribute("aria-hidden")).toBe("true");
});
it("updates the probabilities for the other outcome and back", async () => {
  const view = await open(false);
  const outcomes = view.getByRole("group", { name: "계측기 교차 측정 결과" });
  const [normal, abnormal] = outcomes.querySelectorAll("button");
  const panel = view.container.querySelector(".panel")!;
  fireEvent.click(abnormal);
  expect(abnormal.getAttribute("aria-pressed")).toBe("true");
  expect(panel.textContent).toContain("히터+계측기4→53%");
  expect(panel.textContent).toContain("실제 결과를 누르면 돌아옵니다");
  fireEvent.click(normal);
  expect(panel.textContent).not.toContain("히터+계측기");
  expect(panel.textContent).toContain("39→42%");
  expect(panel.textContent).toContain("5만 원");
});
it("shows finished content at once with reduced motion", async () => {
  const view = await open(true);
  expect(view.container.querySelector(".panel")).toBeNull();
  expect(view.container.querySelectorAll(".inline")).toHaveLength(4);
  expect(
    [...view.container.querySelectorAll(".num [aria-hidden]")].map(
      (e) => e.textContent,
    ),
  ).toEqual(["214만 원", "234만 원", "263만 원", "350만 원"]);
  fireEvent.click(view.getByRole("button", { name: "추가 검사로 원인 확인" }));
  view.getByRole("button", { name: "다시 보기" });
});
it("wakes the server only in a deployed build", async () => {
  const mock = vi.fn(async (_url: string) => new Response("{}"));
  vi.stubGlobal("fetch", mock);
  (await open(false)).unmount();
  expect(mock).not.toHaveBeenCalled();
  vi.stubEnv("PROD", true);
  await open(false);
  expect(mock).toHaveBeenCalledTimes(1);
  expect(mock.mock.calls[0][0]).toMatch(/\/api\/health$/);
});
