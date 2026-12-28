// @vitest-environment jsdom
import { it, expect, vi, afterEach } from "vitest";
import { render, cleanup } from "@testing-library/react";
import { api, ApiError, type Settings } from "../src/api/client";
import { validate } from "../src/pages/Settings";
import { Notice, Probs, ids } from "../src/components/UI";
import { BrandLockup, BrandMark } from "../src/components/BrandLogo";
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});
it("reports validation errors and code", () => {
  const view = render(
    <Notice
      error={
        new ApiError(403, {
          error_code: "TEST_SPLIT_LOCKED",
          message: "평가 잠금",
          detail: {},
        })
      }
    />,
  );
  expect(view.getByRole("alert").textContent).toContain("TEST_SPLIT_LOCKED");
});
it("shows all nine scenarios, including zero and a zero change on hold", () => {
  const p = Object.fromEntries(ids.map((k) => [k, k === "C02" ? 1 : 0]));
  const view = render(<Probs p={p} before={p} />);
  expect(view.getAllByText("0%p")).toHaveLength(9);
  expect(view.getAllByText("0%")).toHaveLength(8);
});
it("rejects downtime longer than duration and zero fee with zero downtime", () => {
  const t = {
    test_id: "T01",
    duration_min: 10,
    downtime_min: 11,
    fee_krw10k: 0,
  };
  const settings = { test_catalog: [t] } as Settings;
  expect(validate(settings)).toContain("초과");
  t.downtime_min = 0;
  expect(validate(settings)).toContain("동시에");
  t.fee_krw10k = 1;
  expect(validate(settings)).toBe("");
});
it("forces validation split in both simulation calls", async () => {
  const mock = vi.fn(
    async (_url: string, _options: RequestInit) => new Response("{}"),
  );
  vi.stubGlobal("fetch", mock);
  await api.simulate({ split: "test" });
  await api.sensitivity({ split: "test" });
  for (const [, options] of mock.mock.calls)
    expect(JSON.parse(String(options.body)).split).toBe("val");
});
it("converts common server error", async () => {
  vi.stubGlobal(
    "fetch",
    async () =>
      new Response(
        JSON.stringify({
          error_code: "CASE_NOT_FOUND",
          message: "없는 사례",
          detail: {},
        }),
        { status: 404 },
      ),
  );
  await expect(api.detail("bad", "direct_nine_scenario")).rejects.toMatchObject(
    { status: 404, message: "없는 사례" },
  );
});
it("renders the FabCheck brand lockup and simplified vs full marks", () => {
  const lockup = render(<BrandLockup />);
  expect(lockup.getByLabelText("FabCheck").textContent).toBe("FabCheck");
  expect(lockup.container.querySelectorAll("circle")).toHaveLength(5);

  cleanup();
  const full = render(<BrandMark variant="light" />);
  expect(full.container.querySelectorAll("circle")).toHaveLength(9);
  expect(full.container.querySelectorAll("path")).toHaveLength(3);
});
