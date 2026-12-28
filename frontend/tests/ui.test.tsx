// @vitest-environment jsdom
import { it, expect, vi, afterEach } from "vitest";
import { render, cleanup } from "@testing-library/react";
import { api, ApiError, type Settings } from "../src/api/client";
import { validate } from "../src/pages/Settings";
import { Notice, Probs, ids } from "../src/components/UI";
import {
  makeSurfaceData,
  spacedLabels,
} from "../src/components/WaferSurface3D";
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
it("builds the 3D wafer surface from the same interpolation as the 2D map", () => {
  // A tilted plane, which the thin-plate spline reproduces exactly.
  const points = [-100, -50, 0, 50, 100].flatMap((x_mm, i) =>
    [-100, -50, 0, 50, 100].map((y_mm, j) => ({
      point_id: i * 5 + j + 1,
      radius_mm: Math.hypot(x_mm, y_mm),
      x_mm,
      y_mm,
      thickness_nm: 100 + (3 * x_mm) / 150,
    })),
  );
  const surface = makeSurfaceData(points)!;
  const { positions, uvs } = surface;
  expect(surface.mean).toBeCloseTo(100);
  expect(positions).toHaveLength((1 + 48 * 128) * 3);
  expect(Math.max(...surface.indices)).toBe(48 * 128);
  expect(positions[1]).toBeCloseTo(0);
  expect(uvs[1]).toBe(0.25);
  // First vertex of the outermost ring sits at (1, 0) wafer radii: 103 nm.
  const edge = 1 + 47 * 128;
  expect(positions[edge * 3]).toBeCloseTo(1);
  expect(positions[edge * 3 + 1]).toBeCloseTo(3);
  expect(Math.floor(uvs[edge * 2] * 9)).toBe(6);
  expect(uvs[edge * 2 + 1]).toBe(0.75);
  expect(surface.lo).toBeCloseTo(97);
  expect(surface.hi).toBeCloseTo(103);
  expect(makeSurfaceData(points.slice(0, 2))).toBeNull();
});
it("hides axis labels that would overlap", () => {
  expect(spacedLabels([40, 30, 20, 10, 0], 15)).toEqual([
    true,
    false,
    true,
    false,
    true,
  ]);
  expect(spacedLabels([40, 20, 0], 15)).toEqual([true, true, true]);
  expect(spacedLabels([], 15)).toEqual([]);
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
