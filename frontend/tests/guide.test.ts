import { expect, it } from "vitest";
import { josa, place, resolve } from "../src/components/guideLogic";
const guideCase = "V2CASE01484";
const at = (change: Partial<Parameters<typeof resolve>[0]>) =>
  resolve({
    path: "/dashboard",
    id: null,
    case: null,
    hash: "",
    phase: "on",
    guideCase,
    ...change,
  });
const session = (tests: number, status = "IN_PROGRESS", case_id = guideCase) =>
  ({ case_id, status, history: Array(tests).fill({}) }) as never;
it("takes the guide step from the page", () => {
  const wafer = { path: "/wafers", id: guideCase };
  expect(at({})).toBe("chamber");
  expect(at({ path: "/wafers" })).toBe("pick");
  expect(at({ ...wafer, phase: "map" })).toBe("map");
  expect(at({ ...wafer, phase: "surface" })).toBe("surface");
  expect(at({ ...wafer, phase: "continue" })).toBe("cause");
  expect(at({ path: "/sessions", case: guideCase })).toBe("start");
  const board = { path: "/sessions", id: "s" };
  expect(at(board)).toBe("wait");
  expect(at({ ...board, session: session(0) })).toBe("test");
  expect(at({ ...board, session: session(1) })).toBe("changed");
  expect(at({ ...board, session: session(1), phase: "continue" })).toBe("test");
  const over = { ...board, session: session(3, "RESOLVED") };
  expect(at(over)).toBe("result");
  expect(at({ ...over, hash: "#report" })).toBe("report");
});
it("ends the guide on any other page, wafer or session", () => {
  expect(at({ path: "/performance" })).toBe("off");
  expect(at({ path: "/wafers", id: "V2CASE00001" })).toBe("off");
  expect(at({ path: "/sessions" })).toBe("off");
  expect(
    at({
      path: "/sessions",
      id: "s",
      session: session(0, "IN_PROGRESS", "V2CASE00001"),
    }),
  ).toBe("off");
});
it("picks the particle from the last syllable", () => {
  expect(josa("히터 온도", "이", "가")).toBe("히터 온도가");
  expect(josa("가스 공급", "을", "를")).toBe("가스 공급을");
});
it("keeps the bubble on screen and off the control", () => {
  const size = { width: 340, height: 200 };
  const spot = { left: 200, top: 0, width: 1100, height: 700 };
  const target = { left: 210, top: 300, width: 1080, height: 50 };
  const p = place(size, spot, target, 1366, 768);
  expect(p.left + size.width).toBeLessThanOrEqual(1366);
  expect(p.top + size.height).toBeLessThanOrEqual(768);
  expect(p.top + size.height <= 300 || p.top >= 350).toBe(true);
});
