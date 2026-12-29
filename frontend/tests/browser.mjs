import { chromium } from "@playwright/test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
if (process.env.FABCHECK_ISOLATED_DB !== "yes")
  throw Error("Use an isolated verification DB before running this test.");
const browser = await chromium.launch({
  channel: process.env.CHANNEL || "msedge",
});
const p = await browser.newPage({ viewport: { width: 1366, height: 940 } });
// The first-visit guide has its own test in guide.mjs.
await p.addInitScript(() => localStorage.setItem("fabcheck-guide-seen", "yes"));
const errors = [];
p.on("pageerror", (e) => errors.push(e.message));
p.setDefaultTimeout(15000);
const click = (name) => p.getByRole("button", { name, exact: true }).click();
const link = (name) => p.getByRole("link", { name, exact: true }).click();
const result = async (path, fn, method = "POST") => {
  const [r] = await Promise.all([
    p.waitForResponse(
      (r) =>
        new URL(r.url()).pathname === path && r.request().method() === method,
      { timeout: 240000 },
    ),
    fn(),
  ]);
  assert.equal(r.status(), 200, await r.text());
  return r.json();
};
try {
  const base = process.env.FABCHECK_TEST_URL || "http://127.0.0.1:5173";
  await p.goto(base + "/dashboard");
  await p.locator(".ring").waitFor();
  await p.getByText("● 서버 연결됨").waitFor();
  assert.equal(await p.locator(".stats svg").count(), 0);
  assert.equal(await p.locator("header").count(), 0);
  await p.locator(".title").getByText("● 서버 연결됨").waitFor();
  await link("Wafer Analysis");
  await click("시연 사례");
  const map = p.getByRole("img", {
    name: "RBF 2D 두께 분포도와 외곽 외삽 영역",
  });
  const overlay = p.locator(".wafer-overlay g");
  await map.waitFor();
  assert(
    await map.evaluate((svg) => {
      const wafer = svg.querySelector("clipPath circle");
      const sampled = svg.querySelector("mask polygon");
      const paths = [...svg.querySelectorAll("g[clip-path] path")];
      const edge = new DOMPoint(156, 8);
      return (
        sampled.isPointInFill(new DOMPoint(156, 156)) &&
        !sampled.isPointInFill(edge) &&
        wafer.isPointInFill(edge) &&
        !wafer.isPointInFill(new DOMPoint(156, 4)) &&
        !!svg.querySelector("rect[mask]") &&
        paths.some((path) => path.isPointInFill(new DOMPoint(156, 156)))
      );
    }),
  );
  assert.equal(await overlay.count(), 0);
  assert.equal(
    await p.getByRole("list", { name: "두께 구간" }).locator("li").count(),
    9,
  );
  const toggle = p.getByRole("checkbox", { name: "측정점 표시" });
  assert(!(await toggle.isChecked()));
  await toggle.check();
  assert.equal(await overlay.count(), 49);
  await toggle.uncheck();
  assert.equal(await overlay.count(), 0);
  await click("3D 표면");
  const surface = p.getByRole("img", {
    name: "RBF 3D 두께 표면과 외곽 외삽 영역",
  });
  await surface.waitFor();
  await p.locator("canvas[data-vertices='6145']").waitFor();
  assert.equal(await map.count(), 0);
  assert.equal(
    await p.getByRole("list", { name: "두께 구간" }).locator("li").count(),
    9,
  );
  const lower = p.getByRole("button", { name: "높이 과장 줄이기" });
  const raise = p.getByRole("button", { name: "높이 과장 늘리기" });
  await lower.click();
  await p.getByText("1 nm를 약 2.3 mm로 과장").waitFor();
  assert(await lower.isDisabled());
  for (let i = 0; i < 7; i++) await raise.click();
  await p.getByText("1 nm를 약 18.0 mm로 과장").waitFor();
  assert(await raise.isDisabled());
  for (let i = 0; i < 4; i++) await lower.click();
  await p.getByText("1 nm를 약 9.0 mm로 과장").waitFor();
  for (const name of ["시점 확대", "시점 축소", "시점 초기화"])
    await click(name);
  await surface.screenshot({ path: ".local/wafer-3d.png" });
  await click("2D 분포도");
  await map.waitFor();
  assert.equal(await surface.count(), 0);
  await click("49점 보기");
  assert.equal(await p.locator(".wafer g").count(), 49);
  await click("2D 분포도");
  assert.equal(await overlay.count(), 0);
  await toggle.check();
  assert.equal(await overlay.count(), 49);
  assert.equal(await p.locator(".prob").count(), 9);
  assert.equal(await p.locator(".deviations dd").count(), 3);
  const modelSelect = p.getByLabel("원인 추정 모델");
  const detailPath = "/api/cases/V2CASE00223";
  const fetchConverted = p.waitForResponse((response) => {
    const url = new URL(response.url());
    return (
      url.pathname === detailPath &&
      url.searchParams.get("model_key") === "multilabel_converted9"
    );
  });
  await modelSelect.selectOption("multilabel_converted9");
  assert.equal(new URL(p.url()).searchParams.get("id"), "V2CASE00223");
  assert(await map.isVisible());
  const converted = await fetchConverted;
  assert.equal(converted.status(), 200);
  assert.equal(
    (await converted.json()).initial_inference.model_key,
    "multilabel_converted9",
  );
  await p.locator(".deviations").waitFor();
  assert.equal(
    await p.locator(".inference-card .inference-action a").count(),
    1,
  );
  assert(
    (
      await p
        .getByRole("link", { name: "트러블슈팅 시작 →" })
        .getAttribute("href")
    ).includes("model=multilabel_converted9"),
  );
  await modelSelect.selectOption("direct_nine_scenario");
  assert.equal(new URL(p.url()).searchParams.get("id"), "V2CASE00223");
  await p.locator(".deviations").waitFor();
  assert(await map.isVisible());
  await p.screenshot({ path: ".local/wafer.png" });
  await link("트러블슈팅 시작 →");
  const initial = await result("/api/sessions", () => click("새 세션 시작"));
  assert.equal(initial.case_id, "V2CASE00223");
  const path = "/api/sessions/" + initial.session_id;
  const pick = async (id) => {
    const b = p.getByRole("row").filter({ hasText: id }).getByRole("button");
    if ((await b.innerText()) === "선택") await b.click();
  };
  await pick("T02");
  let sent = 0;
  p.on("request", (r) => {
    if (r.url().endsWith(path + "/step") && r.method() === "POST") sent++;
  });
  const submit = p.getByRole("button", { name: "결과 반영", exact: true });
  assert(await submit.isDisabled());
  await click("판독 보류");
  assert.equal(sent, 0);
  const held = await result(path + "/step", () =>
    submit.evaluate((b) => {
      b.click();
      b.click();
    }),
  );
  await p.getByText(/판독 보류 · 확률/).waitFor();
  assert.equal(sent, 1);
  assert.deepEqual(held.current_probs, initial.current_probs);
  assert(held.costs.total_cost_krw10k > 0 && held.costs.total_duration_min > 0);
  assert(!held.remaining_tests.includes("T02"));
  await pick("T01");
  await click("이상");
  const changed = await result(path + "/step", () => click("결과 반영"));
  assert.notDeepEqual(held.current_probs, changed.current_probs);
  assert(
    Math.abs(Object.values(changed.current_probs).reduce((a, b) => a + b) - 1) <
      1e-5,
  );
  console.log(
    "HOLD",
    held.costs,
    "ABNORMAL",
    changed.current_probs,
    changed.status,
    changed.stop_reason,
  );
  await p
    .getByRole("button", { name: "1. 유량 검증 T02 · 판독 보류" })
    .waitFor();
  await p.getByRole("button", { name: "2. 온도 측정 T01 · 이상" }).waitFor();
  await p.screenshot({ path: ".local/session.png" });
  await p.reload();
  await p.getByText(/2\. 온도 측정/).waitFor();
  for (const format of ["Markdown", "CSV"]) {
    const [file] = await Promise.all([
      p.waitForEvent("download"),
      click(format),
    ]);
    const text = await readFile(await file.path(), "utf8");
    assert(text.includes("HOLD") && text.includes("ABNORMAL"));
    console.log(format, text.length);
  }
  const next = await result("/api/sessions", () => click("새 세션 시작"));
  const nextPath = "/api/sessions/" + next.session_id;
  const preview = await result(nextPath + "/preview-step", () =>
    click("예시 결과 적용"),
  );
  await p.locator('button[aria-pressed="true"]').waitFor();
  await p.getByLabel("예시 실험 회차").selectOption("2");
  assert(await submit.isDisabled());
  await p.getByLabel("예시 실험 회차").selectOption("1");
  await click("예시 결과 적용");
  const auto = await result(nextPath + "/step", () => click("결과 반영"));
  assert.equal(auto.history[0].outcome, preview);
  assert.equal(auto.history.length, 1);
  await p.getByLabel("과거 세션").selectOption(initial.session_id);
  await p.getByText(/2\. 온도 측정/).waitFor();
  const third = await result("/api/sessions", () => click("새 세션 시작"));
  await pick("T01");
  await click("정상");
  const normal = await result(
    "/api/sessions/" + third.session_id + "/step",
    () => click("결과 반영"),
  );
  assert.equal(normal.history[0].outcome, "NORMAL");
  console.log("NORMAL", normal.current_probs);
  const firstSensitivity = p.waitForResponse(
    (r) => new URL(r.url()).pathname === "/api/simulate/sensitivity",
    { timeout: 240000 },
  );
  const sim = await result("/api/simulate", () => link("Performance"));
  assert.equal(sim.split, "val");
  assert.equal(sim.n_cases, 360);
  assert.equal(Object.keys(sim.strategies).length, 4);
  console.log(sim.split, sim.n_cases, sim.fabcheck_cost_savings_pct);
  await p
    .getByRole("heading", { name: /^FabCheck의 평균 총비용이 무작위/ })
    .waitFor();
  assert.equal(await p.locator(".costs > div").count(), 4);
  await p.getByText("자세한 수치 보기").click();
  assert.equal(await p.locator("tbody tr").count(), 4);
  await p.locator("details .recharts-bar-rectangle").first().waitFor();
  const sen = await (await firstSensitivity).json();
  assert.equal(sen.split, "val");
  assert.equal(sen.points.length, 5);
  await p.getByText(/5가지 경우 모두 FabCheck/).waitFor();
  await p.getByLabel("정지 손실 단가 (만 원/분)").fill("4, 1, 4");
  const recalculated = await result("/api/simulate/sensitivity", () =>
    click("다시 계산"),
  );
  assert.deepEqual(
    recalculated.points.map((v) => v.downtime_rate_krw10k_per_min),
    [1, 4],
  );
  const other = await result("/api/simulate", () =>
    p.getByLabel("원인 추정 모델").selectOption("multilabel_converted9"),
  );
  assert.equal(other.model_key, "multilabel_converted9");
  await p.getByText("원인별로 따로 추정한 뒤").waitFor();
  console.log("sensitivity", sen.points.length);
  await link("Wafer Analysis");
  await click("+ 신규 웨이퍼 추론");
  const spec = await (
    await p.request.get(
      (process.env.VITE_API_BASE_URL || "http://127.0.0.1:8000") +
        "/openapi.json",
    )
  ).json();
  const sample = spec.components.schemas.PredictRequest.examples[0];
  for (const [k, v] of Object.entries(sample))
    if (typeof v === "number")
      await p.locator('input[name="' + k + '"]').fill(String(v));
  const prediction = await result("/api/predict", () =>
    click("실시간 추론 실행"),
  );
  assert(prediction.missing_sensors.length > 0);
  await p.getByText("추천 검사 1순위").waitFor();
  await p.locator(".test-name").waitFor();
  console.log(
    "predict",
    prediction.predicted_scenario,
    prediction.missing_sensors,
  );
  await link("Settings");
  await p.locator("[name=rate]").fill("2");
  await p.getByLabel("T01 downtime_min").fill("999");
  await click("설정 저장");
  await p.getByText(/T01 정지시간/).waitFor();
  await p.getByLabel("T01 downtime_min").fill("90");
  const saved = await result("/api/settings", () => click("설정 저장"), "PUT");
  assert.equal(saved.downtime_rate_krw10k_per_min, 2);
  p.once("dialog", (d) => d.accept());
  const reset = await result("/api/settings/reset", () =>
    click("기본값 초기화"),
  );
  assert.equal(reset.downtime_rate_krw10k_per_min, 1);
  await link("Troubleshooting");
  await p.getByLabel("사례 ID").fill("INVALID_CASE");
  await click("새 세션 시작");
  await p.getByRole("alert").filter({ hasText: "CASE_NOT_FOUND" }).waitFor();
  await p.setViewportSize({ width: 390, height: 844 });
  for (const title of [
    "Dashboard",
    "Wafer Analysis",
    "Troubleshooting",
    "Performance",
    "Settings",
  ]) {
    await link(title);
    if (title === "Wafer Analysis") await click("시연 사례");
    if (title === "Troubleshooting")
      await p.getByLabel("과거 세션").selectOption(initial.session_id);
    await p.waitForTimeout(450);
    assert(
      await p.evaluate(
        () => document.documentElement.scrollWidth <= innerWidth,
      ),
      title,
    );
  }
  assert.deepEqual(errors, []);
  console.log("PASS");
} catch (e) {
  console.log(
    errors,
    p.url(),
    (await p.locator("body").innerText()).slice(-550),
  );
  throw e;
} finally {
  await browser.close();
}
