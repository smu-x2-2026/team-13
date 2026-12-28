import { chromium } from "@playwright/test";
import assert from "node:assert/strict";
if (process.env.FABCHECK_ISOLATED_DB !== "yes")
  throw Error("Use an isolated verification DB before running this test.");
const base = process.env.FABCHECK_TEST_URL || "http://127.0.0.1:5173";
const browser = await chromium.launch({
  channel: process.env.CHANNEL || "msedge",
});
const errors = [];
async function open(width = 1366, height = 768) {
  const context = await browser.newContext({ viewport: { width, height } });
  const p = await context.newPage();
  p.on("pageerror", (e) => errors.push(e.message));
  p.setDefaultTimeout(15000);
  const button = (name) => p.getByRole("button", { name, exact: true });
  const bubble = p.locator(".guide-bubble");
  // Waits for a step, then checks that the bubble leaves its control visible.
  const step = async (title, shot) => {
    await bubble.getByRole("heading", { name: title }).waitFor();
    await p.waitForFunction(
      () => !document.querySelector(".guide-moving"),
      null,
    );
    await p.waitForTimeout(450);
    const clash = await p.evaluate(() => {
      const [a, b] = [".guide-bubble", ".guide-ring"].map((s) =>
        document.querySelector(s)?.getBoundingClientRect(),
      );
      return (
        a.left < 0 ||
        a.top < 0 ||
        a.right > innerWidth ||
        a.bottom > innerHeight ||
        (!!b &&
          a.left < b.right &&
          b.left < a.right &&
          a.top < b.bottom &&
          b.top < a.bottom)
      );
    });
    if (shot) await p.screenshot({ path: ".local/guide-" + shot + ".png" });
    assert(!clash, title + ": the bubble covers its control");
  };
  // A press at the control's place on screen, as a visitor would do it.
  const press = async (locator) => {
    const more = bubble.getByRole("button", { name: /버튼 보기/ });
    if (await more.count()) {
      await more.click();
      await more.waitFor({ state: "detached" });
      await p.waitForTimeout(300);
    }
    await locator.click();
  };
  return { p, button, bubble, step, press, context };
}
async function walk(width, height, prefix) {
  const { p, button, bubble, step, press, context } = await open(width, height);
  const began = Date.now();
  await p.goto(base + "/dashboard");
  const intro = p.getByRole("dialog", {
    name: "불량 웨이퍼 한 장의 원인을 직접 찾아보세요",
  });
  await intro.waitFor();
  await p.waitForTimeout(300);
  const loaded = () =>
    p.evaluate(
      () =>
        [...document.querySelectorAll(".guide-pictures img")].filter(
          (img) => img.complete && img.naturalWidth,
        ).length,
    );
  assert.equal(await loaded(), 3);
  await p.screenshot({ path: `.local/guide-${prefix}0.png` });
  await button("따라 해보기").click();

  await step("먼저 공정 현황을 봅니다", prefix + "1");
  // Neither the pointer nor the keyboard reaches anything else.
  const nav = await p
    .getByRole("link", { name: "Performance", exact: true })
    .boundingBox();
  await p.mouse.click(nav.x + 20, nav.y + 15);
  await p.evaluate(() => document.querySelector("nav a:last-child").click());
  assert.equal(new URL(p.url()).pathname, "/dashboard");
  for (let i = 0; i < 6; i++) {
    await p.keyboard.press("Tab");
    assert(
      await p.evaluate(() =>
        document.activeElement.matches('.guide-bubble *, a[href*="chamber=D"]'),
      ),
    );
  }
  await press(p.getByRole("link", { name: /챔버 D/ }));

  await step("분석할 웨이퍼를 고릅니다", prefix + "2");
  // The list stays readable: the bubble sits beside it, over the sidebar.
  assert(
    await p.evaluate(() => {
      const [a, b] = [".guide-bubble", '[data-guide="cases"]'].map((s) =>
        document.querySelector(s).getBoundingClientRect(),
      );
      return a.right <= b.left;
    }),
  );
  await p.goBack();
  await step("먼저 공정 현황을 봅니다");
  await press(p.getByRole("link", { name: /챔버 D/ }));
  await step("분석할 웨이퍼를 고릅니다");
  await press(p.locator('tr[data-case="V2CASE01484"] td').nth(3));

  await step("막 두께가 고른지 봅니다", prefix + "3a");
  await press(button("3D 표면"));
  await step("가운데가 솟아 있습니다", prefix + "3b");
  await press(button("높이 과장 늘리기"));
  await p.reload();
  await step("막 두께가 고른지 봅니다");
  await press(button("3D 표면"));
  await step("가운데가 솟아 있습니다");
  await button("다음").last().click();

  await step("AI가 의심하는 원인을 봅니다", prefix + "4");
  assert.equal(await p.locator("[data-guide-mark]").count(), 2);
  await press(p.getByRole("link", { name: "트러블슈팅 시작 →" }));

  await step("점검을 시작합니다", prefix + "5a");
  await press(button("새 세션 시작"));
  await step("먼저 할 검사입니다", prefix + "5b");
  await press(button("예시 결과 적용"));
  await step("결과는 정상입니다", prefix + "5c");
  await press(button("결과 반영"));
  await step("AI의 예상이 바뀌었습니다", prefix + "5d");
  assert.match(await bubble.innerText(), /히터 온도가 65\.3%로 1위/);
  await bubble.getByRole("button", { name: "다음" }).click();
  await step("같은 방법으로 해보세요", prefix + "5e");
  await p.reload();
  await step("같은 방법으로 해보세요");
  await press(button("예시 결과 적용"));
  await press(button("결과 반영"));
  await step("이번에는 직접 골라보세요", prefix + "5f");
  assert.equal(await p.locator(".guide-ring").count(), 0);
  await p.locator(".guide-ring").waitFor({ timeout: 7000 });
  // Every result can be chosen and changed before it is applied.
  for (const name of ["정상", "판독 보류", "이상"]) {
    await press(button(name));
    assert.equal(await button(name).getAttribute("aria-pressed"), "true");
  }
  await step("이번에는 직접 골라보세요", prefix + "5g");
  await press(button("결과 반영"));

  await step("가장 유력한 원인은 히터 온도입니다", prefix + "6a");
  assert.match(await bubble.innerText(), /95\.7%.*245만 원.*520만 원/s);
  await press(p.getByRole("link", { name: "점검 이력 보기 ↓" }));
  await step("과정이 모두 기록됩니다", prefix + "6b");
  await button("완료").click();
  await p.getByRole("dialog", { name: "이제 직접 해 보세요" }).waitFor();
  await p.waitForTimeout(300);
  assert.equal(await loaded(), 2);
  await p.screenshot({ path: `.local/guide-${prefix}7.png` });
  await button("다른 웨이퍼 분석하기").click();
  await p.getByRole("link", { name: /챔버 D/ }).waitFor();
  assert.equal(p.url(), base + "/dashboard");
  await p.waitForTimeout(400);
  assert.equal(await p.locator(".guide, .guide-modal").count(), 0);
  // The app is free again, and the button reopens the guide.
  await p.getByRole("link", { name: "Performance", exact: true }).click();
  assert.equal(new URL(p.url()).pathname, "/performance");
  await p.getByRole("link", { name: "Dashboard", exact: true }).click();
  await button("사용법 보기").click();
  await intro.waitFor();
  console.log(prefix || "main", Math.round((Date.now() - began) / 1000) + "s");
  await context.close();
}
// Choosing another result in the third test leads to another conclusion.
async function choose(name, top) {
  const { p, button, bubble, step, press, context } = await open();
  const api = process.env.VITE_API_BASE_URL || "http://127.0.0.1:8000";
  const post = async (path, data) =>
    (await p.request.post(api + "/api/sessions" + path, { data })).json();
  const { session_id: id } = await post("", {
    case_id: "V2CASE01484",
    model_key: "direct_nine_scenario",
  });
  for (const test_id of ["T04", "T02"])
    await post(`/${id}/step`, { test_id, outcome: "NORMAL" });
  await p.addInitScript(() => {
    if (!sessionStorage.getItem("fabcheck-guide"))
      sessionStorage.setItem("fabcheck-guide", '{"phase":"continue"}');
  });
  await p.goto(base + "/sessions?id=" + id);
  await step("이번에는 직접 골라보세요");
  await press(button(name));
  await press(button("결과 반영"));
  for (const label of ["검사 4", "검사 5"]) {
    await bubble.getByText("5/6 · " + label).waitFor();
    await step("아직 확실하지 않습니다");
    await press(button(name));
    await press(button("결과 반영"));
  }
  await step("아직 원인을 확정하지 못했습니다", "other-" + top);
  const text = await bubble.innerText();
  assert(text.includes(top) && text.includes("520만 원"), text);
  await press(p.getByRole("link", { name: "점검 이력 보기 ↓" }));
  await step("과정이 모두 기록됩니다");
  await button("완료").click();
  await p.getByRole("dialog", { name: "이제 직접 해 보세요" }).waitFor();
  await p.waitForTimeout(300);
  assert.equal(await p.locator(".guide-pictures").count(), 0);
  await p.screenshot({ path: ".local/guide-other-end.png" });
  await context.close();
}
async function leave() {
  const { p, button, bubble, step, context } = await open();
  await p.goto(base + "/dashboard");
  await button("건너뛰기").click();
  await p.reload();
  await button("사용법 보기").waitFor();
  await p.locator('[data-guide="chambers"]').waitFor();
  await p.waitForTimeout(500);
  assert.equal(await p.locator(".guide-modal").count(), 0);
  for (const quit of [
    () => p.keyboard.press("Escape"),
    () => button("그만하기").click(),
  ]) {
    await button("사용법 보기").click();
    await button("따라 해보기").click();
    await step("먼저 공정 현황을 봅니다");
    await quit();
    await bubble.waitFor({ state: "detached" });
  }
  // A failed request uncovers the page; retrying resumes the same step.
  await button("사용법 보기").click();
  await button("따라 해보기").click();
  await step("먼저 공정 현황을 봅니다");
  await p.route("**/api/cases?**", (r) => r.abort());
  await p.getByRole("link", { name: /챔버 D/ }).click();
  await bubble.getByText("서버 응답을 받지 못했습니다").waitFor();
  assert.equal(await p.locator(".guide-shield").count(), 0);
  await p.screenshot({ path: ".local/guide-failed.png" });
  await p.unroute("**/api/cases?**");
  await button("다시 시도").click();
  await step("분석할 웨이퍼를 고릅니다");
  await context.close();
  // Phones are outside the guide's scope, so it must not appear there.
  const phone = await open(390, 844);
  await phone.p.goto(base + "/dashboard");
  await phone.p.locator('[data-guide="chambers"]').waitFor();
  await phone.p.waitForTimeout(500);
  assert.equal(await phone.p.locator(".guide-modal").count(), 0);
  assert(!(await phone.button("사용법 보기").isVisible()));
  await phone.context.close();
}
try {
  const runs = await Promise.allSettled([
    walk(1366, 768, ""),
    walk(1920, 1080, "wide-"),
    leave(),
    choose("정상", "압력 제어"),
    choose("판독 보류", "히터 온도"),
  ]);
  for (const r of runs) if (r.status === "rejected") console.error(r.reason);
  assert(runs.every((r) => r.status === "fulfilled"));
  assert.deepEqual(errors, []);
  console.log("PASS");
} finally {
  await browser.close();
}
