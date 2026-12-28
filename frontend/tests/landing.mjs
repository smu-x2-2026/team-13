// Checks the landing page in a real browser. It needs only the frontend server.
import { chromium } from "@playwright/test";
import assert from "node:assert/strict";
const base = process.env.FABCHECK_TEST_URL || "http://127.0.0.1:5173";
const browser = await chromium.launch({
  channel: process.env.CHANNEL || "msedge",
});
const visible = (page) =>
  page.evaluate(() => document.documentElement.scrollWidth <= innerWidth);

async function check(name, options, run) {
  const context = await browser.newContext(options);
  const p = await context.newPage();
  p.setDefaultTimeout(15000);
  const errors = [];
  p.on("pageerror", (e) => errors.push(e.message));
  p.on("console", (m) => m.type() === "error" && errors.push(m.text()));
  try {
    await p.goto(base);
    await p.locator("canvas[data-vertices='6145']").waitFor();
    assert(await visible(p), name + " overflows");
    await run(p, (part) =>
      p.screenshot({ path: `.local/landing-${name}-${part}.png` }),
    );
    assert(await visible(p), name + " overflows");
    assert.deepEqual(errors, []);
    console.log("PASS", name);
  } finally {
    await context.close();
  }
}

const reveal = (p) => p.getByRole("button", { name: "추가 검사로 원인 확인" });
const center = (p, i) =>
  p
    .locator(".step")
    .nth(i)
    .evaluate((e) =>
      e.scrollIntoView({ block: "center", behavior: "instant" }),
    );

async function story(p, shot) {
  await shot("hero");
  await reveal(p).evaluate((e) =>
    e.scrollIntoView({ block: "center", behavior: "instant" }),
  );
  // On touch screens the button pulses, so it never counts as stable.
  await reveal(p).click({ force: true });
  await p.getByRole("button", { name: "다시 보기" }).waitFor();
  await p
    .locator(".pair")
    .evaluate((e) =>
      e.scrollIntoView({ block: "center", behavior: "instant" }),
    );
  await shot("problem");
  const panel = p.locator(".panel");
  for (const [i, text] of [
    [1, "5만 원"],
    [2, "40만 원"],
    [3, "3회 검사, 230만 원으로 가스 공급 이상 96%"],
  ]) {
    await center(p, i);
    await panel.getByText(text, { exact: true }).waitFor();
  }
  await center(p, 2);
  await panel.getByText("정상 / 이상 버튼을 눌러 보세요").waitFor();
  await p.waitForTimeout(700);
  await shot("how");
  const outcomes = p.getByRole("group", { name: "가스 유량 검증 결과" });
  await outcomes.getByRole("button", { name: "정상" }).click();
  await panel.getByText("77%").waitFor();
  await panel.getByText("실제 결과를 누르면 돌아옵니다").waitFor();
  await p.locator("#compare .rows").scrollIntoViewIfNeeded();
  await p.locator(".num [aria-hidden]").getByText("350만 원").waitFor();
  await p.waitForTimeout(400);
  await shot("compare");
}

// However the visitor returns to the landing page, it opens at the top.
async function returns(p) {
  // Only navigation matters here, so the app may keep waiting for its server.
  // The pattern must not match the source files in src/api.
  await p.route(/^https?:\/\/[^/]+\/api\//, () => {});
  const top = async (step) => {
    await p.locator("canvas[data-vertices='6145']").waitFor();
    // The browser restores an old position shortly after the page appears.
    await p.waitForTimeout(400);
    assert.equal(await p.evaluate(() => scrollY), 0, step);
    assert.equal(await p.evaluate(() => location.hash), "", step);
  };
  const near = (id) =>
    p.waitForFunction(
      (id) =>
        Math.abs(document.getElementById(id).getBoundingClientRect().top) < 120,
      id,
    );
  const logo = p.locator(".brand-link");
  await p.locator(".cta .btn").click();
  await logo.click();
  await top("logo");
  await p.goBack();
  await logo.waitFor();
  await p.goBack();
  await top("back to the page left from the last section");
  await p.goForward();
  await logo.waitFor();
  await p.goForward();
  await top("forward");
  await p
    .locator("#compare")
    .evaluate((e) => e.scrollIntoView({ behavior: "instant" }));
  await near("compare");
  await p.locator("header .btn.primary").click();
  await logo.waitFor();
  await p.goBack();
  await top("back after leaving from the middle");
  await p.goto("about:blank");
  await p.goto(base + "/#how");
  await near("how");
  await p.locator("header .btn.primary").click();
  await logo.waitFor();
  await p.goBack();
  await top("back after opening a section link");
}

const desktop = (width, height) => ({ viewport: { width, height } });
try {
  await Promise.all([
    check("1920", desktop(1920, 1080), async (p, shot) => {
      const style = await p.locator(".landing").evaluate((e) => {
        const px = (el, key) =>
          Math.round(parseFloat(getComputedStyle(el)[key]));
        return {
          body: px(e, "fontSize"),
          h1: px(e.querySelector("h1"), "fontSize"),
          magnet: px(e.querySelector(".magnet"), "fontSize"),
          main: px(e.querySelector("main"), "marginLeft"),
          wrap: e.querySelector(".hero .wrap").clientWidth,
        };
      });
      assert.deepEqual(style, {
        body: 18,
        h1: 52,
        magnet: 24,
        main: 0,
        wrap: 1440,
      });
      const canvas = p.locator(".stage canvas");
      const before = await canvas.screenshot();
      await p.waitForTimeout(800);
      assert(!before.equals(await canvas.screenshot()), "hero does not rotate");
      await story(p, shot);
      const button = p.locator(".magnet");
      await button.scrollIntoViewIfNeeded();
      await p.waitForTimeout(500);
      const box = await button.boundingBox();
      await p.mouse.move(box.x + box.width + 40, box.y + box.height / 2);
      await p.waitForTimeout(400);
      assert((await button.boundingBox()).x > box.x + 8, "magnet");
      await p.mouse.move(5, 5);
      await p.waitForTimeout(600);
      assert(Math.abs((await button.boundingBox()).x - box.x) < 1);
    }),
    check("1366", desktop(1366, 768), story),
    check("returns", desktop(1366, 768), returns),
    check(
      "mobile",
      { ...desktop(375, 812), hasTouch: true, isMobile: true },
      async (p, shot) => {
        const canvas = p.locator(".stage canvas");
        const action = () => canvas.evaluate((e) => e.style.touchAction);
        assert.equal(await action(), "pan-y");
        await p.getByRole("button", { name: "탭하여 돌려보기" }).tap();
        await p.getByRole("button", { name: "닫기" }).waitFor();
        assert.equal(await action(), "none");
        await p.locator("h1").tap();
        await p.getByRole("button", { name: "탭하여 돌려보기" }).waitFor();
        assert.equal(await action(), "pan-y");
        assert.equal(await p.locator(".magnet.nudge").count(), 1);
        assert(await p.locator("footer").isVisible());
        await story(p, shot);
      },
    ),
    check(
      "reduced",
      { ...desktop(1366, 768), reducedMotion: "reduce" },
      async (p, shot) => {
        assert.equal(await p.locator(".panel").count(), 0);
        await reveal(p).click();
        await p.getByRole("button", { name: "다시 보기" }).waitFor();
        await p.locator("#how").scrollIntoViewIfNeeded();
        await shot("how");
      },
    ),
  ]);
} finally {
  await browser.close();
}
