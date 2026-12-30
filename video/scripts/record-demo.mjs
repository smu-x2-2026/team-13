// Records the FabCheck app for the Demo composition.
//
//   node scripts/record-demo.mjs
//
// Writes public/demo/recording.mp4 (the screen, without a mouse cursor) and
// public/demo/recording.json (cursor path, clicks, zoom targets, captions and
// scene starts). src/Demo.tsx draws the cursor and the zoom from the JSON, so
// after a change of the app only this script has to run again.
//
// The screen is captured at twice the size (3840x2160 for a 1920x1080 page) so
// that it stays sharp when the video zooms in. Chromium delivers such frames
// too slowly for smooth motion, so the page runs `slowdown` times slower than
// real time and the frame times are divided by the same factor. Values on the
// screen are whatever the app showed: nothing is typed in or replaced.
import { spawnSync } from "node:child_process";
import { mkdirSync, rmSync, writeFileSync } from "node:fs";
import { writeFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";
import { apiUrl, appUrl, startServers } from "./demo-servers.mjs";

// The wafer the video follows. It has to be one that needs additional tests.
const wafer = process.env.DEMO_WAFER || "V2W00730";
const slowdown = Number(process.env.DEMO_SLOWDOWN) || 4;
const width = 1920;
const height = 1080;
const fps = 30;

const video = fileURLToPath(new URL("../", import.meta.url));
const frames = fileURLToPath(new URL("../out/demo-work/frames/", import.meta.url));
const target = fileURLToPath(new URL("../public/demo/", import.meta.url));

// Everything that the composition reads. Times are seconds of the finished
// recording, positions are CSS pixels of the 1920x1080 page.
const log = {
  meta: { width, height, fps, wafer, caseId: "", slowdown, duration: 0 },
  // Start of scenes 3 to 6. Scene 2 starts at 0.
  scenes: {},
  // Moments for the music: a result was applied, a recommendation was shown.
  cues: [],
  // [time, x, y] samples of the cursor.
  cursor: [],
  clicks: [],
  // From `t` on the camera frames `box`, or the whole page when it is null.
  // `wide` marks a box that is watched as a whole, not read.
  camera: [],
  captions: [],
};

let page;
let started = 0;
const now = () => (Date.now() / 1000 - started) / slowdown;
const round = (value) => Math.round(value * 1000) / 1000;

// Waits `seconds` of the finished recording.
const wait = (seconds) => page.waitForTimeout(seconds * slowdown * 1000);
async function until(time) {
  detail("until " + time);
  if (now() < time) await wait(time - now());
}

// Progress on the terminal, with the time in the recording.
function trace(text) {
  console.log(now().toFixed(2).padStart(6), text);
}

// With DEMO_TRACE set, every helper call is reported as well.
const detail = process.env.DEMO_TRACE ? trace : () => {};

const mouse = { x: 1310, y: 760 };
async function place(x, y) {
  mouse.x = x;
  mouse.y = y;
  await page.mouse.move(x, y);
  log.cursor.push([round(now()), round(x), round(y)]);
}

// Moves along a slight arc and slows down toward the end.
async function moveTo(x, y, seconds) {
  const from = { ...mouse };
  const distance = Math.hypot(x - from.x, y - from.y);
  if (distance < 2) return;
  const duration = seconds ?? Math.min(1.1, 0.38 + distance / 2200);
  // Control point of a quadratic curve, to one side of the straight line.
  const bend = Math.min(90, distance * 0.14);
  const control = {
    x: (from.x + x) / 2 + ((y - from.y) / distance) * bend,
    y: (from.y + y) / 2 - ((x - from.x) / distance) * bend,
  };
  const start = now();
  for (;;) {
    const linear = Math.min(1, (now() - start) / duration);
    // Quick start, long deceleration.
    const u = linear ** 0.7;
    const s = u * u * (3 - 2 * u);
    await place(
      (1 - s) ** 2 * from.x + 2 * (1 - s) * s * control.x + s ** 2 * x,
      (1 - s) ** 2 * from.y + 2 * (1 - s) * s * control.y + s ** 2 * y,
    );
    if (linear === 1) break;
    await wait(1 / 60);
  }
}

// Box around what the locators' elements contain, in page pixels. For a
// paragraph that is its text, not the full width of its block, so that a zoom
// centres on what is to be read.
async function boxOf(...locators) {
  const boxes = [];
  for (const locator of locators) {
    await locator.first().waitFor();
    for (const element of await locator.all()) {
      const box = await element.evaluate((node) => {
        const own = node.getBoundingClientRect();
        const range = document.createRange();
        range.selectNodeContents(node);
        const inner = range.getBoundingClientRect();
        const rect = inner.width && inner.height ? inner : own;
        return { x: rect.x, y: rect.y, width: rect.width, height: rect.height };
      });
      if (box.width && box.height) boxes.push(box);
    }
  }
  const x = Math.min(...boxes.map((b) => b.x));
  const y = Math.min(...boxes.map((b) => b.y));
  return {
    x: round(x),
    y: round(y),
    w: round(Math.max(...boxes.map((b) => b.x + b.width)) - x),
    h: round(Math.max(...boxes.map((b) => b.y + b.height)) - y),
  };
}

// Moves to a point of the element: fractions of its box plus pixels.
async function hover(locator, { fx = 0.5, fy = 0.5, dx = 0, dy = 0, seconds } = {}) {
  detail("hover " + locator);
  const box = await boxOf(locator);
  await moveTo(box.x + box.w * fx + dx, box.y + box.h * fy + dy, seconds);
}
// Next to the element's text, so that the cursor does not cover it.
const beside = { fx: 1, dx: 34, fy: 0.5, dy: 6 };
const below = { fx: 0.5, fy: 1, dy: 22 };

async function click(locator) {
  await hover(locator);
  await wait(0.14);
  await page.mouse.down();
  log.clicks.push({ t: round(now()), x: round(mouse.x), y: round(mouse.y) });
  await wait(0.09);
  await page.mouse.up();
}

async function zoom(...locators) {
  detail("zoom " + locators.join(", "));
  log.camera.push({ t: round(now()), box: await boxOf(...locators) });
}
async function zoomWide(...locators) {
  log.camera.push({ t: round(now()), box: await boxOf(...locators), wide: true });
}
function zoomOut() {
  log.camera.push({ t: round(now()), box: null });
}

function caption(text, seconds) {
  log.captions.push({
    from: round(now()),
    to: round(now() + seconds),
    text,
  });
}

// Scrolls the page itself by `delta` pixels, eased.
const scrolls = [];
async function scrollBy(delta, seconds) {
  const from = now();
  await scrollMove(delta, seconds);
  scrolls.push([from, now()]);
}
function scrollMove(delta, seconds) {
  return page.evaluate(
    ([delta, ms]) =>
      new Promise((done) => {
        const from = scrollY;
        const to = Math.max(
          0,
          Math.min(
            document.documentElement.scrollHeight - innerHeight,
            from + delta,
          ),
        );
        const start = performance.now();
        requestAnimationFrame(function tick(time) {
          const t = Math.min(1, Math.max(0, time - start) / ms);
          const eased = t < 0.5 ? 4 * t ** 3 : 1 - (-2 * t + 2) ** 3 / 2;
          scrollTo({ top: from + (to - from) * eased, behavior: "instant" });
          if (t < 1) requestAnimationFrame(tick);
          else done();
        });
      }),
    [delta, seconds * 1000],
  );
}
// So that `locator` ends `offset` pixels below the top of the window.
async function scrollTo(locator, offset, seconds) {
  detail("scroll " + locator);
  await scrollBy((await boxOf(locator)).y - offset, seconds);
}
async function scrollToTop(seconds) {
  await scrollBy(-(await page.evaluate(() => scrollY)), seconds);
}

// ---------------------------------------------------------------------------
// The take: one continuous use of the app, scenes 2 to 6 of the video.
// ---------------------------------------------------------------------------

async function take() {
  const button = (name) => page.getByRole("button", { name, exact: true });
  const thickness = page.locator("[data-guide=thickness]");
  const inference = page.locator(".inference-card");

  // Scene 2: the wafer and its thickness map.
  trace("scene 2: thickness map");
  await wait(0.9);
  caption("측정한 박막 두께를 웨이퍼 맵으로 확인합니다", 6.2);
  const map = thickness.locator(".wafer-map");
  await hover(map, { fx: 0.42, fy: 0.4 });
  await zoom(thickness);
  await wait(1.1);
  await hover(map, { fx: 0.62, fy: 0.62, seconds: 1.3 });
  await wait(0.9);
  const summary = thickness.locator("> p").last();
  await hover(summary, { ...beside, seconds: 0.8 });
  await zoom(summary);
  await until(7.4);

  // Scene 3: cause probabilities, then the recommended tests.
  log.scenes.s3 = round(now());
  trace("scene 3: causes and recommended tests");
  await hover(inference.locator(".prob").nth(2), { fx: 0.3 });
  caption("측정값만으로 원인 후보별 확률을 추정합니다", 3.4);
  await zoom(
    inference.locator("> h2"),
    inference.locator(".inference-summary"),
    inference.locator(".prob"),
  );
  await wait(1.5);
  await hover(inference.locator(".prob").nth(1), { fx: 0.93, seconds: 0.7 });
  await until(11.1);
  zoomOut();
  await click(page.getByRole("link", { name: "트러블슈팅 시작 →" }));
  await click(button("새 세션 시작"));
  const recommend = page.locator("article.recommend");
  const probs = page.locator("[data-guide=probs]");
  await recommend.locator(".recommend-cost").first().waitFor();
  await wait(0.5);
  log.cues.push({ t: round(now()), name: "recommend" });
  caption("비용 대비 정보이득이 큰 검사부터 추천합니다", 7.6);
  await hover(recommend.locator(".recommend-cost").first(), beside);
  await zoom(
    recommend.locator("> h2"),
    recommend.locator(".test-name"),
    recommend.locator("> p"),
  );
  await until(17.4);
  zoomOut();
  const ranking = page.locator("article").filter({
    has: page.getByRole("heading", { name: "검사 추천 순위" }),
  });
  await scrollTo(ranking, 250, 0.9);
  const first = ranking.locator("tbody tr").first();
  await hover(first.locator("td").nth(2), beside);
  // Rank, test, information gain, cost and efficiency of the first three rows.
  await zoom(
    ranking.locator("> h2"),
    ranking.locator("thead th:nth-child(-n+5)"),
    ranking.locator("tbody tr:nth-child(-n+3) td:nth-child(-n+5)"),
  );
  await wait(1.2);
  await hover(first.locator("td").nth(4), { ...beside, seconds: 1.1 });
  await until(21.6);
  zoomOut();
  await scrollToTop(0.8);

  // Scene 4: enter a result, the probabilities change. Until the diagnosis
  // ends.
  log.scenes.s4 = round(now());
  trace("scene 4: results update the probabilities");
  caption("검사 결과를 넣으면 원인 확률을 다시 계산합니다", 7);
  for (let step = 1; ; step++) {
    trace("test " + step);
    await zoomWide(page.locator(".grid"));
    await click(button("예시 결과 적용"));
    await recommend.locator('.outcome-buttons [aria-pressed="true"]').waitFor();
    await wait(0.55);
    await click(button("결과 반영"));
    log.cues.push({ t: round(now()), name: "apply" });
    await page.locator("[data-guide=report] > .row").nth(step).waitFor();
    await wait(0.75);
    const ended = (await button("결과 반영").count()) === 0;
    // The scenario that is now the most likely.
    const top = await probs.locator(".prob").evaluateAll(
      (rows) =>
        rows
          .map((row, i) => [
            parseFloat(row.querySelector("strong").innerText),
            i,
          ])
          .sort((a, b) => b[0] - a[0])[0][1],
    );
    await hover(probs.locator(".prob").nth(top), {
      fx: 0.66,
      fy: 1,
      dy: 8,
      seconds: 0.7,
    });
    await zoom(probs.locator("> .row > h2"), probs.locator(".prob"));
    await wait(step === 1 ? 1.5 : 2.1);
    if (ended || step === 5) break;
  }
  // The conclusion card that replaced the recommendation.
  await hover(recommend.locator("> h3"), { ...beside, dx: 60, seconds: 0.8 });
  await zoom(
    recommend.locator("> h2"),
    recommend.locator("> h3"),
    recommend.locator("> p"),
  );
  await wait(2.3);

  // Scene 5: the four strategies on the validation cases.
  log.scenes.s5 = round(now());
  trace("scene 5: four strategies");
  zoomOut();
  await click(page.getByRole("link", { name: "Performance", exact: true }));
  const costs = page.locator(".costs");
  await costs.waitFor({ timeout: 300000 });
  await wait(0.5);
  caption(
    "같은 사례와 조건에서 네 가지 검사 전략을 비교합니다 · 합성 데이터 기준",
    12.5,
  );
  const intro = page.locator(".intro > p").first();
  await hover(intro, { ...below, fx: 0.3 });
  await zoom(intro);
  await wait(1.8);
  const result = page.locator("article").filter({ has: costs });
  await hover(costs.locator("strong").first(), beside);
  await zoom(
    result.locator("> h2"),
    result.locator("> p").nth(1),
    costs.locator("span"),
    costs.locator("strong"),
  );
  await wait(1.1);
  await hover(costs.locator("strong").last(), { ...beside, seconds: 1.2 });
  await wait(1.0);
  zoomOut();
  await click(page.getByText("자세한 수치 보기"));
  const table = result.locator("details table");
  await table.waitFor();
  await scrollTo(table, 330, 0.7);
  const cell = (row, column) => row.locator("td").nth(column);
  await hover(cell(table.locator("tbody tr").first(), 5), beside);
  // Strategy, cost, time, tests, accuracy and the share left unresolved.
  await zoom(
    table.locator("thead th:nth-child(-n+7)"),
    table.locator("tbody td:nth-child(-n+7)"),
  );
  await wait(0.9);
  await hover(cell(table.locator("tbody tr").last(), 6), {
    ...beside,
    seconds: 1.1,
  });
  await wait(1.0);

  // Scene 6: the official test result, on the landing page.
  log.scenes.s6 = round(now());
  trace("scene 6: test result");
  zoomOut();
  await click(page.getByRole("link", { name: "FabCheck 소개" }));
  const compare = page.locator("#compare");
  await compare.waitFor();
  await wait(0.5);
  caption(
    "최종 평가(test) 결과 · 합성 데이터 기준이며 실제 장비의 실적이 아닙니다",
    12,
  );
  await scrollTo(compare.locator("h2"), 150, 1.5);
  await hover(compare.locator(".c-row .meter").first(), {
    fx: 0.8,
    fy: 1,
    dy: 26,
    seconds: 0.8,
  });
  await zoomWide(compare.locator(".rows"), compare.locator(".same"));
  // The numbers count up once the rows are in view.
  await wait(1.7);
  const notes = compare.locator(".same ~ .note");
  await hover(notes.last(), { ...below, fx: 0.8, seconds: 0.8 });
  await zoom(compare.locator(".same"), notes);
  await wait(2.3);
  zoomOut();
  await wait(0.7);
}

// ---------------------------------------------------------------------------

// Runs inside the page before the app: its clocks run `slow` times slower.
function slowClock(slow) {
  const real = performance.now.bind(performance);
  const base = real();
  performance.now = () => base + (real() - base) / slow;
  const realDate = Date.now.bind(Date);
  const dateBase = realDate();
  Date.now = () => dateBase + (realDate() - dateBase) / slow;
  // The time a frame callback gets is read from the slowed clock, not scaled:
  // Animation.setPlaybackRate already moves the browser's frame time, and by
  // an amount that does not match the clock above.
  const frame = window.requestAnimationFrame.bind(window);
  window.requestAnimationFrame = (callback) =>
    frame(() => callback(performance.now()));
  const timeout = window.setTimeout.bind(window);
  const interval = window.setInterval.bind(window);
  window.setTimeout = (fn, ms = 0, ...rest) => timeout(fn, ms * slow, ...rest);
  window.setInterval = (fn, ms = 0, ...rest) => interval(fn, ms * slow, ...rest);
}

rmSync(frames, { recursive: true, force: true });
mkdirSync(frames, { recursive: true });
mkdirSync(target, { recursive: true });

const stop = await startServers();
const browser = await chromium.launch({
  channel: process.env.CHANNEL || undefined,
  args: [
    // A real scale of 2: the screencast then has 3840x2160 pixels.
    "--force-device-scale-factor=2",
    `--window-size=${width},${height}`,
    "--hide-scrollbars",
  ],
});
const captured = [];
const writes = [];
try {
  const found = await (
    await fetch(`${apiUrl}/api/cases?search=${wafer}&page_size=10`)
  ).json();
  const item = found.items.find((c) => c.wafer_id === wafer);
  if (!item) throw new Error(`No case for wafer ${wafer}`);
  log.meta.caseId = item.case_id;

  const context = await browser.newContext({ viewport: null });
  await context.addInitScript(() =>
    localStorage.setItem("fabcheck-guide-seen", "yes"),
  );
  await context.addInitScript(slowClock, slowdown);
  page = await context.newPage();
  page.setDefaultTimeout(60000);
  const errors = [];
  page.on("pageerror", (error) => errors.push(error.message));
  const size = await page.evaluate(() => [
    innerWidth,
    innerHeight,
    devicePixelRatio,
  ]);
  if (size.join() !== [width, height, 2].join())
    throw new Error(`Unexpected window ${size.join(" x ")}`);

  await page.goto(`${appUrl}/wafers?search=${wafer}&id=${item.case_id}`);
  await page.locator(".inference-card .prob").first().waitFor();
  await page.locator(".wafer-map svg").first().waitFor();
  await page.mouse.move(mouse.x, mouse.y);

  const cdp = await context.newCDPSession(page);
  // CSS transitions and animations follow the slowed clock too.
  await cdp.send("Animation.enable");
  await cdp.send("Animation.setPlaybackRate", { playbackRate: 1 / slowdown });
  await page.waitForTimeout(1500);

  cdp.on("Page.screencastFrame", (frame) => {
    const name = String(captured.length).padStart(6, "0") + ".jpg";
    captured.push({ time: frame.metadata.timestamp, name });
    writes.push(writeFile(frames + name, Buffer.from(frame.data, "base64")));
    cdp
      .send("Page.screencastFrameAck", { sessionId: frame.sessionId })
      .catch(() => {});
  });
  await cdp.send("Page.startScreencast", {
    format: "jpeg",
    quality: 95,
    everyNthFrame: 1,
  });
  // The first frame is the start of the recording.
  while (!captured.length) await page.waitForTimeout(20);
  started = captured[0].time;
  log.cursor.push([0, mouse.x, mouse.y]);

  await take();

  log.meta.duration = round(now());
  await cdp.send("Page.stopScreencast");
  await Promise.all(writes);
  if (errors.length) throw new Error("Page errors: " + errors.join(" | "));
} finally {
  await browser.close();
  stop();
}

// One captured frame per frame of the video: the latest one at that time.
const total = Math.round(log.meta.duration * fps);
log.meta.duration = total / fps;
const list = [];
let index = 0;
for (let i = 0; i < total; i++) {
  const time = started + (i / fps) * slowdown;
  while (index + 1 < captured.length && captured[index + 1].time <= time)
    index++;
  list.push(`file '${captured[index].name}'`, `duration ${1 / fps}`);
}
writeFileSync(frames + "list.txt", list.join("\n") + "\n");
// The JSON first: it cannot be made again without recording again.
writeFileSync(target + "recording.json", JSON.stringify(log, null, 1) + "\n");
// Remotion's own ffmpeg, started without a shell so that the filter's commas
// arrive as written.
const encoded = spawnSync(
  process.execPath,
  [
    "node_modules/@remotion/cli/remotion-cli.js",
    "ffmpeg",
    "-y",
    "-loglevel",
    "error",
    "-f",
    "concat",
    "-safe",
    "0",
    "-i",
    frames + "list.txt",
    "-vf",
    "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
    "-fps_mode",
    "cfr",
    "-r",
    String(fps),
    "-c:v",
    "libx264",
    "-preset",
    "fast",
    "-crf",
    "15",
    // Short groups of frames and none that depend on a later one: Remotion
    // reads single frames from this file, from several threads at once.
    "-g",
    "10",
    "-bf",
    "0",
    "-colorspace",
    "bt709",
    "-color_primaries",
    "bt709",
    "-color_trc",
    "bt709",
    "-movflags",
    "+faststart",
    target + "recording.mp4",
  ],
  { cwd: video, stdio: "inherit" },
);
if (encoded.status !== 0) throw new Error("ffmpeg failed");
rmSync(frames, { recursive: true, force: true });

// How smooth the scrolls came out: the fewest frames captured for a second of
// video. A busy computer captures fewer.
const smoothness = Math.min(
  ...scrolls.map(([from, to]) => {
    const inside = captured.filter((frame) => {
      const time = (frame.time - started) / slowdown;
      return time >= from && time <= to;
    });
    return inside.length / (to - from);
  }),
);
const seconds = log.meta.duration;
console.log(
  [
    `recording.mp4 ${seconds.toFixed(2)} s`,
    `${captured.length} captured frames`,
    `scrolls at ${smoothness.toFixed(0)} frames per second or more`,
    `scenes ${JSON.stringify(log.scenes)}`,
    `${log.clicks.length} clicks, ${log.camera.length} camera moves`,
  ].join(" | "),
);
