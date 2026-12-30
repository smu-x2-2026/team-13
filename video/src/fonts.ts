import { continueRender, delayRender } from "remotion";
import regular from "../../frontend/node_modules/pretendard/dist/web/static/woff2/Pretendard-Regular.woff2";
import medium from "../../frontend/node_modules/pretendard/dist/web/static/woff2/Pretendard-Medium.woff2";
import semibold from "../../frontend/node_modules/pretendard/dist/web/static/woff2/Pretendard-SemiBold.woff2";
import bold from "../../frontend/node_modules/pretendard/dist/web/static/woff2/Pretendard-Bold.woff2";
import extrabold from "../../frontend/node_modules/pretendard/dist/web/static/woff2/Pretendard-ExtraBold.woff2";

// Frames wait until every weight is ready, so no still falls back to a system font.
const handle = delayRender("Pretendard");
Promise.all(
  (
    [
      [400, regular],
      [500, medium],
      [600, semibold],
      [700, bold],
      [800, extrabold],
    ] as const
  ).map(async ([weight, url]) => {
    const face = new FontFace("Pretendard", `url(${url})`, {
      weight: String(weight),
    });
    document.fonts.add(await face.load());
  }),
).then(() => continueRender(handle));
