import type { Session } from "../api/client";

/**
 * What the address alone cannot tell. "on" is the default; "map", "surface"
 * and "cause" are parts of the wafer page, "continue" means the first changed
 * probabilities were read, and "done" shows the closing message.
 */
export type Phase = "on" | "map" | "surface" | "cause" | "continue" | "done";
export type At =
  | "chamber"
  | "pick"
  | "map"
  | "surface"
  | "cause"
  | "start"
  | "wait"
  | "test"
  | "changed"
  | "result"
  | "report"
  | "off";

/** The current step follows the page, so Back and reload need no extra state. */
export function resolve({
  path,
  id,
  case: caseId,
  hash,
  phase,
  session,
  guideCase,
}: {
  path: string;
  id: string | null;
  case: string | null;
  hash: string;
  phase: Phase;
  session?: Pick<Session, "case_id" | "status" | "history">;
  guideCase: string;
}): At {
  if (path === "/dashboard") return "chamber";
  if (path === "/wafers") {
    if (!id) return "pick";
    if (id !== guideCase) return "off";
    return phase === "map" || phase === "surface" ? phase : "cause";
  }
  if (path !== "/sessions") return "off";
  if (!id) return caseId === guideCase ? "start" : "off";
  if (!session) return "wait";
  if (session.case_id !== guideCase) return "off";
  if (session.history.length === 1 && phase !== "continue") return "changed";
  if (session.status === "IN_PROGRESS") return "test";
  return hash === "#report" ? "report" : "result";
}

/** Adds the Korean particle that fits the last syllable. */
export function josa(word: string, closed: string, open: string) {
  const code = word.charCodeAt(word.length - 1) - 0xac00;
  return word + (code >= 0 && code < 11172 && code % 28 ? closed : open);
}

export interface Rect {
  left: number;
  top: number;
  width: number;
  height: number;
}
function overlap(a: Rect, b: Rect) {
  return (
    Math.max(
      0,
      Math.min(a.left + a.width, b.left + b.width) - Math.max(a.left, b.left),
    ) *
    Math.max(
      0,
      Math.min(a.top + a.height, b.top + b.height) - Math.max(a.top, b.top),
    )
  );
}
/** Puts the bubble beside the lit card, never over the control to press. */
export function place(
  size: { width: number; height: number },
  spot: Rect,
  target: Rect | null,
  width: number,
  height: number,
) {
  const gap = 18,
    edge = 12;
  const right = spot.left + spot.width + gap,
    left = spot.left - size.width - gap,
    above = spot.top - size.height - gap,
    below = spot.top + spot.height + gap,
    beside = Math.max(spot.top, edge),
    end = spot.left + spot.width - size.width;
  const options = [
    [right, beside],
    [left, beside],
    [spot.left, below],
    [spot.left, above],
    ...(target
      ? [
          [end, target.top + target.height + gap],
          [end, target.top - size.height - gap],
        ]
      : []),
    [end, height],
    [end, 0],
  ].map(([x, y]) => ({
    left: Math.max(edge, Math.min(x, width - size.width - edge)),
    top: Math.max(edge, Math.min(y, height - size.height - edge)),
  }));
  const cost = (p: { left: number; top: number }) =>
    overlap({ ...p, ...size }, spot) +
    (target ? 1000 * overlap({ ...p, ...size }, target) : 0);
  return options.reduce((best, p) => (cost(p) < cost(best) ? p : best));
}
