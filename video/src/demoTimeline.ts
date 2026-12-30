import { fps, type Schedule } from "./timeline.ts";

// public/demo/recording.json, written by scripts/record-demo.mjs. Times are
// seconds from the start of the recording, positions are pixels of the page.
export type Box = { x: number; y: number; w: number; h: number };
export type Recording = {
  meta: {
    width: number;
    height: number;
    fps: number;
    wafer: string;
    caseId: string;
    slowdown: number;
    duration: number;
  };
  scenes: { s3: number; s4: number; s5: number; s6: number };
  cues: { t: number; name: string }[];
  cursor: number[][];
  clicks: { t: number; x: number; y: number }[];
  camera: { t: number; box: Box | null; wide?: boolean }[];
  captions: { from: number; to: number; text: string }[];
};

// Length of the opening and of the ending, in seconds.
const openingSeconds = 8;
const endingSeconds = 6;

// A bell of the music: which of its notes, and when.
export type Hit = { frame: number; bell: "pick" | "tests" | "logo"; index: number };
export type DemoSchedule = Schedule & { hits: Hit[] };

// Scene starts of the demo. Scenes 2 to 6 are the recording, so their starts
// and the bells follow whatever was recorded.
export function demoSchedule(recording: Recording): DemoSchedule {
  const s2 = openingSeconds * fps;
  const at = (seconds: number) => s2 + Math.round(seconds * fps);
  const s7 = at(recording.meta.duration);
  const applied = recording.cues.filter((cue) => cue.name === "apply");
  return {
    starts: {
      s1: 0,
      s2,
      s3: at(recording.scenes.s3),
      s4: at(recording.scenes.s4),
      s5: at(recording.scenes.s5),
      s6: at(recording.scenes.s6),
      s7,
      end: s7 + endingSeconds * fps,
    },
    riseFrames: 60,
    // Not used: the bells of the demo are listed in `hits`.
    testFrames: 0,
    music: "music-demo.wav",
    hits: [
      ...recording.cues
        .filter((cue) => cue.name === "recommend")
        .map((cue): Hit => ({ frame: at(cue.t), bell: "pick", index: 0 })),
      ...applied.map(
        (cue, index): Hit => ({ frame: at(cue.t), bell: "tests", index }),
      ),
      { frame: s7 + logoCue, bell: "logo", index: 0 },
    ],
  };
}

// The logo appears this many frames into the ending, as in the promo.
export const logoCue = 16;

// ---------------------------------------------------------------------------
// Camera
// ---------------------------------------------------------------------------

// What the window shows: the page point at its middle and the magnification.
export type View = { x: number; y: number; scale: number };

// Seconds a camera move takes.
const moveSeconds = 0.85;
// A framed box fills this share of the window at most.
const fill = 0.86;
// Magnification for something to read, and for something to watch as a whole.
const readScale = [1.6, 2.2] as const;
const wideScale = [1, 1.5] as const;

function clamp(value: number, low: number, high: number) {
  return Math.min(high, Math.max(low, value));
}

function ease(t: number) {
  const x = clamp(t, 0, 1);
  return x < 0.5 ? 4 * x ** 3 : 1 - (-2 * x + 2) ** 3 / 2;
}

// The view that frames a box without leaving the page.
function viewOf(
  entry: Recording["camera"][number],
  { width, height }: Recording["meta"],
): View {
  const { box } = entry;
  if (!box) return { x: width / 2, y: height / 2, scale: 1 };
  const [low, high] = entry.wide ? wideScale : readScale;
  const scale = clamp(
    Math.min((width * fill) / box.w, (height * fill) / box.h),
    low,
    high,
  );
  return {
    x: clamp(box.x + box.w / 2, width / 2 / scale, width - width / 2 / scale),
    y: clamp(box.y + box.h / 2, height / 2 / scale, height - height / 2 / scale),
    scale,
  };
}

// The view at `time`. Each entry starts a move from wherever the camera is at
// that moment, so a move that begins before the last one ended stays smooth.
export function viewAt(recording: Recording, time: number): View {
  const { meta } = recording;
  let view: View = { x: meta.width / 2, y: meta.height / 2, scale: 1 };
  const entries = recording.camera.filter((entry) => entry.t <= time);
  entries.forEach((entry, i) => {
    const until = i + 1 < entries.length ? entries[i + 1].t : time;
    const to = viewOf(entry, meta);
    const k = ease((until - entry.t) / moveSeconds);
    view = {
      x: view.x + (to.x - view.x) * k,
      y: view.y + (to.y - view.y) * k,
      scale: view.scale + (to.scale - view.scale) * k,
    };
  });
  return view;
}

// ---------------------------------------------------------------------------
// Cursor
// ---------------------------------------------------------------------------

// Cursor position at `time`, between the two samples around it.
export function cursorAt(recording: Recording, time: number) {
  const samples = recording.cursor;
  let low = 0;
  let high = samples.length - 1;
  if (time <= samples[0][0]) return { x: samples[0][1], y: samples[0][2] };
  if (time >= samples[high][0])
    return { x: samples[high][1], y: samples[high][2] };
  while (high - low > 1) {
    const middle = (low + high) >> 1;
    if (samples[middle][0] <= time) low = middle;
    else high = middle;
  }
  const [t0, x0, y0] = samples[low];
  const [t1, x1, y1] = samples[high];
  const k = t1 > t0 ? (time - t0) / (t1 - t0) : 0;
  return { x: x0 + (x1 - x0) * k, y: y0 + (y1 - y0) * k };
}
