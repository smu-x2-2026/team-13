import type { ReactNode } from "react";
import {
  AbsoluteFill,
  Html5Audio,
  OffthreadVideo,
  Sequence,
  staticFile,
  useCurrentFrame,
} from "remotion";
import { wafers } from "../../frontend/src/landing/wafers";
import data from "../public/demo/recording.json";
import {
  cursorAt,
  demoSchedule,
  logoCue,
  type Recording,
  viewAt,
} from "./demoTimeline.ts";
import {
  appear,
  Backdrop,
  color,
  EndingContent,
  endingDistance,
  endingWafer,
  example,
  exampleExaggeration,
  Note,
  openingDistance,
  openingWafer,
} from "./scenes";
import { azimuthAt, fps, promo40, ramp } from "./timeline";
import { mmPerNm, Wafer3D } from "./Wafer3D";

// The app as it was recorded by scripts/record-demo.mjs. Where the cursor is,
// where it clicks and what the camera frames all come from this file.
const recording = data as Recording;
export const demo = demoSchedule(recording);
const { starts } = demo;

// Background music, in public/. This track was chosen by ear and is a fixed
// 80 s file: scripts/make-music.mjs does not write it, and its accents do not
// follow the recording. `demo.music` is the track that script does write,
// with a bell at each applied result.
const music = "music-80-upbeat.wav";

// Length of a fade between the opening, the recording and the ending.
const fade = 14;
// The wafer starts to rise from flat at this frame, as in the promo.
const riseStart = 6;
const flat = 0.02;

// The opening and the ending show the recorded wafer when the landing page
// has its measurements, and the promo's example otherwise.
const waferId = recording.meta.wafer in wafers ? recording.meta.wafer : example;
const points = wafers[waferId as keyof typeof wafers];
const heightNote = `높이 과장 ${exampleExaggeration.toFixed(1)}배 (1 nm ≈ ${mmPerNm(exampleExaggeration).toFixed(1)} mm)`;

// Where the recording sits on the 1920x1080 frame. The band under it is kept
// for the caption, which therefore never covers the app.
const page = { width: recording.meta.width, height: recording.meta.height };
const windowScale = 0.9;
const windowBox = {
  left: (1920 - page.width * windowScale) / 2,
  top: 22,
  width: page.width * windowScale,
  height: page.height * windowScale,
};
const captionTop = windowBox.top + windowBox.height;

// The drawn cursor is this many times the size of the arrow below, and it
// grows with the camera's magnification raised to `cursorGrowth`.
const cursorSize = 2.3;
const cursorGrowth = 0.4;
// Seconds the ring around a click takes to spread and fade.
const rippleSeconds = 0.55;

function Cursor({ time, scale }: { time: number; scale: number }) {
  const { x, y } = cursorAt(recording, time);
  // On the page the cursor shrinks as the camera magnifies, but not as much.
  const size = cursorSize * scale ** (cursorGrowth - 1);
  // Pressed in a little around each click.
  const press = Math.max(
    0,
    ...recording.clicks.map((click) => {
      const since = time - click.t;
      return since < 0
        ? ramp(since, -0.1, 0)
        : 1 - ramp(since, 0.05, 0.25);
    }),
  );
  return (
    <>
      {recording.clicks.map((click) => {
        const progress = (time - click.t) / rippleSeconds;
        if (progress < 0 || progress >= 1) return null;
        const spread = 1 - (1 - progress) ** 3;
        const radius = ((10 + 30 * spread) * size) / cursorSize;
        return (
          <div
            key={click.t}
            style={{
              position: "absolute",
              left: click.x - radius,
              top: click.y - radius,
              width: radius * 2,
              height: radius * 2,
              borderRadius: "50%",
              boxSizing: "border-box",
              border: `${(3 * size) / cursorSize}px solid ${color.purple}`,
              background: "rgba(89, 75, 234, 0.16)",
              opacity: (1 - progress) ** 1.5,
            }}
          />
        );
      })}
      <svg
        width={16}
        height={22}
        viewBox="-1.5 -1.5 16 22"
        style={{
          position: "absolute",
          // The tip of the arrow is the pointer's position.
          left: x - 1.5,
          top: y - 1.5,
          overflow: "visible",
          transformOrigin: "1.5px 1.5px",
          transform: `scale(${size * (1 - 0.16 * press)})`,
          filter: "drop-shadow(0 1.2px 1.6px rgba(15, 23, 42, 0.38))",
        }}
      >
        <path
          d="M0 0 L0 16.6 L4.5 12.5 L7.5 19.3 L10.3 18.1 L7.3 11.4 L13.2 11.4 Z"
          fill="#111827"
          stroke="#ffffff"
          strokeWidth={1.3}
          strokeLinejoin="round"
        />
      </svg>
    </>
  );
}

// The recording in its window, seen through the camera.
function Screen({ frame }: { frame: number }) {
  const time = (frame - starts.s2) / fps;
  const view = viewAt(recording, time);
  const shown = Math.min(
    ramp(frame, starts.s2, starts.s2 + fade),
    1 - ramp(frame, starts.s7 - fade, starts.s7),
  );
  return (
    <>
      <AbsoluteFill
        style={{
          opacity: shown,
          background:
            "linear-gradient(135deg, #dde4fb 0%, #e8e3fb 48%, #d6eeea 100%)",
        }}
      />
      <div
        style={{
          position: "absolute",
          ...windowBox,
          overflow: "hidden",
          borderRadius: 16,
          background: "#ffffff",
          boxShadow:
            "0 28px 70px rgba(27, 35, 57, 0.24), 0 2px 10px rgba(27, 35, 57, 0.12)",
          opacity: shown,
          transform: `scale(${0.975 + 0.025 * shown})`,
        }}
      >
        <div
          style={{
            width: page.width,
            height: page.height,
            transformOrigin: "0 0",
            transform: `scale(${windowScale})`,
          }}
        >
          <div
            style={{
              position: "absolute",
              width: page.width,
              height: page.height,
              transformOrigin: "0 0",
              transform: `translate(${page.width / 2 - view.x * view.scale}px, ${page.height / 2 - view.y * view.scale}px) scale(${view.scale})`,
            }}
          >
            <Sequence from={starts.s2} layout="none">
              <OffthreadVideo
                src={staticFile("demo/recording.mp4")}
                muted
                style={{ width: page.width, height: page.height }}
              />
            </Sequence>
            <Cursor time={time} scale={view.scale} />
          </div>
        </div>
      </div>
      {recording.captions.map((caption) => {
        const shownText = Math.min(
          ramp(time, caption.from, caption.from + 0.3),
          1 - ramp(time, caption.to - 0.3, caption.to),
        );
        return (
          shownText > 0 && (
            <Caption key={caption.from} shown={shownText * shown}>
              {caption.text}
            </Caption>
          )
        );
      })}
    </>
  );
}

// One line under the window.
function Caption({ shown, children }: { shown: number; children: ReactNode }) {
  return (
    <div
      style={{
        position: "absolute",
        left: 0,
        right: 0,
        top: captionTop,
        height: 1080 - captionTop,
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        fontSize: 32,
        fontWeight: 600,
        letterSpacing: -0.5,
        opacity: shown,
      }}
    >
      {children}
    </div>
  );
}

// 1. The promo's opening: the wafer rises from flat.
function Opening({ frame }: { frame: number }) {
  const risen = riseStart + demo.riseFrames;
  return (
    <div style={{ opacity: 1 - ramp(frame, starts.s2 - fade, starts.s2) }}>
      <Wafer3D
        points={points}
        azimuth={azimuthAt(frame, promo40)}
        width={openingWafer.width}
        height={openingWafer.height}
        distance={openingDistance}
        exaggeration={
          flat + (exampleExaggeration - flat) * ramp(frame, riseStart, risen)
        }
        style={{
          position: "absolute",
          left: openingWafer.left,
          top: openingWafer.top,
        }}
      />
      <h1
        style={{
          position: "absolute",
          left: 0,
          right: 0,
          top: 818,
          margin: 0,
          textAlign: "center",
          fontSize: 62,
          fontWeight: 700,
          letterSpacing: -1.6,
          lineHeight: 1.25,
          ...appear(ramp(frame, risen + 2, risen + 20)),
        }}
      >
        박막 두께가 고르지 않다. 원인은 무엇인가?
      </h1>
      <Note>
        합성 데이터 예시 · {waferId} · 옅은 외곽은 측정 범위 밖 추정
        <span style={{ opacity: ramp(frame, risen, risen + fade) }}>
          {" · "}
          {heightNote}
        </span>
      </Note>
    </div>
  );
}

// 7. The promo's ending, with the team's name under it.
function Ending({ frame }: { frame: number }) {
  const local = frame - starts.s7;
  return (
    <div style={{ opacity: ramp(local, 0, fade) }}>
      <Wafer3D
        points={points}
        // The promo's ending view.
        azimuth={azimuthAt(promo40.starts.s7 + local, promo40)}
        width={endingWafer.width}
        height={endingWafer.height}
        distance={endingDistance}
        exaggeration={exampleExaggeration}
        style={{
          position: "absolute",
          left: endingWafer.left,
          top: endingWafer.top,
        }}
      />
      <EndingContent
        brand={ramp(local, logoCue, logoCue + 16)}
        line={ramp(local, logoCue + 10, logoCue + 26)}
      />
      <p
        style={{
          position: "absolute",
          left: 0,
          right: 0,
          top: 890,
          margin: 0,
          textAlign: "center",
          fontSize: 30,
          fontWeight: 600,
          color: color.muted,
          ...appear(ramp(local, logoCue + 22, logoCue + 38)),
        }}
      >
        Team 13
      </p>
      <Note>
        합성 데이터 예시 · {waferId} · {heightNote} · 모든 수치는 합성 사례
        기준이며 실제 장비 성능이나 비용 절감 실적이 아닙니다
      </Note>
    </div>
  );
}

// The demo: the promo's opening, the recorded app with a drawn cursor and a
// camera that follows it, and the promo's ending.
export function Demo() {
  const frame = useCurrentFrame();
  return (
    <Backdrop>
      <Html5Audio src={staticFile(music)} />
      {frame < starts.s2 && <Opening frame={frame} />}
      {frame >= starts.s2 && frame < starts.s7 && <Screen frame={frame} />}
      {frame >= starts.s7 && <Ending frame={frame} />}
    </Backdrop>
  );
}
