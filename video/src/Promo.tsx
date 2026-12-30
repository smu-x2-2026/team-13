import type { ReactNode } from "react";
import { Html5Audio, staticFile, useCurrentFrame } from "remotion";
import { wafers } from "../../frontend/src/landing/wafers";
import {
  Backdrop,
  CandidatesContent,
  CompareContent,
  CornerBrand,
  EndingContent,
  endingDistance,
  endingWafer,
  example,
  exampleExaggeration,
  Note,
  notes,
  openingDistance,
  openingWafer,
  OpeningText,
  ProblemContent,
  RecommendContent,
  sideDistance,
  sideWafer,
  UpdateContent,
} from "./scenes";
import { azimuthAt, cues, ramp, type Schedule } from "./timeline";
import { Wafer3D } from "./Wafer3D";

// Length of a fade between scenes, in frames (about 0.45 s).
const fade = 14;
// How long the wafer takes to move between its places (about 0.75 s).
const move = 22;
// The wafer starts to rise from flat at this frame.
const riseStart = 6;
// A scale of exactly 0 leaves the surface without usable normals.
const flat = 0.02;

// 1 while the frame is inside [from, to), with a fade at each end.
function during(frame: number, from: number, to: number) {
  return Math.min(
    ramp(frame, from, from + fade),
    1 - ramp(frame, to - fade, to),
  );
}

// The wafer is drawn once, in its opening view, and moved by a transform.
// A place is the offset and scale that match one of the stills' views.
function place(
  box: { left: number; top: number; width: number; height: number },
  distance: number,
) {
  return {
    x: box.left + box.width / 2 - (openingWafer.left + openingWafer.width / 2),
    y: box.top + box.height / 2 - (openingWafer.top + openingWafer.height / 2),
    // Apparent size follows view height over camera distance.
    scale: box.height / distance / (openingWafer.height / openingDistance),
  };
}
const side = place(sideWafer, sideDistance);
const ending = place(endingWafer, endingDistance);

function Wafer({ frame, schedule }: { frame: number; schedule: Schedule }) {
  const { starts } = schedule;
  const opacity = Math.max(
    during(frame, starts.s1, starts.s2),
    during(frame, starts.s3, starts.s6),
    ramp(frame, starts.s7, starts.s7 + fade),
  );
  if (opacity === 0) return null;
  // To the side as it returns for scene 3, to the middle again for the ending.
  const toEnding = ramp(frame, starts.s7, starts.s7 + move);
  const toSide = ramp(frame, starts.s3, starts.s3 + move) - toEnding;
  const x = side.x * toSide + ending.x * toEnding;
  const y = side.y * toSide + ending.y * toEnding;
  const scale =
    1 + (side.scale - 1) * toSide + (ending.scale - 1) * toEnding;
  return (
    <div
      style={{
        position: "absolute",
        left: openingWafer.left,
        top: openingWafer.top,
        opacity,
        transform: `translate(${x}px, ${y}px) scale(${scale})`,
      }}
    >
      <Wafer3D
        points={wafers[example]}
        azimuth={azimuthAt(frame, schedule)}
        width={openingWafer.width}
        height={openingWafer.height}
        distance={openingDistance}
        exaggeration={
          flat +
          (exampleExaggeration - flat) *
            ramp(frame, riseStart, riseStart + schedule.riseFrames)
        }
      />
    </div>
  );
}

// Mounts a scene only while it is on screen and fades it out at its end.
// The children get the frame counted from the scene's start.
function Scene({
  frame,
  from,
  to,
  children,
}: {
  frame: number;
  from: number;
  to: number;
  children: (local: number) => ReactNode;
}) {
  if (frame < from || frame >= to) return null;
  return (
    <div
      style={{
        position: "absolute",
        inset: 0,
        opacity: 1 - ramp(frame, to - fade, to),
      }}
    >
      {children(frame - from)}
    </div>
  );
}

// The same video for any schedule: only scene lengths, the rise and the pace
// of scene 5 change.
export function Promo({ schedule }: { schedule: Schedule }) {
  const frame = useCurrentFrame();
  const { starts, testFrames } = schedule;
  const risen = riseStart + schedule.riseFrames;
  const noteSpans: [string, number, number][] = [
    [notes.opening, starts.s1, starts.s2],
    [notes.problem, starts.s2, starts.s3],
    [notes.example, starts.s3, starts.s6],
    [notes.compare, starts.s6, starts.s7],
    // The video ends on this one, so it does not fade out.
    [notes.ending, starts.s7, starts.end + fade],
  ];
  return (
    <Backdrop>
      <Html5Audio src={staticFile(schedule.music)} />
      <Wafer frame={frame} schedule={schedule} />

      <Scene frame={frame} from={starts.s1} to={starts.s2}>
        {(t) => <OpeningText shown={ramp(t, risen + 2, risen + 20)} />}
      </Scene>

      <Scene frame={frame} from={starts.s2} to={starts.s3}>
        {(t) => (
          <ProblemContent
            title={ramp(t, 0, 16)}
            maps={[ramp(t, 6, 24), ramp(t, 6, 24)]}
            // 1 s after the maps.
            causes={[ramp(t, 54, 72), ramp(t, 60, 78)]}
          />
        )}
      </Scene>

      <Scene frame={frame} from={starts.s3} to={starts.s4}>
        {(t) => (
          <CandidatesContent
            title={ramp(t, 0, 16)}
            label={ramp(t, 10, 24)}
            rows={[0, 1, 2, 3].map((i) => {
              const start = 16 + i * 3;
              return {
                shown: ramp(t, start, start + 12),
                filled: ramp(t, start + 4, start + 34),
                value: ramp(t, start + 24, start + 38),
              };
            })}
            aside={ramp(t, 60, 74)}
          />
        )}
      </Scene>

      <Scene frame={frame} from={starts.s4} to={starts.s5}>
        {(t) => (
          <RecommendContent
            title={ramp(t, 0, 16)}
            table={ramp(t, 8, 24)}
            pick={ramp(t, cues.pick, cues.pick + 20)}
          />
        )}
      </Scene>

      <Scene frame={frame} from={starts.s5} to={starts.s6}>
        {(t) => (
          <UpdateContent
            title={ramp(t, 0, 16)}
            panel={ramp(t, 8, 24)}
            stage={[0, 1, 2].reduce((sum, i) => {
              const start = cues.firstTest + i * testFrames;
              return sum + ramp(t, start, start + 18);
            }, 0)}
          />
        )}
      </Scene>

      <Scene frame={frame} from={starts.s6} to={starts.s7}>
        {(t) => (
          <CompareContent
            title={ramp(t, 0, 16)}
            table={ramp(t, 6, 20)}
            grown={ramp(t, 16, 46)}
            amounts={ramp(t, 42, 56)}
            asides={ramp(t, 56, 70)}
          />
        )}
      </Scene>

      <Scene frame={frame} from={starts.s7} to={starts.end + fade}>
        {(t) => (
          <EndingContent
            brand={ramp(t, cues.logo, cues.logo + 16)}
            line={ramp(t, cues.logo + 10, cues.logo + 26)}
          />
        )}
      </Scene>

      <div style={{ opacity: 1 - ramp(frame, starts.s7 - fade, starts.s7) }}>
        <CornerBrand />
      </div>
      {noteSpans.map(
        ([text, from, to]) =>
          frame >= from &&
          frame < to && (
            <div key={text} style={{ opacity: during(frame, from, to) }}>
              <Note>
                {text}
                {text === notes.opening && (
                  // Only once the wafer has reached the height it states.
                  <span style={{ opacity: ramp(frame, risen, risen + fade) }}>
                    {notes.openingHeight}
                  </span>
                )}
              </Note>
            </div>
          ),
      )}
    </Backdrop>
  );
}
