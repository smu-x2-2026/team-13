import type { ComponentType } from "react";
import { Composition, Still } from "remotion";
import { Demo, demo } from "./Demo";
import { Promo } from "./Promo";
import {
  Candidates,
  Compare,
  Ending,
  Opening,
  Problem,
  Recommend,
  Update,
} from "./scenes";
import { fps, promo30, promo40 } from "./timeline";

// One still per scene, for choosing the look before any animation exists.
const stills: [string, ComponentType][] = [
  ["S1", Opening],
  ["S2", Problem],
  ["S3", Candidates],
  ["S4", Recommend],
  ["S5", Update],
  ["S6", Compare],
  ["S7", Ending],
];

export default function Root() {
  return (
    <>
      {(
        [
          ["Promo", promo30],
          ["Promo40", promo40],
        ] as const
      ).map(([id, schedule]) => (
        <Composition
          key={id}
          id={id}
          component={Promo}
          defaultProps={{ schedule }}
          width={1920}
          height={1080}
          fps={fps}
          durationInFrames={schedule.starts.end}
        />
      ))}
      <Composition
        id="Demo"
        component={Demo}
        width={1920}
        height={1080}
        fps={fps}
        durationInFrames={demo.starts.end}
      />
      {stills.map(([id, component]) => (
        <Still
          key={id}
          id={id}
          component={component}
          width={1920}
          height={1080}
        />
      ))}
    </>
  );
}
