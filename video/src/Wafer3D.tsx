import { useLayoutEffect, useMemo, useRef, type CSSProperties } from "react";
import {
  createView,
  makeSurfaceData,
  nmHeight,
} from "../../frontend/src/components/WaferSurface3D";
import {
  radius,
  type Point,
} from "../../frontend/src/components/WaferDistribution";

const supersample = 2;

// Same ring fade as frontend/src/landing/HeroSurface.tsx, which does not export it.
function makeHeroData(points: Point[]) {
  const data = makeSurfaceData(points);
  if (!data) return null;
  const measured =
    Math.max(...points.map((p) => Math.hypot(p.x_mm, p.y_mm))) / radius;
  const { positions, uvs } = data;
  for (let i = 0; i < uvs.length / 2; i++) {
    const distance = Math.hypot(positions[i * 3], positions[i * 3 + 2]);
    uvs[i * 2 + 1] = distance > measured + 1e-6 ? 0.75 : 0.25;
  }
  return data;
}

// Drawn height of 1 nm, in mm of wafer, at the given exaggeration.
export function mmPerNm(exaggeration: number) {
  return nmHeight * exaggeration * radius;
}

// The camera angle comes from the props alone, never from the clock.
// `azimuth` and `elevation` are in degrees.
export function Wafer3D({
  points,
  azimuth,
  width,
  height,
  distance = 3.1,
  elevation = 18,
  exaggeration = 1,
  style,
}: {
  points: Point[];
  azimuth: number;
  width: number;
  height: number;
  distance?: number;
  elevation?: number;
  exaggeration?: number;
  style?: CSSProperties;
}) {
  const gl = useRef<HTMLCanvasElement>(null);
  const shown = useRef<HTMLCanvasElement>(null);
  const view = useRef<ReturnType<typeof createView> | null>(null);
  const data = useMemo(() => makeHeroData(points), [points]);

  useLayoutEffect(() => {
    if (!data || !gl.current) return;
    const created = createView(gl.current, data, points, () => {}, true);
    created.controls.maxPolarAngle = Math.PI / 2;
    view.current = created;
    return () => {
      created.dispose();
      view.current = null;
    };
  }, [data, points]);

  useLayoutEffect(() => {
    if (!view.current || !gl.current || !shown.current) return;
    const turn = (azimuth * Math.PI) / 180;
    const tilt = (elevation * Math.PI) / 180;
    view.current.camera.position.set(
      distance * Math.cos(tilt) * Math.sin(turn),
      distance * Math.sin(tilt),
      distance * Math.cos(tilt) * Math.cos(turn),
    );
    view.current.controls.update();
    view.current.update(exaggeration, false);
    // A WebGL buffer is cleared after it is shown, so the screenshot could miss
    // it. Copy it at once to a 2D canvas, which keeps its pixels.
    const context = shown.current.getContext("2d");
    if (!context) return;
    context.clearRect(0, 0, shown.current.width, shown.current.height);
    context.drawImage(
      gl.current,
      0,
      0,
      shown.current.width,
      shown.current.height,
    );
  }, [data, points, azimuth, width, height, distance, elevation, exaggeration]);

  return (
    <div style={{ position: "relative", width, height, ...style }}>
      <div
        style={{
          position: "absolute",
          width: 0,
          height: 0,
          overflow: "hidden",
          visibility: "hidden",
        }}
      >
        <canvas
          ref={gl}
          style={{
            display: "block",
            width: width * supersample,
            height: height * supersample,
          }}
        />
      </div>
      <canvas
        ref={shown}
        width={width * supersample}
        height={height * supersample}
        style={{ display: "block", width, height }}
      />
    </div>
  );
}
