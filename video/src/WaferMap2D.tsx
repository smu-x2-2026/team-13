import { useLayoutEffect, useRef } from "react";
import {
  bands,
  makeEstimate,
  radius,
  type Point,
} from "../../frontend/src/components/WaferDistribution";

const supersample = 2;
// Same fade as the `pale` mode of the landing page map.
const paleMix = 0.6;

// Banded 2D thickness map. Outside the outermost points it is drawn pale.
export function WaferMap2D({
  points,
  size,
}: {
  points: Point[];
  size: number;
}) {
  const canvas = useRef<HTMLCanvasElement>(null);

  useLayoutEffect(() => {
    const context = canvas.current?.getContext("2d");
    const model = makeEstimate(points);
    if (!context || !model) return;
    const pixels = size * supersample;
    const image = context.createImageData(pixels, pixels);
    const measured =
      Math.max(...points.map((p) => Math.hypot(p.x_mm, p.y_mm))) / radius;
    for (let row = 0; row < pixels; row++) {
      for (let col = 0; col < pixels; col++) {
        const x = ((col + 0.5) / pixels) * 2 - 1;
        const y = 1 - ((row + 0.5) / pixels) * 2;
        const distance = Math.hypot(x, y);
        if (distance > 1) continue;
        const thickness = model.estimate({ x, y });
        const { rgb } = bands.find((band) => thickness < band.upper)!;
        const mix = distance > measured ? paleMix : 0;
        image.data.set(
          [...rgb.map((v) => Math.round(v + (255 - v) * mix)), 255],
          (row * pixels + col) * 4,
        );
      }
    }
    context.putImageData(image, 0, 0);
  }, [points, size]);

  return (
    <canvas
      ref={canvas}
      width={size * supersample}
      height={size * supersample}
      style={{
        display: "block",
        width: size,
        height: size,
        borderRadius: "50%",
      }}
    />
  );
}
