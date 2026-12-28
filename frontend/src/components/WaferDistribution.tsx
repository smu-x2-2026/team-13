import { useId, useMemo } from "react";
import { contours } from "d3-contour";
import { type S } from "../api/client";

export type Point = S["WaferPointSchema"];
export type Coordinate = { x: number; y: number };
export const radius = 150;
export const bands = [
  { upper: 93, label: "< 93", rgb: [49, 23, 114] },
  { upper: 95, label: "93–<95", rgb: [34, 65, 205] },
  { upper: 97, label: "95–<97", rgb: [21, 134, 230] },
  { upper: 99, label: "97–<99", rgb: [9, 186, 181] },
  { upper: 101, label: "99–<101", rgb: [41, 177, 71] },
  { upper: 103, label: "101–<103", rgb: [232, 211, 48] },
  { upper: 105, label: "103–<105", rgb: [249, 147, 34] },
  { upper: 107, label: "105–<107", rgb: [232, 65, 42] },
  { upper: Infinity, label: "≥ 107", rgb: [153, 24, 38] },
];

function cross(a: Coordinate, b: Coordinate, c: Coordinate) {
  return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
}

function convexHull(points: Coordinate[]) {
  const sorted = [...points].sort((a, b) => a.x - b.x || a.y - b.y);
  function half(values: Coordinate[]) {
    const result: Coordinate[] = [];
    for (const point of values) {
      while (
        result.length > 1 &&
        cross(result[result.length - 2], result[result.length - 1], point) <= 0
      )
        result.pop();
      result.push(point);
    }
    return result.slice(0, -1);
  }
  return [...half(sorted), ...half(sorted.reverse())];
}

function kernel(a: Coordinate, b: Coordinate) {
  const dx = a.x - b.x;
  const dy = a.y - b.y;
  const distanceSquared = dx * dx + dy * dy;
  return distanceSquared === 0
    ? 0
    : 0.5 * distanceSquared * Math.log(distanceSquared);
}

// Thin-plate spline with the affine terms and constraints of the comparison draft.
function fit(points: Coordinate[], values: number[]) {
  const n = points.length;
  const matrix = points.map((point, i) => [
    ...points.map((other) => kernel(point, other)),
    1,
    point.x,
    point.y,
    values[i],
  ]);
  for (const project of [
    (p: Coordinate) => 1,
    (p: Coordinate) => p.x,
    (p: Coordinate) => p.y,
  ]) {
    matrix.push([...points.map(project), 0, 0, 0, 0]);
  }
  const size = matrix.length;
  for (let col = 0; col < size; col++) {
    let pivot = col;
    for (let row = col + 1; row < size; row++) {
      if (Math.abs(matrix[row][col]) > Math.abs(matrix[pivot][col]))
        pivot = row;
    }
    if (Math.abs(matrix[pivot][col]) < 1e-12) return null;
    [matrix[col], matrix[pivot]] = [matrix[pivot], matrix[col]];
    for (let row = col + 1; row < size; row++) {
      const ratio = matrix[row][col] / matrix[col][col];
      for (let j = col; j <= size; j++)
        matrix[row][j] -= ratio * matrix[col][j];
    }
  }
  const coefficients = new Array<number>(size).fill(0);
  for (let row = size - 1; row >= 0; row--) {
    let value = matrix[row][size];
    for (let j = row + 1; j < size; j++)
      value -= matrix[row][j] * coefficients[j];
    coefficients[row] = value / matrix[row][row];
  }
  return (point: Coordinate) => {
    let value =
      coefficients[n] +
      coefficients[n + 1] * point.x +
      coefficients[n + 2] * point.y;
    for (let i = 0; i < n; i++)
      value += coefficients[i] * kernel(point, points[i]);
    return value;
  };
}

const gridSize = 156;
const gridStep = 2;
const mapSize = gridSize * gridStep;

// Shared by the 2D and 3D views. Coordinates are in wafer radii.
export function makeEstimate(points: Point[]) {
  const coordinates = points.map((p) => ({
    x: p.x_mm / radius,
    y: p.y_mm / radius,
  }));
  const hull = convexHull(coordinates);
  if (hull.length < 3) return null;
  const estimate = fit(
    coordinates,
    points.map((p) => p.thickness_nm),
  );
  if (!estimate) return null;
  return { estimate, hull };
}

function makeDistribution(points: Point[]) {
  const model = makeEstimate(points);
  if (!model) return null;
  const { estimate, hull } = model;

  const values = Array.from({ length: gridSize ** 2 }, (_, i) =>
    estimate({
      x: (((i % gridSize) + 0.5) * gridStep - mapSize / 2) / radius,
      y: (mapSize / 2 - (Math.floor(i / gridSize) + 0.5) * gridStep) / radius,
    }),
  );
  const thresholds = bands.slice(0, -1).map(({ upper }) => upper);
  const layers = contours().size([gridSize, gridSize]).thresholds(thresholds)(
    values,
  );
  const outline = hull
    .map(
      ({ x, y }) => `${mapSize / 2 + x * radius},${mapSize / 2 - y * radius}`,
    )
    .join(" ");

  return { layers, outline };
}

// `pale` fades everything outside the outermost points instead of hatching it.
export function Distribution({
  points,
  pale = false,
  label = "RBF 2D 두께 분포도와 외곽 외삽 영역",
}: {
  points: Point[];
  pale?: boolean;
  label?: string;
}) {
  const id = useId();
  const center = mapSize / 2;
  const distribution = useMemo(() => makeDistribution(points), [points]);
  if (!distribution) {
    return (
      <p className="wafer-map-error" role="status">
        2D 분포도를 계산할 수 없습니다.
      </p>
    );
  }

  return (
    <svg
      className="wafer-contours"
      viewBox={`0 0 ${mapSize} ${mapSize}`}
      role="img"
      aria-label={label}
    >
      <defs>
        <clipPath id={`${id}-wafer`}>
          <circle cx={center} cy={center} r={radius} />
        </clipPath>
        <mask
          id={`${id}-edge`}
          maskUnits="userSpaceOnUse"
          x={0}
          y={0}
          width={mapSize}
          height={mapSize}
        >
          <circle cx={center} cy={center} r={radius} fill="white" />
          {pale ? (
            <circle
              cx={center}
              cy={center}
              r={Math.max(...points.map((p) => Math.hypot(p.x_mm, p.y_mm)))}
              fill="black"
            />
          ) : (
            <polygon points={distribution.outline} fill="black" />
          )}
        </mask>
        <pattern
          id={`${id}-hatch`}
          width={6}
          height={6}
          patternUnits="userSpaceOnUse"
          patternTransform="rotate(45)"
        >
          <rect width={6} height={6} fill="white" fillOpacity={0.16} />
          <path
            d="M0 0V6"
            stroke="#18253a"
            strokeOpacity={0.62}
            strokeWidth={1.6}
          />
          <path d="M2 0V6" stroke="white" strokeOpacity={0.62} />
        </pattern>
      </defs>
      <g clipPath={`url(#${id}-wafer)`}>
        <rect
          width={mapSize}
          height={mapSize}
          fill={`rgb(${bands[0].rgb.join(",")})`}
        />
        {distribution.layers.map((layer, i) => {
          const path = layer.coordinates
            .flatMap((polygon) =>
              polygon.map(
                (ring) =>
                  "M" +
                  ring
                    .map(
                      ([x, y]) =>
                        `${(x * gridStep).toFixed(2)},${(y * gridStep).toFixed(2)}`,
                    )
                    .join("L") +
                  "Z",
              ),
            )
            .join("");
          return (
            <path
              key={layer.value}
              d={path}
              fill={`rgb(${bands[i + 1].rgb.join(",")})`}
              fillRule="evenodd"
            />
          );
        })}
      </g>
      <rect
        width={mapSize}
        height={mapSize}
        fill={pale ? "#fff" : `url(#${id}-hatch)`}
        fillOpacity={pale ? 0.6 : undefined}
        mask={`url(#${id}-edge)`}
      />
      {!pale && (
        <polygon
          points={distribution.outline}
          fill="none"
          stroke="#fff"
          strokeOpacity={0.84}
          strokeWidth={1}
        />
      )}
    </svg>
  );
}

export function DistributionScale({ pale = false }: { pale?: boolean }) {
  return (
    <div className="wafer-band-legend">
      <strong>두께 (nm)</strong>
      <ul aria-label="두께 구간">
        {bands
          .slice()
          .reverse()
          .map(({ label, rgb }) => (
            <li key={label}>
              <span
                aria-hidden="true"
                style={{ backgroundColor: `rgb(${rgb.join(",")})` }}
              />
              {label}
            </li>
          ))}
      </ul>
      <div className="wafer-edge-key">
        <span aria-hidden="true" className={pale ? "pale" : undefined} />
        외삽 영역 (추정)
      </div>
    </div>
  );
}
