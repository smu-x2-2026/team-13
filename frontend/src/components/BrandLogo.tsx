import { useId } from "react";

const WAFER_VNOTCH_PATH =
  "M 86.65 36.66 A 39.00 39.00 0 0 1 56.44 88.47 L 50.00 82.80 L 43.56 88.47 A 39.00 39.00 0 1 1 70.09 16.57";

const ARROW1_PATH =
  "M 28.38 46.62 L 40.03 58.27 L 35.36 59.26 L 48.80 62.80 L 45.26 49.36 L 44.27 54.03 L 32.62 42.38 A 3.00 3.00 0 0 0 28.38 46.62 Z";

const ARROW2_PATH =
  "M 54.08 61.75 L 86.49 23.96 L 88.10 29.29 L 91.50 13.50 L 76.41 19.27 L 81.93 20.05 L 49.52 57.85 A 3.00 3.00 0 0 0 54.08 61.75 Z";

const ARROW1_SIMPLE_PATH =
  "M 28.17 46.83 L 39.40 58.06 L 34.59 59.19 L 48.80 62.80 L 45.19 48.59 L 44.06 53.40 L 32.83 42.17 A 3.30 3.30 0 0 0 28.17 46.83 Z";

const ARROW2_SIMPLE_PATH =
  "M 54.31 61.95 L 86.32 24.61 L 88.09 30.07 L 91.50 13.50 L 75.64 19.40 L 81.31 20.31 L 49.29 57.65 A 3.30 3.30 0 0 0 54.31 61.95 Z";

const FULL_DOTS: readonly [number, number][] = [
  [50.0, 23.0],
  [37.5, 34.5],
  [50.0, 34.5],
  [62.5, 34.5],
  [23.5, 48.0],
  [50.0, 46.5],
  [75.5, 49.0],
  [64.0, 62.0],
  [50.0, 73.2],
];

const SIMPLE_DOTS: readonly [number, number][] = [
  [50.0, 25.0],
  [37.5, 35.5],
  [50.0, 45.5],
  [65.0, 62.5],
  [25.5, 51.0],
];

export type BrandVariant = "badge" | "light" | "dark";

export function BrandMark({
  size = 36,
  variant = "badge",
  simplified = variant === "badge",
  className,
}: {
  size?: number;
  variant?: BrandVariant;
  simplified?: boolean;
  className?: string;
}) {
  const uid = useId().replace(/:/g, "");
  const a1Id = `fc-a1-${uid}`;
  const a2Id = `fc-a2-${uid}`;

  const isDarkPalette = variant === "badge" || variant === "dark";
  const ringColor = isDarkPalette ? "#FFFFFF" : "#0F172A";
  const dotColor = isDarkPalette ? "#475569" : "#CBD5E1";
  const a1Start = isDarkPalette ? "#FDBA74" : "#FB923C";
  const a1End = isDarkPalette ? "#F97316" : "#EA580C";
  const a2Start = isDarkPalette ? "#3B82F6" : "#2563EB";
  const a2End = isDarkPalette ? "#2DD4BF" : "#0D9488";

  const dots = simplified ? SIMPLE_DOTS : FULL_DOTS;
  const dotR = simplified ? 3.3 : 2.9;
  const ringW = simplified ? 7.4 : isDarkPalette ? 6.8 : 6.4;
  const arrow1Path = simplified ? ARROW1_SIMPLE_PATH : ARROW1_PATH;
  const arrow2Path = simplified ? ARROW2_SIMPLE_PATH : ARROW2_PATH;

  const content = (
    <>
      {dots.map(([cx, cy], idx) => (
        <circle key={idx} cx={cx} cy={cy} r={dotR} fill={dotColor} />
      ))}
      <path
        d={WAFER_VNOTCH_PATH}
        fill="none"
        stroke={ringColor}
        strokeWidth={ringW}
        strokeLinecap="round"
        strokeLinejoin="miter"
        strokeMiterlimit={6}
      />
      <path d={arrow1Path} fill={`url(#${a1Id})`} />
      <path d={arrow2Path} fill={`url(#${a2Id})`} />
    </>
  );

  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 100 100"
      aria-hidden="true"
      className={className}
    >
      <defs>
        <linearGradient id={a1Id} x1="30%" y1="45%" x2="49%" y2="63%">
          <stop offset="0%" stopColor={a1Start} />
          <stop offset="100%" stopColor={a1End} />
        </linearGradient>
        <linearGradient id={a2Id} x1="52%" y1="60%" x2="92%" y2="14%">
          <stop offset="0%" stopColor={a2Start} />
          <stop offset="100%" stopColor={a2End} />
        </linearGradient>
      </defs>
      {variant === "badge" ? (
        <>
          <rect width="100" height="100" rx="23" fill="#0F172A" />
          <g transform="translate(8.5 8.5) scale(0.83)">{content}</g>
        </>
      ) : (
        content
      )}
    </svg>
  );
}

export function BrandLockup({
  size = 36,
  variant = "badge",
  className = "brand",
}: {
  size?: number;
  variant?: BrandVariant;
  className?: string;
}) {
  return (
    <div className={className} aria-label="FabCheck">
      <BrandMark size={size} variant={variant} />
      <span className="brand-word">
        <span className="brand-fab">Fab</span>
        <span className="brand-check">Check</span>
      </span>
    </div>
  );
}
