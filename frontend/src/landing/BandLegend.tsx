import { bands } from "../components/WaferDistribution";

// Shows only the bands that the given thickness range touches.
export function BandLegend({ lo, hi }: { lo: number; hi: number }) {
  return (
    <ul className="bands" aria-label="두께 구간 (nm)">
      {bands.map(({ upper, label, rgb }, i) => {
        const floor = i ? bands[i - 1].upper : -Infinity;
        if (upper <= lo || floor > hi) return null;
        return (
          <li key={label}>
            <i
              aria-hidden="true"
              style={{ background: `rgb(${rgb.join(",")})` }}
            />
            {label.replace("–<", "–")}
          </li>
        );
      })}
      <li aria-hidden="true">nm</li>
    </ul>
  );
}
