import { useEffect, useMemo, useRef, useState } from "react";
import { createView, makeSurfaceData } from "../components/WaferSurface3D";
import { radius, type Point } from "../components/WaferDistribution";

const resumeDelay = 3000;

// Without the outline that the app draws, the edge of the measured area would
// look jagged on the polar mesh. Fade whole rings instead.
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

export default function HeroSurface({
  points,
  label,
  reduce,
}: {
  points: Point[];
  label: string;
  reduce: boolean;
}) {
  const stage = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const view = useRef<ReturnType<typeof createView> | null>(null);
  const [active, setActive] = useState(false);
  const [failed, setFailed] = useState(false);
  const data = useMemo(() => makeHeroData(points), [points]);
  // On touch screens the page must keep scrolling until the user opts in.
  const touch = useMemo(
    () => window.matchMedia?.("(pointer: coarse)").matches ?? false,
    [],
  );

  useEffect(() => {
    if (!data || !canvas.current || !stage.current) return;
    let created: ReturnType<typeof createView>;
    try {
      created = createView(canvas.current, data, points, () => {}, true);
    } catch {
      setFailed(true);
      return;
    }
    view.current = created;
    const { camera, controls } = created;
    // The thinnest side (-y) faces left, seen from about 18 degrees above.
    camera.position.set(2.75, 0.96, 1.07);
    controls.maxPolarAngle = Math.PI / 2;
    controls.enableDamping = true;
    controls.autoRotate = !reduce;
    controls.autoRotateSpeed = 1.2; // one turn in 50 s
    controls.update();
    created.update(1, false);

    let resume: ReturnType<typeof setTimeout> | undefined;
    if (!touch) {
      controls.addEventListener("start", () => {
        clearTimeout(resume);
        controls.autoRotate = false;
      });
      controls.addEventListener("end", () => {
        if (!reduce)
          resume = setTimeout(() => (controls.autoRotate = true), resumeDelay);
      });
    }

    let frame = 0;
    let last = 0;
    function loop(now: number) {
      // Elapsed time keeps the speed independent of the refresh rate.
      controls.update(Math.min(0.1, last ? (now - last) / 1000 : 0.016));
      last = now;
      frame = requestAnimationFrame(loop);
    }
    const observer = new IntersectionObserver(([entry]) => {
      cancelAnimationFrame(frame);
      last = 0;
      if (entry.isIntersecting) frame = requestAnimationFrame(loop);
      else setActive(false);
    });
    observer.observe(stage.current);
    return () => {
      observer.disconnect();
      cancelAnimationFrame(frame);
      clearTimeout(resume);
      created.dispose();
      view.current = null;
    };
  }, [data, points, reduce, touch]);

  useEffect(() => {
    if (!touch || !view.current || !canvas.current) return;
    const { controls } = view.current;
    controls.enabled = active;
    controls.autoRotate = !active && !reduce;
    canvas.current.style.touchAction = active ? "none" : "pan-y";
    if (!active) return;
    function outside(event: PointerEvent) {
      if (!stage.current?.contains(event.target as Node)) setActive(false);
    }
    document.addEventListener("pointerdown", outside);
    return () => document.removeEventListener("pointerdown", outside);
  }, [active, touch, reduce, data]);

  if (!data || failed)
    return (
      <div className="stage">
        <p className="fallback" role="status">
          이 브라우저에서는 3D 표면을 표시할 수 없습니다.
        </p>
      </div>
    );
  return (
    <div
      ref={stage}
      className={"stage" + (touch ? " touch" : "") + (active ? " active" : "")}
    >
      <canvas ref={canvas} role="img" aria-label={label} />
      <span className="hint">드래그하여 회전</span>
      <button className="tap" type="button" onClick={() => setActive(true)}>
        <span>탭하여 돌려보기</span>
      </button>
      <button className="close" type="button" onClick={() => setActive(false)}>
        닫기
      </button>
    </div>
  );
}
