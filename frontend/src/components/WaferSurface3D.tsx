import { useEffect, useMemo, useRef, useState } from "react";
import {
  AmbientLight,
  BufferAttribute,
  BufferGeometry,
  CanvasTexture,
  DataTexture,
  DirectionalLight,
  DoubleSide,
  Group,
  Line,
  LineBasicMaterial,
  LineLoop,
  LineSegments,
  Mesh,
  MeshLambertMaterial,
  NearestFilter,
  PerspectiveCamera,
  Raycaster,
  Scene,
  SphereGeometry,
  Sprite,
  SpriteMaterial,
  SRGBColorSpace,
  Vector2,
  WebGLRenderer,
} from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import {
  bands,
  makeEstimate,
  radius,
  type Coordinate,
  type Point,
} from "./WaferDistribution";

const rings = 48;
const segments = 128;
const bandStep = bands[1].upper - bands[0].upper;
const bandFloor = bands[0].upper - bandStep;
// Drawn height of 1 nm at 1x, in wafer radii. Fixed so wafers stay comparable.
export const nmHeight = 0.03;
const minExaggeration = 0.5;
const maxExaggeration = 4;
const exaggerationStep = 0.5;
const axis = { x: -0.8, z: -0.8 };

function bandCoordinate(thickness: number) {
  const u = (thickness - bandFloor) / (bandStep * bands.length);
  return Math.min(0.999, Math.max(0.001, u));
}

function inside(hull: Coordinate[], p: Coordinate) {
  let sign = 0;
  for (let i = 0; i < hull.length; i++) {
    const a = hull[i];
    const b = hull[(i + 1) % hull.length];
    const side = (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x);
    if (Math.abs(side) < 1e-12) continue;
    if (sign && Math.sign(side) !== sign) return false;
    sign = Math.sign(side);
  }
  return true;
}

// Heights are thickness minus the measured mean, in nm. Wafer +y maps to -z.
export function makeSurfaceData(points: Point[]) {
  const model = makeEstimate(points);
  if (!model) return null;
  const { estimate, hull } = model;
  const mean =
    points.reduce((sum, p) => sum + p.thickness_nm, 0) / points.length;
  const count = 1 + rings * segments;
  const positions = new Float32Array(count * 3);
  const uvs = new Float32Array(count * 2);
  let lo = Infinity;
  let hi = -Infinity;
  function put(i: number, x: number, y: number) {
    const thickness = estimate({ x, y });
    lo = Math.min(lo, thickness);
    hi = Math.max(hi, thickness);
    positions.set([x, thickness - mean, -y], i * 3);
    uvs.set(
      [bandCoordinate(thickness), inside(hull, { x, y }) ? 0.25 : 0.75],
      i * 2,
    );
  }
  put(0, 0, 0);
  for (let r = 1; r <= rings; r++) {
    for (let s = 0; s < segments; s++) {
      const angle = (2 * Math.PI * s) / segments;
      const distance = r / rings;
      put(
        1 + (r - 1) * segments + s,
        distance * Math.cos(angle),
        distance * Math.sin(angle),
      );
    }
  }
  const indices: number[] = [];
  for (let s = 0; s < segments; s++) {
    const next = (s + 1) % segments;
    indices.push(0, 1 + s, 1 + next);
    for (let r = 1; r < rings; r++) {
      const a = 1 + (r - 1) * segments + s;
      const b = 1 + (r - 1) * segments + next;
      const c = a + segments;
      const d = b + segments;
      indices.push(a, c, d, a, d, b);
    }
  }
  const outline: number[] = [];
  hull.forEach((a, i) => {
    const b = hull[(i + 1) % hull.length];
    for (let k = 0; k < 12; k++) {
      const x = a.x + ((b.x - a.x) * k) / 12;
      const y = a.y + ((b.y - a.y) * k) / 12;
      outline.push(x, estimate({ x, y }) - mean, -y);
    }
  });
  return {
    positions,
    uvs,
    indices: new Uint32Array(indices),
    outline: new Float32Array(outline),
    mean,
    lo,
    hi,
  };
}

// Keeps a label only if it is at least minGap pixels from the last one kept.
export function spacedLabels(ys: number[], minGap: number) {
  let last: number | null = null;
  return ys.map((y) => {
    if (last !== null && Math.abs(y - last) < minGap) return false;
    last = y;
    return true;
  });
}

type SurfaceData = NonNullable<ReturnType<typeof makeSurfaceData>>;
type Tip = { left: number; top: number; text: string };

function bandTexture() {
  const pixels = new Uint8Array(bands.length * 2 * 4);
  bands.forEach(({ rgb }, i) => {
    pixels.set([...rgb, 255], i * 4);
    pixels.set(
      [...rgb.map((v) => Math.round(v + (255 - v) * 0.6)), 255],
      (bands.length + i) * 4,
    );
  });
  const texture = new DataTexture(pixels, bands.length, 2);
  texture.colorSpace = SRGBColorSpace;
  texture.magFilter = texture.minFilter = NearestFilter;
  texture.needsUpdate = true;
  return texture;
}

function label(text: string) {
  const canvas = document.createElement("canvas");
  canvas.width = 192;
  canvas.height = 64;
  const context = canvas.getContext("2d");
  if (context) {
    context.font = "600 34px Pretendard, sans-serif";
    context.textAlign = "right";
    context.textBaseline = "middle";
    context.fillStyle = "#33435d";
    context.fillText(text, 184, 34);
  }
  const texture = new CanvasTexture(canvas);
  texture.colorSpace = SRGBColorSpace;
  const sprite = new Sprite(
    new SpriteMaterial({ map: texture, depthTest: false }),
  );
  sprite.scale.set(0.36, 0.12, 1);
  return sprite;
}

// `plain` leaves only the surface and its rim, for the landing page.
export function createView(
  canvas: HTMLCanvasElement,
  data: SurfaceData,
  points: Point[],
  onTip: (tip: Tip | null) => void,
  plain = false,
) {
  const renderer = new WebGLRenderer({ canvas, antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  const scene = new Scene();
  const camera = new PerspectiveCamera(36, 1, 0.1, 20);
  camera.position.set(-1.1, 1.75, 2.75);
  scene.add(new AmbientLight(0xffffff, 2.3));
  const sun = new DirectionalLight(0xffffff, 1.5);
  sun.position.set(-2, 4, 1.5);
  scene.add(sun);

  // Everything in `relief` is in nm vertically and scaled as one.
  const relief = new Group();
  scene.add(relief);
  const geometry = new BufferGeometry();
  geometry.setAttribute("position", new BufferAttribute(data.positions, 3));
  geometry.setAttribute("uv", new BufferAttribute(data.uvs, 2));
  geometry.setIndex(new BufferAttribute(data.indices, 1));
  geometry.computeVertexNormals();
  const texture = bandTexture();
  const surface = new Mesh(
    geometry,
    new MeshLambertMaterial({
      map: texture,
      side: DoubleSide,
      polygonOffset: true,
      polygonOffsetFactor: 1,
      polygonOffsetUnits: 1,
    }),
  );
  relief.add(surface);

  const dark = new LineBasicMaterial({
    color: 0x18253a,
    transparent: true,
    opacity: 0.75,
  });
  const faint = new LineBasicMaterial({ color: 0x8b96ab });
  const outline = new BufferGeometry();
  outline.setAttribute("position", new BufferAttribute(data.outline, 3));
  if (!plain) relief.add(new LineLoop(outline, dark));

  const ticks = (plain ? [] : bands.slice(0, -1))
    .map(({ upper }) => upper)
    .filter((t) => t >= data.lo - bandStep && t <= data.hi + bandStep);
  const span = ticks.length
    ? [ticks[0], ticks[ticks.length - 1]]
    : [data.lo, data.hi];
  const axisLine = new BufferGeometry();
  axisLine.setAttribute(
    "position",
    new BufferAttribute(
      new Float32Array(span.flatMap((t) => [axis.x, t - data.mean, axis.z])),
      3,
    ),
  );
  if (!plain) relief.add(new Line(axisLine, faint));
  const tickMarks = new BufferGeometry();
  tickMarks.setAttribute(
    "position",
    new BufferAttribute(
      new Float32Array(
        ticks.flatMap((t) => [
          axis.x - 0.04,
          t - data.mean,
          axis.z,
          axis.x,
          t - data.mean,
          axis.z,
        ]),
      ),
      3,
    ),
  );
  relief.add(new LineSegments(tickMarks, faint));
  const labels = ticks.map((t) => {
    const sprite = label(t + " nm");
    sprite.userData.nm = t - data.mean;
    scene.add(sprite);
    return sprite;
  });

  // Wafer rim at the measured mean, as a flat reference.
  const rim = new BufferGeometry();
  rim.setAttribute(
    "position",
    new BufferAttribute(
      new Float32Array(
        Array.from({ length: segments }, (_, s) => {
          const angle = (2 * Math.PI * s) / segments;
          return [Math.cos(angle), 0, -Math.sin(angle)];
        }).flat(),
      ),
      3,
    ),
  );
  scene.add(new LineLoop(rim, faint));

  const dotGeometry = new SphereGeometry(0.02, 14, 10);
  const dotMaterial = new MeshLambertMaterial({ color: 0xffffff });
  const dots = new Group();
  scene.add(dots);
  for (const p of points) {
    const dot = new Mesh(dotGeometry, dotMaterial);
    dot.userData = {
      nm: p.thickness_nm - data.mean,
      text: `#${p.point_id} (${p.x_mm}, ${p.y_mm}) mm · ${p.thickness_nm} nm`,
    };
    dot.position.set(p.x_mm / radius, 0, -p.y_mm / radius);
    dots.add(dot);
  }

  const controls = new OrbitControls(camera, canvas);
  controls.enablePan = false;
  // Wheel zoom would hijack page scrolling; the buttons zoom instead.
  controls.enableZoom = false;
  controls.maxPolarAngle = Math.PI * 0.56;
  controls.saveState();
  function render() {
    // Hide tick labels that would overlap on screen at this view and scale.
    camera.updateMatrixWorld();
    const height = canvas.clientHeight;
    const focal = height / (2 * Math.tan((camera.fov * Math.PI) / 360));
    const textHeight =
      (0.12 * 0.55 * focal) / camera.position.distanceTo(controls.target);
    const shown = spacedLabels(
      labels.map(
        (sprite) => (-sprite.position.clone().project(camera).y * height) / 2,
      ),
      textHeight,
    );
    labels.forEach((sprite, i) => (sprite.visible = shown[i]));
    renderer.render(scene, camera);
  }
  controls.addEventListener("change", render);

  function resize() {
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    if (!width || !height) return;
    renderer.setSize(width, height, false);
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
    render();
  }
  const observer = new ResizeObserver(resize);
  observer.observe(canvas);

  const raycaster = new Raycaster();
  function move(event: PointerEvent) {
    if (event.buttons || !dots.visible) return onTip(null);
    const box = canvas.getBoundingClientRect();
    raycaster.setFromCamera(
      new Vector2(
        ((event.clientX - box.left) / box.width) * 2 - 1,
        1 - ((event.clientY - box.top) / box.height) * 2,
      ),
      camera,
    );
    const hit = raycaster.intersectObjects(dots.children)[0];
    onTip(
      hit
        ? {
            left: event.clientX - box.left,
            top: event.clientY - box.top,
            text: hit.object.userData.text,
          }
        : null,
    );
  }
  function leave() {
    onTip(null);
  }
  canvas.addEventListener("pointermove", move);
  canvas.addEventListener("pointerleave", leave);
  canvas.dataset.vertices = String(data.positions.length / 3);

  return {
    camera,
    controls,
    update(exaggeration: number, showPoints: boolean) {
      const scale = nmHeight * exaggeration;
      relief.scale.y = scale;
      for (const sprite of labels)
        sprite.position.set(axis.x - 0.24, sprite.userData.nm * scale, axis.z);
      for (const dot of dots.children) dot.position.y = dot.userData.nm * scale;
      dots.visible = showPoints;
      resize();
    },
    zoom(factor: number) {
      const distance = camera.position.length() * factor;
      camera.position.setLength(Math.min(6, Math.max(1.6, distance)));
      controls.update();
      render();
    },
    reset() {
      controls.reset();
      render();
    },
    dispose() {
      observer.disconnect();
      canvas.removeEventListener("pointermove", move);
      canvas.removeEventListener("pointerleave", leave);
      controls.dispose();
      for (const sprite of labels) {
        sprite.material.map?.dispose();
        sprite.material.dispose();
      }
      for (const item of [
        geometry,
        outline,
        axisLine,
        tickMarks,
        rim,
        dotGeometry,
        dotMaterial,
        surface.material,
        texture,
        dark,
        faint,
      ])
        item.dispose();
      renderer.dispose();
    },
  };
}

export default function WaferSurface3D({
  points,
  showPoints,
}: {
  points: Point[];
  showPoints: boolean;
}) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const view = useRef<ReturnType<typeof createView> | null>(null);
  const [exaggeration, setExaggeration] = useState(1);
  const [failed, setFailed] = useState(false);
  const [tip, setTip] = useState<Tip | null>(null);
  const data = useMemo(() => makeSurfaceData(points), [points]);

  useEffect(() => {
    if (!data || !canvas.current) return;
    try {
      view.current = createView(canvas.current, data, points, setTip);
    } catch {
      setFailed(true);
      return;
    }
    return () => {
      view.current?.dispose();
      view.current = null;
    };
  }, [data, points]);
  useEffect(() => {
    view.current?.update(exaggeration, showPoints);
  }, [data, points, exaggeration, showPoints]);

  if (!data || failed) {
    return (
      <p className="wafer-map-error" role="status">
        {data
          ? "이 브라우저에서 3D 표면을 표시할 수 없습니다. 2D 분포도를 이용하세요."
          : "3D 표면을 계산할 수 없습니다."}
      </p>
    );
  }
  return (
    <div className="wafer-surface">
      <div className="wafer-surface-view">
        <canvas
          ref={canvas}
          role="img"
          aria-label="RBF 3D 두께 표면과 외곽 외삽 영역"
        />
        {tip && (
          <span
            className="wafer-surface-tip"
            style={{ left: tip.left, top: tip.top }}
          >
            {tip.text}
          </span>
        )}
      </div>
      <div className="wafer-surface-controls">
        <div
          className="wafer-surface-height"
          role="group"
          aria-label="높이 과장"
        >
          <span>높이 과장</span>
          <button
            aria-label="높이 과장 줄이기"
            disabled={exaggeration <= minExaggeration}
            onClick={() => setExaggeration((v) => v - exaggerationStep)}
          >
            −
          </button>
          <output>{exaggeration.toFixed(1)}배</output>
          <button
            aria-label="높이 과장 늘리기"
            disabled={exaggeration >= maxExaggeration}
            onClick={() => setExaggeration((v) => v + exaggerationStep)}
          >
            +
          </button>
        </div>
        <p className="wafer-surface-ratio">
          1 nm를 약 {(nmHeight * exaggeration * radius).toFixed(1)} mm로 과장
        </p>
        <div className="actions">
          <button onClick={() => view.current?.zoom(0.85)}>시점 확대</button>
          <button onClick={() => view.current?.zoom(1 / 0.85)}>
            시점 축소
          </button>
          <button onClick={() => view.current?.reset()}>시점 초기화</button>
        </div>
      </div>
      <p className="wafer-surface-note">회색 원: 평균 두께 · 드래그하여 회전</p>
    </div>
  );
}
