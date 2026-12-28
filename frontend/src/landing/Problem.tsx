import { useEffect, useRef, useState, type CSSProperties } from "react";
import { Distribution } from "../components/WaferDistribution";
import { BandLegend } from "./BandLegend";
import { wafers } from "./wafers";

const cases = [
  {
    id: "V2W00725",
    nu: "4.84%",
    cause: "히터 이상",
    cost: "190만 원",
    tone: "heat",
    delay: 0,
  },
  {
    id: "V2W00730",
    nu: "4.70%",
    cause: "가스 공급 이상",
    cost: "35만 원",
    tone: "gas",
    delay: 0.15,
  },
] as const;

const scanMs = 1400;
const revealMs = 1100;
const reach = 80;
const maxPull = 12;

function delay(seconds: number) {
  return { "--d": seconds + "s" } as CSSProperties;
}

function clamp(value: number) {
  return Math.max(-maxPull, Math.min(maxPull, value));
}

// Pulls the button toward a nearby cursor.
function useMagnet(enabled: boolean) {
  const ref = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    if (!enabled) return;
    let x = 0;
    let y = 0;
    function move(event: PointerEvent) {
      const button = ref.current;
      if (!button) return;
      const box = button.getBoundingClientRect();
      const dx = event.clientX - (box.left + box.width / 2 - x);
      const dy = event.clientY - (box.top + box.height / 2 - y);
      const near =
        Math.abs(dx) < box.width / 2 + reach &&
        Math.abs(dy) < box.height / 2 + reach;
      x = near ? clamp(dx * 0.18) : 0;
      y = near ? clamp(dy * 0.3) : 0;
      button.classList.toggle("pull", near);
      button.style.setProperty("--mx", x.toFixed(1) + "px");
      button.style.setProperty("--my", y.toFixed(1) + "px");
    }
    window.addEventListener("pointermove", move, { passive: true });
    return () => window.removeEventListener("pointermove", move);
  }, [enabled]);
  return ref;
}

type Phase = "idle" | "scanning" | "revealing" | "done";

export function Problem({ reduce }: { reduce: boolean }) {
  const [phase, setPhase] = useState<Phase>("idle");
  const [hover] = useState(
    () =>
      window.matchMedia?.("(hover: hover) and (pointer: fine)").matches ??
      false,
  );
  const button = useMagnet(hover && !reduce);
  const shown = phase === "revealing" || phase === "done";

  useEffect(() => {
    if (phase !== "scanning" && phase !== "revealing") return;
    const scanning = phase === "scanning";
    const timer = setTimeout(
      () => setPhase(scanning ? "revealing" : "done"),
      scanning ? scanMs : revealMs,
    );
    return () => clearTimeout(timer);
  }, [phase]);

  function run() {
    if (phase === "idle" || phase === "done")
      setPhase(reduce ? "done" : "scanning");
  }

  return (
    <section
      id="problem"
      className={
        "problem" +
        (phase === "scanning" ? " scanning" : "") +
        (shown ? " revealed" : "")
      }
    >
      <div className="wrap">
        <h2>
          두께 분포는 같아 보여도,
          <br className="m" /> 원인은 다릅니다
        </h2>
        <div className="pair">
          {cases.map((c) => (
            <div key={c.id}>
              <div className="map">
                <Distribution
                  points={wafers[c.id]}
                  pale
                  label={`웨이퍼 ${c.id}의 2D 두께 분포. 중심이 두껍고 외곽이 얇은 동심원 형태.`}
                />
                <div className="scanline" />
              </div>
              <p className="wid">{c.id}</p>
              <p className="stat">
                평균 98.3 nm<span className="dot"> · </span>
                <br className="m" />
                불균일도 {c.nu}
              </p>
              <div className="result" aria-hidden={!shown}>
                <span className="rv cause" style={delay(c.delay)}>
                  <span>
                    <span
                      className={"hl " + c.tone}
                      style={delay(c.delay + 0.3)}
                    >
                      {c.cause}
                    </span>
                  </span>
                </span>
                <span className="rv cost" style={delay(c.delay + 0.6)}>
                  <span>확인 검사 {c.cost}</span>
                </span>
              </div>
            </div>
          ))}
        </div>
        <BandLegend lo={93.8} hi={103.4} />
        <button
          ref={button}
          type="button"
          className={
            "btn primary magnet" +
            (!hover && !reduce && phase === "idle" ? " nudge" : "")
          }
          onClick={run}
        >
          {phase === "idle"
            ? "추가 검사로 원인 확인"
            : phase === "done"
              ? "다시 보기"
              : "추가 검사 중…"}
        </button>
        <p className="sr" aria-live="polite" aria-atomic="true">
          {shown &&
            cases
              .map((c) => `${c.id}: ${c.cause}, 확인 검사 ${c.cost}.`)
              .join(" ")}
        </p>
        <p className="note">
          합성 데이터 중 유사한 사례를 선별 · 비용은 시나리오 가정
        </p>
      </div>
    </section>
  );
}
