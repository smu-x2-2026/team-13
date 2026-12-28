import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type ReactNode,
} from "react";
import { createPortal } from "react-dom";
import { useLocation, useNavigate } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { api, direct } from "../api/client";
import { fmt, names, tests } from "./UI";
import { josa, place, resolve, type Phase, type Rect } from "./guideLogic";
import wafer3d from "../assets/guide/wafer.webp";
import pressure from "../assets/guide/pressure.webp";
import heater from "../assets/guide/heater.webp";
import heaterAfter from "../assets/guide/heater-after.webp";
import result from "../assets/guide/result.webp";
import "./guide.css";

export const guideCase = "V2CASE01484";
const listPath = "/wafers?chamber=D&result=FAIL";
const flow = ["현황", "선택", "두께", "원인", "검사", "결론"];
const mark = (name: string) => '[data-guide="' + name + '"]';
const percent = (x: number) => (x * 100).toFixed(1) + "%";
const calm = () => matchMedia("(prefers-reduced-motion: reduce)").matches;

// Progress lives in this tab so that a reload resumes; "seen" lasts longer.
const progressKey = "fabcheck-guide",
  seenKey = "fabcheck-guide-seen";
interface Progress {
  phase: Phase;
  // Cost of running every test, read before the first one is used up.
  full?: number;
}
function read(storage: () => Storage, key: string) {
  try {
    return storage().getItem(key);
  } catch {
    return null;
  }
}
function write(storage: () => Storage, key: string, value: string | null) {
  try {
    if (value === null) storage().removeItem(key);
    else storage().setItem(key, value);
  } catch {
    // Storage may be blocked; the guide then restarts after a reload.
  }
}
function saved(): Progress | null {
  try {
    const value = JSON.parse(read(() => sessionStorage, progressKey) ?? "null");
    // A reload always reopens the wafer map in 2D.
    return value?.phase === "surface" ? { ...value, phase: "map" } : value;
  } catch {
    return null;
  }
}

/** The page of the chamber D failure list that holds the example wafer. */
async function findPage() {
  const size = 100;
  for (let page = 1; ; page++) {
    const { items, total } = await api.cases({
      chamber: "D",
      result: "FAIL",
      sort_by: "case_id",
      sort_order: "asc",
      page,
      page_size: size,
      model_key: direct,
    });
    const i = items.findIndex((c) => c.case_id === guideCase);
    if (i >= 0) return Math.floor(((page - 1) * size + i) / 10) + 1;
    if (page * size >= total) throw Error("Example wafer not found");
  }
}

interface Step {
  key: string;
  no: number;
  label?: string;
  title: string;
  text: ReactNode;
  spot: string;
  /** The one control to press. */
  target?: string;
  /** The usable area, when it is wider than the outlined control. */
  allow?: string;
  /** Replaces the control's own click. */
  action?: () => void;
  /** Runs along with the control's own click. */
  also?: () => void;
  next?: { label: string; run: () => void };
  back?: () => void;
  /** Hold the outline back so the visitor tries alone first. */
  alone?: boolean;
  /** Fits the bubble over the sidebar when the lit card spans the page. */
  narrow?: boolean;
}
interface Frame {
  spot: Rect | null;
  target: Rect | null;
  /** The part of the page that takes clicks. */
  area: Rect | null;
  bubble: { width: number; height: number };
  alert: boolean;
  busy: boolean;
  outcome: string;
  surface: "none" | "ready" | "failed";
  width: number;
  height: number;
}
const blank: Frame = {
  spot: null,
  target: null,
  area: null,
  bubble: { width: 340, height: 180 },
  alert: false,
  busy: false,
  outcome: "",
  surface: "none",
  width: 0,
  height: 0,
};
function rect(selector?: string): Rect | null {
  const element = selector && document.querySelector(selector);
  if (!element) return null;
  const { left, top, width, height } = element.getBoundingClientRect();
  return width && height
    ? {
        left: Math.round(left),
        top: Math.round(top),
        width: Math.round(width),
        height: Math.round(height),
      }
    : null;
}
function observe(step: Step | null, bubble: HTMLElement | null): Frame {
  const surface = document.querySelector(mark("surface"));
  return {
    spot: rect(step?.spot),
    target: rect(step?.target),
    area: rect(step?.allow ?? step?.target),
    bubble: {
      width: bubble?.offsetWidth ?? blank.bubble.width,
      height: bubble?.offsetHeight ?? blank.bubble.height,
    },
    alert: !!document.querySelector('main [role="alert"]'),
    busy: !!document.querySelector(mark("recommend") + " fieldset:disabled"),
    outcome:
      document.querySelector(
        mark("recommend") + ' .outcome-buttons [aria-pressed="true"]',
      )?.textContent ?? "",
    surface:
      !surface || surface.querySelector(mark("surface-loading"))
        ? "none"
        : surface.querySelector("canvas")
          ? "ready"
          : "failed",
    width: document.documentElement.clientWidth,
    height: window.innerHeight,
  };
}

function Modal({
  title,
  pictures,
  children,
  onClose,
}: {
  title: ReactNode;
  /** Screen captures of the example wafer: a large one, then rows over it. */
  pictures?: string[];
  children: ReactNode;
  onClose: () => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    if (!dialog.current?.open) dialog.current?.showModal();
  }, []);
  return createPortal(
    <dialog
      ref={dialog}
      className="guide-modal"
      aria-labelledby="guide-modal-title"
      onCancel={(e) => {
        e.preventDefault();
        onClose();
      }}
    >
      {pictures && (
        <div className="guide-pictures">
          {pictures.map((src) => (
            <img key={src} src={src} alt="" />
          ))}
        </div>
      )}
      <h2 id="guide-modal-title">{title}</h2>
      {children}
    </dialog>,
    document.body,
  );
}

export default function Guide() {
  const location = useLocation(),
    navigate = useNavigate();
  const [progress, setProgress] = useState(saved);
  const [intro, setIntro] = useState(false);
  const save = useCallback((value: Progress | null) => {
    write(() => sessionStorage, progressKey, value && JSON.stringify(value));
    setProgress(value);
  }, []);
  const stop = useCallback(() => save(null), [save]);
  const phase = progress?.phase;
  const setPhase = (next: Phase) => save({ ...progress, phase: next });

  // Offer the guide once, after the dashboard has something to point at.
  const home = location.pathname === "/dashboard";
  useEffect(() => {
    if (!home || phase || read(() => localStorage, seenKey)) return;
    if (!matchMedia("(min-width: 768px)").matches) return;
    const timer = setInterval(() => {
      if (!document.querySelector(mark("chambers"))) return;
      clearInterval(timer);
      write(() => localStorage, seenKey, "yes");
      setIntro(true);
    }, 150);
    return () => clearInterval(timer);
  }, [home, phase]);

  const params = new URLSearchParams(location.search);
  const sessionId =
    location.pathname === "/sessions" ? (params.get("id") ?? "") : "";
  const page = useQuery({
    queryKey: ["guide-page"],
    queryFn: findPage,
    enabled: phase === "on" && home,
    staleTime: Infinity,
  });
  const wafer = useQuery({
    queryKey: ["case", guideCase, direct],
    queryFn: () => api.detail(guideCase, direct),
    enabled: !!phase && !home && phase !== "done",
  }).data;
  const session = useQuery({
    queryKey: ["session", sessionId],
    queryFn: () => api.session(sessionId),
    enabled: !!phase && !!sessionId,
  }).data;
  const at = phase
    ? resolve({
        path: location.pathname,
        id: params.get("id"),
        case: params.get("case"),
        hash: location.hash,
        phase,
        session,
        guideCase,
      })
    : null;
  useEffect(() => {
    if (phase && at === "off") stop();
  }, [phase, at, stop]);
  // Leaving the wafer page closes its 3D view.
  const place3d = location.pathname + location.search;
  const lastPlace = useRef(place3d);
  useEffect(() => {
    if (lastPlace.current === place3d) return;
    lastPlace.current = place3d;
    if (progress?.phase === "surface") save({ ...progress, phase: "map" });
  }, [place3d, progress, save]);
  const fresh =
    session?.history.length === 0 && session.recommendations.length === 5
      ? session.recommendations.reduce((sum, r) => sum + r.total_cost_krw10k, 0)
      : undefined;
  useEffect(() => {
    if (progress && fresh !== undefined && progress.full !== fresh)
      save({ ...progress, full: fresh });
  }, [progress, fresh, save]);

  const [frame, setFrame] = useState(blank);
  const describe = (): Step | null => {
    const stats = wafer?.wafer_summary;
    const history = session?.history ?? [];
    const last = history.at(-1);
    const top = session && names[session.predicted_scenario];
    const initial = wafer && names[wafer.initial_inference.predicted_scenario];
    switch (at) {
      case "chamber":
        return page.data
          ? {
              key: at,
              no: 1,
              title: "먼저 공정 현황을 봅니다",
              text: (
                <>
                  챔버는 웨이퍼에 막을 입히는 장비입니다. 예시 웨이퍼가 나온{" "}
                  <b>챔버 D</b>를 눌러 보세요.
                </>
              ),
              spot: mark("chambers"),
              target: mark("chambers") + ' a[href*="chamber=D"]',
              action: () => navigate(listPath + "&page=" + page.data),
            }
          : null;
      case "pick":
        return {
          key: at,
          no: 2,
          title: "분석할 웨이퍼를 고릅니다",
          text: (
            <>
              챔버 D의 불량 웨이퍼 목록입니다. 다른 웨이퍼와 달리 AI가 원인을
              확신하지 못하는 <b>{guideCase}</b>를 눌러 보세요.
            </>
          ),
          spot: mark("cases"),
          narrow: true,
          target: mark("cases") + ' tr[data-case="' + guideCase + '"]',
          action: () => {
            setPhase("map");
            params.set("id", guideCase);
            navigate("/wafers?" + params);
          },
        };
      case "map":
        return stats
          ? {
              key: at,
              no: 3,
              title: "막 두께가 고른지 봅니다",
              text: (
                <>
                  색이 두께입니다. 가운데는 약 {fmt(stats.center_nm, 0)} nm,
                  외곽은 약 {fmt(stats.edge_mean_nm, 0)} nm로{" "}
                  {fmt(stats.gap_nm, 0)} nm쯤 차이 납니다. <b>3D 표면</b>을 눌러
                  모양을 확인해 보세요.
                </>
              ),
              spot: mark("thickness"),
              target: mark("surface-button"),
              also: () => setPhase("surface"),
            }
          : null;
      case "surface":
        return stats
          ? {
              key: at,
              no: 3,
              title:
                frame.surface === "none"
                  ? "3D 그림을 불러오는 중입니다"
                  : "가운데가 솟아 있습니다",
              text: (
                <>
                  {frame.surface === "ready" &&
                    "끌어서 돌려 보세요. 잘 보이도록 높이를 과장한 그림입니다. "}
                  고르지 않은 정도가 {fmt(stats.NU_pct)}%로 기준 3%를 넘어
                  불량(FAIL)입니다.
                </>
              ),
              spot: mark("thickness"),
              allow: mark("surface"),
              next: { label: "다음", run: () => setPhase("cause") },
            }
          : null;
      case "cause": {
        if (!wafer) return null;
        const [first, second] = Object.entries(
          wafer.initial_inference.probs_all,
        ).sort((a, b) => b[1] - a[1]);
        return {
          key: at,
          no: 4,
          title: "AI가 의심하는 원인을 봅니다",
          text: (
            <>
              {josa(names[first[0]], "이", "가")} {percent(first[1])}로 가장
              높지만, {names[second[0]]}도 {percent(second[1])}라 아직 확실하지
              않습니다. 어떤 검사를 해야 할지 <b>트러블슈팅 시작</b>을 눌러
              알아보세요.
            </>
          ),
          spot: mark("cause"),
          target: mark("cause") + " .inference-action a",
          back: () => setPhase(frame.surface === "none" ? "map" : "surface"),
        };
      }
      case "start":
        return {
          key: at,
          no: 5,
          title: "점검을 시작합니다",
          text: (
            <>
              고른 웨이퍼가 입력되어 있습니다. <b>새 세션 시작</b>을 누르면 어떤
              검사부터 할지 추천해 줍니다.
            </>
          ),
          spot: mark("start"),
          target: mark("start-button"),
          also: () => save({ phase: "on" }),
        };
      case "test": {
        const rec = session?.recommendations[0];
        if (!rec) return null;
        const n = history.length,
          cause = names[tests[rec.test_id].cause],
          chosen = frame.outcome;
        const base = {
          key: at + n,
          no: 5,
          label: "검사 " + (n + 1),
          spot: mark("recommend"),
          target: mark(chosen ? "apply" : "example"),
        };
        // Two examples taught the steps; from here the visitor decides.
        if (n >= 2)
          return {
            ...base,
            target: chosen
              ? mark("apply")
              : mark("recommend") + " .outcome-buttons",
            allow: mark("recommend") + " .result-input",
            alone: !chosen,
            title:
              n === 2 ? "이번에는 직접 골라보세요" : "아직 확실하지 않습니다",
            text: (
              <>
                {josa(top!, "이", "가")} {percent(session.top_probability)}로
                가장 높습니다.{" "}
                {n === 2
                  ? "이번 검사 결과가 어떨지 원하는 대로 고르고 "
                  : "추천하는 다음 검사도 결과를 고르고 "}
                <b>결과 반영</b>을 눌러 보세요.
                {n === 2 && " 무엇을 고르느냐에 따라 결론이 달라집니다."}
              </>
            ),
          };
        if (chosen && n === 0)
          return {
            ...base,
            title:
              chosen === "판독 보류"
                ? "결과를 판독하지 못했습니다"
                : "결과는 " + chosen + "입니다",
            text: (
              <>
                {chosen === "정상" && cause + "에는 문제가 없었습니다. "}
                {chosen === "이상" && cause + "에서 문제가 나타났습니다. "}
                <b>결과 반영</b>을 눌러 보세요.
              </>
            ),
          };
        if (n === 0)
          return {
            ...base,
            title: "먼저 할 검사입니다",
            text: (
              <>
                비용에 비해 원인을 가장 많이 좁혀 주는 검사를 추천합니다.
                실제로는 검사한 뒤 정상, 이상, 판독 보류 중에서 고릅니다. 지금은{" "}
                <b>예시 결과 적용</b>으로 준비된 결과를 불러오세요.
              </>
            ),
          };
        return {
          ...base,
          title: "같은 방법으로 해보세요",
          text: (
            <>
              이번 검사는 <b>{tests[rec.test_id].name}</b>입니다.
            </>
          ),
        };
      }
      case "changed": {
        if (!session || !last || !wafer) return null;
        const moved =
          wafer.initial_inference.predicted_scenario !==
          session.predicted_scenario;
        const result = { NORMAL: "정상", ABNORMAL: "이상", HOLD: "판독 보류" }[
          last.outcome
        ];
        return {
          key: at,
          no: 5,
          title: moved ? "AI의 예상이 바뀌었습니다" : "확률이 바뀌었습니다",
          text: (
            <>
              {josa(names[tests[last.test_id].cause], "이", "가")} {result}
              {result === "판독 보류" ? "로" : "으로"} 나오자{" "}
              {josa(top!, "이", "가")} {percent(session.top_probability)}로{" "}
              {moved ? "1위가 됐습니다." : "가장 높습니다."}
            </>
          ),
          spot: mark("probs"),
          next: { label: "다음", run: () => setPhase("continue") },
        };
      }
      case "result": {
        if (!session || !wafer) return null;
        const cost = session.costs.total_cost_krw10k,
          full = progress?.full;
        if (session.status !== "RESOLVED")
          return {
            key: at,
            no: 6,
            title: "아직 원인을 확정하지 못했습니다",
            text: (
              <>
                검사 {history.length}번 뒤 {josa(top!, "이", "가")}{" "}
                {percent(session.top_probability)}로 가장 높지만, 확정할 만큼
                높지는 않습니다. 고른 결과에 따라 이렇게 끝날 수도 있습니다.
                비용은 {fmt(cost)}만 원입니다.
                <small>비용은 시나리오 가정</small>
              </>
            ),
            spot: mark("recommend"),
            target: mark("recommend") + ' a[href="#report"]',
          };
        return {
          key: at,
          no: 6,
          title: "가장 유력한 원인은 " + top + "입니다",
          text: (
            <>
              {initial !== top &&
                "처음에는 " + josa(initial!, "을", "를") + " 의심했지만, "}
              검사 {history.length}번으로 {josa(top!, "이", "가")}{" "}
              {percent(session.top_probability)}가 됐습니다. 비용은 {fmt(cost)}
              만 원
              {full && cost < full
                ? "으로, 다섯 가지 검사를 모두 할 때의 " +
                  fmt(full) +
                  "만 원보다 적습니다."
                : "입니다."}
              <small>비용은 시나리오 가정</small>
            </>
          ),
          spot: mark("recommend"),
          target: mark("recommend") + ' a[href="#report"]',
        };
      }
      case "report":
        return {
          key: at,
          no: 6,
          title: "과정이 모두 기록됩니다",
          text: "어떤 검사를 했고 얼마가 들었는지 남습니다. 파일로 내려받을 수도 있습니다.",
          spot: mark("report"),
          next: { label: "완료", run: () => setPhase("done") },
        };
      default:
        return null;
    }
  };
  const running = !!phase && phase !== "done" && at !== "off";
  const described = running ? describe() : null;
  // While a result is being saved, keep showing the step that saved it.
  const held = useRef<Step | null>(null);
  const step =
    frame.busy && held.current?.key.startsWith("test")
      ? held.current
      : described;
  const current = useRef<Step | null>(null);
  useEffect(() => {
    held.current = step;
    current.current = step;
  });

  const bubble = useRef<HTMLElement>(null);
  useEffect(() => {
    if (!running) return setFrame(blank);
    let id = 0,
      previous = "";
    const tick = () => {
      const next = observe(current.current, bubble.current);
      const text = JSON.stringify(next);
      if (text !== previous) {
        previous = text;
        setFrame(next);
      }
      id = requestAnimationFrame(tick);
    };
    tick();
    return () => cancelAnimationFrame(id);
  }, [running]);

  const found = !!frame.spot && !!step;
  const failed = frame.alert || (at === "chamber" && page.isError);
  // Keep the screen dim between pages, but never trap a visitor behind it.
  const [lifted, lift] = useState(false);
  useEffect(() => {
    lift(false);
    if (!running || found) return;
    const timer = setTimeout(() => lift(true), 1000);
    return () => clearTimeout(timer);
  }, [running, found]);
  const covering = running && !failed && !lifted;
  const key = found && covering ? step.key : "";

  const scrollToTarget = useCallback((name: string) => {
    document.querySelector(name)?.scrollIntoView({
      block: "center",
      behavior: calm() ? "auto" : "smooth",
    });
  }, []);
  const [moving, setMoving] = useState(false);
  const [helped, help] = useState(false);
  useEffect(() => {
    if (!key) return;
    const now = current.current!;
    const spot = document.querySelector(now.spot);
    const tall = (spot?.clientHeight ?? 0) > window.innerHeight - 40;
    if (tall && now.key === "pick") scrollToTarget(now.target!);
    else
      spot?.scrollIntoView({
        block: tall ? "start" : "center",
        behavior: calm() ? "auto" : "smooth",
      });
    setMoving(true);
    const timer = setTimeout(() => {
      setMoving(false);
      bubble.current?.focus({ preventScroll: true });
    }, 350);
    return () => clearTimeout(timer);
  }, [key, scrollToTarget]);
  useEffect(() => {
    help(false);
    if (!key) return;
    const timer = setTimeout(() => help(true), 5000);
    return () => clearTimeout(timer);
  }, [key, frame.outcome]);
  // Tint the two causes the text compares.
  useEffect(() => {
    if (key !== "cause" || !wafer) return;
    const rows = Object.entries(wafer.initial_inference.probs_all)
      .sort((a, b) => b[1] - a[1])
      .slice(0, 2)
      .map(([k]) =>
        document.querySelector(mark("cause") + ' [data-scenario="' + k + '"]'),
      );
    rows.forEach((row) => row?.setAttribute("data-guide-mark", ""));
    return () => rows.forEach((row) => row?.removeAttribute("data-guide-mark"));
  }, [key, wafer]);

  useEffect(() => {
    if (!covering) return;
    const area = () => {
      const now = current.current;
      const name = now?.allow ?? now?.target;
      return name ? document.querySelector(name) : null;
    };
    const inside = (node: EventTarget | null) =>
      node instanceof Node &&
      (bubble.current?.contains(node) || area()?.contains(node));
    const block = (e: Event) => {
      e.preventDefault();
      e.stopPropagation();
    };
    const click = (e: MouseEvent) => {
      const now = current.current;
      if (!inside(e.target)) return block(e);
      if (!now?.target || bubble.current?.contains(e.target as Node)) return;
      // Opening the control in a new tab would leave the guide behind.
      if (e.ctrlKey || e.metaKey || e.shiftKey || e.button) return block(e);
      if (now.action) {
        block(e);
        now.action();
      } else now.also?.();
    };
    const keydown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        block(e);
        stop();
      } else if (e.key === "Tab") {
        block(e);
        const stops = [area(), bubble.current].flatMap((root) =>
          root
            ? [root, ...root.querySelectorAll("*")].filter(
                (x): x is HTMLElement =>
                  x instanceof HTMLElement &&
                  x.matches(
                    "a[href], button:not(:disabled), select:not(:disabled)",
                  ),
              )
            : [],
        );
        const i = stops.indexOf(document.activeElement as HTMLElement);
        const next = e.shiftKey ? (i <= 0 ? stops.length : i) - 1 : i + 1;
        stops[next % stops.length]?.focus();
      } else if (
        !inside(document.activeElement) &&
        document.activeElement !== document.body
      )
        block(e);
    };
    window.addEventListener("click", click, true);
    window.addEventListener("auxclick", click, true);
    window.addEventListener("keydown", keydown, true);
    return () => {
      window.removeEventListener("click", click, true);
      window.removeEventListener("auxclick", click, true);
      window.removeEventListener("keydown", keydown, true);
    };
  }, [covering, stop]);

  const open = (
    <button className="guide-open" onClick={() => setIntro(true)}>
      사용법 보기
    </button>
  );
  if (intro)
    return (
      <>
        {home && open}
        <Modal
          title={
            <>
              불량 웨이퍼 한 장의 <br />
              원인을 직접 찾아보세요
            </>
          }
          pictures={[wafer3d, pressure, heater]}
          onClose={() => setIntro(false)}
        >
          <p>약 2분 걸립니다.</p>
          <div className="guide-choice">
            <button
              className="primary"
              onClick={() => {
                setIntro(false);
                save({ phase: "on" });
                navigate("/dashboard");
              }}
            >
              따라 해보기
            </button>
            <button onClick={() => setIntro(false)}>건너뛰기</button>
          </div>
        </Modal>
      </>
    );
  // The closing picture fits only the ending it was captured from.
  const asCaptured =
    session?.status === "RESOLVED" &&
    session.predicted_scenario === "C01" &&
    percent(session.top_probability) === "95.7%" &&
    session.costs.total_cost_krw10k === 245;
  if (phase === "done")
    return (
      <Modal
        title="이제 직접 해 보세요"
        pictures={asCaptured ? [result, heaterAfter] : undefined}
        onClose={stop}
      >
        <p>다른 웨이퍼도 방금 따라 한 순서로 분석하면 됩니다.</p>
        <div className="guide-choice">
          <button
            className="primary"
            onClick={() => {
              stop();
              navigate("/dashboard");
            }}
          >
            다른 웨이퍼 분석하기
          </button>
          <button onClick={stop}>닫기</button>
        </div>
        <small>
          더 보기: Performance에서 검사 전략 네 가지의 비용을 비교할 수
          있습니다.
        </small>
      </Modal>
    );
  if (!running) return home ? open : null;
  if (failed)
    return createPortal(
      <section
        className="guide-bubble guide-failed"
        role="alertdialog"
        aria-labelledby="guide-title"
      >
        <h2 id="guide-title">서버 응답을 받지 못했습니다</h2>
        <p>다시 시도하면 하던 단계부터 이어집니다.</p>
        <div className="actions">
          <button className="primary" onClick={() => window.location.reload()}>
            다시 시도
          </button>
          <button onClick={stop}>그만하기</button>
        </div>
      </section>,
      document.body,
    );
  if (!covering) return null;

  const { spot, target, area, width, height } = frame;
  const pad = 6;
  const hole = area && {
    left: area.left - 3,
    top: area.top - 3,
    right: area.left + area.width + 3,
    bottom: area.top + area.height + 3,
  };
  const hidden =
    !!step?.target &&
    !!target &&
    (target.top + target.height > height || target.top < 0);
  const at2d = spot && place(frame.bubble, spot, area, width, height);
  return createPortal(
    <div className={"guide" + (moving ? " guide-moving" : "")}>
      <div
        className="guide-shield"
        style={
          found && hole
            ? {
                clipPath: `polygon(evenodd, 0 0, 100% 0, 100% 100%, 0 100%, 0 0, ${hole.left}px ${hole.top}px, ${hole.right}px ${hole.top}px, ${hole.right}px ${hole.bottom}px, ${hole.left}px ${hole.bottom}px, ${hole.left}px ${hole.top}px)`,
              }
            : undefined
        }
      />
      {found && spot ? (
        <>
          <div
            className="guide-spot"
            style={{
              left: spot.left - pad,
              top: spot.top - pad,
              width: spot.width + 2 * pad,
              height: spot.height + 2 * pad,
            }}
          />
          {step.target && target && (!step.alone || helped) && (
            <div
              className="guide-ring"
              style={{
                left: Math.max(target.left, spot.left) - 4,
                top: target.top - 4,
                width: Math.min(target.width, spot.width) + 8,
                height: target.height + 8,
              }}
            />
          )}
          <section
            ref={bubble}
            className={"guide-bubble" + (step.narrow ? " guide-narrow" : "")}
            role="dialog"
            aria-labelledby="guide-title"
            aria-describedby="guide-text"
            tabIndex={-1}
            style={at2d ?? undefined}
          >
            <small>
              {step.no}/{flow.length} · {step.label ?? flow[step.no - 1]}
            </small>
            <h2 id="guide-title">{step.title}</h2>
            <p id="guide-text">{step.text}</p>
            <div className="actions">
              {step.next && (
                <button className="primary" onClick={step.next.run}>
                  {step.next.label}
                </button>
              )}
              {hidden && (
                <button onClick={() => scrollToTarget(step.target!)}>
                  버튼 보기 {target.top < 0 ? "↑" : "↓"}
                </button>
              )}
              {step.back && <button onClick={step.back}>이전</button>}
              <button className="guide-stop" onClick={stop}>
                그만하기
              </button>
            </div>
          </section>
        </>
      ) : (
        <div className="guide-dim" />
      )}
    </div>,
    document.body,
  );
}
