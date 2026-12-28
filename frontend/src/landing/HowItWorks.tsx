import { useEffect, useRef, useState } from "react";
import { steps, type Outcome, type Probabilities } from "./steps";

const last = steps.length - 1;
const causes = [
  ["C02", "가스 공급", "gas"],
  ["C01", "히터", "heat"],
  ["M02", "히터+가스", ""],
  ["M03", "히터+계측기", ""],
] as const;

function shown(index: number, counter: boolean): Probabilities {
  const step = steps[index];
  return counter && step.test ? step.test.other : step.actual;
}

function Bars({ index, counter }: { index: number; counter: boolean }) {
  // Heater + metrology only matters if the first test had come back abnormal.
  const withM03 = counter && index === 1;
  function values(p: Probabilities) {
    const rows = causes
      .filter(([id]) => withM03 || id !== "M03")
      .map(([id, name, tone]) => ({ name, tone: tone as string, p: p[id] }));
    const rest = 100 - rows.reduce((sum, row) => sum + row.p, 0);
    return [...rows, { name: "기타", tone: "other", p: Math.max(0, rest) }];
  }
  const before = index ? values(steps[index - 1].actual) : null;
  return values(shown(index, counter)).map(({ name, tone, p }, i) => {
    const now = Math.round(p);
    const was = before ? Math.round(before[i].p) : now;
    const solved = index === last && !counter && tone === "gas";
    return (
      <div className="bar-row" key={name}>
        <span className="lab">
          <span
            className={tone === "gas" ? "hl gas" + (solved ? " on" : "") : ""}
          >
            {name}
          </span>
        </span>
        <div className="meter">
          <div className={"fill " + tone} style={{ width: p + "%" }} />
        </div>
        <span className="val">
          {was !== now && (
            <span className="prev" key={was + "-" + now}>
              {was}→
            </span>
          )}
          {now}%
        </span>
      </div>
    );
  });
}

function summary(index: number, counter: boolean) {
  const p = shown(index, counter);
  const [id, name] = causes.reduce((a, b) => (p[b[0]] > p[a[0]] ? b : a));
  return `${steps[index].title}${counter ? " (만약 결과가 달랐다면)" : ""}: 가장 유력한 원인은 ${name} ${Math.round(p[id])}%.`;
}

function guide(index: number, counter: boolean) {
  if (counter) return "실제 결과를 누르면 돌아옵니다";
  if (index === last) return "3회 검사, 230만 원으로 가스 공급 이상 96%";
  return index
    ? "정상 / 이상 버튼을 눌러 보세요"
    : "스크롤해서 검사를 진행해 보세요";
}

export function HowItWorks({ reduce }: { reduce: boolean }) {
  const [view, setView] = useState({ index: 0, counter: false });
  // With reduced motion every step is laid out at once and keeps its own answer.
  const [answers, setAnswers] = useState(() => steps.map(() => false));
  const [live, setLive] = useState("");
  const list = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (reduce || !list.current) return;
    const items = [...list.current.children];
    const observer = new IntersectionObserver(
      (entries) => {
        const entry = entries.find((e) => e.isIntersecting);
        if (entry)
          setView({ index: items.indexOf(entry.target), counter: false });
      },
      { rootMargin: "-50% 0px -50% 0px" },
    );
    items.forEach((item) => observer.observe(item));
    return () => observer.disconnect();
  }, [reduce]);

  function choose(index: number, counter: boolean) {
    if (reduce)
      setAnswers((all) => all.map((v, i) => (i === index ? counter : v)));
    else setView({ index, counter });
    setLive(summary(index, counter));
  }

  const message = guide(view.index, view.counter);
  const total = steps[view.index].total;
  return (
    <section className="how" id="how">
      <div className="wrap">
        <h2>검사할 때마다, 원인이 좁혀집니다</h2>
        <p className="note">
          합성 데이터 사례 V2W00730 · 비용은 시나리오 가정
          {reduce && " · 정상 / 이상 버튼을 눌러 보세요"}
        </p>
        <p className="sr" aria-live="polite" aria-atomic="true">
          {live}
        </p>
        <div className="how-grid">
          {!reduce && (
            <div className="panel">
              <div className="panel-head">
                <span>원인 확률</span>
                <span className={"whatif" + (view.counter ? " on" : "")}>
                  만약 결과가 달랐다면
                </span>
              </div>
              <Bars index={view.index} counter={view.counter} />
              <div className="panel-foot">
                <span>누적 검사 비용</span>
                <b>{total ? total + "만 원" : "0원"}</b>
              </div>
              <p
                className={
                  "final" +
                  (view.index === last && !view.counter ? " done" : "")
                }
              >
                <span className="rv" key={message}>
                  <span>{message}</span>
                </span>
              </p>
            </div>
          )}
          <div ref={list}>
            {steps.map((step, i) => {
              const current = reduce || i === view.index;
              const counter = reduce ? answers[i] : current && view.counter;
              const reached = reduce || i <= view.index;
              return (
                <div
                  key={step.title}
                  className={"step" + (current ? " current" : "")}
                >
                  <p className="no">{i ? "추천 검사 " + i : "시작"}</p>
                  <h3>{step.title}</h3>
                  {step.test && (
                    <>
                      <p className="fee">{step.test.fee}</p>
                      <p className="ask">검사 결과는?</p>
                      <div
                        className="outs"
                        role="group"
                        aria-label={step.title + " 결과"}
                      >
                        {(["N", "A"] as Outcome[]).map((outcome) => {
                          const real = outcome === step.test?.outcome;
                          const pressed = reached && real !== counter;
                          return (
                            <button
                              key={outcome}
                              type="button"
                              className={
                                "out" +
                                (pressed && current && !reduce ? " press" : "")
                              }
                              aria-pressed={pressed}
                              onClick={() => choose(i, !real)}
                            >
                              {outcome === "N" ? "정상" : "이상"}
                              <small>{real ? "실제 결과" : "만약에"}</small>
                            </button>
                          );
                        })}
                      </div>
                    </>
                  )}
                  <p className="say">
                    {counter ? step.test?.otherSay : step.say}
                  </p>
                  {reduce && (
                    <div className="inline">
                      <Bars index={i} counter={counter} />
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      </div>
    </section>
  );
}
