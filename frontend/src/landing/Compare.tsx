import { useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";

// Official v2.1 test run (docs/5-spec/final-test-report.md), averaged over the
// 93 runs (31 cases x 3) that needed a test: overall mean x 1080 / 93.
const strategies = [
  ["FabCheck", "정보이득을 비용으로 나눠 가장 큰 검사부터", 214],
  ["최대 정보이득", "비용은 보지 않고 정보가 많은 검사부터", 234],
  ["최소비용", "싼 검사부터", 263],
  ["무작위", "순서를 정하지 않고", 350],
] as const;
const largest = Math.max(...strategies.map(([, , cost]) => cost));
const countMs = 1000;

export function Compare({ reduce }: { reduce: boolean }) {
  const rows = useRef<HTMLDivElement>(null);
  const [started, setStarted] = useState(reduce);
  const [progress, setProgress] = useState(reduce ? 1 : 0);

  useEffect(() => {
    if (started || !rows.current) return;
    const observer = new IntersectionObserver(
      ([entry]) => entry.isIntersecting && setStarted(true),
      { threshold: 0.4 },
    );
    observer.observe(rows.current);
    return () => observer.disconnect();
  }, [started]);
  useEffect(() => {
    if (!started || reduce) return;
    const start = performance.now();
    let frame = requestAnimationFrame(function tick(now) {
      const t = Math.min(1, Math.max(0, now - start) / countMs);
      setProgress(1 - (1 - t) ** 3);
      if (t < 1) frame = requestAnimationFrame(tick);
    });
    return () => cancelAnimationFrame(frame);
  }, [started, reduce]);

  return (
    <section className="compare" id="compare">
      <div className="wrap">
        <h2>같은 정확도, 더 적은 검사 비용</h2>
        <p className="note">
          추가 검사가 필요했던 사례의 평균 총비용 (직접비 + 정지 손실)
        </p>
        <div className="rows" ref={rows}>
          {strategies.map(([name, description, cost], i) => (
            <div className={"c-row" + (i ? "" : " me")} key={name}>
              <span className="name">
                {name}
                <span className="desc">{description}</span>
              </span>
              <div className="meter" aria-hidden="true">
                <div
                  className="fill"
                  style={{ width: started ? (cost / largest) * 100 + "%" : 0 }}
                />
              </div>
              <span className="num">
                <span aria-hidden="true">
                  {Math.round(cost * progress)}만 원
                </span>
                <span className="sr">{cost}만 원</span>
              </span>
            </div>
          ))}
        </div>
        <p className="same">네 전략 모두 정확도 95.7%</p>
        <p className="note">
          끝까지 원인을 확정하지 못한 비율은 전략에 따라 20~25%입니다. 평균 검사
          횟수는 최대 정보이득 전략이 1.99회로 FabCheck(2.12회)보다 적습니다.
        </p>
        <p className="note">
          합성 데이터 최종 평가 360건 중 추가 검사가 필요했던 31건 평균(3회
          반복) · 비용은 시나리오 가정
        </p>
        <Link className="more" to="/performance">
          검증 데이터로 직접 비교해 보기 →
        </Link>
      </div>
    </section>
  );
}
