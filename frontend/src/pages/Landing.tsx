import {
  lazy,
  Suspense,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  type MouseEvent,
} from "react";
import { Link } from "react-router-dom";
import { api } from "../api/client";
import { BrandLockup } from "../components/BrandLogo";
import { BandLegend } from "../landing/BandLegend";
import { Compare } from "../landing/Compare";
import { HowItWorks } from "../landing/HowItWorks";
import { Problem } from "../landing/Problem";
import { wafers } from "../landing/wafers";
import "../landing/landing.css";

const HeroSurface = lazy(() => import("../landing/HeroSurface"));
const start = "/dashboard";
const repository = "https://github.com/smu-x2-2026/team-13";
const documents = [
  ["GitHub", repository],
  ["공정 설계", repository + "/blob/main/docs/5-spec/01-process.md"],
  ["데이터 명세", repository + "/blob/main/data/README.md"],
];

// Scrolls without adding the section to the browser history, so that going
// back never lands in the middle of this page.
function jump(e: MouseEvent<HTMLAnchorElement>) {
  if (e.ctrlKey || e.metaKey || e.shiftKey || e.altKey) return;
  const target = document.querySelector<HTMLElement>(e.currentTarget.hash);
  if (!target) return;
  e.preventDefault();
  target.scrollIntoView();
  // Keyboard focus continues from the section, as with a normal anchor.
  target.tabIndex = -1;
  target.focus({ preventScroll: true });
}

export default function Landing() {
  const [reduce] = useState(
    () =>
      window.matchMedia?.("(prefers-reduced-motion: reduce)").matches ?? false,
  );
  const [scrolled, setScrolled] = useState(false);
  const [pastHero, setPastHero] = useState(false);
  const cta = useRef<HTMLAnchorElement>(null);

  // The rem scale and smooth scrolling belong to this page only.
  useLayoutEffect(() => {
    const root = document.documentElement;
    root.classList.add("landing-page");
    // The browser would restore the position the visitor left this page from.
    history.scrollRestoration = "manual";
    const target = document.getElementById(location.hash.slice(1));
    const top = () => window.scrollTo({ top: 0, behavior: "instant" });
    const settle = () => window.removeEventListener("scroll", top);
    let timer = 0;
    if (target) target.scrollIntoView({ behavior: "instant" });
    else {
      top();
      // The rest of a smooth scroll cut off by leaving can arrive just after
      // the return.
      window.addEventListener("scroll", top);
      timer = window.setTimeout(settle, 300);
    }
    // A shared section link works once; coming back opens the top.
    if (location.hash)
      history.replaceState(
        history.state,
        "",
        location.pathname + location.search,
      );
    return () => {
      clearTimeout(timer);
      settle();
      root.classList.remove("landing-page");
      history.scrollRestoration = "auto";
    };
  }, []);
  // Wake a sleeping deployed server while the visitor reads this page.
  useEffect(() => {
    if (import.meta.env.PROD) api.health().catch(() => {});
  }, []);
  useEffect(() => {
    const update = () => setScrolled(window.scrollY > 8);
    update();
    window.addEventListener("scroll", update, { passive: true });
    return () => window.removeEventListener("scroll", update);
  }, []);
  useEffect(() => {
    if (!cta.current) return;
    const observer = new IntersectionObserver(([entry]) =>
      setPastHero(!entry.isIntersecting),
    );
    observer.observe(cta.current);
    return () => observer.disconnect();
  }, []);

  return (
    <div className={"landing" + (reduce ? " reduce" : "")}>
      <header className={scrolled ? "scrolled" : ""}>
        <div className="wrap">
          <a href="#hero" onClick={jump} aria-label="FabCheck 맨 위로">
            <BrandLockup size={36} variant="badge" />
          </a>
          <nav aria-label="구역 이동">
            <a href="#problem" onClick={jump}>
              문제
            </a>
            <a href="#how" onClick={jump}>
              작동 방식
            </a>
            <a href="#compare" onClick={jump}>
              전략 비교
            </a>
          </nav>
          <Link
            className={"btn primary" + (pastHero ? " show" : "")}
            to={start}
          >
            분석 시작하기
          </Link>
        </div>
      </header>
      <main>
        <section className="hero" id="hero">
          <div className="wrap">
            <div>
              <p className="tag">
                AI 기반 CVD 공정 불량 원인 분석 및 트러블슈팅 비용 최적화
                프로그램
              </p>
              <h1>
                박막 두께 불균일의 원인을 추정하고,
                <br />
                검사 우선순위를 추천합니다
              </h1>
              <div className="btns">
                <Link ref={cta} className="btn primary" to={start}>
                  분석 시작하기
                </Link>
                <a className="btn" href="#how" onClick={jump}>
                  작동 방식 보기
                </a>
              </div>
            </div>
            <div>
              <Suspense
                fallback={
                  <div className="stage">
                    <p className="fallback">3D 표면을 불러오는 중입니다…</p>
                  </div>
                }
              >
                <HeroSurface
                  points={wafers.V2W00975}
                  label="웨이퍼 V2W00975의 3D 두께 표면. 중심이 두껍고 아래쪽 외곽이 가장 얇다."
                  reduce={reduce}
                />
              </Suspense>
              <BandLegend lo={86.4} hi={105.2} />
              <p className="caption">
                합성 데이터 예시 · V2W00975 · 옅은 외곽은 측정 범위 밖 추정
              </p>
            </div>
          </div>
        </section>
        <Problem reduce={reduce} />
        <HowItWorks reduce={reduce} />
        <Compare reduce={reduce} />
        <section className="limits">
          <div className="wrap">
            <h2>이 결과의 범위</h2>
            <ul>
              <li>
                모든 데이터는 합성 데이터입니다. 실제 장비의 성능이나 비용 절감
                실적이 아닙니다.
              </li>
              <li>검사 비용과 정지 손실은 시나리오 가정입니다.</li>
              <li>대표 원인 5종과 일부 복합 원인만 다룹니다.</li>
            </ul>
          </div>
        </section>
        <section className="cta">
          <div className="wrap">
            <h2>직접 분석해 보세요</h2>
            <Link className="btn primary" to={start}>
              분석 시작하기
            </Link>
          </div>
        </section>
      </main>
      <footer>
        <div className="wrap">
          <span>FabCheck · Team 13</span>
          <span>
            {documents.map(([name, url]) => (
              <a key={name} href={url} target="_blank" rel="noreferrer">
                {name}
              </a>
            ))}
          </span>
        </div>
      </footer>
    </div>
  );
}
