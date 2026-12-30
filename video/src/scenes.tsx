import type { CSSProperties, ReactNode } from "react";
import { AbsoluteFill, useCurrentFrame } from "remotion";
import { steps } from "../../frontend/src/landing/steps";
import { wafers } from "../../frontend/src/landing/wafers";
import mark from "../../frontend/public/logo-mark.svg";
import "./fonts";
import { azimuthAt, promo30 } from "./timeline";
import { mmPerNm, Wafer3D } from "./Wafer3D";
import { WaferMap2D } from "./WaferMap2D";

// Colors of frontend/src/landing/landing.css and frontend/src/style.css.
export const color = {
  bg: "#f5f7fb",
  text: "#1b2339",
  muted: "#647189",
  line: "#e3e7ee",
  track: "#edf0f6",
  neutral: "#8c99b1",
  bar: "#c6cddb",
  purple: "#594bea",
  heat: "#e8791a",
  gas: "#119187",
  heatHighlight: "rgba(249, 147, 34, 0.38)",
  gasHighlight: "rgba(17, 160, 148, 0.3)",
};

// The stills show scene starts of the 30 s cut.
const { starts } = promo30;

// The whole video follows one wafer: the README 5.5 example case.
export const example = "V2W00730";
export const exampleExaggeration = 2;

const heightNote = `높이 과장 ${exampleExaggeration.toFixed(1)}배 (1 nm ≈ ${mmPerNm(exampleExaggeration).toFixed(1)} mm)`;

// The synthetic data notice at the bottom of each scene.
export const notes = {
  // The height part comes last so that it can appear once the wafer has risen.
  opening: `합성 데이터 예시 · ${example} · 옅은 외곽은 측정 범위 밖 추정`,
  openingHeight: ` · ${heightNote}`,
  problem: "합성 데이터 중 유사한 사례를 선별",
  example: `합성 데이터 예시 · ${example} · ${heightNote} · 비용은 시나리오 가정`,
  compare:
    "합성 데이터 최종 평가 360건 중 추가 검사가 필요했던 31건 평균(3회 반복) · 비용은 시나리오 가정 · 실제 장비의 실적이 아님",
  ending: `합성 데이터 예시 · ${example} · ${heightNote} · 모든 수치는 합성 사례 기준이며 실제 장비 성능이나 비용 절감 실적이 아닙니다`,
};

// Fades in while rising a little. `shown` runs from 0 to 1.
export function appear(shown: number): CSSProperties {
  return {
    opacity: shown,
    transform: `translateY(${((1 - shown) * 18).toFixed(2)}px)`,
  };
}

export function Brand({ size = 34 }: { size?: number }) {
  return (
    <div style={{ display: "flex", alignItems: "center", gap: size * 0.3 }}>
      <img src={mark} style={{ width: size, height: size }} />
      <span
        style={{ fontSize: size * 0.78, fontWeight: 800, letterSpacing: -0.5 }}
      >
        <span style={{ color: "#0f172a" }}>Fab</span>
        <span
          style={{
            background: "linear-gradient(90deg, #2563eb, #0d9488)",
            WebkitBackgroundClip: "text",
            backgroundClip: "text",
            color: "transparent",
          }}
        >
          Check
        </span>
      </span>
    </div>
  );
}

export function Backdrop({ children }: { children: ReactNode }) {
  return (
    <AbsoluteFill
      style={{
        background: color.bg,
        color: color.text,
        fontFamily: "Pretendard, sans-serif",
        wordBreak: "keep-all",
      }}
    >
      {children}
    </AbsoluteFill>
  );
}

export function CornerBrand() {
  return (
    <div style={{ position: "absolute", left: 96, top: 64 }}>
      <Brand />
    </div>
  );
}

export function Note({ children }: { children: ReactNode }) {
  return (
    <p
      style={{
        position: "absolute",
        left: 96,
        right: 96,
        bottom: 52,
        margin: 0,
        fontSize: 21,
        color: color.muted,
      }}
    >
      {children}
    </p>
  );
}

function Shell({
  note,
  brand = true,
  children,
}: {
  note: string;
  brand?: boolean;
  children: ReactNode;
}) {
  return (
    <Backdrop>
      {children}
      {brand && <CornerBrand />}
      <Note>{note}</Note>
    </Backdrop>
  );
}

function Headline({
  children,
  size = 68,
  style,
}: {
  children: ReactNode;
  size?: number;
  style?: CSSProperties;
}) {
  return (
    <h1
      style={{
        margin: 0,
        fontSize: size,
        fontWeight: 700,
        letterSpacing: -1.6,
        lineHeight: 1.25,
        ...style,
      }}
    >
      {children}
    </h1>
  );
}

function Aside({ children }: { children: ReactNode }) {
  return (
    <p style={{ margin: 0, fontSize: 24, color: color.muted, lineHeight: 1.5 }}>
      {children}
    </p>
  );
}

// Where the wafer sits in the opening, as a 1500 x 720 view.
export const openingWafer = { left: 210, top: 50, width: 1500, height: 720 };
export const openingDistance = 2.8;

// 1. The sentence under the wafer.
export function OpeningText({ shown = 1 }: { shown?: number }) {
  return (
    <Headline
      style={{
        position: "absolute",
        left: 0,
        right: 0,
        top: 818,
        textAlign: "center",
        ...appear(shown),
      }}
    >
      두께 분포는 같아 보여도 원인은 다릅니다
    </Headline>
  );
}

export function Opening() {
  const frame = useCurrentFrame();
  return (
    <Shell note={notes.opening + notes.openingHeight}>
      <Wafer3D
        points={wafers[example]}
        azimuth={azimuthAt(starts.s1 + frame, promo30)}
        width={openingWafer.width}
        height={openingWafer.height}
        distance={openingDistance}
        exaggeration={exampleExaggeration}
        style={{
          position: "absolute",
          left: openingWafer.left,
          top: openingWafer.top,
        }}
      />
      <OpeningText />
    </Shell>
  );
}

// Landing "problem" section: frontend/src/landing/Problem.tsx.
const pair = [
  {
    id: "V2W00725",
    nu: "4.84%",
    cause: "히터 이상",
    highlight: color.heatHighlight,
  },
  {
    id: "V2W00730",
    nu: "4.70%",
    cause: "가스 공급 이상",
    highlight: color.gasHighlight,
  },
] as const;

// 2. Two similar maps with different causes. Each value runs from 0 to 1, per
// wafer where it is a pair.
export function ProblemContent({
  title = 1,
  maps = [1, 1],
  causes: revealed = [1, 1],
}: {
  title?: number;
  maps?: number[];
  causes?: number[];
}) {
  return (
    <>
      <Headline
        size={60}
        style={{
          position: "absolute",
          left: 0,
          right: 0,
          top: 130,
          textAlign: "center",
          ...appear(title),
        }}
      >
        측정값은 비슷하지만, 원인은 서로 다릅니다
      </Headline>
      <div
        style={{
          position: "absolute",
          left: 0,
          right: 0,
          top: 270,
          display: "flex",
          justifyContent: "center",
          gap: 220,
        }}
      >
        {pair.map((c, i) => (
          <div
            key={c.id}
            style={{
              display: "flex",
              flexDirection: "column",
              alignItems: "center",
            }}
          >
            <div
              style={{
                display: "flex",
                flexDirection: "column",
                alignItems: "center",
                ...appear(maps[i]),
              }}
            >
              <WaferMap2D points={wafers[c.id]} size={460} />
              <p
                style={{
                  margin: "26px 0 0",
                  fontSize: 22,
                  fontWeight: 600,
                  color: color.muted,
                }}
              >
                {c.id}
              </p>
              <p style={{ margin: "4px 0 0", fontSize: 26 }}>
                평균 98.3 nm · 불균일도 {c.nu}
              </p>
            </div>
            <p
              style={{
                margin: "18px 0 0",
                fontSize: 44,
                fontWeight: 700,
                opacity: Math.min(1, revealed[i] * 2),
              }}
            >
              <span
                style={{
                  backgroundImage: `linear-gradient(transparent 55%, ${c.highlight} 55%)`,
                  backgroundRepeat: "no-repeat",
                  backgroundSize: `${revealed[i] * 100}% 100%`,
                  padding: "0 6px",
                }}
              >
                {c.cause}
              </span>
            </p>
          </div>
        ))}
      </div>
    </>
  );
}

export function Problem() {
  return (
    <Shell note={notes.problem}>
      <ProblemContent />
    </Shell>
  );
}

// Case V2CASE00730. Probabilities per step come from the landing page's
// steps.ts; where README.md 5.5 lists a value, the two agree. Index 0 is before
// any test. Short names as on the landing page.
const causes = (
  [
    ["C02", "가스 공급", color.gas],
    ["C01", "히터", color.heat],
    ["M02", "히터+가스", color.neutral],
    ["M03", "히터+계측기", color.neutral],
  ] as const
).map(([id, name, tone]) => ({
  id,
  name,
  tone,
  values: steps.map((step) => step.actual[id]),
}));

// Where the wafer sits beside the panels of scenes 3 to 5.
export const sideWafer = { left: 50, top: 290, width: 860, height: 640 };
export const sideDistance = 3.2;

function ExampleWafer({ start }: { start: number }) {
  const frame = useCurrentFrame();
  return (
    <Wafer3D
      points={wafers[example]}
      azimuth={azimuthAt(start + frame, promo30)}
      width={sideWafer.width}
      height={sideWafer.height}
      distance={sideDistance}
      exaggeration={exampleExaggeration}
      style={{
        position: "absolute",
        left: sideWafer.left,
        top: sideWafer.top,
      }}
    />
  );
}

function Panel({
  children,
  top = 250,
}: {
  children: ReactNode;
  top?: number;
}) {
  return (
    <div style={{ position: "absolute", left: 960, right: 96, top }}>
      {children}
    </div>
  );
}

function Bar({
  value,
  tone,
  faded = false,
}: {
  value: number;
  tone: string;
  faded?: boolean;
}) {
  return (
    <div
      style={{
        height: faded ? 10 : 26,
        borderRadius: 8,
        background: color.track,
      }}
    >
      <div
        style={{
          width: value + "%",
          height: "100%",
          borderRadius: 8,
          background: tone,
          opacity: faded ? 0.45 : 1,
        }}
      />
    </div>
  );
}

// 3. Candidate causes and the initial probabilities. `rows` holds, per cause,
// how far its row has appeared and how far its bar has filled.
export function CandidatesContent({
  title = 1,
  label = 1,
  rows = causes.map(() => ({ shown: 1, filled: 1, value: 1 })),
  aside = 1,
}: {
  title?: number;
  label?: number;
  rows?: { shown: number; filled: number; value: number }[];
  aside?: number;
}) {
  return (
    <>
      <Headline
        size={60}
        style={{ position: "absolute", left: 96, top: 140, ...appear(title) }}
      >
        측정값만으로는 세 원인이 비슷합니다
      </Headline>
      <Panel top={390}>
        <p
          style={{
            margin: "0 0 28px",
            fontSize: 24,
            fontWeight: 600,
            color: color.muted,
            opacity: label,
          }}
        >
          원인 후보 · 검사 전 추정 확률
        </p>
        {causes.map((c, i) => (
          <div
            key={c.id}
            style={{
              display: "grid",
              gridTemplateColumns: "250px 1fr 130px",
              gap: 24,
              alignItems: "center",
              padding: "20px 0",
              opacity: rows[i].shown,
            }}
          >
            <span style={{ fontSize: 30, fontWeight: 700 }}>
              {c.name}
              <span
                style={{
                  marginLeft: 10,
                  fontSize: 20,
                  fontWeight: 500,
                  color: color.muted,
                }}
              >
                {c.id}
              </span>
            </span>
            <Bar value={c.values[0] * rows[i].filled} tone={c.tone} />
            <span
              style={{
                fontSize: 34,
                fontWeight: 700,
                textAlign: "right",
                opacity: rows[i].value,
              }}
            >
              {c.values[0].toFixed(1)}%
            </span>
          </div>
        ))}
        <div style={{ marginTop: 22, opacity: aside }}>
          <Aside>그 밖의 후보: C04 1.7% · C05 0.8% · 나머지 0.1% 미만</Aside>
        </div>
      </Panel>
    </>
  );
}

export function Candidates() {
  return (
    <Shell note={notes.example}>
      <ExampleWafer start={starts.s3} />
      <CandidatesContent />
    </Shell>
  );
}

// README.md 5.5, step 1 scores: [id, name, IG bit, cost 만 원, IG / cost].
const tests = [
  ["T05", "교차 측정", "0.210", "5", "0.0420"],
  ["T02", "유량 검증", "0.560", "35", "0.0160"],
  ["T01", "온도 분포 측정", "0.720", "190", "0.0038"],
  ["T04", "압력계 대조", "0.060", "20", "0.0030"],
  ["T03", "샤워헤드 점검", "0.032", "270", "0.0001"],
] as const;

// 4. Choosing the next test. `pick` draws the frame around the first row.
export function RecommendContent({
  title = 1,
  table = 1,
  pick = 1,
}: {
  title?: number;
  table?: number;
  pick?: number;
}) {
  const columns = "310px 1fr 1fr 1fr";
  return (
    <>
      <Headline
        size={60}
        style={{ position: "absolute", left: 96, top: 140, ...appear(title) }}
      >
        비용 대비 정보이득이 가장 큰 검사부터 합니다
      </Headline>
      <Panel top={370}>
        <div style={{ opacity: table }}>
          <div
            style={{
              display: "grid",
              gridTemplateColumns: columns,
              padding: "0 24px 14px",
              fontSize: 21,
              fontWeight: 600,
              color: color.muted,
              textAlign: "right",
            }}
          >
            <span style={{ textAlign: "left" }}>검사</span>
            <span>정보이득 (bit)</span>
            <span>총비용 (만 원)</span>
            <span>점수 (bit/만 원)</span>
          </div>
          {tests.map(([id, name, gain, cost, score], i) => (
            <div
              key={id}
              style={{
                position: "relative",
                display: "grid",
                gridTemplateColumns: columns,
                alignItems: "center",
                padding: "20px 24px",
                fontSize: 29,
                fontWeight: i ? 400 : 700,
                textAlign: "right",
                borderTop: `1px solid ${i > 1 ? color.line : "transparent"}`,
              }}
            >
              {i === 0 && (
                <div
                  style={{
                    position: "absolute",
                    inset: 0,
                    border: `2px solid ${color.purple}`,
                    borderRadius: 14,
                    background: "#fff",
                    opacity: pick,
                  }}
                />
              )}
              <span
                style={{
                  position: "relative",
                  textAlign: "left",
                  fontWeight: 700,
                }}
              >
                {name}
                <span
                  style={{
                    marginLeft: 10,
                    fontSize: 20,
                    fontWeight: 500,
                    color: color.muted,
                  }}
                >
                  {id}
                </span>
              </span>
              <span style={{ position: "relative" }}>{gain}</span>
              <span style={{ position: "relative" }}>{cost}</span>
              <span
                style={{
                  position: "relative",
                  color:
                    i === 0
                      ? `color-mix(in srgb, ${color.purple} ${pick * 100}%, ${color.text})`
                      : undefined,
                }}
              >
                {score}
              </span>
            </div>
          ))}
          <div style={{ marginTop: 30, padding: "0 24px" }}>
            <Aside>
              정보이득은 온도 분포 측정이 가장 크지만, 비용이 교차 측정의
              38배입니다
            </Aside>
          </div>
        </div>
      </Panel>
    </>
  );
}

export function Recommend() {
  return (
    <Shell note={notes.example}>
      <ExampleWafer start={starts.s4} />
      <RecommendContent />
    </Shell>
  );
}

// README.md 5.5: the tests FabCheck ran on this case and their results.
const results = ["교차 측정 정상", "유량 검증 이상", "온도 분포 측정 정상"];
const last = steps.length - 1;

function clamp(value: number) {
  return Math.min(1, Math.max(0, value));
}

// 5. The probabilities after each test. `stage` counts the tests reflected so
// far, 0 to 3; a fraction is the change from one test's result to the next.
export function UpdateContent({
  title = 1,
  panel = 1,
  stage = last,
}: {
  title?: number;
  panel?: number;
  stage?: number;
}) {
  const from = Math.min(last - 1, Math.floor(stage));
  const part = stage - from;
  // Texts switch halfway: the old one fades out, then the new one fades in.
  const text = part < 0.5 ? from : from + 1;
  const textOpacity = Math.abs(part * 2 - 1);
  return (
    <>
      <Headline
        size={60}
        style={{ position: "absolute", left: 96, top: 140, ...appear(title) }}
      >
        검사 결과가 나올 때마다 확률을 다시 계산합니다
      </Headline>
      <Panel top={380}>
        <div style={{ opacity: panel }}>
          <p
            style={{
              margin: "0 0 18px",
              fontSize: 24,
              fontWeight: 600,
              color: color.muted,
            }}
          >
            {results.map((result, i) => (
              <span key={result} style={{ opacity: clamp(stage - i) }}>
                {i > 0 && " → "}
                {result}
              </span>
            ))}
            {/* Keeps the line's height before the first result. */}
            &nbsp;
          </p>
          {causes.map((c) => (
            <div
              key={c.id}
              style={{
                display: "grid",
                gridTemplateColumns: "250px 1fr 270px",
                gap: 24,
                alignItems: "center",
                padding: "17px 0",
              }}
            >
              <span style={{ fontSize: 30, fontWeight: 700 }}>
                {c.name}
                <span
                  style={{
                    marginLeft: 10,
                    fontSize: 20,
                    fontWeight: 500,
                    color: color.muted,
                  }}
                >
                  {c.id}
                </span>
              </span>
              <div style={{ display: "grid", gap: 6 }}>
                <Bar value={c.values[0]} tone={c.tone} faded />
                <Bar
                  value={
                    c.values[from] +
                    (c.values[from + 1] - c.values[from]) * part
                  }
                  tone={c.tone}
                />
              </div>
              <span
                style={{ fontSize: 34, fontWeight: 700, textAlign: "right" }}
              >
                <span
                  style={{
                    fontSize: 24,
                    fontWeight: 500,
                    color: color.muted,
                    opacity: clamp(stage * 2 - 1),
                  }}
                >
                  {c.values[0].toFixed(1)}% →{" "}
                </span>
                <span style={{ opacity: textOpacity }}>
                  {c.values[text].toFixed(1)}%
                </span>
              </span>
            </div>
          ))}
          <p
            style={{
              margin: "26px 0 10px",
              fontSize: 28,
              fontWeight: 600,
              opacity: text ? textOpacity : 0,
            }}
          >
            검사 {text}회 · 누적 {steps[text].total}만 원
            <span
              style={{
                fontWeight: 400,
                color: color.muted,
                opacity: text === last ? 1 : 0,
              }}
            >
              {" "}
              (직접비 125만 원 + 정지 손실 105만 원)
            </span>
          </p>
          <div style={{ opacity: clamp((stage - last + 1) * 2 - 1) }}>
            <Aside>
              이 사례에서는 최대 정보이득 전략이 225만 원으로 5만 원 덜
              들었습니다
            </Aside>
          </div>
        </div>
      </Panel>
    </>
  );
}

export function Update() {
  return (
    <Shell note={notes.example}>
      <ExampleWafer start={starts.s5} />
      <UpdateContent />
    </Shell>
  );
}

// Landing "compare" section: frontend/src/landing/Compare.tsx.
const strategies = [
  ["FabCheck", "정보이득을 비용으로 나눠 가장 큰 검사부터", 214],
  ["최대 정보이득", "비용은 보지 않고 정보가 많은 검사부터", 234],
  ["최소비용", "싼 검사부터", 263],
  ["무작위", "순서를 정하지 않고", 350],
] as const;

// 6. The four strategies in one table.
export function CompareContent({
  title = 1,
  table = 1,
  grown = 1,
  amounts = 1,
  asides = 1,
}: {
  title?: number;
  table?: number;
  grown?: number;
  amounts?: number;
  asides?: number;
}) {
  const columns = "560px 1fr 190px 170px";
  return (
    <>
      <Headline
        size={60}
        style={{
          position: "absolute",
          left: 0,
          right: 0,
          top: 140,
          textAlign: "center",
          ...appear(title),
        }}
      >
        같은 사례에 네 가지 검사 순서를 적용했습니다
      </Headline>
      <div style={{ position: "absolute", left: 230, right: 230, top: 290 }}>
        <div style={{ opacity: table }}>
          <div
            style={{
              display: "grid",
              gridTemplateColumns: columns,
              gap: 24,
              paddingBottom: 14,
              fontSize: 21,
              fontWeight: 600,
              color: color.muted,
            }}
          >
            <span>전략</span>
            <span>평균 총비용 (직접비 + 정지 손실)</span>
            <span />
            <span style={{ textAlign: "right" }}>정확도</span>
          </div>
          {strategies.map(([name, rule, cost], i) => (
            <div
              key={name}
              style={{
                display: "grid",
                gridTemplateColumns: columns,
                gap: 24,
                alignItems: "center",
                padding: "20px 0",
                borderTop: `1px solid ${color.line}`,
              }}
            >
              <span style={{ fontSize: 30, fontWeight: 700 }}>
                {name}
                <span
                  style={{
                    display: "block",
                    fontSize: 21,
                    fontWeight: 400,
                    color: color.muted,
                  }}
                >
                  {rule}
                </span>
              </span>
              <div
                style={{
                  height: 30,
                  borderRadius: 8,
                  background: color.track,
                }}
              >
                <div
                  style={{
                    width: (cost / 350) * 100 * grown + "%",
                    height: "100%",
                    borderRadius: 8,
                    background: i ? color.bar : color.purple,
                  }}
                />
              </div>
              <span
                style={{
                  fontSize: 34,
                  fontWeight: 700,
                  textAlign: "right",
                  color: i ? undefined : color.purple,
                  opacity: amounts,
                }}
              >
                {cost}만 원
              </span>
              <span
                style={{ fontSize: 30, textAlign: "right", opacity: amounts }}
              >
                95.7%
              </span>
            </div>
          ))}
        </div>
        <div style={{ marginTop: 30, display: "grid", gap: 6, opacity: asides }}>
          <Aside>
            끝까지 원인을 확정하지 못한 비율은 전략에 따라 20~25%입니다
          </Aside>
          <Aside>
            평균 검사 횟수는 최대 정보이득 전략이 1.99회로 FabCheck(2.12회)보다
            적습니다
          </Aside>
        </div>
      </div>
    </>
  );
}

export function Compare() {
  return (
    <Shell note={notes.compare}>
      <CompareContent />
    </Shell>
  );
}

// Where the wafer sits in the ending.
export const endingWafer = { left: 360, top: 30, width: 1200, height: 600 };
export const endingDistance = 3.1;

// 7. Logo and the closing sentence.
export function EndingContent({
  brand = 1,
  line = 1,
}: {
  brand?: number;
  line?: number;
}) {
  return (
    <div
      style={{
        position: "absolute",
        left: 0,
        right: 0,
        top: 660,
        display: "flex",
        flexDirection: "column",
        alignItems: "center",
        gap: 34,
      }}
    >
      <div style={appear(brand)}>
        <Brand size={92} />
      </div>
      <Headline
        size={50}
        style={{ fontWeight: 600, letterSpacing: -1, ...appear(line) }}
      >
        원인을 추정하고, 검사 우선순위를 추천합니다
      </Headline>
    </div>
  );
}

export function Ending() {
  const frame = useCurrentFrame();
  return (
    <Shell brand={false} note={notes.ending}>
      <Wafer3D
        points={wafers[example]}
        azimuth={azimuthAt(starts.s7 + frame, promo30)}
        width={endingWafer.width}
        height={endingWafer.height}
        distance={endingDistance}
        exaggeration={exampleExaggeration}
        style={{
          position: "absolute",
          left: endingWafer.left,
          top: endingWafer.top,
        }}
      />
      <EndingContent />
    </Shell>
  );
}
