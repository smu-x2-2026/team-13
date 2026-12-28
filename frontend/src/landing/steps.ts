// Case V2W00730 replayed with the FabCheck strategy. Probabilities (%) come from
// bayesian_update in scripts/recommendation_engine.py, starting from the
// direct_nine_scenario model. Causes not listed are grouped as "other".
export type Outcome = "N" | "A";
export type Probabilities = Record<"C01" | "C02" | "M02" | "M03", number>;
export type Step = {
  title: string;
  say: string;
  total: number;
  actual: Probabilities;
  test?: {
    fee: string;
    outcome: Outcome;
    // What the other outcome would have led to.
    other: Probabilities;
    otherSay: string;
  };
};

export const steps: Step[] = [
  {
    title: "웨이퍼 측정값만 본 상태",
    say: "측정값만으로는 세 원인이 비슷합니다",
    total: 0,
    actual: { C01: 27.9, C02: 39.2, M02: 25.9, M03: 4.4 },
  },
  {
    title: "계측기 교차 측정",
    say: "비용 대비 정보이득이 가장 큰 검사부터 합니다",
    total: 5,
    actual: { C01: 29.8, C02: 41.5, M02: 26.8, M03: 0.1 },
    test: {
      fee: "5만 원 · 장비 정지 없음",
      outcome: "N",
      other: { C01: 6.8, C02: 14.3, M02: 15.6, M03: 52.8 },
      otherSay:
        "계측기가 이상이었다면, 히터와 계측기가 함께 문제일 가능성이 가장 커집니다",
    },
  },
  {
    title: "가스 유량 검증",
    say: "히터 단독 원인이 거의 사라집니다",
    total: 40,
    actual: { C01: 2.4, C02: 59.0, M02: 38.4, M03: 0 },
    test: {
      fee: "35만 원 · 직접비 20만 원 + 정지 15분",
      outcome: "A",
      other: { C01: 77.0, C02: 11.3, M02: 6.9, M03: 0.2 },
      otherSay: "유량이 정상이었다면, 히터 이상이 1위로 올라섭니다",
    },
  },
  {
    title: "온도 분포 측정",
    say: "히터까지 겹친 문제인지 가려냅니다",
    total: 230,
    actual: { C01: 0.2, C02: 96.3, M02: 3.1, M03: 0 },
    test: {
      fee: "190만 원 · 직접비 100만 원 + 정지 90분",
      outcome: "N",
      other: { C01: 5.4, C02: 5.7, M02: 88.8, M03: 0 },
      otherSay:
        "온도까지 이상이었다면, 히터와 가스가 함께 문제인 경우로 좁혀집니다",
    },
  },
];
