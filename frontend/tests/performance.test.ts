import { expect, it } from "vitest";
import {
  accuracySummary,
  costSummary,
  sensitivitySummary,
} from "../src/pages/Performance";

type Values = [
  fabcheck: number,
  min_cost: number,
  max_ig: number,
  random: number,
];
const map = <T>(values: Values, make: (v: number) => T) => ({
  fabcheck: make(values[0]),
  min_cost: make(values[1]),
  max_ig: make(values[2]),
  random: make(values[3]),
});
const costs = (...values: Values) =>
  costSummary({
    strategies: map(values, (v) => ({ mean_total_cost_krw10k: v })),
    fabcheck_cost_savings_pct: {
      vs_random: values[3] ? (1 - values[0] / values[3]) * 100 : null,
    },
  } as never);
const accuracies = (...values: Values) =>
  accuracySummary({
    strategies: map(values, (accuracy) => ({ accuracy })),
  } as never);
const rates = (...points: Values[]) =>
  sensitivitySummary(
    points.map((values, i) => ({
      downtime_rate_krw10k_per_min: i + 1,
      strategies: map(values, (v) => ({ mean_total_cost_krw10k: v })),
    })) as never,
  );

it("states how FabCheck's cost compares, also when it is not the lowest", () => {
  expect(costs(8.4, 9.81, 10.06, 17.13)).toBe(
    "FabCheck의 평균 총비용이 무작위보다 51% 낮습니다",
  );
  expect(costs(8, 7, 9, 10)).toBe(
    "FabCheck의 평균 총비용이 무작위보다 20% 낮습니다. 가장 낮은 전략은 최소비용입니다",
  );
  expect(costs(12, 13, 14, 10)).toBe(
    "FabCheck의 평균 총비용이 무작위보다 20% 높습니다. 가장 낮은 전략은 무작위입니다",
  );
  expect(costs(10, 10, 10, 10)).toBe(
    "FabCheck의 평균 총비용이 무작위와 비슷합니다",
  );
  expect(costs(0, 0, 0, 0)).toBe("추가 검사가 필요한 사례가 없었습니다");
});
it("calls the accuracy equal only when it is", () => {
  expect(accuracies(0.9935, 0.9935, 0.9935, 0.9935)).toBe(
    "정확도는 네 전략 모두 99.35%로 같습니다.",
  );
  expect(accuracies(0.9778, 0.9778, 0.9806, 0.9778)).toBe(
    "정확도는 최대 정보이득 전략이 98.06%로 가장 높고, FabCheck는 97.78%입니다.",
  );
  expect(accuracies(0.99, 0.98, 0.98, 0.98)).toBe(
    "정확도는 FabCheck가 99%로 가장 높습니다.",
  );
});
it("describes how the ranking holds across downtime rates", () => {
  expect(rates([1, 2, 3, 4], [2, 3, 4, 5])).toBe(
    "단가를 바꿔도 순위는 같습니다. 2가지 경우 모두 FabCheck의 평균 총비용이 가장 낮습니다.",
  );
  expect(rates([1, 2, 3, 4], [1, 3, 2, 4])).toBe(
    "2가지 경우 모두 FabCheck의 평균 총비용이 가장 낮습니다.",
  );
  expect(rates([1, 2, 3, 4], [3, 2, 4, 5])).toBe(
    "단가에 따라 가장 낮은 전략이 다릅니다. 2만 원/분에서는 최소비용 전략의 평균 총비용이 가장 낮습니다.",
  );
  expect(rates([1, 2, 3, 4])).toBe(
    "이 단가에서 FabCheck의 평균 총비용이 가장 낮습니다.",
  );
});
