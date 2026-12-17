import test from "node:test";
import assert from "node:assert/strict";

import {
  computeMonthlyLlmCost,
  rankModelsForWorkload,
  rankGpuOffers,
  computeGpuBreakEven,
  exportRowsToCsv,
} from "../src/calc.mjs";

test("computeMonthlyLlmCost calculates uncached and cached token spend accurately", () => {
  const model = {
    id: "anthropic/claude-sonnet-4.6",
    inputPer1M: 3.0,
    outputPer1M: 15.0,
    cacheReadPer1M: 0.3,
  };
  const workload = {
    monthlyRequests: 1_000_000,
    avgInputTokens: 2000,
    avgOutputTokens: 500,
    cacheHitRatio: 0.5,
  };

  // Total input: 2000M tokens (1000M uncached @ $3 = $3000, 1000M cached @ $0.30 = $300)
  // Total output: 500M tokens @ $15 = $7500 -> Total = $10,800
  const res = computeMonthlyLlmCost(model, workload);
  assert.equal(res.uncachedInputCostUsd, 3000);
  assert.equal(res.cachedInputCostUsd, 300);
  assert.equal(res.outputCostUsd, 7500);
  assert.equal(res.totalMonthlyUsd, 10800);
  assert.equal(res.usesProviderCacheRate, true);
  assert.ok(Math.abs(res.costPerRequestUsd - 0.0108) < 1e-9);
});

test("computeMonthlyLlmCost assumes no discount when cacheReadPer1M is null", () => {
  const model = { inputPer1M: 0.4, outputPer1M: 0.8, cacheReadPer1M: null };
  const res = computeMonthlyLlmCost(model, {
    monthlyRequests: 1_000_000,
    avgInputTokens: 1000,
    avgOutputTokens: 1000,
    cacheHitRatio: 0.8,
  });
  // 1000M * 0.4 + 1000M * 0.8 = 400 + 800 = 1200
  assert.equal(res.totalMonthlyUsd, 1200);
  assert.equal(res.usesProviderCacheRate, false);
});

test("rankModelsForWorkload filters context, provider, search and computes baseline savings", () => {
  const models = [
    {
      id: "openai/gpt-4o-2024-11-20",
      name: "GPT-4o",
      provider: "openai",
      contextLength: 128000,
      isFree: false,
      isBatchVariant: false,
      inputPer1M: 2.5,
      outputPer1M: 10.0,
      cacheReadPer1M: 1.25,
    },
    {
      id: "deepseek/deepseek-chat-v3.1",
      name: "DeepSeek V3.1",
      provider: "deepseek",
      contextLength: 163840,
      isFree: false,
      isBatchVariant: false,
      inputPer1M: 0.25,
      outputPer1M: 0.95,
      cacheReadPer1M: 0.13,
    },
    {
      id: "qwen/qwen-short",
      name: "Qwen Short",
      provider: "qwen",
      contextLength: 32768,
      isFree: false,
      isBatchVariant: false,
      inputPer1M: 0.1,
      outputPer1M: 0.1,
      cacheReadPer1M: null,
    },
  ];

  const ranked = rankModelsForWorkload(
    models,
    { monthlyRequests: 100_000, avgInputTokens: 1000, avgOutputTokens: 500, cacheHitRatio: 0 },
    { minContext: 100000, benchmarkModel: models[0] }
  );

  assert.equal(ranked.totalMatched, 2);
  assert.equal(ranked.rows[0].id, "deepseek/deepseek-chat-v3.1");
  // GPT-4o: 100M in ($250) + 50M out ($500) = $750
  // DeepSeek: 100M in ($25) + 50M out ($47.5) = $72.5 -> savings = $677.5/mo = $8130/yr
  assert.equal(ranked.baselineMonthlyUsd, 750);
  assert.equal(ranked.rows[0].totalMonthlyUsd, 72.5);
  assert.equal(ranked.rows[0].monthlySavingsUsd, 677.5);
  assert.equal(ranked.rows[0].annualSavingsUsd, 8130);
});

test("rankGpuOffers filters GPU family, source, min VRAM and sorts by $/VRAM-GB/hr", () => {
  const offers = [
    {
      id: "runpod:H100 PCIe",
      source: "runpod",
      gpuFamily: "H100",
      gpuModel: "H100 PCIe",
      gpuFullName: "NVIDIA H100 PCIe",
      totalVramGb: 80,
      hourlyUsd: 1.99,
      dollarPerVramGbHr: 0.024875,
      region: "Global",
    },
    {
      id: "vastai:1001",
      source: "vastai",
      gpuFamily: "RTX 4090",
      gpuModel: "RTX 4090",
      gpuFullName: "RTX 4090 (1x)",
      totalVramGb: 24,
      hourlyUsd: 0.34,
      dollarPerVramGbHr: 0.014167,
      region: "US",
    },
  ];

  const allSorted = rankGpuOffers(offers, { sortBy: "dollarPerVramGbHr" });
  assert.equal(allSorted[0].id, "vastai:1001");
  assert.ok(Math.abs(allSorted[0].monthly24x7Usd - 0.34 * 730) < 1e-6);

  const h100Only = rankGpuOffers(offers, { gpuFamily: "H100", minVramGb: 80 });
  assert.equal(h100Only.length, 1);
  assert.equal(h100Only[0].id, "runpod:H100 PCIe");
});

test("computeGpuBreakEven computes crossover token volume and multi-node scaling", () => {
  const sim = computeGpuBreakEven({
    gpuHourlyUsd: 2.0,
    gpuCount: 1,
    hoursPerMonth: 730,
    opsOverheadMonthlyUsd: 140,
    sustainedTokensPerSec: 1000,
    utilizationPct: 50,
    inputOutputRatio: 3, // 75% in, 25% out
    apiInputPer1M: 2.0,
    apiOutputPer1M: 10.0,
    monthlyTokensMillions: 600,
  });

  // Fixed monthly = 2*730 + 140 = $1600
  // Blended API/1M = 0.75*2 + 0.25*10 = 1.5 + 2.5 = $4.00/1M
  // Break-even = 1600 / 4 = 400M tokens/month
  assert.equal(sim.singleNodeFixedMonthlyUsd, 1600);
  assert.equal(sim.blendedApiPer1M, 4.0);
  assert.equal(sim.breakEvenTokensMillions, 400);
  // Capacity = 1000 * 0.5 * 730 * 3600 / 1e6 = 1314M tokens/mo -> 1 node suffices for 600M
  assert.equal(sim.requiredNodes, 1);
  assert.equal(sim.apiMonthlyAtWorkloadUsd, 2400);
  assert.equal(sim.monthlyNetSavingsUsd, 800);
  assert.equal(sim.selfHostWins, true);
  assert.equal(sim.chartPoints.length, 11);
});

test("exportRowsToCsv escapes commas, quotes, and newlines properly", () => {
  const csv = exportRowsToCsv(
    ["Model", "Notes", "Cost"],
    [
      ["deepseek/v3", 'Fast, "cheap" model', 12.5],
      ["openai/gpt-4o", "Line1\nLine2", 250],
    ]
  );
  assert.equal(
    csv,
    'Model,Notes,Cost\ndeepseek/v3,"Fast, ""cheap"" model",12.5\nopenai/gpt-4o,"Line1\nLine2",250'
  );
});
