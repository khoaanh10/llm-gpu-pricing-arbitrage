/**
 * Pure deterministic FinOps calculation utilities shared by browser UI and Node tests.
 */

const clamp = (value, min, max) => Math.min(max, Math.max(min, value));

const safeNonNegative = (value, fallback = 0) => {
  const num = Number(value);
  return Number.isFinite(num) && num >= 0 ? num : fallback;
};

/**
 * Compute monthly LLM spend for a single model and workload profile.
 *
 * @param {object} model
 * @param {object} workload
 */
export function computeMonthlyLlmCost(model, workload) {
  const monthlyRequests = safeNonNegative(workload?.monthlyRequests, 0);
  const avgInputTokens = safeNonNegative(workload?.avgInputTokens, 0);
  const avgOutputTokens = safeNonNegative(workload?.avgOutputTokens, 0);
  const cacheHitRatio = clamp(Number(workload?.cacheHitRatio ?? 0) || 0, 0, 1);

  const inputPer1M = safeNonNegative(model?.inputPer1M, 0);
  const outputPer1M = safeNonNegative(model?.outputPer1M, 0);
  const hasCacheRate =
    model?.cacheReadPer1M !== null &&
    model?.cacheReadPer1M !== undefined &&
    Number.isFinite(Number(model.cacheReadPer1M)) &&
    Number(model.cacheReadPer1M) >= 0;
  const effectiveCachePer1M = hasCacheRate ? Number(model.cacheReadPer1M) : inputPer1M;

  const totalInputTokens = monthlyRequests * avgInputTokens;
  const totalOutputTokens = monthlyRequests * avgOutputTokens;
  const cachedInputTokens = totalInputTokens * cacheHitRatio;
  const uncachedInputTokens = totalInputTokens - cachedInputTokens;

  const uncachedInputCostUsd = (uncachedInputTokens / 1_000_000) * inputPer1M;
  const cachedInputCostUsd = (cachedInputTokens / 1_000_000) * effectiveCachePer1M;
  const inputCostUsd = uncachedInputCostUsd + cachedInputCostUsd;
  const outputCostUsd = (totalOutputTokens / 1_000_000) * outputPer1M;
  const totalMonthlyUsd = inputCostUsd + outputCostUsd;

  const totalTokens = totalInputTokens + totalOutputTokens;
  const costPerRequestUsd = monthlyRequests > 0 ? totalMonthlyUsd / monthlyRequests : 0;
  const effectivePer1MTokensUsd = totalTokens > 0 ? (totalMonthlyUsd / totalTokens) * 1_000_000 : 0;

  return {
    uncachedInputCostUsd,
    cachedInputCostUsd,
    inputCostUsd,
    outputCostUsd,
    totalMonthlyUsd,
    totalInputTokens,
    totalOutputTokens,
    costPerRequestUsd,
    effectivePer1MTokensUsd,
    usesProviderCacheRate: hasCacheRate,
  };
}

/**
 * Filter, price, and rank models for a given workload and baseline model.
 *
 * @param {Array<object>} models
 * @param {object} workload
 * @param {object} options
 */
export function rankModelsForWorkload(models, workload, options = {}) {
  const {
    minContext = 0,
    provider = "all",
    search = "",
    includeFree = true,
    includeBatch = false,
    benchmarkModel = null,
    sortBy = "monthlyCost",
    limit = 200,
  } = options;

  const needle = String(search || "").trim().toLowerCase();
  const minCtx = safeNonNegative(minContext, 0);

  const baselineCost = benchmarkModel
    ? computeMonthlyLlmCost(benchmarkModel, workload).totalMonthlyUsd
    : 0;

  const pricedRows = [];
  for (const model of models || []) {
    if (!includeFree && model.isFree) continue;
    if (!includeBatch && model.isBatchVariant) continue;
    if ((model.contextLength || 0) < minCtx) continue;
    if (provider !== "all" && model.provider !== provider) continue;
    if (needle) {
      const hay = `${model.id} ${model.name} ${model.provider}`.toLowerCase();
      if (!hay.includes(needle)) continue;
    }

    const cost = computeMonthlyLlmCost(model, workload);
    const monthlySavingsUsd = benchmarkModel ? baselineCost - cost.totalMonthlyUsd : 0;
    const annualSavingsUsd = monthlySavingsUsd * 12;
    const savingsPct =
      benchmarkModel && baselineCost > 0 ? (monthlySavingsUsd / baselineCost) * 100 : 0;

    pricedRows.push({
      ...model,
      ...cost,
      baselineMonthlyUsd: baselineCost,
      monthlySavingsUsd,
      annualSavingsUsd,
      savingsPct,
    });
  }

  pricedRows.sort((a, b) => {
    switch (sortBy) {
      case "inputPrice":
        return a.inputPer1M - b.inputPer1M || a.totalMonthlyUsd - b.totalMonthlyUsd || a.id.localeCompare(b.id);
      case "outputPrice":
        return a.outputPer1M - b.outputPer1M || a.totalMonthlyUsd - b.totalMonthlyUsd || a.id.localeCompare(b.id);
      case "contextLength":
        return b.contextLength - a.contextLength || a.totalMonthlyUsd - b.totalMonthlyUsd || a.id.localeCompare(b.id);
      case "savings":
        return b.annualSavingsUsd - a.annualSavingsUsd || b.contextLength - a.contextLength || a.id.localeCompare(b.id);
      case "monthlyCost":
      default:
        return a.totalMonthlyUsd - b.totalMonthlyUsd || b.contextLength - a.contextLength || a.id.localeCompare(b.id);
    }
  });

  return {
    baselineMonthlyUsd: baselineCost,
    totalMatched: pricedRows.length,
    rows: limit > 0 ? pricedRows.slice(0, limit) : pricedRows,
  };
}

/**
 * Filter and rank GPU cloud offers across RunPod and Vast.ai.
 *
 * @param {Array<object>} offers
 * @param {object} filters
 */
export function rankGpuOffers(offers, filters = {}) {
  const {
    gpuFamily = "all",
    source = "all",
    minVramGb = 0,
    search = "",
    sortBy = "dollarPerVramGbHr",
  } = filters;

  const minVram = safeNonNegative(minVramGb, 0);
  const needle = String(search || "").trim().toLowerCase();
  const targetFamily = String(gpuFamily || "all").toUpperCase();

  const filtered = [];
  for (const offer of offers || []) {
    if (source !== "all" && offer.source !== source) continue;
    if ((offer.totalVramGb || 0) < minVram) continue;
    if (targetFamily !== "ALL") {
      const famHay = `${offer.gpuFamily || ""} ${offer.gpuModel || ""} ${offer.gpuFullName || ""}`.toUpperCase();
      if (!famHay.includes(targetFamily)) continue;
    }
    if (needle) {
      const hay = `${offer.gpuFullName} ${offer.gpuModel} ${offer.region} ${offer.source}`.toLowerCase();
      if (!hay.includes(needle)) continue;
    }

    const monthly24x7Usd = offer.hourlyUsd * 730;
    filtered.push({
      ...offer,
      monthly24x7Usd,
    });
  }

  filtered.sort((a, b) => {
    switch (sortBy) {
      case "hourlyUsd":
        return a.hourlyUsd - b.hourlyUsd || b.totalVramGb - a.totalVramGb || a.id.localeCompare(b.id);
      case "totalVramGb":
        return b.totalVramGb - a.totalVramGb || a.hourlyUsd - b.hourlyUsd || a.id.localeCompare(b.id);
      case "dollarPerVramGbHr":
      default:
        return a.dollarPerVramGbHr - b.dollarPerVramGbHr || a.hourlyUsd - b.hourlyUsd || a.id.localeCompare(b.id);
    }
  });

  return filtered;
}

/**
 * Simulate dedicated vLLM GPU self-hosting economics vs closed API billing.
 *
 * @param {object} params
 */
export function computeGpuBreakEven(params) {
  const gpuHourlyUsd = safeNonNegative(params?.gpuHourlyUsd, 1.99);
  const gpuCount = Math.max(1, Math.floor(safeNonNegative(params?.gpuCount, 1) || 1));
  const hoursPerMonth = clamp(safeNonNegative(params?.hoursPerMonth, 730), 1, 744);
  const opsOverheadMonthlyUsd = safeNonNegative(params?.opsOverheadMonthlyUsd, 0);
  const sustainedTokensPerSec = safeNonNegative(params?.sustainedTokensPerSec, 1500);
  const utilizationPct = clamp(safeNonNegative(params?.utilizationPct, 35), 1, 100);
  const inputOutputRatio = safeNonNegative(params?.inputOutputRatio, 3);
  const apiInputPer1M = safeNonNegative(params?.apiInputPer1M, 2.5);
  const apiOutputPer1M = safeNonNegative(params?.apiOutputPer1M, 10.0);
  const monthlyTokensMillions = safeNonNegative(params?.monthlyTokensMillions, 250);

  const singleNodeFixedMonthlyUsd = gpuHourlyUsd * gpuCount * hoursPerMonth + opsOverheadMonthlyUsd;

  const denom = inputOutputRatio + 1;
  const inputShare = denom > 0 ? inputOutputRatio / denom : 0.75;
  const outputShare = denom > 0 ? 1 / denom : 0.25;
  const blendedApiPer1M = inputShare * apiInputPer1M + outputShare * apiOutputPer1M;

  const maxCapacityTokensMillions =
    (sustainedTokensPerSec * (utilizationPct / 100) * hoursPerMonth * 3600) / 1_000_000;

  const requiredNodes =
    maxCapacityTokensMillions > 0 && monthlyTokensMillions > 0
      ? Math.max(1, Math.ceil(monthlyTokensMillions / maxCapacityTokensMillions))
      : 1;

  const selfHostMonthlyAtWorkloadUsd = singleNodeFixedMonthlyUsd * requiredNodes;
  const apiMonthlyAtWorkloadUsd = monthlyTokensMillions * blendedApiPer1M;
  const monthlyNetSavingsUsd = apiMonthlyAtWorkloadUsd - selfHostMonthlyAtWorkloadUsd;

  const breakEvenTokensMillions =
    blendedApiPer1M > 0 ? singleNodeFixedMonthlyUsd / blendedApiPer1M : Infinity;

  const capacityUsedPct =
    maxCapacityTokensMillions > 0
      ? (monthlyTokensMillions / (maxCapacityTokensMillions * requiredNodes)) * 100
      : 0;

  const selfHostEffectivePer1M =
    monthlyTokensMillions > 0 ? selfHostMonthlyAtWorkloadUsd / monthlyTokensMillions : Infinity;

  // Build 11 curve points spanning 0 -> max(2x break-even, 1.4x workload) for clean SVG chart
  const maxChartVolume = Math.max(
    Number.isFinite(breakEvenTokensMillions) ? breakEvenTokensMillions * 2 : 500,
    monthlyTokensMillions * 1.4,
    100
  );
  const chartPoints = [];
  for (let i = 0; i <= 10; i += 1) {
    const volM = (maxChartVolume * i) / 10;
    const nodesAtVol =
      maxCapacityTokensMillions > 0 && volM > 0
        ? Math.max(1, Math.ceil(volM / maxCapacityTokensMillions))
        : 1;
    chartPoints.push({
      tokensMillions: volM,
      apiCostUsd: volM * blendedApiPer1M,
      selfHostCostUsd: singleNodeFixedMonthlyUsd * nodesAtVol,
      nodes: nodesAtVol,
    });
  }

  return {
    singleNodeFixedMonthlyUsd,
    blendedApiPer1M,
    breakEvenTokensMillions,
    maxCapacityTokensMillions,
    requiredNodes,
    capacityUsedPct,
    selfHostMonthlyAtWorkloadUsd,
    apiMonthlyAtWorkloadUsd,
    monthlyNetSavingsUsd,
    annualNetSavingsUsd: monthlyNetSavingsUsd * 12,
    selfHostEffectivePer1M,
    selfHostWins: monthlyNetSavingsUsd > 0,
    chartPoints,
  };
}

/**
 * Convert tabular headers and rows to RFC 4180 CSV text.
 *
 * @param {Array<string>} headers
 * @param {Array<Array<string|number|boolean|null|undefined>>} rows
 */
export function exportRowsToCsv(headers, rows) {
  const escapeCell = (val) => {
    if (val === null || val === undefined) return "";
    const str = String(val);
    if (/[",\r\n]/.test(str)) {
      return `"${str.replaceAll('"', '""')}"`;
    }
    return str;
  };

  const lines = [
    (headers || []).map(escapeCell).join(","),
    ...(rows || []).map((row) => (row || []).map(escapeCell).join(",")),
  ];
  return lines.join("\n");
}
