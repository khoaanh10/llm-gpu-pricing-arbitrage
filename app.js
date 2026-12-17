import {
  rankModelsForWorkload,
  rankGpuOffers,
  computeGpuBreakEven,
  exportRowsToCsv,
} from "./src/calc.mjs";

const MAJOR_ORDER = [
  "openai",
  "anthropic",
  "google",
  "deepseek",
  "meta-llama",
  "meta",
  "qwen",
  "mistralai",
  "x-ai",
  "cohere",
];

const state = {
  llmData: null,
  gpuData: null,
  selectedGpuFamily: "all",
  lastLlmRows: [],
  lastGpuRows: [],
};

const fmtUsd = (val, decimals = 2) => {
  if (val === null || val === undefined || !Number.isFinite(val)) return "--";
  return new Intl.NumberFormat("en-US", {
    style: "currency",
    currency: "USD",
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  }).format(val);
};

const fmtCompact = (num) => {
  if (!Number.isFinite(num)) return "--";
  if (num >= 1_000_000_000) return `${(num / 1_000_000_000).toFixed(2)}B`;
  if (num >= 1_000_000) return `${(num / 1_000_000).toFixed(1)}M`;
  if (num >= 1_000) return `${Math.round(num / 1_000)}K`;
  return String(num);
};

const fmtRatePer1M = (val) => {
  if (val === null || val === undefined || !Number.isFinite(val)) return "--";
  if (val === 0) return "$0.00";
  if (val < 0.05) return `$${val.toFixed(4)}`;
  return `$${val.toFixed(3).replace(/0$/, "")}`;
};

const el = (id) => document.getElementById(id);

function escapeHtml(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function downloadCsv(filename, csvText) {
  const blob = new Blob([csvText], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

function switchTab(tabId) {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    const active = btn.dataset.tab === tabId;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", active ? "true" : "false");
  });
  document.querySelectorAll(".tab-panel").forEach((panel) => {
    panel.classList.toggle("active", panel.id === tabId);
  });
}

function initTabs() {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });
  document.querySelectorAll("[data-jump-tab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      switchTab(btn.dataset.jumpTab);
      el("calculator-workspace")?.scrollIntoView({ behavior: "smooth" });
    });
  });
}

function populateProviderDropdown(models) {
  const select = el("llmProvider");
  const counts = new Map();
  for (const m of models) {
    counts.set(m.provider, (counts.get(m.provider) || 0) + 1);
  }
  const sortedProviders = [...counts.keys()].sort((a, b) => {
    const ia = MAJOR_ORDER.indexOf(a);
    const ib = MAJOR_ORDER.indexOf(b);
    if (ia !== -1 && ib !== -1) return ia - ib;
    if (ia !== -1) return -1;
    if (ib !== -1) return 1;
    return a.localeCompare(b);
  });

  select.innerHTML = `<option value="all">All Providers (${models.length})</option>`;
  for (const p of sortedProviders) {
    const opt = document.createElement("option");
    opt.value = p;
    opt.textContent = `${p} (${counts.get(p)})`;
    select.appendChild(opt);
  }
}

function populateSimPresets() {
  const gpuPresetSelect = el("simGpuPreset");
  const offers = state.gpuData?.offers || [];
  const preferred = [];

  const findOffer = (fn) => offers.find(fn);
  const picks = [
    ["RunPod H100 PCIe (80GB)", findOffer((o) => o.source === "runpod" && o.gpuModel === "H100 PCIe")],
    ["RunPod H100 SXM (80GB)", findOffer((o) => o.source === "runpod" && o.gpuModel === "H100 SXM")],
    ["RunPod A100 80GB PCIe", findOffer((o) => o.source === "runpod" && o.gpuModel === "A100 PCIe")],
    ["RunPod L40S (48GB)", findOffer((o) => o.source === "runpod" && o.gpuModel === "L40S")],
    ["RunPod RTX 4090 (24GB)", findOffer((o) => o.source === "runpod" && o.gpuModel === "RTX 4090")],
    ["RunPod MI300X Secure (192GB)", findOffer((o) => o.source === "runpod" && o.gpuModel === "MI300X")],
    ["Cheapest Vast.ai RTX 4090", findOffer((o) => o.source === "vastai" && o.gpuFamily === "RTX 4090" && o.gpuCount === 1)],
    ["Cheapest Vast.ai RTX 5090", findOffer((o) => o.source === "vastai" && o.gpuFamily === "RTX 5090" && o.gpuCount === 1)],
  ];

  for (const [label, offer] of picks) {
    if (!offer) continue;
    const rate = offer.gpuModel === "MI300X" && offer.secureUsd ? offer.secureUsd : offer.hourlyUsd;
    preferred.push({ label, rate, count: offer.gpuCount || 1 });
  }

  gpuPresetSelect.innerHTML = `<option value="custom">Custom GPU Hourly Rate</option>`;
  preferred.forEach((p, idx) => {
    const opt = document.createElement("option");
    opt.value = `${p.rate}|${p.count}`;
    opt.textContent = `${p.label} — $${p.rate.toFixed(2)}/hr`;
    if (idx === 0) opt.selected = true;
    gpuPresetSelect.appendChild(opt);
  });

  if (preferred.length > 0) {
    el("simGpuHourly").value = preferred[0].rate.toFixed(2);
    el("simGpuCount").value = String(preferred[0].count);
  }

  const apiSelect = el("simApiPreset");
  const benchmarks = state.llmData?.summary?.benchmarks || {};
  const apiOptions = [
    ["OpenAI GPT-4o", benchmarks.gpt4o],
    ["Anthropic Claude Sonnet", benchmarks.claudeSonnet],
    ["DeepSeek V3.1", benchmarks.deepseek],
    ["Google Gemini Flash Lite", benchmarks.geminiFlash],
  ].filter(([, m]) => Boolean(m));

  apiSelect.innerHTML = `<option value="custom">Custom API Token Pricing</option>`;
  apiOptions.forEach(([label, m], idx) => {
    const opt = document.createElement("option");
    opt.value = `${m.inputPer1M}|${m.outputPer1M}`;
    opt.textContent = `${label} ($${m.inputPer1M} in / $${m.outputPer1M} out per 1M)`;
    if (idx === 0) opt.selected = true;
    apiSelect.appendChild(opt);
  });

  if (apiOptions.length > 0) {
    const first = apiOptions[0][1];
    el("simApiInput").value = String(first.inputPer1M);
    el("simApiOutput").value = String(first.outputPer1M);
  }
}

function updateTicker() {
  const llmSummary = state.llmData?.summary;
  const gpuSummary = state.gpuData?.summary;
  if (llmSummary) {
    el("tickLlmCount").textContent = String(llmSummary.totalModels);
    el("tickProviders").textContent = `${llmSummary.providerCount} providers · ${llmSummary.freeModels} free`;
    el("tickCheapestLlm").textContent = fmtRatePer1M(llmSummary.cheapestPaidBlendedPer1M) + "/1M";
    el("tickCheapestLlmName").textContent = llmSummary.cheapestPaidName || llmSummary.cheapestPaidId || "--";
    el("syncText").textContent = `Synced ${state.llmData.updatedAtUtc.replace("T", " ").replace("Z", " UTC")}`;
  }
  if (gpuSummary) {
    el("tickGpuCount").textContent = String(gpuSummary.totalOffers);
    el("tickGpuSplit").textContent = `${state.gpuData.runpodCount} RunPod · ${state.gpuData.vastaiCount} Vast.ai`;
    el("tickBestVram").textContent = `$${Number(gpuSummary.cheapestDollarPerVramGbHr).toFixed(4)}`;
    el("tickBestVramName").textContent = gpuSummary.cheapestOfferName || "--";
    const h100 = gpuSummary.medianH100HourlyPerGpu ? `$${gpuSummary.medianH100HourlyPerGpu.toFixed(2)}` : "--";
    const rtx = gpuSummary.medianRtx4090HourlyPerGpu ? `$${gpuSummary.medianRtx4090HourlyPerGpu.toFixed(2)}` : "--";
    el("tickMedians").textContent = `${h100} / ${rtx}`;
  }
}

function renderLlmTab() {
  if (!state.llmData) return;
  const requests = Number(el("llmRequests").value) || 0;
  const avgIn = Number(el("llmInputTokens").value) || 0;
  const avgOut = Number(el("llmOutputTokens").value) || 0;
  const cachePct = Number(el("llmCacheRatio").value) || 0;
  el("llmCacheRatioLabel").textContent = `${cachePct}%`;

  const minContext = Number(el("llmMinContext").value) || 0;
  const provider = el("llmProvider").value;
  const baselineKey = el("llmBaseline").value;
  const sortBy = el("llmSort").value;
  const search = el("llmSearch").value;
  const includeFree = el("llmIncludeFree").checked;
  const includeBatch = el("llmIncludeBatch").checked;

  const benchmarks = state.llmData.summary?.benchmarks || {};
  const benchmarkModel = benchmarks[baselineKey] || benchmarks.gpt4o || state.llmData.models[0];

  const workload = {
    monthlyRequests: requests,
    avgInputTokens: avgIn,
    avgOutputTokens: avgOut,
    cacheHitRatio: cachePct / 100,
  };

  const result = rankModelsForWorkload(state.llmData.models, workload, {
    minContext,
    provider,
    search,
    includeFree,
    includeBatch,
    benchmarkModel,
    sortBy,
    limit: 200,
  });

  state.lastLlmRows = result.rows;
  el("llmMatchedCount").textContent = `${result.totalMatched} matched (showing top ${result.rows.length})`;

  el("kpiBaselineTitle").textContent = `Baseline (${benchmarkModel?.name?.split(":")[0] || "Benchmark"})`;
  el("kpiBaselineCost").textContent = fmtUsd(result.baselineMonthlyUsd);
  el("kpiBaselineMeta").textContent = `${benchmarkModel?.id || "--"}`;

  const bestPaid = result.rows.find((r) => !r.isFree) || result.rows[0];
  if (bestPaid) {
    el("kpiBestPaidCost").textContent = fmtUsd(bestPaid.totalMonthlyUsd);
    el("kpiBestPaidMeta").textContent = `${bestPaid.name} (${fmtRatePer1M(bestPaid.inputPer1M)} / ${fmtRatePer1M(bestPaid.outputPer1M)})`;
    const sign = bestPaid.annualSavingsUsd >= 0 ? "+" : "";
    el("kpiAnnualSavings").textContent = `${sign}${fmtUsd(bestPaid.annualSavingsUsd, 0)}/yr`;
    el("kpiSavingsPct").textContent = `${bestPaid.savingsPct.toFixed(1)}% cost reduction vs baseline`;
  } else {
    el("kpiBestPaidCost").textContent = "--";
    el("kpiBestPaidMeta").textContent = "No models match active filters";
    el("kpiAnnualSavings").textContent = "--";
    el("kpiSavingsPct").textContent = "Adjust filters";
  }

  const totalTokens = requests * (avgIn + avgOut);
  el("kpiVolumeTokens").textContent = `${fmtCompact(totalTokens)} tok`;
  el("kpiVolumeSplit").textContent = `${fmtCompact(requests * avgIn)} in + ${fmtCompact(requests * avgOut)} out`;

  const tbody = el("llmTableBody");
  if (result.rows.length === 0) {
    tbody.innerHTML = `<tr><td colspan="8" style="text-align:center; padding: 2rem; color: var(--text-secondary);">No models matched your current filters.</td></tr>`;
    return;
  }

  tbody.innerHTML = result.rows
    .map((row) => {
      const savClass = row.annualSavingsUsd >= 0 ? "savings-pos" : "savings-neg";
      const savPrefix = row.annualSavingsUsd >= 0 ? "+" : "";
      const cacheBadge =
        row.cacheReadPer1M !== null && row.cacheReadPer1M !== undefined
          ? `<span class="badge badge-cache">${fmtRatePer1M(row.cacheReadPer1M)}</span>`
          : `<span style="color: var(--text-muted);">--</span>`;
      const freeBadge = row.isFree ? `<span class="badge badge-free">FREE</span>` : "";

      return `
        <tr>
          <td>
            <div class="model-cell">
              <span class="model-name">${escapeHtml(row.name)} ${freeBadge}</span>
              <span class="model-id">${escapeHtml(row.id)}</span>
            </div>
          </td>
          <td><span class="badge badge-provider">${escapeHtml(row.provider)}</span></td>
          <td class="num">${fmtCompact(row.contextLength)}</td>
          <td class="num">${fmtRatePer1M(row.inputPer1M)}</td>
          <td class="num">${fmtRatePer1M(row.outputPer1M)}</td>
          <td class="num">${cacheBadge}</td>
          <td class="num"><strong>${fmtUsd(row.totalMonthlyUsd)}</strong></td>
          <td class="num ${savClass}">${savPrefix}${fmtUsd(row.annualSavingsUsd, 0)} (${row.savingsPct.toFixed(1)}%)</td>
        </tr>
      `;
    })
    .join("");
}

function renderGpuTab() {
  if (!state.gpuData) return;
  const source = el("gpuSource").value;
  const minVramGb = Number(el("gpuMinVram").value) || 0;
  const sortBy = el("gpuSort").value;
  const search = el("gpuSearch").value;

  const rows = rankGpuOffers(state.gpuData.offers, {
    gpuFamily: state.selectedGpuFamily,
    source,
    minVramGb,
    search,
    sortBy,
  });

  state.lastGpuRows = rows;
  el("kpiGpuCount").textContent = String(rows.length);

  if (rows.length > 0) {
    const bestEff = [...rows].sort((a, b) => a.dollarPerVramGbHr - b.dollarPerVramGbHr)[0];
    el("kpiGpuBestEff").textContent = `$${bestEff.dollarPerVramGbHr.toFixed(4)}/GB·hr`;
    el("kpiGpuBestEffMeta").textContent = `${bestEff.source.toUpperCase()} ${bestEff.gpuFullName} (${bestEff.totalVramGb} GB)`;
  } else {
    el("kpiGpuBestEff").textContent = "--";
    el("kpiGpuBestEffMeta").textContent = "No matching offers";
  }

  const rpMin = rows.filter((r) => r.source === "runpod").sort((a, b) => a.hourlyUsd - b.hourlyUsd)[0];
  if (rpMin) {
    el("kpiGpuRunpodMin").textContent = `$${rpMin.hourlyUsd.toFixed(2)}/hr`;
    el("kpiGpuRunpodMeta").textContent = `${rpMin.gpuFullName} (${rpMin.totalVramGb} GB)`;
  } else {
    el("kpiGpuRunpodMin").textContent = "--";
    el("kpiGpuRunpodMeta").textContent = "No RunPod matches";
  }

  const vastMin = rows.filter((r) => r.source === "vastai").sort((a, b) => a.hourlyUsd - b.hourlyUsd)[0];
  if (vastMin) {
    el("kpiGpuVastMin").textContent = `$${vastMin.hourlyUsd.toFixed(2)}/hr`;
    el("kpiGpuVastMeta").textContent = `${vastMin.gpuFullName} (${vastMin.totalVramGb} GB · ${vastMin.region})`;
  } else {
    el("kpiGpuVastMin").textContent = "--";
    el("kpiGpuVastMeta").textContent = "No Vast.ai matches";
  }

  const tbody = el("gpuTableBody");
  if (rows.length === 0) {
    tbody.innerHTML = `<tr><td colspan="9" style="text-align:center; padding: 2rem; color: var(--text-secondary);">No GPU offers match your current filters.</td></tr>`;
    return;
  }

  tbody.innerHTML = rows
    .map((o) => {
      const srcBadge =
        o.source === "runpod"
          ? `<span class="badge badge-runpod">RunPod</span>`
          : `<span class="badge badge-vastai">Vast.ai</span>`;

      let tierDetail = o.priceTier;
      if (o.source === "runpod") {
        const parts = [];
        if (o.communityUsd) parts.push(`Comm $${o.communityUsd.toFixed(2)}`);
        if (o.secureUsd) parts.push(`Sec $${o.secureUsd.toFixed(2)}`);
        tierDetail = parts.join(" · ") || o.priceTier;
      } else {
        tierDetail = `Spot $${o.hourlyUsd.toFixed(3)}`;
      }

      const telemetry =
        o.source === "vastai"
          ? `${escapeHtml(o.region)}${o.reliability ? ` · ${(o.reliability * 100).toFixed(1)}% rel` : ""}${o.dlperf ? ` · ${o.dlperf} DLPerf` : ""}`
          : escapeHtml(o.region);

      return `
        <tr>
          <td>${srcBadge}</td>
          <td>
            <div class="model-cell" style="min-width: 170px;">
              <span class="model-name">${escapeHtml(o.gpuFullName)}</span>
              <span class="model-id">${escapeHtml(o.gpuFamily)}</span>
            </div>
          </td>
          <td class="num">${o.gpuCount}x</td>
          <td class="num">${o.totalVramGb.toFixed(1)} GB</td>
          <td class="num"><strong>$${o.hourlyUsd.toFixed(3)}</strong></td>
          <td style="font-family: var(--font-mono); font-size: 0.78rem; color: var(--text-secondary);">${escapeHtml(tierDetail)}</td>
          <td class="num" style="color: var(--accent-emerald);">$${o.dollarPerVramGbHr.toFixed(4)}</td>
          <td class="num">${fmtUsd(o.monthly24x7Usd, 0)}</td>
          <td style="font-size: 0.8rem; color: var(--text-secondary);">${telemetry}</td>
        </tr>
      `;
    })
    .join("");
}

function renderBreakEvenChart(sim, currentWorkloadM) {
  const svg = el("simChartSvg");
  const pts = sim.chartPoints || [];
  if (!pts.length) {
    svg.innerHTML = "";
    return;
  }

  const w = 640;
  const h = 270;
  const padL = 62;
  const padR = 24;
  const padT = 20;
  const padB = 38;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  const maxX = Math.max(...pts.map((p) => p.tokensMillions), 1);
  const maxY = Math.max(
    ...pts.map((p) => Math.max(p.apiCostUsd, p.selfHostCostUsd)),
    100
  );

  const sx = (x) => padL + (x / maxX) * plotW;
  const sy = (y) => padT + plotH - (y / maxY) * plotH;

  const apiLine = pts.map((p) => `${sx(p.tokensMillions).toFixed(1)},${sy(p.apiCostUsd).toFixed(1)}`).join(" ");
  const selfLine = pts.map((p) => `${sx(p.tokensMillions).toFixed(1)},${sy(p.selfHostCostUsd).toFixed(1)}`).join(" ");

  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((t) => {
    const val = maxY * t;
    const y = sy(val);
    return `
      <line x1="${padL}" y1="${y.toFixed(1)}" x2="${w - padR}" y2="${y.toFixed(1)}" stroke="rgba(148,163,184,0.12)" stroke-dasharray="3 4" />
      <text x="${padL - 8}" y="${(y + 4).toFixed(1)}" fill="#64748b" font-size="10" font-family="JetBrains Mono, monospace" text-anchor="end">$${fmtCompact(Math.round(val))}</text>
    `;
  });

  const xTicks = [0, 0.25, 0.5, 0.75, 1].map((t) => {
    const val = maxX * t;
    const x = sx(val);
    return `
      <text x="${x.toFixed(1)}" y="${h - 12}" fill="#64748b" font-size="10" font-family="JetBrains Mono, monospace" text-anchor="middle">${Math.round(val)}M</text>
    `;
  });

  let breakEvenMarker = "";
  if (Number.isFinite(sim.breakEvenTokensMillions) && sim.breakEvenTokensMillions <= maxX) {
    const bx = sx(sim.breakEvenTokensMillions);
    const by = sy(sim.singleNodeFixedMonthlyUsd);
    breakEvenMarker = `
      <line x1="${bx.toFixed(1)}" y1="${padT}" x2="${bx.toFixed(1)}" y2="${padT + plotH}" stroke="#fbbf24" stroke-dasharray="4 4" stroke-width="1.2" />
      <circle cx="${bx.toFixed(1)}" cy="${by.toFixed(1)}" r="4.5" fill="#fbbf24" />
      <text x="${Math.min(bx + 6, w - 135).toFixed(1)}" y="${Math.max(by - 8, padT + 14).toFixed(1)}" fill="#fbbf24" font-size="10" font-family="JetBrains Mono, monospace">Break-even: ${Math.round(sim.breakEvenTokensMillions)}M</text>
    `;
  }

  const curX = sx(Math.min(currentWorkloadM, maxX));
  const curMarker = `
    <line x1="${curX.toFixed(1)}" y1="${padT}" x2="${curX.toFixed(1)}" y2="${padT + plotH}" stroke="rgba(241,245,249,0.35)" stroke-width="1" />
    <circle cx="${curX.toFixed(1)}" cy="${sy(sim.apiMonthlyAtWorkloadUsd).toFixed(1)}" r="4" fill="#38bdf8" />
    <circle cx="${curX.toFixed(1)}" cy="${sy(sim.selfHostMonthlyAtWorkloadUsd).toFixed(1)}" r="4" fill="#34d399" />
  `;

  svg.innerHTML = `
    ${yTicks.join("")}
    ${xTicks.join("")}
    <polyline fill="none" stroke="#38bdf8" stroke-width="2.4" points="${apiLine}" />
    <polyline fill="none" stroke="#34d399" stroke-width="2.4" points="${selfLine}" />
    ${breakEvenMarker}
    ${curMarker}
    <g font-family="Inter, sans-serif" font-size="11">
      <rect x="${padL + 8}" y="${padT + 4}" width="10" height="3" fill="#38bdf8" />
      <text x="${padL + 24}" y="${padT + 9}" fill="#cbd5e1">Closed API Monthly Cost</text>
      <rect x="${padL + 175}" y="${padT + 4}" width="10" height="3" fill="#34d399" />
      <text x="${padL + 191}" y="${padT + 9}" fill="#cbd5e1">Self-Host vLLM Cost</text>
    </g>
  `;
}

function renderBreakEvenTab() {
  const utilPct = Number(el("simUtilization").value) || 35;
  el("simUtilLabel").textContent = `${utilPct}%`;

  const workloadM = Number(el("simWorkloadM").value) || 0;
  const sim = computeGpuBreakEven({
    gpuHourlyUsd: Number(el("simGpuHourly").value),
    gpuCount: Number(el("simGpuCount").value),
    hoursPerMonth: Number(el("simHoursMonth").value),
    opsOverheadMonthlyUsd: Number(el("simOpsOverhead").value),
    sustainedTokensPerSec: Number(el("simThroughput").value),
    utilizationPct: utilPct,
    inputOutputRatio: Number(el("simIoRatio").value),
    apiInputPer1M: Number(el("simApiInput").value),
    apiOutputPer1M: Number(el("simApiOutput").value),
    monthlyTokensMillions: workloadM,
  });

  el("simBreakEvenVol").textContent = Number.isFinite(sim.breakEvenTokensMillions)
    ? `${sim.breakEvenTokensMillions.toFixed(1)}M tok`
    : "Never (API Free)";
  el("simBreakEvenMeta").textContent = `Fixed node floor: ${fmtUsd(sim.singleNodeFixedMonthlyUsd)}/mo`;

  const verdictCard = el("simVerdictCard");
  verdictCard.classList.toggle("highlight", sim.selfHostWins);
  const deltaPrefix = sim.monthlyNetSavingsUsd >= 0 ? "+" : "";
  el("simNetDelta").textContent = `${deltaPrefix}${fmtUsd(sim.monthlyNetSavingsUsd, 0)}/mo`;
  el("simNetDelta").style.color = sim.selfHostWins ? "var(--accent-emerald)" : "var(--accent-rose)";
  el("simVerdictMeta").textContent = sim.selfHostWins
    ? `Self-hosting saves ${fmtUsd(sim.annualNetSavingsUsd, 0)}/yr vs API`
    : `API is cheaper by ${fmtUsd(Math.abs(sim.monthlyNetSavingsUsd), 0)}/mo at this volume`;

  el("simApiMonthly").textContent = fmtUsd(sim.apiMonthlyAtWorkloadUsd, 0);
  el("simApiBlended").textContent = `Blended API rate: $${sim.blendedApiPer1M.toFixed(3)}/1M`;

  el("simSelfMonthly").textContent = fmtUsd(sim.selfHostMonthlyAtWorkloadUsd, 0);
  el("simNodesMeta").textContent = `${sim.requiredNodes} node(s) · ${sim.capacityUsedPct.toFixed(0)}% capacity used`;

  renderBreakEvenChart(sim, workloadM);
}

function wireEvents() {
  const llmInputs = [
    "llmRequests",
    "llmInputTokens",
    "llmOutputTokens",
    "llmCacheRatio",
    "llmMinContext",
    "llmProvider",
    "llmBaseline",
    "llmSort",
    "llmSearch",
    "llmIncludeFree",
    "llmIncludeBatch",
  ];
  llmInputs.forEach((id) => {
    const node = el(id);
    if (!node) return;
    node.addEventListener("input", renderLlmTab);
    node.addEventListener("change", renderLlmTab);
  });

  el("exportLlmCsvBtn").addEventListener("click", () => {
    const headers = [
      "Model ID",
      "Name",
      "Provider",
      "Context Length",
      "Input $/1M",
      "Output $/1M",
      "Cache Read $/1M",
      "Monthly Spend USD",
      "Annual Savings USD",
      "Savings %",
    ];
    const rows = state.lastLlmRows.map((r) => [
      r.id,
      r.name,
      r.provider,
      r.contextLength,
      r.inputPer1M,
      r.outputPer1M,
      r.cacheReadPer1M ?? "",
      r.totalMonthlyUsd.toFixed(2),
      r.annualSavingsUsd.toFixed(2),
      r.savingsPct.toFixed(2),
    ]);
    downloadCsv("llm-token-arbitrage.csv", exportRowsToCsv(headers, rows));
  });

  document.querySelectorAll("#gpuFamilyChips .chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      document.querySelectorAll("#gpuFamilyChips .chip").forEach((c) => c.classList.remove("active"));
      chip.classList.add("active");
      state.selectedGpuFamily = chip.dataset.gpu;
      renderGpuTab();
    });
  });

  ["gpuSource", "gpuMinVram", "gpuSort", "gpuSearch"].forEach((id) => {
    const node = el(id);
    if (!node) return;
    node.addEventListener("input", renderGpuTab);
    node.addEventListener("change", renderGpuTab);
  });

  el("exportGpuCsvBtn").addEventListener("click", () => {
    const headers = [
      "Offer ID",
      "Source",
      "GPU Model",
      "GPU Count",
      "Total VRAM GB",
      "Hourly USD",
      "Community USD",
      "Secure USD",
      "$/VRAM-GB/hr",
      "24x7 Monthly USD",
      "Region",
    ];
    const rows = state.lastGpuRows.map((o) => [
      o.id,
      o.source,
      o.gpuFullName,
      o.gpuCount,
      o.totalVramGb,
      o.hourlyUsd,
      o.communityUsd ?? "",
      o.secureUsd ?? "",
      o.dollarPerVramGbHr,
      o.monthly24x7Usd.toFixed(2),
      o.region,
    ]);
    downloadCsv("gpu-arbitrage-offers.csv", exportRowsToCsv(headers, rows));
  });

  el("simGpuPreset").addEventListener("change", (e) => {
    if (e.target.value === "custom") return;
    const [rate, count] = e.target.value.split("|");
    el("simGpuHourly").value = rate;
    el("simGpuCount").value = count;
    renderBreakEvenTab();
  });

  el("simApiPreset").addEventListener("change", (e) => {
    if (e.target.value === "custom") return;
    const [inRate, outRate] = e.target.value.split("|");
    el("simApiInput").value = inRate;
    el("simApiOutput").value = outRate;
    renderBreakEvenTab();
  });

  [
    "simGpuHourly",
    "simGpuCount",
    "simHoursMonth",
    "simOpsOverhead",
    "simThroughput",
    "simUtilization",
    "simApiInput",
    "simApiOutput",
    "simIoRatio",
    "simWorkloadM",
  ].forEach((id) => {
    const node = el(id);
    if (!node) return;
    node.addEventListener("input", renderBreakEvenTab);
    node.addEventListener("change", renderBreakEvenTab);
  });
}

async function boot() {
  initTabs();
  wireEvents();

  try {
    const [llmResp, gpuResp] = await Promise.all([
      fetch("./data/llm_pricing.json"),
      fetch("./data/gpu_pricing.json"),
    ]);
    if (!llmResp.ok || !gpuResp.ok) {
      throw new Error(`HTTP ${llmResp.status} / ${gpuResp.status}`);
    }
    state.llmData = await llmResp.json();
    state.gpuData = await gpuResp.json();

    populateProviderDropdown(state.llmData.models || []);
    populateSimPresets();
    updateTicker();
    renderLlmTab();
    renderGpuTab();
    renderBreakEvenTab();
  } catch (err) {
    el("syncText").textContent = "Feed unavailable";
    el("llmTableBody").innerHTML = `<tr><td colspan="8" style="color: var(--accent-rose); padding: 1.5rem;">Failed loading pricing feeds: ${escapeHtml(err.message)}</td></tr>`;
  }
}

boot();
