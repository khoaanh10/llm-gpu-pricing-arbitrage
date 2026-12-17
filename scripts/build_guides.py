"""Build 15 data-driven programmatic SEO FinOps guides, update index.html guide grid, sitemap.xml, and robots.txt."""

from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
GUIDES_DIR = ROOT_DIR / "guides"
BASE_URL = "https://khoaanh10.github.io/llm-gpu-pricing-arbitrage"


def _fmt_usd(val: float | None, decimals: int = 2) -> str:
    if val is None:
        return "--"
    return f"${val:,.{decimals}f}"


def _fmt_rate(val: float | None) -> str:
    if val is None:
        return "--"
    if val == 0:
        return "$0.00"
    if val < 0.05:
        return f"${val:.4f}"
    text = f"{val:.3f}"
    if text.endswith("0"):
        return f"${val:.2f}"
    return f"${text}"


def _fmt_ctx(ctx: int) -> str:
    if ctx >= 1_000_000:
        return f"{ctx / 1_000_000:.2f}".rstrip("0").rstrip(".") + "M"
    if ctx >= 1_000:
        return f"{round(ctx / 1000)}K"
    return str(ctx)


def _monthly_cost(model: dict[str, Any], reqs: int, in_tok: int, out_tok: int, cache_hit: float = 0.0) -> float:
    total_in = reqs * in_tok
    total_out = reqs * out_tok
    cached_in = total_in * cache_hit
    uncached_in = total_in - cached_in
    cache_rate = model["cacheReadPer1M"] if model.get("cacheReadPer1M") is not None else model["inputPer1M"]
    return (uncached_in / 1e6) * model["inputPer1M"] + (cached_in / 1e6) * cache_rate + (total_out / 1e6) * model["outputPer1M"]


def _pick_model(models: list[dict[str, Any]], substrings: list[str], *, allow_batch: bool = False) -> dict[str, Any]:
    for sub in substrings:
        for m in models:
            if not allow_batch and m.get("isBatchVariant"):
                continue
            if sub == m["id"]:
                return m
    for sub in substrings:
        for m in models:
            if not allow_batch and m.get("isBatchVariant"):
                continue
            if sub in m["id"] and not m.get("isFree"):
                return m
    return models[0]


def _pick_gpu(offers: list[dict[str, Any]], source: str | None, family: str) -> dict[str, Any]:
    for o in offers:
        if source and o["source"] != source:
            continue
        if o["gpuFamily"].upper() == family.upper() or family.upper() in o["gpuFullName"].upper():
            return o
    return offers[0]


def _render_model_table(models: list[dict[str, Any]], reqs: int = 1_000_000, in_tok: int = 2000, out_tok: int = 500, cache_hit: float = 0.0) -> str:
    rows_html = []
    for m in models:
        monthly = _monthly_cost(m, reqs, in_tok, out_tok, cache_hit)
        cache_str = _fmt_rate(m.get("cacheReadPer1M")) if m.get("cacheReadPer1M") is not None else "N/A"
        rows_html.append(
            "<tr>"
            f"<td><strong>{html.escape(m['name'])}</strong><br><span class=\"model-id\">{html.escape(m['id'])}</span></td>"
            f"<td class=\"num\">{_fmt_ctx(m['contextLength'])}</td>"
            f"<td class=\"num\">{_fmt_rate(m['inputPer1M'])}</td>"
            f"<td class=\"num\">{_fmt_rate(m['outputPer1M'])}</td>"
            f"<td class=\"num\">{cache_str}</td>"
            f"<td class=\"num\"><strong>{_fmt_usd(monthly)}</strong></td>"
            "</tr>"
        )
    return (
        "<div class=\"table-wrap\"><table><thead><tr>"
        "<th>Model</th><th class=\"num\">Context</th><th class=\"num\">Input / 1M</th>"
        "<th class=\"num\">Output / 1M</th><th class=\"num\">Cache Read / 1M</th>"
        f"<th class=\"num\">Est. Monthly ({reqs // 1000}K reqs)</th>"
        "</tr></thead><tbody>"
        + "".join(rows_html)
        + "</tbody></table></div>"
    )


def _render_gpu_table(offers: list[dict[str, Any]]) -> str:
    rows_html = []
    for o in offers:
        monthly = o["hourlyUsd"] * 730.0
        rows_html.append(
            "<tr>"
            f"<td><span class=\"badge badge-{o['source']}\">{o['source'].upper()}</span></td>"
            f"<td><strong>{html.escape(o['gpuFullName'])}</strong></td>"
            f"<td class=\"num\">{o['totalVramGb']:.1f} GB</td>"
            f"<td class=\"num\">${o['hourlyUsd']:.3f}</td>"
            f"<td class=\"num\">${o['dollarPerVramGbHr']:.4f}</td>"
            f"<td class=\"num\">{_fmt_usd(monthly, 0)}</td>"
            f"<td>{html.escape(o['region'])}</td>"
            "</tr>"
        )
    return (
        "<div class=\"table-wrap\"><table><thead><tr>"
        "<th>Marketplace</th><th>GPU Configuration</th><th class=\"num\">VRAM</th>"
        "<th class=\"num\">Hourly $/hr</th><th class=\"num\">$/VRAM-GB/hr</th>"
        "<th class=\"num\">24/7 Monthly</th><th>Region</th>"
        "</tr></thead><tbody>"
        + "".join(rows_html)
        + "</tbody></table></div>"
    )


def build_guides_data(llm_payload: dict[str, Any], gpu_payload: dict[str, Any]) -> list[dict[str, Any]]:
    models = llm_payload["models"]
    offers = gpu_payload["offers"]
    updated_utc = llm_payload["updatedAtUtc"]

    gpt4o = _pick_model(models, ["openai/gpt-4o-2024-11-20", "openai/gpt-4o"])
    gpt4o_mini = _pick_model(models, ["openai/gpt-4o-mini"])
    gpt41_mini = _pick_model(models, ["openai/gpt-4.1-mini"])
    gpt41_nano = _pick_model(models, ["openai/gpt-4.1-nano"])
    claude_sonnet = _pick_model(models, ["anthropic/claude-sonnet-4.6", "anthropic/claude-sonnet-5.5", "anthropic/claude-3.5-sonnet"])
    claude_haiku = _pick_model(models, ["anthropic/claude-haiku-4.5", "anthropic/claude-haiku-5.5"])
    claude_opus = _pick_model(models, ["anthropic/claude-opus-4.6", "anthropic/claude-opus-4.7"])
    gemini_flash_lite = _pick_model(models, ["google/gemini-2.5-flash-lite"])
    gemini_pro = _pick_model(models, ["google/gemini-2.5-pro"])
    deepseek_v3 = _pick_model(models, ["deepseek/deepseek-chat-v3.1", "deepseek/deepseek-chat"])
    deepseek_r1 = _pick_model(models, ["deepseek/deepseek-r1-0528", "deepseek/deepseek-r1"])
    qwen_72b = _pick_model(models, ["qwen/qwen-2.5-72b-instruct", "qwen/qwen3"])
    qwen_flash = _pick_model(models, ["qwen/qwen3.7-flash", "qwen/qwen3.5-flash"])
    mistral_large = _pick_model(models, ["mistralai/mistral-large-2512", "mistralai/mistral-large"])
    mistral_small = _pick_model(models, ["mistralai/mistral-small-3.2-24b-instruct", "mistralai/mistral-small"])
    mistral_nemo = _pick_model(models, ["mistralai/mistral-nemo"])
    llama_70b = _pick_model(models, ["meta-llama/llama-3.3-70b-instruct", "meta-llama/llama-4-maverick"])
    llama_scout = _pick_model(models, ["meta-llama/llama-4-scout", "meta-llama/llama-3.1-8b-instruct"])

    batch_models = [m for m in models if m.get("isBatchVariant") and not m.get("isFree")][:6]
    rp_h100 = _pick_gpu(offers, "runpod", "H100")
    rp_a100 = _pick_gpu(offers, "runpod", "A100")
    rp_4090 = _pick_gpu(offers, "runpod", "RTX 4090")
    rp_l40s = _pick_gpu(offers, "runpod", "L40S")
    rp_mi300x = _pick_gpu(offers, "runpod", "MI300X")
    vast_4090 = _pick_gpu(offers, "vastai", "RTX 4090")
    vast_5090 = _pick_gpu(offers, "vastai", "RTX 5090")
    vast_h200 = _pick_gpu(offers, "vastai", "H200")

    ds_gpt_delta_pct = (
        (1.0 - _monthly_cost(deepseek_v3, 1_000_000, 2000, 500) / _monthly_cost(gpt4o, 1_000_000, 2000, 500)) * 100
        if _monthly_cost(gpt4o, 1_000_000, 2000, 500) > 0
        else 0.0
    )

    h100_mo = rp_h100["hourlyUsd"] * 730
    rtx4090_mo = rp_4090["hourlyUsd"] * 730
    sonnet_1m_cost = _monthly_cost(claude_sonnet, 500_000, 2500, 500)
    gemini_1m_cost = _monthly_cost(gemini_flash_lite, 500_000, 2500, 500)

    guides = [
        {
            "slug": "01-deepseek-vs-openai-cost-arbitrage.html",
            "category": "Token Arbitrage",
            "readTime": "7 min read",
            "teaser": f"{ds_gpt_delta_pct:.1f}% lower monthly COGS",
            "title": "DeepSeek vs OpenAI Cost Arbitrage: Live Token Margin Analysis",
            "description": f"Live FinOps comparison of {deepseek_v3['name']} (${deepseek_v3['inputPer1M']}/${deepseek_v3['outputPer1M']} per 1M) vs {gpt4o['name']} (${gpt4o['inputPer1M']}/${gpt4o['outputPer1M']} per 1M).",
            "sections": [
                (
                    "Live Unit Economics: DeepSeek vs OpenAI Flagships",
                    f"<p>On today's live OpenRouter feed (synced {updated_utc}), <strong>{html.escape(gpt4o['name'])}</strong> bills at <strong>{_fmt_rate(gpt4o['inputPer1M'])}/1M input</strong> and <strong>{_fmt_rate(gpt4o['outputPer1M'])}/1M output</strong>. By contrast, <strong>{html.escape(deepseek_v3['name'])}</strong> clears at <strong>{_fmt_rate(deepseek_v3['inputPer1M'])}/1M input</strong> and <strong>{_fmt_rate(deepseek_v3['outputPer1M'])}/1M output</strong>—a structural <strong>{ds_gpt_delta_pct:.1f}% unit cost reduction</strong> on mixed 4:1 workloads.</p>"
                    + _render_model_table([deepseek_v3, deepseek_r1, gpt41_nano, gpt4o_mini, gpt41_mini, gpt4o], 1_000_000, 2000, 500),
                ),
                (
                    "When Reasoning Overhead Shifts the Arbitrage Curve",
                    "<p>Cheap per-token list prices hide a subtle FinOps trap: reasoning models expand hidden chain-of-thought tokens billed at the <strong>output token rate</strong>. If a reasoning model emits 2,200 internal tokens to return a 300-token answer, effective output cost multiplies by 8.3x. Always benchmark <em>total billed tokens per resolved ticket</em> rather than raw $/1M sticker prices.</p>"
                    "<div class=\"formula-box\">Effective Cost / Request = (InputTokens * InputRate + (VisibleOut + ThinkingTokens) * OutputRate) / 1,000,000</div>",
                ),
                (
                    "Production Migration Blueprint",
                    "<ul><li><strong>Stage 1 (Shadow Evaluation):</strong> Replay 5,000 production prompts asynchronously against DeepSeek V3.1 and GPT-4.1 Mini; measure schema validity and JSON pass rate.</li><li><strong>Stage 2 (Confidence Gating):</strong> Route 80% of deterministic classification, summarization, and SQL drafting to DeepSeek while retaining GPT-4o / Claude Sonnet exclusively for high-ambiguity escalations.</li><li><strong>Stage 3 (Cache Alignment):</strong> Pin system prompts at the top of message arrays to capture provider cache-read pricing automatically.</li></ul>",
                ),
            ],
            "faqs": [
                ("How much cheaper is DeepSeek V3.1 than GPT-4o at 1M requests/month?", f"At 2,000 input and 500 output tokens per request (2B input + 500M output tokens/month), {gpt4o['name']} costs {_fmt_usd(_monthly_cost(gpt4o, 1_000_000, 2000, 500))}/mo while {deepseek_v3['name']} costs {_fmt_usd(_monthly_cost(deepseek_v3, 1_000_000, 2000, 500))}/mo—saving {ds_gpt_delta_pct:.1f}% before caching."),
                ("Does DeepSeek support prompt caching discounts?", f"Yes. Live OpenRouter telemetry reports cache read pricing at {_fmt_rate(deepseek_v3.get('cacheReadPer1M'))}/1M tokens for {deepseek_v3['name']} compared to {_fmt_rate(deepseek_v3['inputPer1M'])}/1M uncached."),
                ("When is OpenAI GPT-4.1 Nano or Mini better than DeepSeek?", "When strict ultra-low time-to-first-token (TTFT) SLAs in US-East regions or native OpenAI Structured Outputs strict-mode compliance outweigh raw unit cost differences."),
                ("Can I run DeepSeek and OpenAI behind one fallback key?", "Yes. Using OpenRouter or an internal LiteLLM proxy lets you declare DeepSeek as primary and fall back to GPT-4o automatically on 429/5xx bursts."),
            ],
        },
        {
            "slug": "02-claude-vs-gemini-long-context-pricing.html",
            "category": "Long Context FinOps",
            "readTime": "8 min read",
            "teaser": f"{_fmt_usd(sonnet_1m_cost)} vs {_fmt_usd(gemini_1m_cost)} / mo",
            "title": "Claude vs Gemini Long-Context Pricing: 128K to 1M Token Economics",
            "description": "Compare Anthropic Claude Sonnet & Haiku against Google Gemini 2.5 Pro & Flash Lite across 200K–1M context workloads and tiered pricing thresholds.",
            "sections": [
                (
                    "Long-Context Rate Cards Compared Live",
                    "<p>Long-context workflows—codebase indexing, 150-page diligence PDFs, and multi-turn agent transcripts—shift 90%+ of AI COGS onto <strong>input and cache-read tokens</strong>. Below is the live comparison at 500K monthly requests (2,500 input / 500 output):</p>"
                    + _render_model_table([gemini_flash_lite, gemini_pro, claude_haiku, claude_sonnet, claude_opus], 500_000, 2500, 500),
                ),
                (
                    "Watch Out for the 200K Prompt Cliff",
                    "<p>Several flagship models apply tiered surcharges once prompt length crosses 200,000 tokens (often doubling prompt rates and adding 50% to completion rates). Splitting monolithic 300K prompts into a 12K cached system preamble plus targeted 40K retrieval chunks avoids tier-jump penalties while improving retrieval precision.</p>"
                    "<div class=\"callout\"><strong>FinOps Rule of Thumb:</strong> If a prompt exceeds 120K tokens and repeats across >=3 user turns, Anthropic or Gemini context caching cuts input spend by up to 90%.</div>",
                ),
            ],
            "faqs": [
                ("Which model has the lowest 1M-context cost per token?", f"Among 1M-context commercial models in our live feed, {gemini_flash_lite['name']} prices at {_fmt_rate(gemini_flash_lite['inputPer1M'])}/1M input and {_fmt_rate(gemini_flash_lite['outputPer1M'])}/1M output."),
                ("How big is Claude Sonnet's cache read discount?", f"Live OpenRouter pricing shows {claude_sonnet['name']} cache reads at {_fmt_rate(claude_sonnet.get('cacheReadPer1M'))}/1M vs {_fmt_rate(claude_sonnet['inputPer1M'])}/1M uncached input—a huge lever for agentic coding loops."),
                ("Should I stuff entire repositories into 1M context instead of RAG?", "Only for low-frequency offline audits. At high query rates (>50K calls/month), selective RAG plus 32K prompts typically runs 6x–15x cheaper than brute-force 500K prompts."),
                ("Does Gemini 2.5 Pro charge extra above 200K tokens?", "Yes, OpenRouter pricing overrides show higher prompt and completion multipliers once prompts exceed 200,000 tokens."),
            ],
        },
        {
            "slug": "03-h100-vs-rtx4090-vllm-economics.html",
            "category": "GPU Infrastructure",
            "readTime": "8 min read",
            "teaser": f"${rp_h100['hourlyUsd']:.2f}/hr vs ${rp_4090['hourlyUsd']:.2f}/hr",
            "title": "NVIDIA H100 vs RTX 4090 vLLM Inference Economics",
            "description": "Compare HBM3 memory bandwidth, continuous batching throughput, and $/VRAM-GB/hr between H100, RTX 4090, L40S, and MI300X on live RunPod & Vast.ai data.",
            "sections": [
                (
                    "Live Cloud GPU Pricing Snapshot",
                    "<p>Choosing between datacenter HBM GPUs (H100, A100, MI300X) and prosumer GDDR6X cards (RTX 4090, RTX 5090) depends on whether your bottleneck is <strong>weight capacity (VRAM)</strong> or <strong>decode memory bandwidth (GB/s)</strong>.</p>"
                    + _render_gpu_table([rp_4090, vast_4090, vast_5090, rp_l40s, rp_a100, rp_h100, rp_mi300x]),
                ),
                (
                    "Memory Bandwidth Determines Decode Ceiling",
                    "<p>LLM token generation (decode) is strictly memory-bandwidth bound at low batch sizes. An RTX 4090 delivers ~1,008 GB/s across 24 GB VRAM—ideal for quantized 7B–14B models (AWQ/FP8) serving moderate concurrency. An H100 SXM delivers ~3,350 GB/s across 80 GB HBM3 plus native FP8 Tensor Cores, sustaining far higher concurrent batch sizes under vLLM PagedAttention without KV-cache thrashing.</p>"
                    "<div class=\"formula-box\">24/7 Monthly Hardware Floor: H100 (" + _fmt_usd(h100_mo, 0) + "/mo) vs RTX 4090 (" + _fmt_usd(rtx4090_mo, 0) + "/mo)</div>",
                ),
            ],
            "faqs": [
                ("Can a single RTX 4090 serve a 70B model in production?", "Not at acceptable context lengths. A 70B 4-bit quantized model needs ~40 GB just for weights before KV cache, requiring either 2x RTX 4090, an L40S (48 GB), or an A100/H100 (80 GB)."),
                ("When does H100 beat a cluster of RTX 4090s?", "Once model weights exceed 24 GB or concurrency exceeds 20–40 parallel requests, single-node NVLink/HBM3 on H100 eliminates tensor-parallel PCIe overhead and wins on cost per served token."),
                ("How do I compare heterogeneous GPUs fairly?", "Start with $/VRAM-GB/hr for memory capacity sizing, then divide hourly cost by measured vLLM output tokens/sec at your target p95 time-per-output-token (TPOT)."),
                ("Is AMD MI300X viable for vLLM?", "Yes—with 192 GB HBM3, a single MI300X hosts unquantized 70B models or dense KV caches without multi-GPU sharding complexity."),
            ],
        },
        {
            "slug": "04-prompt-caching-roi-guide.html",
            "category": "Cost Optimization",
            "readTime": "6 min read",
            "teaser": "Up to 90% input token savings",
            "title": "Prompt Caching ROI Guide: Structuring Prefixes for 50%–90% Input Savings",
            "description": "Exact math for prompt cache hit rates, TTL break-even thresholds, and prefix layout patterns across Anthropic, OpenAI, Google Gemini, and DeepSeek.",
            "sections": [
                (
                    "Live Cache-Read Discounts Across Major APIs",
                    "<p>When your application prepends a 4,000-token system prompt, tool schema, or RAG knowledge block to every user turn, repeating uncached prefixes wastes 40%–85% of input spend. Live provider cache-read rates:</p>"
                    + _render_model_table([m for m in [claude_sonnet, claude_haiku, gpt4o, gemini_flash_lite, deepseek_v3] if m.get("cacheReadPer1M") is not None], 1_000_000, 3000, 400, 0.7),
                ),
                (
                    "Cache Write Premium vs Hit-Rate Break-Even",
                    "<p>Some providers (like Anthropic) charge a 1.25x cache-write surcharge on the first cold miss before granting a 90% discount on subsequent reads within the 5-minute TTL. You come out ahead as soon as each cached prefix receives <strong>2 or more hits</strong> within its TTL window:</p>"
                    "<div class=\"formula-box\">Net Cache Savings = HitRequests * PrefixTokens * (UncachedRate - CacheReadRate) - MissRequests * PrefixTokens * WritePremium</div>",
                ),
            ],
            "faqs": [
                ("What is the #1 mistake that breaks LLM prompt caching?", "Injecting dynamic timestamps, request UUIDs, or user-specific metadata at the very top of the system prompt. Any changing byte near index 0 invalidates the entire downstream prefix hash."),
                ("How high does my cache hit rate need to be?", "For OpenAI/DeepSeek automatic caching (zero write premium), any hit rate >0% saves money immediately. For explicit write-premium caches (1.25x write, 0.1x read), >=25% hit ratio yields net positive ROI."),
                ("Should tool definitions go before or after RAG documents?", "Place static tool schemas and global instructions first, semi-static domain docs second, and volatile user queries last."),
                ("Can I model cache hit rates before deploying?", "Yes—drag the Prompt Cache Hit % slider in Tab 1 of our calculator to preview live savings across 400+ models."),
            ],
        },
        {
            "slug": "05-self-hosted-llama-vs-api-breakeven.html",
            "category": "Build vs Buy",
            "readTime": "9 min read",
            "teaser": "Exact M-token crossover math",
            "title": "Self-Hosted Llama vs Closed API Break-Even: Utilization & Concurrency Math",
            "description": "Learn why naive 100% GPU utilization assumptions fail and how to calculate the true monthly token crossover for self-hosted vLLM on RunPod or Vast.ai.",
            "sections": [
                (
                    "The Real Break-Even Equation (Including Idle Hours)",
                    "<p>Most teams calculate GPU break-even assuming 100% saturation around the clock. In real B2B SaaS products, traffic swings 4x–8x between peak business hours and overnight troughs, resulting in <strong>25%–40% average utilization</strong> unless you batch offline jobs overnight.</p>"
                    "<div class=\"formula-box\">Break-Even Monthly Tokens (M) = (GPU_Hourly * GPUs * Hours + OpsOverhead) / Blended_API_Rate_Per_1M</div>"
                    f"<p>Using live pricing for <strong>{html.escape(rp_h100['gpuFullName'])}</strong> (${rp_h100['hourlyUsd']:.2f}/hr, {_fmt_usd(h100_mo, 0)}/mo 24/7 + $150 ops = {_fmt_usd(h100_mo + 150, 0)}/mo) vs <strong>{html.escape(gpt4o['name'])}</strong> (3:1 blended ${_fmt_rate((3*gpt4o['inputPer1M']+gpt4o['outputPer1M'])/4)}/1M), break-even hits around <strong>{(h100_mo + 150) / ((3*gpt4o['inputPer1M']+gpt4o['outputPer1M'])/4):.0f}M tokens/month</strong>.</p>",
                ),
                (
                    "Comparing Self-Host Candidates vs Managed Open-Weight APIs",
                    "<p>Before provisioning dedicated GPUs for Llama or Qwen, benchmark against managed open-weight endpoints first:</p>"
                    + _render_model_table([llama_scout, llama_70b, qwen_72b, deepseek_v3], 1_000_000, 2000, 500),
                ),
            ],
            "faqs": [
                ("Why not self-host at 20M tokens/month?", "At 20M tokens/month against a $0.43/1M API model, API billing is only ~$8.60/month—far below a single $248–$1,450/month dedicated GPU rental plus engineering maintenance."),
                ("When does self-hosting Llama 3.3 70B beat managed APIs?", "Typically above 500M–1.5B monthly tokens, or immediately when data residency, VPC isolation, LoRA multi-tenant adapters, or uncapped rate limits are mandatory."),
                ("How do I fill overnight idle GPU capacity?", "Schedule asynchronous summarization, synthetic eval generation, and document re-indexing queues during off-peak UTC hours so effective utilization climbs from 30% to 75%+."),
                ("Can I simulate multi-node step scaling interactively?", "Use Tab 3 (Self-Host vs API Break-Even Simulator) on the main terminal to test node counts, utilization %, and API presets."),
            ],
        },
        {
            "slug": "06-runpod-vs-vastai-spot-gpu-guide.html",
            "category": "Cloud GPU Arbitrage",
            "readTime": "7 min read",
            "teaser": f"{gpu_payload['runpodCount']} RunPod vs {gpu_payload['vastaiCount']} Vast rigs",
            "title": "RunPod vs Vast.ai Spot GPU Arbitrage: Reliability, Ingress & Multi-GPU Pricing",
            "description": "Live inventory breakdown comparing RunPod Community/Secure Cloud against Vast.ai decentralized spot rigs across reliability, DLPerf, and $/VRAM-GB/hr.",
            "sections": [
                (
                    "Marketplace Architecture & Pricing Spread",
                    f"<p>Our live telemetry tracks <strong>{gpu_payload['runpodCount']} RunPod SKUs</strong> and <strong>{gpu_payload['vastaiCount']} Vast.ai spot listings</strong>. RunPod standardizes container templates and distinguishes Community Cloud (host-operated) from Secure Cloud (Tier-3/4 audited datacenters). Vast.ai operates an open auction marketplace exposing per-host reliability scores, network bandwidth, and DLPerf telemetry.</p>"
                    + _render_gpu_table([o for o in offers if o["gpuFamily"] in ("RTX 4090", "RTX 5090", "A100", "H100")][:10]),
                ),
                (
                    "Preemption Mitigation for Spot Inference",
                    "<ul><li><strong>Filter >= 98.5% Reliability:</strong> Avoid chasing the bottom 5% spot price if preemption drains active SSE streams.</li><li><strong>Cache Model Weights on Network Volumes or Fast Mirrors:</strong> Keeping HuggingFace safetensors pre-warmed shrinks replacement pod cold-start from 6 minutes to under 35 seconds.</li><li><strong>Dual-Cloud Health Router:</strong> Point a weighted load balancer at Vast.ai primary pods with an automatic serverless fallback on OpenRouter during instance churn.</li></ul>",
                ),
            ],
            "faqs": [
                ("Is Vast.ai always cheaper than RunPod?", "Usually on consumer/prosumer GPUs (RTX 4090, RTX 5090) and multi-GPU rigs, though RunPod Community Cloud often matches or beats spot prices on select datacenter SKUs."),
                ("What is $/VRAM-GB/hr and why track it?", "It normalizes hourly rent by total gigabytes of GPU memory—the primary constraint when sizing KV caches and quantized model weights."),
                ("Should production inference run on spot GPUs?", "Only behind stateless autoscaling replicas with fast health checks and an API fallback tier; never place single-instance stateful workloads on interruptible spot nodes."),
                ("How often does GPU pricing change on Vast.ai?", "Continuously via supply/demand auction dynamics, which is why our pipeline refreshes both Vast.ai and RunPod snapshots daily."),
            ],
        },
        {
            "slug": "07-rag-embedding-reranking-cost-optimization.html",
            "category": "RAG FinOps",
            "readTime": "7 min read",
            "teaser": "Cut RAG context bloat by 65%",
            "title": "RAG Embedding & Reranking Cost Optimization: Shrinking Generation COGS",
            "description": "How reranking and chunk compression cut downstream LLM generation costs by 60%+ while improving grounded answer accuracy.",
            "sections": [
                (
                    "Why Generation Dominates RAG Bills",
                    "<p>Engineering teams often obsess over embedding bills even though one-time vectorization typically accounts for under 3% of total RAG spend. The silent budget killer is stuffing <code>top_k = 20</code> noisy 800-token chunks (16,000 tokens!) into every user query at generation time.</p>"
                    + _render_model_table([gemini_flash_lite, gpt41_nano, deepseek_v3, gpt4o, claude_sonnet], 1_000_000, 8000, 400),
                ),
                (
                    "Three High-ROI RAG Compression Levers",
                    "<ol><li><strong>Two-Stage Reranking:</strong> Retrieve 30 candidates via fast hybrid BM25+dense search, rerank down to top 5 chunks—cutting generation prompt tokens by 75%.</li><li><strong>Semantic Deduplication:</strong> Merge overlapping sliding-window chunks before LLM assembly so the model never pays twice for duplicated paragraphs.</li><li><strong>Tiered Synthesis:</strong> Use ultra-cheap flash models for query rewriting and citation extraction, reserving frontier models only when multi-hop synthesis fails confidence checks.</li></ol>",
                ),
            ],
            "faqs": [
                ("How much does reducing top_k from 20 to 5 save?", "At 600 tokens per chunk, shrinking from 20 to 5 chunks removes 9,000 input tokens per query—cutting uncached input spend by ~75% instantly."),
                ("Does reranking add unacceptable latency?", "A lightweight cross-encoder or hosted reranker adds ~40–90ms, which is frequently recouped because the downstream LLM processes 4x fewer prefill tokens."),
                ("Should I embed with 3072 dimensions or 1024/512?", "Matryoshka truncation to 512 or 1024 dimensions halves vector RAM and HNSW search cost with minimal recall loss."),
                ("When should RAG chunks be cached?", "Popular FAQ/policy chunks shared across users should live in a deterministic static preamble block to trigger provider prompt caching."),
            ],
        },
        {
            "slug": "08-multi-model-routing-architecture.html",
            "category": "Architecture",
            "readTime": "8 min read",
            "teaser": "Cascade 75% traffic to sub-$0.30/1M",
            "title": "Multi-Model Routing Architecture: Semantic Cascades Without Quality Loss",
            "description": "Design deterministic task routers and semantic difficulty classifiers that shift 70%–85% of LLM traffic from $10+/1M flagships to sub-$0.50/1M models.",
            "sections": [
                (
                    "The Three-Tier AI Routing Matrix",
                    "<p>Sending 'classify this support ticket' and 'architect a distributed lock protocol' to the same frontier model guarantees terrible unit margins. Live blended pricing across a 3-tier router:</p>"
                    + _render_model_table([mistral_nemo, gemini_flash_lite, gpt41_nano, deepseek_v3, qwen_72b, claude_sonnet], 2_000_000, 1500, 350),
                ),
                (
                    "Escalation Triggers That Protect UX",
                    "<ul><li><strong>Structural Validation Failure:</strong> Retry on Tier 2/3 whenever Pydantic/JSON schema parsing or tool-call typing fails.</li><li><strong>Logprob / Self-Consistency Gate:</strong> Escalate low-confidence classifications or ambiguous multi-file code edits.</li><li><strong>Explicit Complexity Heuristics:</strong> Prompts >25K tokens with >=3 tool steps route straight to Tier 3 frontier models.</li></ul>",
                ),
            ],
            "faqs": [
                ("How much money does multi-model routing save in practice?", "Shifting 75% of easy/medium requests from Claude Sonnet or GPT-4o to Gemini Flash Lite or DeepSeek V3.1 routinely reduces blended AI spend by 65%–82%."),
                ("Does adding a classifier LLM slow down responses?", "Use deterministic heuristics (token length, endpoint type, tenant tier) or a <20ms local classifier rather than calling an external LLM router on every turn."),
                ("How do I maintain consistent tone across routed models?", "Standardize system instructions, enforce JSON output contracts, and run automated LLM-as-judge regression suites before promoting any cheaper tier."),
                ("What is the easiest way to start routing?", "Put all providers behind one unified OpenRouter or gateway endpoint so swapping model slugs is a single config change."),
            ],
        },
        {
            "slug": "09-coding-agent-token-budget-guide.html",
            "category": "Agent FinOps",
            "readTime": "7 min read",
            "teaser": "Control 20-turn tool-loop sprawl",
            "title": "Coding Agent Token Budget Guide: Preventing Runaway Multi-Turn Context Growth",
            "description": "Why autonomous coding agents experience quadratic O(N^2) token inflation across tool calls and how caching, diff truncation, and subagent delegation stop bill spikes.",
            "sections": [
                (
                    "The Quadratic O(N^2) Context Explosion",
                    "<p>When a coding agent runs 20 sequential file reads, grep searches, and test runs, each turn re-sends the cumulative conversation history. Without truncation or caching, a 20-turn session re-bills early file outputs 15+ times:</p>"
                    "<div class=\"formula-box\">Cumulative Input Tokens ~ N * SystemPrompt + (N * (N + 1) / 2) * AvgToolOutputTokens</div>"
                    + _render_model_table([deepseek_v3, qwen_flash, gemini_flash_lite, gpt41_mini, claude_sonnet], 200_000, 12000, 800, 0.75),
                ),
                (
                    "Four Essential Coding-Agent Cost Guardrails",
                    "<ul><li><strong>Hard Line-Range Reads:</strong> Never dump entire 3,000-line files; slice 150-line windows around grep matches.</li><li><strong>Subagent Summarization:</strong> Delegate noisy codebase exploration to a cheap fast model returning a 400-token structured brief to the frontier planner.</li><li><strong>Strict Per-Task Dollar Caps:</strong> Terminate or ask user confirmation when cumulative session spend crosses a configured ceiling.</li><li><strong>Cache Warmth Preservation:</strong> Keep tool definitions immutable mid-session so cache hit rates remain above 75%.</li></ul>",
                ),
            ],
            "faqs": [
                ("Why did one coding agent run cost $4 even on a $3/1M model?", "Thirty turns averaging 45,000 accumulated context tokens consumes 1.35M input tokens in a single task—highlighting why prompt caching and line-range slicing are critical."),
                ("Which models maximize coding agent ROI?", "Combining a frontier planner like Claude Sonnet (with 90% cache-read discount) and fast low-cost exploration/subagents like DeepSeek V3.1 or Gemini Flash Lite gives the best cost-to-success ratio."),
                ("Does truncating old tool outputs break prompt caching?", "Mutating earlier messages invalidates the prefix cache from the mutation point onward; prefer compacting only at clean phase boundaries."),
                ("How do I estimate coding agent COGS per seat?", "Multiply expected turns/task * avg cached context * cache-read rate + uncached delta tokens, then test in Tab 1 with Cache Hit % set to 70%–85%."),
            ],
        },
        {
            "slug": "10-batch-api-50-percent-discount-playbook.html",
            "category": "Async Workflows",
            "readTime": "6 min read",
            "teaser": f"{len(batch_models)}+ live :batch SKUs tracked",
            "title": "Batch API 50% Discount Playbook: Async Pipelines That Cut Bills in Half",
            "description": "Identify offline AI workloads eligible for 50% Batch API discounts across OpenAI, Anthropic, and Mistral using live batch pricing tiers.",
            "sections": [
                (
                    "Live Batch Pricing Tiers in Today's Market",
                    "<p>Asynchronous Batch APIs trade 24-hour SLA completion windows for an instant <strong>50% reduction</strong> on both input and output tokens—with zero model quality compromise. Live `:batch` variants currently tracked:</p>"
                    + _render_model_table(batch_models if batch_models else [gpt4o_mini, claude_sonnet, mistral_large], 1_000_000, 2000, 500),
                ),
                (
                    "High-Value Workloads to Move Off Synchronous Endpoints",
                    "<ul><li>Nightly CRM enrichment, catalog attribute extraction, and taxonomy tagging</li><li>Offline evaluation suites, golden-set regression runs, and synthetic training data generation</li><li>Document OCR post-processing, legal clause indexing, and weekly executive digest generation</li></ul>",
                ),
            ],
            "faqs": [
                ("Do Batch APIs stack with prompt caching discounts?", "Provider rules vary, though batch pricing already slices base uncached input and output rates by 50%, making it ideal for diverse non-overlapping prompts."),
                ("How fast do Batch jobs actually finish?", "While formal SLAs allow up to 24 hours, off-peak queues frequently drain within 1–4 hours."),
                ("Can batch APIs replace self-hosted GPUs for nightly jobs?", "Yes—before renting extra GPUs solely for bulk offline processing, compare against 50%-discounted `:batch` endpoints which carry zero idle cost."),
                ("How can I inspect `:batch` variants in the calculator?", "Check the 'Include :batch variants' box in Tab 1 to compare synchronous vs batch rates side by side."),
            ],
        },
        {
            "slug": "11-openrouter-vs-direct-provider-billing.html",
            "category": "Billing & Procurement",
            "readTime": "6 min read",
            "teaser": "Single ledger vs 6 API contracts",
            "title": "OpenRouter vs Direct Provider Billing: Routing Overhead vs Velocity",
            "description": "Evaluate unified multi-provider gateways against direct OpenAI, Anthropic, and Google Vertex/Gemini enterprise agreements.",
            "sections": [
                (
                    "Comparing Routing Agility Against Committed Spend Discounts",
                    "<p>As startups scale from $500/mo to $50,000/mo in inference spend, procurement teams debate whether to consolidate on a unified router (OpenRouter) or negotiate direct enterprise tiers across Anthropic, OpenAI, and GCP Vertex.</p>"
                    + _render_model_table([gpt4o, claude_sonnet, gemini_flash_lite, deepseek_v3, qwen_72b], 1_000_000, 2000, 500),
                ),
                (
                    "Decision Framework by Monthly Spend Band",
                    "<ul><li><strong>$0 – $5K/mo:</strong> Unified OpenRouter billing eliminates 5 separate credit cards, rate-limit fragmentation, and single-provider outages.</li><li><strong>$5K – $25K/mo:</strong> Keep unified routing for long-tail fallback and experimentation while moving top-volume steady workloads onto cached or batch direct endpoints if startup credits apply.</li><li><strong>$25K+/mo:</strong> Blend committed cloud credits (AWS Bedrock / GCP Vertex / Azure) with open-weight GPU pods for predictable high-volume routes.</li></ul>",
                ),
            ],
            "faqs": [
                ("Does OpenRouter mark up token prices?", "OpenRouter passes through provider rates transparently across hundreds of endpoints while giving instant cross-provider fallback and consolidated usage analytics."),
                ("When do cloud credits change the math?", "If you hold $50K–$100K in unused GCP or AWS startup credits, running Gemini on Vertex or Claude on Bedrock effectively reduces cash outflow to $0 during the credit window."),
                ("How do rate limits compare?", "Routing across multiple upstream providers through one gateway dramatically raises effective tokens-per-minute (TPM) burst capacity."),
                ("Can I switch providers without changing SDK code?", "Yes—using OpenAI-compatible chat-completion schemas across OpenRouter and vLLM lets you switch backends via environment config."),
            ],
        },
        {
            "slug": "12-qwen-vs-mistral-enterprise-cost.html",
            "category": "Open-Weight Models",
            "readTime": "7 min read",
            "teaser": f"From {_fmt_rate(mistral_nemo['inputPer1M'])}/1M input",
            "title": "Qwen vs Mistral Enterprise Cost Analysis: API vs Self-Hosted Quantization",
            "description": "Head-to-head pricing comparison of Qwen3 / Qwen 2.5 72B vs Mistral Large, Small 24B, and Nemo across hosted APIs and dedicated GPU pods.",
            "sections": [
                (
                    "Live Hosted API Rates: Qwen vs Mistral",
                    "<p>Both Alibaba's Qwen family and Mistral AI offer aggressive commercial endpoints alongside permissive open-weight checkpoints suitable for private VPC deployment:</p>"
                    + _render_model_table([mistral_nemo, qwen_flash, mistral_small, qwen_72b, mistral_large], 1_000_000, 2000, 500),
                ),
                (
                    "Quantized Deployment Sizing on Live GPUs",
                    f"<p>A 24B–32B class model (Mistral Small 24B / Qwen 32B) in FP8/AWQ fits comfortably on a single <strong>48 GB L40S (${rp_l40s['hourlyUsd']:.2f}/hr)</strong> or <strong>24 GB RTX 4090 (${rp_4090['hourlyUsd']:.2f}/hr)</strong> at 4-bit precision, whereas 72B+ models need an <strong>80 GB A100/H100</strong> for healthy KV-cache concurrency.</p>",
                ),
            ],
            "faqs": [
                ("Which open-weight ecosystem is cheaper on hosted APIs?", f"At the ultra-budget tier, {mistral_nemo['name']} ({_fmt_rate(mistral_nemo['inputPer1M'])}/{_fmt_rate(mistral_nemo['outputPer1M'])}) and {qwen_flash['name']} ({_fmt_rate(qwen_flash['inputPer1M'])}/{_fmt_rate(qwen_flash['outputPer1M'])}) both clear well under $0.50/1M blended."),
                ("Is 4-bit AWQ safe for structured JSON extraction?", "Yes for 32B–72B models when paired with constrained decoding (Outlines / xgrammar); for smaller 7B–9B models prefer FP8 or BF16."),
                ("Where does Mistral excel for European enterprises?", "GDPR data residency options, predictable EU compliance posture, and strong multilingual latency across European cloud regions."),
                ("How do I compare Qwen/Mistral APIs against renting a GPU?", "Plug your exact monthly millions of tokens into Tab 3 alongside live RunPod L40S or A100 rates."),
            ],
        },
        {
            "slug": "13-high-volume-extraction-llm-costs.html",
            "category": "Data Pipelines",
            "readTime": "6 min read",
            "teaser": "Process 10M docs under budget",
            "title": "High-Volume Document Extraction Costs: Optimizing Input-Heavy Pipelines",
            "description": "Unit economics for invoice parsing, HTML-to-JSON scraping, and bulk ETL classification using ultra-low-cost LLMs and batch workflows.",
            "sections": [
                (
                    "Input-Skewed Ratios Change Model Rankings",
                    "<p>Structured data extraction commonly sends <strong>4,000 input tokens</strong> (HTML/PDF text) and receives only <strong>150 output tokens</strong> of JSON—a <strong>26:1 input-to-output ratio</strong>. Models with low input rates dominate total spend even if output tokens appear slightly pricier.</p>"
                    + _render_model_table([mistral_nemo, gemini_flash_lite, gpt41_nano, qwen_flash, deepseek_v3, gpt4o_mini], 2_000_000, 4000, 150),
                ),
                (
                    "HTML Stripping & Deterministic Pre-Filtering",
                    "<ul><li>Strip navigation chrome, inline SVGs, and CSS classes via Readability/Markdown pre-parsers before calling any LLM—cutting input tokens 55%–80% for free.</li><li>Use regex/schema rules for known domains and reserve LLM extraction for unseen layouts.</li><li>Pair automated web scraping pipelines (like Apify Actors) with JSON-schema batch extraction to maximize per-record gross margin.</li></ul>",
                ),
            ],
            "faqs": [
                ("Why strip HTML before sending pages to an LLM?", "Raw DOM markup easily inflates a 1,200-token article into 14,000 tokens of div tags and classes—paying 11x extra for zero semantic signal."),
                ("What is the cheapest reliable model for JSON extraction?", f"Models like {gemini_flash_lite['name']} (${gemini_flash_lite['inputPer1M']}/1M in) and {gpt41_nano['name']} (${gpt41_nano['inputPer1M']}/1M in) deliver sub-cent extraction across thousands of records."),
                ("Should extraction run synchronously or in batches?", "Batch whenever user interaction isn't waiting on the screen—cutting API rates an extra 50%."),
                ("How do I price an extraction SaaS product safely?", "Calculate worst-case p95 token length per document in Tab 1, add a 3x safety margin, and avoid flat-rate unlimited tiers without soft concurrency throttles."),
            ],
        },
        {
            "slug": "14-fine-tuning-vs-long-prompt-economics.html",
            "category": "Optimization Strategy",
            "readTime": "7 min read",
            "teaser": "Payback in <30 days at scale",
            "title": "Fine-Tuning vs Long-Prompt Economics: When Weight Adaptation Beats Few-Shot",
            "description": "Compute the exact request volume where LoRA fine-tuning eliminates 3,000-token few-shot system prompts and recoups training cost.",
            "sections": [
                (
                    "The Hidden Tax of 3,000-Token Few-Shot Prompts",
                    "<p>Adding 15 domain examples to every API call injects ~3,000 tokens of recurring input tax. Fine-tuning a compact model (8B–32B or mini tier) encodes behavior into weights so prompts shrink to 250 tokens—a <strong>91% prompt reduction</strong>.</p>"
                    "<div class=\"formula-box\">Payback Requests = Training_Cost / ((LongPromptTokens - ShortPromptTokens) / 1e6 * InputRate)</div>",
                ),
                (
                    "Model Baseline Comparison (3,000-Token vs 250-Token Prompt)",
                    "<p>Even before considering quality gains, trimming 2,750 input tokens across 5,000,000 monthly requests eliminates <strong>13.75B input tokens/month</strong>:</p>"
                    + _render_model_table([gpt4o_mini, gpt41_mini, deepseek_v3, llama_scout], 5_000_000, 2750, 0),
                ),
            ],
            "faqs": [
                ("When should I choose prompt caching instead of fine-tuning?", "Choose prompt caching first when your instructions evolve weekly or volume is under 1M requests/month; fine-tune when tone, proprietary schema, or latency needs smaller weights."),
                ("Does fine-tuning hurt zero-shot generalization?", "Full-parameter tuning can cause catastrophic forgetting; rank-16/32 LoRA adapters on curated 2,000-example datasets preserve base reasoning cleanly."),
                ("Can I host multiple fine-tuned LoRAs on one GPU?", "Yes—vLLM supports multi-LoRA serving so dozens of customer adapters share a single base model memory footprint."),
                ("How much does a LoRA run cost on RunPod or Vast.ai?", "Training a 8B–14B LoRA on 10K examples typically completes in 1–3 hours on an A100 80GB (~$2–$6 total compute)."),
            ],
        },
        {
            "slug": "15-startup-ai-cogs-audit-checklist.html",
            "category": "Executive FinOps",
            "readTime": "8 min read",
            "teaser": "Protect 70%+ SaaS gross margins",
            "title": "Startup AI COGS Audit Checklist: Protecting 70%+ SaaS Gross Margins",
            "description": "A 12-point engineering and financial audit for CTOs and FinOps leads to cut AI API bills, eliminate zombie GPUs, and enforce unit-margin telemetry.",
            "sections": [
                (
                    "Why Unchecked AI Features Erode Software Margins",
                    "<p>Traditional B2B SaaS runs at 78%–85% gross margin. Unoptimized AI products defaulting every workflow to frontier models without caching or routing frequently collapse to 35%–50% gross margin as power users scale.</p>"
                    + _render_model_table([gemini_flash_lite, deepseek_v3, gpt41_mini, gpt4o, claude_sonnet], 1_000_000, 2000, 500),
                ),
                (
                    "12-Point Quarterly AI FinOps Audit",
                    "<ol><li>Instrument per-tenant and per-feature token cost logging (never aggregate into one opaque monthly invoice).</li><li>Enforce hard <code>max_tokens</code> caps on every completion call.</li><li>Audit system prompt ordering for provider cache-read hit rates >=60%.</li><li>Move async enrichment, evals, and summarization onto 50%-off <code>:batch</code> endpoints.</li><li>Replace frontier models with routed fast tiers on >=70% of simple classifications.</li><li>Pre-strip HTML/boilerplate and compress RAG chunks via reranking before prefill.</li><li>Audit idle GPU pods and terminate orphaned dev instances running 24/7 at 2% load.</li><li>Benchmark $/VRAM-GB/hr monthly across RunPod and Vast.ai before committing annual GPU reservations.</li><li>Add circuit breakers capping runaway recursive agent loops.</li><li>Deduplicate identical frequent queries in Redis semantic/exact caches.</li><li>Re-evaluate pricing monthly against newly released open-weight and flash models.</li><li>Publish unit cost per active seat vs revenue per seat in weekly finance reviews.</li></ol>",
                ),
            ],
            "faqs": [
                ("What is a healthy AI COGS target for SaaS startups?", "Aim for total inference + vector + GPU COGS under 15%–25% of seat revenue so overall company gross margin stays above 70%."),
                ("Which optimization delivers the fastest savings without quality risk?", "Enabling prompt caching and moving async background tasks to `:batch` APIs typically saves 30%–55% within one sprint with zero model changes."),
                ("How often should teams re-benchmark LLM pricing?", "Monthly or quarterly—frontier-equivalent intelligence drops roughly 50%–80% in price every 9–12 months."),
                ("How can teams automate pricing checks?", "Bookmark this terminal or pull our daily JSON feeds directly into CI/CD Slack alerts."),
            ],
        },
    ]

    return guides


def render_guide_html(guide: dict[str, Any], all_guides: list[dict[str, Any]], updated_utc: str) -> str:
    slug = guide["slug"]
    url = f"{BASE_URL}/guides/{slug}"
    hero_url = f"{BASE_URL}/assets/hero.png"

    article_ld = {
        "@context": "https://schema.org",
        "@type": "Article",
        "headline": guide["title"],
        "description": guide["description"],
        "dateModified": updated_utc,
        "datePublished": updated_utc,
        "image": hero_url,
        "mainEntityOfPage": url,
        "author": {"@type": "Organization", "name": "AI FinOps Arbitrage Terminal"},
        "publisher": {"@type": "Organization", "name": "AI FinOps Arbitrage Terminal"},
    }
    faq_ld = {
        "@context": "https://schema.org",
        "@type": "FAQPage",
        "mainEntity": [
            {
                "@type": "Question",
                "name": q,
                "acceptedAnswer": {"@type": "Answer", "text": a},
            }
            for q, a in guide["faqs"]
        ],
    }

    sections_html = "".join(
        f"<section><h2>{html.escape(heading)}</h2>{body}</section>"
        for heading, body in guide["sections"]
    )
    faqs_html = "".join(
        f"<div class=\"faq-item\"><h3>{html.escape(q)}</h3><p>{html.escape(a)}</p></div>"
        for q, a in guide["faqs"]
    )

    idx = next(i for i, g in enumerate(all_guides) if g["slug"] == slug)
    siblings = [all_guides[(idx + offset) % len(all_guides)] for offset in (1, 2, 3)]
    siblings_html = "".join(
        f"<a class=\"guide-card\" href=\"./{s['slug']}\">"
        f"<span class=\"guide-cat\">{html.escape(s['category'])}</span>"
        f"<h3>{html.escape(s['title'])}</h3>"
        f"<span class=\"guide-foot\"><span>{html.escape(s['teaser'])}</span><span>Read &rarr;</span></span>"
        "</a>"
        for s in siblings
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>{html.escape(guide['title'])} | AI FinOps Arbitrage</title>
  <meta name="description" content="{html.escape(guide['description'])}">
  <link rel="canonical" href="{url}">
  <meta property="og:type" content="article">
  <meta property="og:title" content="{html.escape(guide['title'])}">
  <meta property="og:description" content="{html.escape(guide['description'])}">
  <meta property="og:url" content="{url}">
  <meta property="og:image" content="{hero_url}">
  <meta name="twitter:card" content="summary_large_image">
  <meta name="twitter:title" content="{html.escape(guide['title'])}">
  <meta name="twitter:description" content="{html.escape(guide['description'])}">
  <meta name="twitter:image" content="{hero_url}">
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600;700&display=swap" rel="stylesheet">
  <link rel="stylesheet" href="../styles.css">
  <script type="application/ld+json">{json.dumps(article_ld)}</script>
  <script type="application/ld+json">{json.dumps(faq_ld)}</script>
</head>
<body>
  <header class="topbar">
    <div class="container topbar-inner">
      <a class="brand" href="../index.html">
        <span class="brand-mark">Δ$</span>
        <span>AI FinOps Arbitrage Terminal</span>
      </a>
      <nav class="nav-links" aria-label="Primary">
        <a href="../index.html#calculator-workspace">Live Calculators</a>
        <a href="../index.html#deploy-arbitrage">Cloud Providers</a>
        <a href="../index.html#finops-guides">All 15 Guides</a>
      </nav>
    </div>
  </header>

  <main class="article-wrap">
    <nav class="breadcrumb" aria-label="Breadcrumb">
      <a href="../index.html">Terminal Home</a>
      <span>/</span>
      <a href="../index.html#finops-guides">FinOps Guides</a>
      <span>/</span>
      <span>{html.escape(guide['category'])}</span>
    </nav>

    <article class="article-shell">
      <div class="eyebrow">{html.escape(guide['category'])} &bull; {html.escape(guide['teaser'])}</div>
      <h1>{html.escape(guide['title'])}</h1>
      <div class="article-meta">
        <span>Data Sync: {html.escape(updated_utc)}</span>
        <span>{html.escape(guide['readTime'])}</span>
        <span>Sources: OpenRouter, RunPod, Vast.ai</span>
      </div>

      <p>{html.escape(guide['description'])}</p>

      {sections_html}

      <section>
        <h2>Frequently Asked Questions</h2>
        {faqs_html}
      </section>

      <section class="callout" style="margin-top: 1.8rem;">
        <strong>Run This Scenario Live:</strong> Plug your exact request volume, cache hit rate, and GPU node choice into the <a href="../index.html#calculator-workspace">Interactive Arbitrage Terminal</a> or deploy directly via <a href="https://openrouter.ai/models" target="_blank" rel="noopener noreferrer">OpenRouter</a>, <a href="https://www.runpod.io/console/gpu-cloud" target="_blank" rel="noopener noreferrer">RunPod</a>, or <a href="https://cloud.vast.ai/" target="_blank" rel="noopener noreferrer">Vast.ai</a>. Also explore <a href="https://apify.com/murmuring_booth" target="_blank" rel="noopener noreferrer">Apify Web Extraction Actors</a> and the <a href="https://khoaanh10.github.io/chrome-utility-extensions-suite/" target="_blank" rel="noopener noreferrer">Chrome Utility Extensions Suite</a>.
      </section>

      <section class="related-guides">
        <h2 style="margin-top:0;">Continue Reading FinOps Playbooks</h2>
        <div class="guides-grid">
          {siblings_html}
        </div>
      </section>
    </article>
  </main>

  <footer class="site-footer">
    <div class="container footer-inner">
      <div><strong>AI FinOps Arbitrage Terminal</strong> &mdash; Live data updated daily.</div>
      <div><a href="../index.html">Back to Interactive Calculator</a></div>
    </div>
  </footer>
</body>
</html>
"""


def update_index_guides_grid(guides: list[dict[str, Any]]) -> None:
    index_path = ROOT_DIR / "index.html"
    content = index_path.read_text(encoding="utf-8")
    cards = "".join(
        f"<a class=\"guide-card\" href=\"./guides/{g['slug']}\">"
        "<div>"
        f"<div class=\"guide-cat\">{html.escape(g['category'])}</div>"
        f"<h3>{html.escape(g['title'])}</h3>"
        f"<p>{html.escape(g['description'])}</p>"
        "</div>"
        f"<div class=\"guide-foot\"><span>{html.escape(g['teaser'])}</span><span>{html.escape(g['readTime'])} &rarr;</span></div>"
        "</a>"
        for g in guides
    )
    replacement = f"<!-- GUIDES_GRID_START -->\n      <div class=\"guides-grid\" id=\"guidesGrid\">\n        {cards}\n      </div>\n      <!-- GUIDES_GRID_END -->"
    updated = re.sub(
        r"<!-- GUIDES_GRID_START -->.*?<!-- GUIDES_GRID_END -->",
        replacement,
        content,
        flags=re.DOTALL,
    )
    index_path.write_text(updated, encoding="utf-8")


def write_sitemap_and_robots(guides: list[dict[str, Any]], updated_utc: str) -> None:
    lastmod = updated_utc.split("T", 1)[0]
    urls = [f"{BASE_URL}/"] + [f"{BASE_URL}/guides/{g['slug']}" for g in guides]
    url_nodes = "\n".join(
        f"  <url>\n    <loc>{u}</loc>\n    <lastmod>{lastmod}</lastmod>\n    <changefreq>daily</changefreq>\n  </url>"
        for u in urls
    )
    sitemap = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        f"{url_nodes}\n"
        "</urlset>\n"
    )
    (ROOT_DIR / "sitemap.xml").write_text(sitemap, encoding="utf-8")

    robots = (
        "User-agent: *\n"
        "Allow: /\n"
        f"Sitemap: {BASE_URL}/sitemap.xml\n"
    )
    (ROOT_DIR / "robots.txt").write_text(robots, encoding="utf-8")


def main() -> int:
    llm_payload = json.loads((DATA_DIR / "llm_pricing.json").read_text(encoding="utf-8"))
    gpu_payload = json.loads((DATA_DIR / "gpu_pricing.json").read_text(encoding="utf-8"))
    updated_utc = llm_payload["updatedAtUtc"]

    GUIDES_DIR.mkdir(parents=True, exist_ok=True)
    guides = build_guides_data(llm_payload, gpu_payload)
    for g in guides:
        html_doc = render_guide_html(g, guides, updated_utc)
        (GUIDES_DIR / g["slug"]).write_text(html_doc, encoding="utf-8")

    update_index_guides_grid(guides)
    write_sitemap_and_robots(guides, updated_utc)
    print(f"Built {len(guides)} guides, updated index.html, sitemap.xml, and robots.txt.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
