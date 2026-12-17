"""Pytest suite validating live normalized pricing data and ingestion normalizers."""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "scripts"))

import update_pricing  # noqa: E402

LLM_JSON = ROOT_DIR / "data" / "llm_pricing.json"
GPU_JSON = ROOT_DIR / "data" / "gpu_pricing.json"

EXPECTED_GUIDES = [
    "01-deepseek-vs-openai-cost-arbitrage.html",
    "02-claude-vs-gemini-long-context-pricing.html",
    "03-h100-vs-rtx4090-vllm-economics.html",
    "04-prompt-caching-roi-guide.html",
    "05-self-hosted-llama-vs-api-breakeven.html",
    "06-runpod-vs-vastai-spot-gpu-guide.html",
    "07-rag-embedding-reranking-cost-optimization.html",
    "08-multi-model-routing-architecture.html",
    "09-coding-agent-token-budget-guide.html",
    "10-batch-api-50-percent-discount-playbook.html",
    "11-openrouter-vs-direct-provider-billing.html",
    "12-qwen-vs-mistral-enterprise-cost.html",
    "13-high-volume-extraction-llm-costs.html",
    "14-fine-tuning-vs-long-prompt-economics.html",
    "15-startup-ai-cogs-audit-checklist.html",
]


def test_llm_pricing_json_schema_and_freshness() -> None:
    assert LLM_JSON.is_file(), "data/llm_pricing.json must exist"
    payload = json.loads(LLM_JSON.read_text(encoding="utf-8"))

    updated_at = datetime.fromisoformat(payload["updatedAtUtc"].replace("Z", "+00:00"))
    age_hours = abs((datetime.now(timezone.utc) - updated_at).total_seconds()) / 3600.0
    assert age_hours <= 48.0, f"LLM pricing snapshot is stale ({age_hours:.1f}h old)"

    models = payload["models"]
    assert payload["count"] == len(models)
    assert len(models) >= 100

    providers = {m["provider"] for m in models}
    for required_provider in ("openai", "anthropic", "google", "deepseek", "qwen", "mistralai"):
        assert required_provider in providers, f"Missing provider {required_provider}"

    for m in models:
        assert not m["id"].startswith("~")
        assert m["provider"] != "openrouter"
        assert m["contextLength"] > 0
        assert m["inputPer1M"] >= 0
        assert m["outputPer1M"] >= 0
        if m["inputPer1M"] == 0 and m["outputPer1M"] == 0:
            assert m["isFree"] is True
            assert m["id"].endswith(":free")


def test_gpu_pricing_json_schema_and_freshness() -> None:
    assert GPU_JSON.is_file(), "data/gpu_pricing.json must exist"
    payload = json.loads(GPU_JSON.read_text(encoding="utf-8"))

    updated_at = datetime.fromisoformat(payload["updatedAtUtc"].replace("Z", "+00:00"))
    age_hours = abs((datetime.now(timezone.utc) - updated_at).total_seconds()) / 3600.0
    assert age_hours <= 48.0, f"GPU pricing snapshot is stale ({age_hours:.1f}h old)"

    offers = payload["offers"]
    assert payload["count"] == len(offers)
    assert len(offers) >= 50
    assert payload["runpodCount"] >= 20
    assert payload["vastaiCount"] >= 20

    for o in offers:
        assert o["source"] in ("runpod", "vastai")
        assert "unknown" not in o["gpuFullName"].lower()
        assert o["totalVramGb"] > 0
        assert o["hourlyUsd"] > 0
        assert o["dollarPerVramGbHr"] > 0


def test_normalizer_filters_invalid_rows() -> None:
    sample = [
        {
            "id": "openrouter/auto",
            "name": "Auto",
            "context_length": 128000,
            "architecture": {"modality": "text->text", "output_modalities": ["text"]},
            "pricing": {"prompt": "-1", "completion": "-1"},
        },
        {
            "id": "google/lyria-4",
            "name": "Lyria",
            "context_length": 100000,
            "architecture": {"modality": "text+audio->text+audio", "output_modalities": ["text", "audio"]},
            "pricing": {"prompt": "0", "completion": "0", "request": "0.1"},
        },
        {
            "id": "deepseek/deepseek-chat-v3.1",
            "name": "DeepSeek V3.1",
            "context_length": 163840,
            "is_open_weight": True,
            "architecture": {"modality": "text->text", "output_modalities": ["text"]},
            "pricing": {"prompt": "0.00000025", "completion": "0.00000095", "input_cache_read": "0.00000013"},
        },
    ]
    out = update_pricing.normalize_openrouter_models(sample)
    assert [m["id"] for m in out] == ["deepseek/deepseek-chat-v3.1"]
    assert out[0]["inputPer1M"] == 0.25
    assert out[0]["outputPer1M"] == 0.95
    assert out[0]["cacheReadPer1M"] == 0.13


def test_seo_guides_assets_sitemap_and_no_placeholders() -> None:
    index_html = (ROOT_DIR / "index.html").read_text(encoding="utf-8")
    assert "assets/hero.png" in index_html
    assert (ROOT_DIR / "assets" / "hero.png").is_file()

    sitemap = (ROOT_DIR / "sitemap.xml").read_text(encoding="utf-8")
    robots = (ROOT_DIR / "robots.txt").read_text(encoding="utf-8")
    assert "sitemap.xml" in robots

    ld_pattern = re.compile(r'<script type="application/ld\+json">(.*?)</script>', re.DOTALL)
    forbidden = ("example.com", "john doe", "lorem ipsum", "todo")

    for slug in EXPECTED_GUIDES:
        guide_path = ROOT_DIR / "guides" / slug
        assert guide_path.is_file(), f"Missing guide {slug}"
        assert slug in index_html, f"{slug} missing from index.html"
        assert slug in sitemap, f"{slug} missing from sitemap.xml"

        text = guide_path.read_text(encoding="utf-8")
        assert "1.05MM" not in text
        ld_blocks = [json.loads(block) for block in ld_pattern.findall(text)]
        types = {b.get("@type") for b in ld_blocks}
        assert {"Article", "FAQPage"}.issubset(types), f"{slug} missing Article/FAQPage JSON-LD"

        lower_text = text.lower()
        for word in forbidden:
            assert word not in lower_text, f"Forbidden placeholder '{word}' found in {slug}"

    for static_file in ("index.html", "app.js", "styles.css", "src/calc.mjs"):
        lower_static = (ROOT_DIR / static_file).read_text(encoding="utf-8").lower()
        for word in forbidden:
            assert word not in lower_static, f"Forbidden placeholder '{word}' found in {static_file}"
