"""Live pricing ingestion pipeline for OpenRouter LLMs, RunPod GPUs, and Vast.ai spot rigs."""

from __future__ import annotations

import json
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"

OPENROUTER_URL = "https://openrouter.ai/api/v1/models"
RUNPOD_URL = "https://api.runpod.io/graphql"
VASTAI_URL = (
    "https://console.vast.ai/api/v0/bundles/"
    "?q=%7B%22rentable%22%3A%7B%22eq%22%3Atrue%7D%2C%22limit%22%3A80%7D"
)

RUNPOD_QUERY = (
    "{ gpuTypes { id displayName memoryInGb communityPrice securePrice "
    "lowestPrice { minimumBidPrice uninterruptablePrice } } }"
)

MAJOR_PROVIDERS = {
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
}


def _to_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if parsed != parsed:  # NaN check
        return None
    return parsed


def _request_json_with_retry(
    client: httpx.Client,
    method: str,
    url: str,
    *,
    json_body: dict[str, Any] | None = None,
    attempts: int = 3,
) -> dict[str, Any]:
    last_err: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            resp = client.request(method, url, json=json_body)
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if attempt < attempts:
                time.sleep(1.2 * attempt)
    raise RuntimeError(f"Failed fetching {url} after {attempts} attempts: {last_err}")


def _extract_benchmark(models: list[dict[str, Any]], candidates: list[str]) -> dict[str, Any] | None:
    by_id = {m["id"]: m for m in models}
    for prefix in candidates:
        if prefix in by_id:
            m = by_id[prefix]
            return {
                "id": m["id"],
                "name": m["name"],
                "inputPer1M": m["inputPer1M"],
                "outputPer1M": m["outputPer1M"],
                "cacheReadPer1M": m["cacheReadPer1M"],
                "contextLength": m["contextLength"],
            }
    for prefix in candidates:
        for m in models:
            if m["id"].startswith(prefix) and ":free" not in m["id"] and ":batch" not in m["id"]:
                return {
                    "id": m["id"],
                    "name": m["name"],
                    "inputPer1M": m["inputPer1M"],
                    "outputPer1M": m["outputPer1M"],
                    "cacheReadPer1M": m["cacheReadPer1M"],
                    "contextLength": m["contextLength"],
                }
    return None


def normalize_openrouter_models(raw_models: list[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for row in raw_models:
        model_id = str(row.get("id") or "").strip()
        if not model_id or "/" not in model_id or model_id in seen_ids:
            continue
        if model_id.startswith("~"):
            continue

        provider = model_id.split("/", 1)[0].lower()
        if provider == "openrouter":
            continue

        context_length = int(row.get("context_length") or 0)
        if context_length <= 0:
            continue

        arch = row.get("architecture") or {}
        modality = str(arch.get("modality") or "text->text")
        output_modalities = arch.get("output_modalities") or []
        if output_modalities:
            if "text" not in [str(x).lower() for x in output_modalities]:
                continue
        elif "->" in modality and "text" not in modality.split("->", 1)[1].lower():
            continue

        pricing = row.get("pricing") or {}
        prompt_tok = _to_float(pricing.get("prompt"))
        completion_tok = _to_float(pricing.get("completion"))
        if prompt_tok is None or completion_tok is None:
            continue
        if prompt_tok < 0 or completion_tok < 0:
            continue

        is_free_tagged = model_id.endswith(":free")
        if prompt_tok == 0.0 and completion_tok == 0.0 and not is_free_tagged:
            continue

        input_per_1m = round(prompt_tok * 1_000_000.0, 6)
        output_per_1m = round(completion_tok * 1_000_000.0, 6)

        cache_read_tok = _to_float(pricing.get("input_cache_read"))
        cache_read_per_1m = (
            round(cache_read_tok * 1_000_000.0, 6)
            if cache_read_tok is not None and cache_read_tok >= 0
            else None
        )

        # Standard 3:1 input-to-output token blend for quick cross-model sorting
        blended_per_1m = round((3.0 * input_per_1m + output_per_1m) / 4.0, 6)
        is_free = input_per_1m == 0.0 and output_per_1m == 0.0

        seen_ids.add(model_id)
        normalized.append(
            {
                "id": model_id,
                "name": str(row.get("name") or model_id).strip(),
                "provider": provider,
                "isMajorProvider": provider in MAJOR_PROVIDERS,
                "contextLength": context_length,
                "modality": modality,
                "isFree": is_free,
                "isOpenWeight": bool(row.get("is_open_weight", False)),
                "isBatchVariant": model_id.endswith(":batch"),
                "inputPer1M": input_per_1m,
                "outputPer1M": output_per_1m,
                "cacheReadPer1M": cache_read_per_1m,
                "blendedPer1M": blended_per_1m,
            }
        )

    normalized.sort(key=lambda m: (m["blendedPer1M"], -m["contextLength"], m["id"]))
    return normalized


def build_llm_payload(raw_models: list[dict[str, Any]], updated_at: str) -> dict[str, Any]:
    models = normalize_openrouter_models(raw_models)
    paid = [m for m in models if not m["isFree"] and not m["isBatchVariant"]]
    free = [m for m in models if m["isFree"]]

    cheapest_paid = min(paid, key=lambda m: (m["blendedPer1M"], -m["contextLength"])) if paid else None
    median_in = round(statistics.median([m["inputPer1M"] for m in paid]), 4) if paid else 0.0
    median_out = round(statistics.median([m["outputPer1M"] for m in paid]), 4) if paid else 0.0
    max_ctx = max((m["contextLength"] for m in models), default=0)

    benchmarks = {
        "gpt4o": _extract_benchmark(models, ["openai/gpt-4o-2024-11-20", "openai/gpt-4o"]),
        "claudeSonnet": _extract_benchmark(
            models,
            ["anthropic/claude-sonnet-4.6", "anthropic/claude-sonnet-4.5", "anthropic/claude-3.5-sonnet"],
        ),
        "deepseek": _extract_benchmark(
            models,
            ["deepseek/deepseek-chat-v3.1", "deepseek/deepseek-v3.2", "deepseek/deepseek-chat"],
        ),
        "geminiFlash": _extract_benchmark(
            models,
            ["google/gemini-2.5-flash", "google/gemini-2.5-flash-lite", "google/gemini-2.0-flash"],
        ),
        "qwen": _extract_benchmark(models, ["qwen/qwen3-235b-a22b", "qwen/qwen-2.5-72b-instruct", "qwen/qwen3"]),
    }

    providers = sorted({m["provider"] for m in models})

    return {
        "updatedAtUtc": updated_at,
        "sources": {
            "openrouter": OPENROUTER_URL,
        },
        "count": len(models),
        "summary": {
            "totalModels": len(models),
            "freeModels": len(free),
            "paidModels": len(paid),
            "providerCount": len(providers),
            "medianInputPer1M": median_in,
            "medianOutputPer1M": median_out,
            "maxContextLength": max_ctx,
            "cheapestPaidId": cheapest_paid["id"] if cheapest_paid else None,
            "cheapestPaidName": cheapest_paid["name"] if cheapest_paid else None,
            "cheapestPaidBlendedPer1M": cheapest_paid["blendedPer1M"] if cheapest_paid else None,
            "benchmarks": {k: v for k, v in benchmarks.items() if v is not None},
        },
        "models": models,
    }


def _normalize_gpu_family(raw_name: str) -> str:
    upper = raw_name.upper()
    for canonical, tokens in [
        ("H200", ["H200"]),
        ("H100", ["H100"]),
        ("B300", ["B300"]),
        ("B200", ["B200"]),
        ("A100", ["A100"]),
        ("MI350X", ["MI350"]),
        ("MI300X", ["MI300X"]),
        ("L40S", ["L40S"]),
        ("L40", ["L40"]),
        ("L4", [" L4", "NVIDIA L4"]),
        ("RTX 5090", ["5090"]),
        ("RTX 4090", ["4090"]),
        ("RTX 3090", ["3090"]),
        ("RTX PRO 6000", ["PRO 6000"]),
        ("RTX PRO 5000", ["PRO 5000"]),
        ("RTX 6000 Ada", ["6000 ADA"]),
        ("A6000", ["A6000"]),
        ("A40", ["A40"]),
    ]:
        if any(tok in upper for tok in tokens):
            return canonical
    return raw_name.strip()


def normalize_runpod_offers(gpu_types: list[dict[str, Any]]) -> list[dict[str, Any]]:
    offers: list[dict[str, Any]] = []
    for row in gpu_types:
        gpu_id = str(row.get("id") or "").strip()
        display_name = str(row.get("displayName") or gpu_id).strip()
        if not gpu_id or gpu_id.lower() == "unknown" or display_name.lower() == "unknown":
            continue

        vram_gb = _to_float(row.get("memoryInGb")) or 0.0
        if vram_gb <= 0:
            continue

        comm = _to_float(row.get("communityPrice"))
        sec = _to_float(row.get("securePrice"))
        lp = row.get("lowestPrice") or {}
        min_bid = _to_float(lp.get("minimumBidPrice"))
        unint = _to_float(lp.get("uninterruptablePrice"))

        comm_valid = round(comm, 4) if comm and comm > 0 else None
        sec_valid = round(sec, 4) if sec and sec > 0 else None
        spot_valid = round(min_bid, 4) if min_bid and min_bid > 0 else None

        candidates = [
            ("community", comm_valid),
            ("secure", sec_valid),
            ("community", round(unint, 4) if unint and unint > 0 else None),
            ("spot", spot_valid),
        ]
        valid_pairs = [(tier, val) for tier, val in candidates if val is not None]
        if not valid_pairs:
            continue

        # Prefer community price as headline RunPod rate if available, else lowest valid rate
        if comm_valid is not None:
            price_tier, hourly_usd = "community", comm_valid
        else:
            price_tier, hourly_usd = min(valid_pairs, key=lambda x: x[1])

        offers.append(
            {
                "id": f"runpod:{gpu_id}",
                "source": "runpod",
                "gpuFamily": _normalize_gpu_family(f"{display_name} {gpu_id}"),
                "gpuModel": display_name,
                "gpuFullName": gpu_id,
                "gpuCount": 1,
                "vramPerGpuGb": round(vram_gb, 1),
                "totalVramGb": round(vram_gb, 1),
                "hourlyUsd": hourly_usd,
                "communityUsd": comm_valid,
                "secureUsd": sec_valid,
                "spotUsd": spot_valid,
                "priceTier": price_tier,
                "dollarPerVramGbHr": round(hourly_usd / vram_gb, 6),
                "dlperf": None,
                "reliability": None,
                "region": "RunPod Global Cloud",
            }
        )
    return offers


def normalize_vastai_offers(raw_offers: list[dict[str, Any]]) -> list[dict[str, Any]]:
    offers: list[dict[str, Any]] = []
    for row in raw_offers:
        offer_id = row.get("id")
        gpu_name = str(row.get("gpu_name") or "").strip()
        gpu_count = int(row.get("num_gpus") or 1)
        gpu_ram_mib = _to_float(row.get("gpu_ram")) or 0.0
        dph_total = _to_float(row.get("dph_total")) or 0.0
        if not offer_id or not gpu_name or gpu_count <= 0 or gpu_ram_mib <= 0 or dph_total <= 0:
            continue

        vram_per_gpu_gb = round(gpu_ram_mib / 1024.0, 1)
        total_vram_gb = round(vram_per_gpu_gb * gpu_count, 1)
        if total_vram_gb <= 0:
            continue

        hourly_usd = round(dph_total, 4)
        dlperf = _to_float(row.get("dlperf"))
        reliability = _to_float(row.get("reliability2"))

        offers.append(
            {
                "id": f"vastai:{offer_id}",
                "source": "vastai",
                "gpuFamily": _normalize_gpu_family(gpu_name),
                "gpuModel": gpu_name,
                "gpuFullName": f"{gpu_name} ({gpu_count}x)",
                "gpuCount": gpu_count,
                "vramPerGpuGb": vram_per_gpu_gb,
                "totalVramGb": total_vram_gb,
                "hourlyUsd": hourly_usd,
                "communityUsd": None,
                "secureUsd": None,
                "spotUsd": hourly_usd,
                "priceTier": "spot",
                "dollarPerVramGbHr": round(hourly_usd / total_vram_gb, 6),
                "dlperf": round(dlperf, 1) if dlperf is not None else None,
                "reliability": round(reliability, 4) if reliability is not None else None,
                "region": str(row.get("geolocation") or "Unspecified").strip(),
            }
        )
    return offers


def build_gpu_payload(
    runpod_types: list[dict[str, Any]],
    vast_offers: list[dict[str, Any]],
    updated_at: str,
) -> dict[str, Any]:
    rp = normalize_runpod_offers(runpod_types)
    va = normalize_vastai_offers(vast_offers)
    combined = rp + va
    combined.sort(key=lambda o: (o["dollarPerVramGbHr"], o["hourlyUsd"], o["id"]))

    cheapest_eff = combined[0] if combined else None
    h100_prices = [o["hourlyUsd"] / o["gpuCount"] for o in combined if o["gpuFamily"] == "H100"]
    rtx4090_prices = [o["hourlyUsd"] / o["gpuCount"] for o in combined if o["gpuFamily"] == "RTX 4090"]
    a100_prices = [o["hourlyUsd"] / o["gpuCount"] for o in combined if o["gpuFamily"] == "A100"]

    return {
        "updatedAtUtc": updated_at,
        "sources": {
            "runpod": RUNPOD_URL,
            "vastai": VASTAI_URL,
        },
        "count": len(combined),
        "runpodCount": len(rp),
        "vastaiCount": len(va),
        "summary": {
            "totalOffers": len(combined),
            "cheapestDollarPerVramGbHr": cheapest_eff["dollarPerVramGbHr"] if cheapest_eff else None,
            "cheapestOfferName": (
                f"{cheapest_eff['source'].upper()} {cheapest_eff['gpuFullName']}"
                if cheapest_eff
                else None
            ),
            "cheapestOfferHourlyUsd": cheapest_eff["hourlyUsd"] if cheapest_eff else None,
            "medianH100HourlyPerGpu": round(statistics.median(h100_prices), 3) if h100_prices else None,
            "medianA100HourlyPerGpu": round(statistics.median(a100_prices), 3) if a100_prices else None,
            "medianRtx4090HourlyPerGpu": round(statistics.median(rtx4090_prices), 3) if rtx4090_prices else None,
            "maxVramGb": max((o["totalVramGb"] for o in combined), default=0.0),
        },
        "offers": combined,
    }


def main() -> int:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    updated_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    headers = {"User-Agent": "llm-gpu-pricing-arbitrage/1.0 (+https://khoaanh10.github.io/llm-gpu-pricing-arbitrage/)"}

    with httpx.Client(timeout=35.0, follow_redirects=True, headers=headers) as client:
        or_json = _request_json_with_retry(client, "GET", OPENROUTER_URL)
        rp_json = _request_json_with_retry(client, "POST", RUNPOD_URL, json_body={"query": RUNPOD_QUERY})
        vast_json = _request_json_with_retry(client, "GET", VASTAI_URL)

    raw_models = or_json.get("data") or []
    raw_runpod = (rp_json.get("data") or {}).get("gpuTypes") or []
    raw_vast = vast_json.get("offers") or []

    llm_payload = build_llm_payload(raw_models, updated_at)
    gpu_payload = build_gpu_payload(raw_runpod, raw_vast, updated_at)

    if llm_payload["count"] < 100:
        raise RuntimeError(f"Expected >= 100 normalized LLMs, got {llm_payload['count']}")
    if gpu_payload["count"] < 50:
        raise RuntimeError(f"Expected >= 50 normalized GPU offers, got {gpu_payload['count']}")

    llm_path = DATA_DIR / "llm_pricing.json"
    gpu_path = DATA_DIR / "gpu_pricing.json"
    llm_path.write_text(json.dumps(llm_payload, indent=2) + "\n", encoding="utf-8")
    gpu_path.write_text(json.dumps(gpu_payload, indent=2) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "updatedAtUtc": updated_at,
                "llmCount": llm_payload["count"],
                "gpuCount": gpu_payload["count"],
                "runpodCount": gpu_payload["runpodCount"],
                "vastaiCount": gpu_payload["vastaiCount"],
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
