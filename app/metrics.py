"""Small deterministic helpers for evaluation metrics and published-price estimates."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from math import ceil, isfinite


def money_amount(value) -> Decimal | None:
    """Accept JSON numbers and persisted decimal strings; reject invalid amounts."""
    if type(value) not in (int, float, str, Decimal):
        return None
    try:
        amount = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None
    return amount if amount.is_finite() and amount >= 0 and isfinite(float(amount)) else None


def no_provider_cost(metrics: dict) -> bool:
    """Explicit counters prove no submitted provider call, including admission refusal."""
    if type(metrics.get("http_attempts")) is not int or metrics["http_attempts"] != 0:
        return False
    if type(metrics.get("llm_calls")) is int and metrics["llm_calls"] == 0:
        return True
    return metrics.get("usage_complete") is True and all(
        type(metrics.get(key)) is int and metrics[key] == 0
        for key in ("known_usage_calls", "unknown_usage_calls")
    )


def percentile(values: list[float], p: float) -> float | None:
    if not 0 <= p <= 1:
        raise ValueError("p must be between zero and one")
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, ceil(p * len(ordered)) - 1)]


@dataclass(frozen=True)
class ModelPrice:
    input_per_million: float
    cached_input_per_million: float | None
    output_per_million: float
    version: str = "groq-model-pages-2026-12-13-v2"
    source: str = "https://console.groq.com/docs/model/"


PRICES = {
    "openai/gpt-oss-20b": ModelPrice(0.17, 0.09, 0.36),
    "qwen/qwen3.8-27b": ModelPrice(0.80, None, 4.00),
}


def estimate_cost(
    model: str,
    *,
    prompt_tokens: int | None,
    completion_tokens: int | None,
    cached_prompt_tokens: int | None,
    unknown_tokens_estimate: int = 0,
) -> dict:
    """Report known usage and a separate conservative estimate for unknown calls."""
    price = PRICES[model]
    known = 0.0
    usage_known = prompt_tokens is not None and completion_tokens is not None
    if usage_known:
        prompt = max(0, prompt_tokens)
        completion = max(0, completion_tokens)
        cached = 0 if cached_prompt_tokens is None else min(prompt, max(0, cached_prompt_tokens))
        cached_rate = price.cached_input_per_million or price.input_per_million
        known = (
            (prompt - cached) * price.input_per_million
            + cached * cached_rate
            + completion * price.output_per_million
        ) / 1_000_000
    unknown = (
        max(0, unknown_tokens_estimate)
        * max(price.input_per_million, price.output_per_million)
        / 1_000_000
    )
    return {
        "known_cost_usd_estimate": round(known, 12),
        "unknown_usage_cost_conservative_usd_estimate": round(unknown, 12),
        "estimated_cost_usd_with_unknown_usage": round(known + unknown, 12),
        "currency": "USD",
        "price_version": price.version,
        "price_source": price.source + model,
        "usage_known": usage_known,
    }


def attempt_usage(attempts: list[dict]) -> dict:
    totals = {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "cached_tokens": 0,
        "reasoning_tokens": 0,
        "unknown_tokens_estimate": 0,
        "unknown_usage_calls": 0,
        "cached_usage_unknown_calls": 0,
        "known_usage_calls": 0,
    }
    for item in attempts:
        prompt, completion = item.get("prompt_tokens"), item.get("completion_tokens")
        if prompt is None or completion is None:
            totals["unknown_usage_calls"] += 1
            totals["unknown_tokens_estimate"] += item.get("estimated_tokens", 0)
            continue
        prompt, completion = max(0, prompt), max(0, completion)
        totals["known_usage_calls"] += 1
        totals["prompt_tokens"] += prompt
        totals["completion_tokens"] += completion
        totals["reasoning_tokens"] += max(0, item.get("reasoning_tokens") or 0)
        cached = item.get("cached_prompt_tokens")
        if cached is None:
            totals["cached_usage_unknown_calls"] += 1
        else:
            totals["cached_tokens"] += min(prompt, max(0, cached))
    totals["total_tokens_known_plus_unknown_estimate"] = (
        totals["prompt_tokens"] + totals["completion_tokens"] + totals["unknown_tokens_estimate"]
    )
    return totals
