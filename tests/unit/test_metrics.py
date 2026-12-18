import pytest

from app.metrics import attempt_usage, estimate_cost, percentile
from tools.load_runner import load_latency_metrics, quota_failure_status


def test_percentiles_use_nearest_rank_and_milliseconds_as_given():
    assert percentile([100, 200, 300, 400], 0.50) == 200
    assert percentile([100, 200, 300, 400], 0.95) == 400
    assert percentile([], 0.95) is None


def test_cost_separates_cached_input_output_and_unknown_usage():
    result = estimate_cost(
        "openai/gpt-oss-20b",
        prompt_tokens=1_000_000,
        cached_prompt_tokens=400_000,
        completion_tokens=100_000,
        unknown_tokens_estimate=10_000,
    )
    assert result["known_cost_usd_estimate"] == pytest.approx(0.102 + 0.036 + 0.036)
    assert result["unknown_usage_cost_conservative_usd_estimate"] == pytest.approx(0.0036)
    assert result["estimated_cost_usd_with_unknown_usage"] == pytest.approx(0.1776)
    assert result["usage_known"] is True


def test_missing_usage_is_not_reported_as_zero_cost():
    result = estimate_cost(
        "qwen/qwen3.8-27b",
        prompt_tokens=None,
        completion_tokens=None,
        cached_prompt_tokens=None,
        unknown_tokens_estimate=100,
    )
    assert result["known_cost_usd_estimate"] == 0
    assert result["unknown_usage_cost_conservative_usd_estimate"] == pytest.approx(0.0004)
    assert result["usage_known"] is False


def test_attempt_usage_keeps_provider_usage_and_estimates_distinct():
    result = attempt_usage(
        [
            {
                "prompt_tokens": 100,
                "completion_tokens": 20,
                "cached_prompt_tokens": 40,
                "reasoning_tokens": 10,
            },
            {"prompt_tokens": None, "completion_tokens": None, "estimated_tokens": 50},
        ]
    )
    assert result["prompt_tokens"] == 100
    assert result["completion_tokens"] == 20
    assert result["unknown_tokens_estimate"] == 50
    assert result["total_tokens_known_plus_unknown_estimate"] == 170
    assert result["reasoning_tokens"] == 10  # Included in completion, not added again.
    assert result["unknown_usage_calls"] == 1
    cost = estimate_cost(
        "openai/gpt-oss-20b",
        prompt_tokens=result["prompt_tokens"],
        completion_tokens=result["completion_tokens"],
        cached_prompt_tokens=result["cached_tokens"],
        unknown_tokens_estimate=result["unknown_tokens_estimate"],
    )
    assert cost["known_cost_usd_estimate"] == pytest.approx(
        (60 * 0.17 + 40 * 0.09 + 20 * 0.36) / 1_000_000
    )
    assert cost["unknown_usage_cost_conservative_usd_estimate"] == pytest.approx(
        50 * 0.36 / 1_000_000
    )


def test_load_report_separates_local_daily_minute_and_provider_429():
    assert quota_failure_status("quota_exhausted", "minute") == (
        "local_minute_quota_wait_exhausted"
    )
    assert quota_failure_status("quota_exhausted", "day") == "local_daily_quota_exhausted"
    assert quota_failure_status("provider_rate_limited") == "provider_429"


def test_load_latency_uses_content_ttft_and_excludes_warmup():
    result = load_latency_metrics(
        [
            {"warmup": True, "duration_ms": 1, "ttft_content_ms": 1},
            {"duration_ms": 100, "ttft_content_ms": 20, "quota_wait_ms": 10},
            {"duration_ms": 200, "ttft_content_ms": 40, "quota_wait_ms": 30},
            {"duration_ms": 300, "ttft_content_ms": 60, "quota_wait_ms": 50},
        ],
        elapsed_seconds=1,
    )
    assert result == {
        "request_p50_ms": 200,
        "request_p95_ms": 300,
        "ttft_p50_ms": 40,
        "ttft_p95_ms": 60,
        "client_ttft_first_nonempty_p50_ms": None,
        "client_ttft_first_nonempty_p95_ms": None,
        "client_ttft_committed_p50_ms": None,
        "client_ttft_committed_p95_ms": None,
        "message_http_duration_p50_ms": None,
        "message_http_duration_p95_ms": None,
        "dialog_creation_duration_p50_ms": None,
        "dialog_creation_duration_p95_ms": None,
        "quota_wait_p50_ms": 30,
        "quota_wait_p95_ms": 50,
        "throughput_rps": 3,
    }


def test_load_metrics_normalize_persisted_numeric_strings():
    rows = [
        {
            "warmup": True,
            "duration_ms": "9999",
            "ttft_content_ms": "9999",
            "quota_wait_ms": "9999",
        },
        {"duration_ms": "100", "ttft_content_ms": "20", "quota_wait_ms": "2.5"},
        {"duration_ms": "200", "ttft_content_ms": "40", "quota_wait_ms": "7.5"},
        {"duration_ms": "300", "ttft_content_ms": "60", "quota_wait_ms": "10"},
    ]
    result = load_latency_metrics(rows, elapsed_seconds=1)

    assert result["request_p50_ms"] == 200
    assert result["request_p95_ms"] == 300
    assert result["ttft_p50_ms"] == 40
    assert result["ttft_p95_ms"] == 60
    assert result["quota_wait_p50_ms"] == 7.5
    assert result["quota_wait_p95_ms"] == 10
