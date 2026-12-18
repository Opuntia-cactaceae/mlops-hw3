from app.llm.groq import ProviderError
from app.llm.models import LLMResponse
from app.llm.quota import QuotaExceeded
from tools.smoke_live import _call_diagnostics


def test_live_smoke_records_finish_usage_attempts_and_cost():
    attempt = {
        "estimated_tokens": 200,
        "prompt_tokens": 100,
        "completion_tokens": 50,
        "cached_prompt_tokens": 40,
        "reasoning_tokens": 20,
        "provider_started": True,
        "status": "completed",
        "finish_reason": "stop",
        "http_status": 200,
        "rate_limit_headers": {"x-ratelimit-remaining-tokens": "5123"},
    }
    response = LLMResponse(
        "ready",
        prompt_tokens=100,
        completion_tokens=50,
        cached_prompt_tokens=40,
        reasoning_tokens=20,
        finish_reason="stop",
        attempts=[attempt],
        http_attempts=1,
        rate_limit_headers={"x-ratelimit-remaining-tokens": "5123"},
    )

    result = _call_diagnostics("openai/gpt-oss-20b", response=response)

    assert result["finish_reason"] == "stop"
    assert result["http_attempts"] == 1
    assert result["usage_coverage"] == 1
    assert result["usage"]["reasoning_tokens"] == 20
    assert result["cost_status"] == "known"
    assert result["cost_estimate"]["known_cost_usd_estimate"] == 0.0000318
    assert result["attempts"][0]["cost_status"] == "known"


def test_live_smoke_keeps_unknown_sent_cost_and_only_safe_headers():
    error = ProviderError(
        "provider body must not be persisted",
        429,
        {
            "retry-after": "2",
            "authorization": "synthetic-secret",
            "x-ratelimit-remaining-requests": "4",
            "x-provider-debug": "private",
        },
    )
    error.attempts = [
        {
            "estimated_tokens": 1000,
            "prompt_tokens": None,
            "completion_tokens": None,
            "provider_started": True,
            "status": "429",
            "http_status": 429,
            "error_type": "ProviderError",
            "rate_limit_headers": error.headers,
        }
    ]
    error.provider_http_attempts = 1
    error.retry_statuses = ["429"]
    error.waited_seconds = 0.25

    result = _call_diagnostics("openai/gpt-oss-20b", error=error)

    assert result["error_type"] == "ProviderError"
    assert result["http_status"] == 429
    assert result["http_attempts"] == 1
    assert result["usage_coverage"] == 0
    assert result["cost_status"] == "partial"
    assert result["cost_estimate"]["unknown_usage_cost_conservative_usd_estimate"] > 0
    assert result["rate_limit_headers"] == {
        "retry-after": "2",
        "x-ratelimit-remaining-requests": "4",
    }
    assert "synthetic-secret" not in repr(result)
    assert "provider body must not be persisted" not in repr(result)


def test_live_smoke_marks_pre_provider_quota_rejection_as_not_sent():
    error = QuotaExceeded(30, "minute")
    error.attempts = []
    error.provider_http_attempts = 0
    error.retry_statuses = []
    error.waited_seconds = 4.0

    result = _call_diagnostics("openai/gpt-oss-20b", error=error)

    assert result["request_not_sent"] is True
    assert result["http_attempts"] == 0
    assert result["quota_scope"] == "minute"
    assert result["quota_wait_seconds"] == 4.0
    assert result["cost_status"] == "not_sent"
    assert result["cost_estimate"] is None
