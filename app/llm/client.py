import asyncio
import json
import random
import re
import time
import uuid
from collections.abc import Sequence
from contextlib import aclosing
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any

from opentelemetry import trace
from opentelemetry.trace import StatusCode

from app.config import Settings
from app.llm.groq import ProviderError
from app.llm.models import LLMResponse, StreamEvent
from app.llm.provider import LLMProvider
from app.llm.quota import QuotaCharge, QuotaExceeded, QuotaLedger
from app.metrics import PRICES, estimate_cost
from app.model_inputs import evidence
from app.tokens import count_tokens

tracer = trace.get_tracer(__name__)


def _safe_rate_headers(headers):
    allowed = {
        "x-ratelimit-limit-requests",
        "x-ratelimit-limit-tokens",
        "x-ratelimit-remaining-requests",
        "x-ratelimit-remaining-tokens",
        "x-ratelimit-reset-requests",
        "x-ratelimit-reset-tokens",
        "retry-after",
    }
    result = {}
    for name, value in headers.items():
        name = name.lower()
        if name not in allowed or not isinstance(value, str) or len(value) > 80:
            continue
        if re.fullmatch(r"(?:\d+(?:\.\d+)?(?:ms|s|m|h|d))*\d*(?:\.\d+)?", value) and value:
            result[name] = value
        elif name == "retry-after":
            try:
                parsed = parsedate_to_datetime(value)
                result[name] = parsed.isoformat()
            except (TypeError, ValueError, OverflowError):
                pass
    return result


def _attempt_diagnostic(record, *, error=None, response=None):
    finish = getattr(error or response, "finish_reason", None)
    record["finish_reason"] = (
        finish if finish in {"stop", "tool_calls", "length", "content_filter"} else None
    )
    record["error_type"] = type(error).__name__ if error is not None else None
    if isinstance(error, ProviderError):
        record["provider_error_kind"] = error.diagnostic_kind
        record["provider_error_code"] = error.diagnostic_code
    record["http_status"] = getattr(error, "status_code", None) if error is not None else 200
    headers = getattr(error, "headers", {}) if error is not None else response.rate_limit_headers
    record["rate_limit_headers"] = _safe_rate_headers(headers or {})


def generation_parameters(settings, tools, *, streaming: bool) -> dict:
    params = {
        "max_completion_tokens": settings.llm_max_completion_tokens,
        "reasoning_effort": settings.llm_reasoning_effort,
        "stream": streaming,
    }
    if tools:
        params.update(tool_choice="auto", parallel_tool_calls=settings.llm_parallel_tool_calls)
    if settings.llm_include_reasoning is not None:
        params["include_reasoning"] = settings.llm_include_reasoning
    if settings.llm_reasoning_format is not None:
        params["reasoning_format"] = settings.llm_reasoning_format
    if streaming:
        params["stream_options"] = {"include_usage": True}
    return params


class RequestBudgetExceeded(RuntimeError):
    pass


class BudgetedLLMClient:
    """Shared process limiter and bounded retry pipeline for model calls."""

    def __init__(
        self,
        provider: LLMProvider,
        settings: Settings,
        ledger: QuotaLedger,
        semaphore: asyncio.Semaphore | None = None,
    ):
        self.provider, self.settings, self.ledger = provider, settings, ledger
        self.semaphore = semaphore or asyncio.Semaphore(settings.llm_max_concurrency)

    @staticmethod
    def estimate_tokens(messages, completion_limit, tools=None):
        payload = json.dumps(
            {"messages": list(messages), "tools": tools or []},
            ensure_ascii=False,
            separators=(",", ":"),
            default=str,
        )
        return max(1, int(count_tokens(payload) * 1.15 + 16)) + completion_limit

    async def _admit(self, estimated: int, deadline: float) -> tuple[QuotaCharge, float]:
        started = time.monotonic()
        wait_deadline = min(deadline, started + self.settings.llm_quota_wait_seconds)
        while True:
            if time.monotonic() >= deadline:
                raise TimeoutError("user request deadline exceeded while waiting for quota")
            try:
                charge = await self.ledger.admit(estimated)
                return charge, time.monotonic() - started
            except asyncio.CancelledError:
                raise
            except QuotaExceeded as error:
                error.waited_seconds = time.monotonic() - started
                if error.scope != "minute":
                    raise
                wait_for = min(error.retry_after_seconds, wait_deadline - time.monotonic())
                if wait_for <= 0 or wait_for >= deadline - time.monotonic():
                    raise
                await asyncio.sleep(wait_for)

    @staticmethod
    def _retry_after(headers):
        value = headers.get("retry-after")
        if not value:
            return None
        try:
            return max(0.0, float(value))
        except ValueError:
            try:
                date = parsedate_to_datetime(value)
                return max(
                    0.0,
                    (date.replace(tzinfo=date.tzinfo or UTC) - datetime.now(UTC)).total_seconds(),
                )
            except (TypeError, ValueError):
                return None

    async def generate(self, messages, tools=None, **kwargs) -> LLMResponse:
        async with aclosing(self._attempts(messages, tools, streaming=False, **kwargs)) as events:
            async for event in events:
                if event.response is not None:
                    return event.response
        raise ProviderError("Provider returned no final response")

    async def stream(self, messages, tools=None, **kwargs):
        async with aclosing(self._attempts(messages, tools, streaming=True, **kwargs)) as events:
            async for event in events:
                yield event

    async def _attempts(
        self,
        messages: Sequence[dict[str, Any]],
        tools=None,
        *,
        streaming,
        request_id=None,
        deadline_at=None,
        call_number=1,
    ):
        request_id = request_id or str(uuid.uuid4())
        deadline = deadline_at or time.monotonic() + self.settings.request_deadline_seconds
        estimated = self.estimate_tokens(messages, self.settings.llm_max_completion_tokens, tools)
        attempts, retry_statuses = [], []
        quota_wait = 0.0
        concurrency_max = 0
        try:
            if call_number > self.settings.llm_max_calls_per_user_request:
                raise RequestBudgetExceeded("user request LLM call limit reached")

            for attempt in range(self.settings.llm_max_retries + 1):
                with tracer.start_as_current_span(
                    "llm.attempt", record_exception=False, set_status_on_exception=False
                ) as span:
                    span.set_attribute("request.id", request_id)
                    span.set_attribute("llm.attempt", attempt + 1)
                    span.set_attribute("llm.estimated_tokens", estimated)
                    span.set_attribute("llm.call_number", call_number)
                    span.set_attribute("llm.model", self.settings.llm_model)
                    span.set_attribute("llm.is_retry", attempt > 0)
                    span.set_attribute("llm.retry_scheduled", False)
                    span.set_attribute(
                        "llm.parameters",
                        json.dumps(
                            generation_parameters(self.settings, tools, streaming=streaming),
                            sort_keys=True,
                        ),
                    )

                    if time.monotonic() >= deadline:
                        span.set_attribute("llm.status", "failed")
                        span.set_attribute("llm.provider_started", False)
                        span.set_attribute("llm.cost_unavailable_reason", "provider_not_called")
                        span.set_attribute("llm.error_type", "TimeoutError")
                        span.set_status(StatusCode.ERROR)
                        raise TimeoutError("user request deadline exceeded")

                    charge = None
                    record = None
                    result = None
                    received_text = False
                    settled = False
                    provider_started = None
                    provider_finished = None
                    first_text_at = None
                    attempt_status = "not_started"
                    queue_started = time.perf_counter()
                    admitted_to_queue = False
                    try:
                        async with asyncio.timeout_at(deadline):
                            async with self.semaphore:
                                admitted_to_queue = True
                                span.set_attribute(
                                    "llm.queue_wait_ms",
                                    (time.perf_counter() - queue_started) * 1000,
                                )
                                if time.monotonic() >= deadline:
                                    raise TimeoutError("user request deadline exceeded")
                                quota_started = time.perf_counter()
                                try:
                                    charge, waited = await self._admit(estimated, deadline)
                                except BaseException:
                                    quota_wait += time.perf_counter() - quota_started
                                    raise
                                finally:
                                    span.set_attribute(
                                        "llm.quota_wait_ms",
                                        (time.perf_counter() - quota_started) * 1000,
                                    )
                                quota_wait += waited
                                span.set_attribute("llm.quota_wait_seconds", waited)
                                record = {
                                    "estimated_tokens": estimated,
                                    "prompt_tokens": None,
                                    "completion_tokens": None,
                                    "cached_prompt_tokens": None,
                                    "reasoning_tokens": None,
                                    "provider_started": False,
                                    "status": "unknown",
                                }
                                attempts.append(record)
                                concurrency_max = max(
                                    concurrency_max,
                                    self.settings.llm_max_concurrency - self.semaphore._value,
                                )
                                async with asyncio.timeout(
                                    min(
                                        self.settings.llm_timeout_seconds,
                                        deadline - time.monotonic(),
                                    )
                                ):
                                    if streaming:
                                        yield StreamEvent(model_input=evidence(messages))
                                        provider_started = time.perf_counter()
                                        record["provider_started"] = True
                                        async with aclosing(
                                            self.provider.stream(messages, tools)
                                        ) as events:
                                            async for event in events:
                                                if event.response is not None:
                                                    if result is not None:
                                                        raise ProviderError(
                                                            "Duplicate final provider response"
                                                        )
                                                    result = event.response
                                                if event.text:
                                                    if first_text_at is None:
                                                        first_text_at = time.perf_counter()
                                                    received_text = True
                                                    yield event
                                    else:
                                        provider_started = time.perf_counter()
                                        record["provider_started"] = True
                                        result = await self.provider.generate(messages, tools)
                                provider_finished = time.perf_counter()
                                if result is None:
                                    raise ProviderError("Provider returned no final response")

                        record.update(
                            {
                                key: getattr(result, key)
                                for key in (
                                    "prompt_tokens",
                                    "completion_tokens",
                                    "cached_prompt_tokens",
                                    "reasoning_tokens",
                                )
                            }
                        )
                        actual = (
                            result.prompt_tokens + result.completion_tokens
                            if result.prompt_tokens is not None
                            and result.completion_tokens is not None
                            else None
                        )
                        settled = True
                        await self.ledger.settle(charge, actual)
                        record["status"] = "completed"
                        _attempt_diagnostic(record, response=result)
                        attempt_status = "completed"
                        if result.finish_reason in {
                            "stop",
                            "tool_calls",
                            "length",
                            "content_filter",
                        }:
                            span.set_attribute("llm.finish_reason", result.finish_reason)
                        span.set_attribute("llm.http_attempts", len(attempts))
                        result.attempts = list(attempts)
                        result.http_attempts = len(attempts)
                        result.quota_wait_seconds = quota_wait
                        result.retry_statuses = list(retry_statuses)
                        result.provider_concurrency_at_start = concurrency_max
                        result.estimated_tokens = estimated
                        yield StreamEvent(response=result)
                        return
                    except BaseException as error:
                        if provider_started is not None and provider_finished is None:
                            provider_finished = time.perf_counter()
                        if attempt_status != "completed":
                            attempt_status = (
                                "cancelled"
                                if isinstance(error, (asyncio.CancelledError, GeneratorExit))
                                else "failed"
                            )
                        finish_reason = getattr(error, "finish_reason", None)
                        if finish_reason in {"stop", "tool_calls", "length", "content_filter"}:
                            span.set_attribute("llm.finish_reason", finish_reason)
                        if record is not None and attempt_status != "completed":
                            _attempt_diagnostic(record, error=error)
                            if result is None and getattr(error, "usage", None):
                                record.update(error.usage)
                        if charge is not None and not settled:
                            prompt = record.get("prompt_tokens") if record else None
                            completion = record.get("completion_tokens") if record else None
                            actual = (
                                prompt + completion
                                if prompt is not None and completion is not None
                                else None
                            )
                            settled = True
                            await self.ledger.settle(charge, actual)
                        if not isinstance(error, Exception):
                            raise
                        span.set_status(StatusCode.ERROR)
                        span.set_attribute("llm.error_type", type(error).__name__)
                        if isinstance(error, ProviderError):
                            span.set_attribute("llm.provider_error_kind", error.diagnostic_kind)
                            if error.diagnostic_code is not None:
                                span.set_attribute("llm.provider_error_code", error.diagnostic_code)
                        status = error.status_code if isinstance(error, ProviderError) else None
                        if status is not None:
                            span.set_attribute("llm.http_status", status)
                        if record is not None:
                            record["status"] = str(status or type(error).__name__)
                        retryable = isinstance(error, TimeoutError) or (
                            isinstance(error, ProviderError)
                            and (error.retryable or status == 429 or (status or 0) >= 500)
                        )
                        if (
                            received_text
                            or not retryable
                            or attempt >= self.settings.llm_max_retries
                        ):
                            raise
                        retry_statuses.append(str(status or type(error).__name__))
                        delay = (
                            self._retry_after(error.headers)
                            if isinstance(error, ProviderError)
                            else None
                        )
                        if delay is None:
                            delay = (
                                self.settings.llm_retry_backoff_seconds
                                * 2**attempt
                                * random.uniform(0.75, 1.25)
                            )
                        if delay >= deadline - time.monotonic():
                            raise TimeoutError(
                                "retry would exceed user request deadline"
                            ) from error
                        span.set_attribute("llm.retry_scheduled", True)
                        span.set_attribute("llm.retry_delay_ms", delay * 1000)
                        retry_started = time.perf_counter()
                        try:
                            await asyncio.sleep(delay)
                        finally:
                            span.set_attribute(
                                "llm.retry_wait_ms", (time.perf_counter() - retry_started) * 1000
                            )
                    finally:
                        span.set_attribute("llm.status", attempt_status)
                        if not admitted_to_queue:
                            span.set_attribute(
                                "llm.queue_wait_ms", (time.perf_counter() - queue_started) * 1000
                            )
                        span.set_attribute("llm.provider_started", provider_started is not None)
                        if provider_started is not None:
                            span.set_attribute(
                                "llm.provider_elapsed_ms",
                                ((provider_finished or time.perf_counter()) - provider_started)
                                * 1000,
                            )
                            if first_text_at is not None:
                                span.set_attribute(
                                    "llm.ttft_ms", (first_text_at - provider_started) * 1000
                                )
                        if record is not None:
                            if record.get("rate_limit_headers"):
                                span.set_attribute(
                                    "llm.rate_limit_headers",
                                    json.dumps(record["rate_limit_headers"], sort_keys=True),
                                )
                            for key in (
                                "prompt_tokens",
                                "completion_tokens",
                                "cached_prompt_tokens",
                                "reasoning_tokens",
                            ):
                                if record.get(key) is not None:
                                    span.set_attribute("llm." + key, record[key])
                        usage_known = bool(
                            record is not None
                            and record.get("prompt_tokens") is not None
                            and record.get("completion_tokens") is not None
                        )
                        span.set_attribute("llm.usage_unknown", not usage_known)
                        span.set_attribute(
                            "llm.usage_source",
                            "provider"
                            if usage_known
                            else "local_estimate"
                            if provider_started is not None
                            else "not_available",
                        )
                        if provider_started is None:
                            span.set_attribute("llm.cost_unavailable_reason", "provider_not_called")
                        elif self.settings.llm_model not in PRICES:
                            span.set_attribute(
                                "llm.cost_unavailable_reason", "price_not_configured"
                            )
                        else:
                            cost = estimate_cost(
                                self.settings.llm_model,
                                prompt_tokens=record.get("prompt_tokens") if record else None,
                                completion_tokens=record.get("completion_tokens")
                                if record
                                else None,
                                cached_prompt_tokens=record.get("cached_prompt_tokens")
                                if record
                                else None,
                                unknown_tokens_estimate=0 if usage_known else estimated,
                            )
                            span.set_attribute(
                                "llm.cost_estimate", json.dumps(cost, sort_keys=True)
                            )
                            if not usage_known:
                                span.set_attribute(
                                    "llm.cost_unavailable_reason",
                                    "provider_usage_missing_estimate_only",
                                )
        except BaseException as error:
            error.attempts = list(attempts)
            error.provider_http_attempts = len(attempts)
            error.retry_statuses = list(retry_statuses)
            error.estimated_tokens_unknown = sum(
                item["estimated_tokens"]
                for item in attempts
                if item["prompt_tokens"] is None or item["completion_tokens"] is None
            )
            error.provider_concurrency_at_start = concurrency_max
            error.waited_seconds = quota_wait
            raise
