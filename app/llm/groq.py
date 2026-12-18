import asyncio
import json
import time
from collections import Counter
from collections.abc import AsyncIterator, Sequence
from contextvars import ContextVar
from typing import Any

import httpx
from openai import APIConnectionError, APIError, APIStatusError, AsyncOpenAI

from app.config import Settings
from app.llm.models import LLMResponse, StreamEvent, ToolCall

RATE_HEADERS: ContextVar[dict[str, str] | None] = ContextVar("groq_rate_headers", default=None)


class ProviderError(RuntimeError):
    def __init__(
        self,
        message: str,
        status_code: int | None = None,
        headers: dict[str, str] | None = None,
        retryable: bool = False,
        tool_validation_error: bool = False,
        diagnostic_kind: str = "provider_error",
        diagnostic_code: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.headers = headers or {}
        self.retryable = retryable
        self.tool_validation_error = tool_validation_error
        self.diagnostic_kind = diagnostic_kind
        self.diagnostic_code = diagnostic_code


def usage_fields(usage):
    prompt_details = getattr(usage, "prompt_tokens_details", None) if usage else None
    completion_details = getattr(usage, "completion_tokens_details", None) if usage else None
    return {
        "prompt_tokens": getattr(usage, "prompt_tokens", None),
        "completion_tokens": getattr(usage, "completion_tokens", None),
        "reasoning_tokens": getattr(completion_details, "reasoning_tokens", None),
        "cached_prompt_tokens": getattr(prompt_details, "cached_tokens", None),
    }


class GroqProvider:
    def __init__(self, settings: Settings, http_client: httpx.AsyncClient | None = None) -> None:
        if not settings.llm_allow_live:
            raise ValueError("Live LLM calls are disabled; set LLM_ALLOW_LIVE=true explicitly")
        if not settings.api_key:
            raise ValueError("No LLM key configured (LLM_API_KEY or GROQ_API_KEY)")
        self.settings = settings

        async def capture_headers(response: httpx.Response) -> None:
            RATE_HEADERS.set(
                {
                    key.lower(): value
                    for key, value in response.headers.items()
                    if key.lower().startswith("x-ratelimit-") or key.lower() == "retry-after"
                }
            )

        http_client = http_client or httpx.AsyncClient()
        if http_client.event_hooks is not None:
            http_client.event_hooks.setdefault("response", []).append(capture_headers)
        self.client = AsyncOpenAI(
            api_key=settings.api_key,
            base_url=settings.llm_base_url,
            timeout=settings.llm_timeout_seconds,
            max_retries=0,
            http_client=http_client,
        )

    def _params(
        self, messages: Sequence[dict[str, str]], tools: list[dict[str, Any]] | None
    ) -> dict:
        params: dict[str, Any] = {
            "model": self.settings.llm_model,
            "messages": list(messages),
            "max_completion_tokens": self.settings.llm_max_completion_tokens,
        }
        if tools:
            params["tools"] = tools
            params["tool_choice"] = "auto"
            params["parallel_tool_calls"] = self.settings.llm_parallel_tool_calls
        extra = {"reasoning_effort": self.settings.llm_reasoning_effort}
        if self.settings.llm_include_reasoning is not None:
            extra["include_reasoning"] = self.settings.llm_include_reasoning
        if self.settings.llm_reasoning_format is not None:
            extra["reasoning_format"] = self.settings.llm_reasoning_format
        params["extra_body"] = extra
        return params

    @staticmethod
    def _validate_completion(reason: str | None, calls: list[ToolCall]) -> None:
        if reason not in {"stop", "tool_calls"}:
            raise ProviderError(
                f"Incomplete model completion: {reason or 'missing_finish_reason'}",
                diagnostic_kind="invalid_completion",
            )
        if (reason == "tool_calls") != bool(calls):
            raise ProviderError(
                "Inconsistent tool batch finish reason", diagnostic_kind="invalid_completion"
            )
        for call in calls:
            if call.name == "__invalid_tool_name__":
                raise ProviderError(
                    "Incomplete tool batch: missing name", diagnostic_kind="invalid_tool_batch"
                )
            try:
                parse_tool_arguments(call)
            except ValueError as error:
                raise ProviderError(
                    "Incomplete tool batch: invalid arguments", diagnostic_kind="invalid_tool_batch"
                ) from error

    @staticmethod
    def _normalize_tool_calls(calls: list[ToolCall]) -> list[ToolCall]:
        """Keep tool-call correlation unique; malformed names never get fuzzy-matched."""
        identifiers = Counter(call.id for call in calls if call.id)
        seen: set[str] = set()
        normalized = []
        for index, call in enumerate(calls):
            call_id = call.id
            if not call_id or identifiers[call_id] > 1 or call_id in seen:
                call_id = f"local-tool-call-{index}"
                while call_id in seen:
                    call_id += "-x"
            seen.add(call_id)
            normalized.append(
                ToolCall(call_id, call.name or "__invalid_tool_name__", call.arguments or "")
            )
        return normalized

    @staticmethod
    def _convert_error(error: Exception, has_tools: bool = False) -> ProviderError:
        if isinstance(error, ProviderError):
            return error
        code = getattr(error, "code", None)
        safe_code = (
            code
            if code
            in (
                "tool_use_failed",
                "invalid_request_error",
                "rate_limit_exceeded",
                "internal_server_error",
                "server_error",
            )
            else None
        )
        if isinstance(error, APIStatusError):
            status = error.status_code
            headers = {
                key.lower(): value
                for key, value in error.response.headers.items()
                if key.lower().startswith("x-ratelimit-") or key.lower() == "retry-after"
            }
            try:
                body = json.dumps(error.response.json(), ensure_ascii=False).casefold()
            except (ValueError, TypeError):
                body = ""
            tool_validation = (
                has_tools
                and status == 400
                and ("tool" in body or "function" in body)
                and any(word in body for word in ("invalid", "validation", "schema", "format"))
            )
            return ProviderError(
                f"LLM provider returned HTTP {status}",
                status,
                headers,
                retryable=tool_validation,
                tool_validation_error=tool_validation,
                diagnostic_kind="http_error",
                diagnostic_code=safe_code,
            )
        if isinstance(error, APIConnectionError):
            return ProviderError(
                "LLM provider connection failed", retryable=True, diagnostic_kind="connection_error"
            )
        if isinstance(error, APIError):
            # The SDK can raise APIError for an error event inside an HTTP 200 stream.
            # Do not invent a status code or change the retry policy.
            return ProviderError(
                "LLM provider SDK error", diagnostic_kind="sdk_api_error", diagnostic_code=safe_code
            )
        return ProviderError("LLM provider request failed", diagnostic_kind="unexpected_exception")

    async def generate(
        self, messages: Sequence[dict[str, str]], tools: list[dict[str, Any]] | None = None
    ) -> LLMResponse:
        started = time.perf_counter()
        RATE_HEADERS.set({})
        try:
            response = await self.client.chat.completions.create(**self._params(messages, tools))
        except Exception as error:
            raise self._convert_error(error, bool(tools)) from error
        if not response.choices:
            error = ProviderError("Provider returned no choice", headers=RATE_HEADERS.get() or {})
            error.usage = usage_fields(response.usage)
            raise error
        choice = response.choices[0]
        calls = self._normalize_tool_calls(
            [
                ToolCall(call.id, call.function.name, call.function.arguments)
                for call in (choice.message.tool_calls or [])
            ]
        )
        try:
            self._validate_completion(choice.finish_reason, calls)
        except ProviderError as error:
            error.usage = usage_fields(response.usage)
            error.headers = RATE_HEADERS.get() or {}
            error.finish_reason = choice.finish_reason
            raise
        usage = response.usage
        return LLMResponse(
            text=choice.message.content or "",
            tool_calls=calls,
            **usage_fields(usage),
            total_tokens=usage.total_tokens if usage else None,
            model=response.model,
            finish_reason=choice.finish_reason,
            elapsed_seconds=time.perf_counter() - started,
            rate_limit_headers=RATE_HEADERS.get() or {},
        )

    async def stream(
        self,
        messages: Sequence[dict[str, str]],
        tools: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator[StreamEvent]:
        started = time.perf_counter()
        RATE_HEADERS.set({})
        usage = None
        finish_reason = None
        try:
            params = self._params(messages, tools)
            stream = await self.client.chat.completions.create(
                **params, stream=True, stream_options={"include_usage": True}
            )
            calls: dict[int, dict[str, str]] = {}
            text = ""
            usage = None
            model = self.settings.llm_model
            try:
                async for chunk in stream:
                    model = chunk.model or model
                    if chunk.usage:
                        usage = chunk.usage
                    delta = chunk.choices[0].delta if chunk.choices else None
                    if chunk.choices and chunk.choices[0].finish_reason:
                        finish_reason = chunk.choices[0].finish_reason
                    if not delta:
                        continue
                    if delta.content:
                        text += delta.content
                        yield StreamEvent(text=delta.content)
                    for item in delta.tool_calls or []:
                        entry = calls.setdefault(
                            item.index, {"id": "", "name": "", "arguments": ""}
                        )
                        if item.id:
                            entry["id"] += item.id
                        if item.function and item.function.name:
                            entry["name"] += item.function.name
                        if item.function and item.function.arguments:
                            entry["arguments"] += item.function.arguments
            finally:
                await stream.close()
            tool_calls = self._normalize_tool_calls(
                [
                    ToolCall(part["id"], part["name"], part["arguments"])
                    for _, part in sorted(calls.items())
                ]
            )
            if finish_reason is None:
                raise ProviderError(
                    "LLM stream ended without a finish reason",
                    retryable=True,
                    diagnostic_kind="missing_finish_reason",
                )
            if finish_reason == "tool_calls" and not tool_calls:
                raise ProviderError(
                    "LLM stream declared tool calls but returned none",
                    retryable=True,
                    diagnostic_kind="invalid_tool_batch",
                )
            self._validate_completion(finish_reason, tool_calls)
            result = LLMResponse(
                text=text,
                tool_calls=tool_calls,
                **usage_fields(usage),
                total_tokens=usage.total_tokens if usage else None,
                model=model,
                finish_reason=finish_reason,
                elapsed_seconds=time.perf_counter() - started,
                rate_limit_headers=RATE_HEADERS.get() or {},
            )
            yield StreamEvent(response=result)
        except (asyncio.CancelledError, GeneratorExit) as error:
            error.usage = usage_fields(usage)
            error.finish_reason = finish_reason
            raise
        except Exception as error:
            converted = self._convert_error(error, bool(tools))
            converted.usage = usage_fields(usage)
            if not converted.headers:
                converted.headers = RATE_HEADERS.get() or {}
            converted.finish_reason = finish_reason
            raise converted from error


def parse_tool_arguments(call: ToolCall) -> dict[str, Any]:
    try:
        value = json.loads(call.arguments)
    except json.JSONDecodeError as error:
        raise ValueError("Tool arguments are not valid JSON") from error
    if not isinstance(value, dict):
        raise ValueError("Tool arguments must be a JSON object")
    return value
