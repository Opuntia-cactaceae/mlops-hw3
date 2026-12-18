import json

import httpx
import pytest
from pydantic import SecretStr

from app.config import Settings
from app.llm.groq import GroqProvider, ProviderError


def _chunk(choices, usage=None):
    return {
        "id": "stream-test",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "qwen/qwen3.8-27b",
        "choices": choices,
        "usage": usage,
    }


@pytest.mark.asyncio
async def test_interleaved_streamed_tool_calls_are_reassembled_by_index():
    events = [
        _chunk(
            [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call-a",
                                "type": "function",
                                "function": {"name": "get_account", "arguments": "{"},
                            }
                        ]
                    },
                    "finish_reason": None,
                }
            ]
        ),
        _chunk(
            [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 1,
                                "id": "call-b",
                                "type": "function",
                                "function": {
                                    "name": "get_service_status",
                                    "arguments": '{"service_id":',
                                },
                            }
                        ]
                    },
                    "finish_reason": None,
                }
            ]
        ),
        _chunk(
            [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "function": {"arguments": "}"},
                            }
                        ]
                    },
                    "finish_reason": None,
                }
            ]
        ),
        _chunk(
            [
                {
                    "index": 0,
                    "delta": {"tool_calls": [{"index": 1, "function": {"arguments": '"upload"}'}}]},
                    "finish_reason": "tool_calls",
                }
            ]
        ),
        _chunk(
            [],
            {
                "prompt_tokens": 100,
                "completion_tokens": 9,
                "total_tokens": 109,
                "prompt_tokens_details": {"cached_tokens": 40},
                "completion_tokens_details": {"reasoning_tokens": 3},
            },
        ),
    ]
    body = "".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n"

    async def handler(_request):
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

    settings = Settings(
        llm_provider="groq",
        llm_allow_live=True,
        llm_api_key=SecretStr("test-only-key"),
        llm_base_url="http://mock/v1",
        llm_model="qwen/qwen3.8-27b",
        llm_reasoning_effort="none",
        llm_include_reasoning=None,
        llm_reasoning_format="hidden",
    )
    provider = GroqProvider(settings, httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    received = [
        event async for event in provider.stream([{"role": "user", "content": "Check"}], tools=[])
    ]
    result = received[-1].response
    assert result is not None
    assert [(call.id, call.name, call.arguments) for call in result.tool_calls] == [
        ("call-a", "get_account", "{}"),
        ("call-b", "get_service_status", '{"service_id":"upload"}'),
    ]
    assert result.cached_prompt_tokens == 40
    assert result.reasoning_tokens == 3
    assert result.finish_reason == "tool_calls"
    await provider.client.close()


@pytest.mark.asyncio
async def test_stream_without_terminal_finish_reason_is_an_incomplete_provider_error():
    body = (
        "data: "
        + json.dumps(
            _chunk(
                [
                    {
                        "index": 0,
                        "delta": {"content": "partial"},
                        "finish_reason": None,
                    }
                ]
            )
        )
        + "\n\ndata: [DONE]\n\n"
    )

    async def handler(_request):
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

    settings = Settings(
        llm_provider="groq",
        llm_allow_live=True,
        llm_api_key=SecretStr("test-only-key"),
        llm_base_url="http://mock/v1",
        llm_model="qwen/qwen3.8-27b",
        llm_reasoning_effort="none",
        llm_include_reasoning=None,
        llm_reasoning_format="hidden",
    )
    provider = GroqProvider(settings, httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    with pytest.raises(ProviderError, match="without a finish reason"):
        _ = [event async for event in provider.stream([{"role": "user", "content": "Check"}])]
    await provider.client.close()


@pytest.mark.asyncio
async def test_groq_tool_validation_400_is_classified_for_single_bounded_fallback():
    async def handler(request):
        return httpx.Response(
            400,
            json={"error": {"message": "tool call schema validation failed"}},
            request=request,
        )

    settings = Settings(
        llm_provider="groq",
        llm_allow_live=True,
        llm_api_key=SecretStr("test-only-key"),
        llm_base_url="http://mock/v1",
        llm_model="qwen/qwen3.8-27b",
        llm_reasoning_effort="none",
        llm_include_reasoning=None,
        llm_reasoning_format="hidden",
    )
    provider = GroqProvider(settings, httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    with pytest.raises(ProviderError) as error:
        _ = [
            event
            async for event in provider.stream(
                [{"role": "user", "content": "Check"}], tools=[{"type": "function"}]
            )
        ]
    assert error.value.status_code == 400
    assert error.value.tool_validation_error is True
    assert error.value.retryable is True
    await provider.client.close()


@pytest.mark.parametrize("reason", ["length", "content_filter", "unknown"])
@pytest.mark.asyncio
async def test_truncated_or_filtered_stream_cannot_produce_a_final_response(reason):
    body = (
        "data: "
        + json.dumps(
            _chunk([{"index": 0, "delta": {"content": "partial"}, "finish_reason": reason}])
        )
        + "\n\ndata: [DONE]\n\n"
    )
    provider = GroqProvider(
        Settings(
            llm_provider="groq",
            llm_allow_live=True,
            llm_api_key="fake",
            llm_base_url="http://mock/v1",
        ),
        httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(
                    200, text=body, headers={"content-type": "text/event-stream"}
                )
            )
        ),
    )
    try:
        with pytest.raises(ProviderError, match="Incomplete model completion"):
            _ = [item async for item in provider.stream([{"role": "user", "content": "test"}])]
    finally:
        await provider.client.close()


@pytest.mark.asyncio
async def test_partial_tool_batch_rejected_before_any_result_is_yielded():
    body = (
        "data: "
        + json.dumps(
            _chunk(
                [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "c",
                                    "type": "function",
                                    "function": {
                                        "name": "prepare_ticket_proposal",
                                        "arguments": "{",
                                    },
                                }
                            ]
                        },
                        "finish_reason": "tool_calls",
                    }
                ]
            )
        )
        + "\n\ndata: [DONE]\n\n"
    )
    provider = GroqProvider(
        Settings(
            llm_provider="groq",
            llm_allow_live=True,
            llm_api_key="fake",
            llm_base_url="http://mock/v1",
        ),
        httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(
                    200, text=body, headers={"content-type": "text/event-stream"}
                )
            )
        ),
    )
    try:
        with pytest.raises(ProviderError, match="Incomplete tool batch"):
            _ = [item async for item in provider.stream([{"role": "user", "content": "test"}])]
    finally:
        await provider.client.close()


@pytest.mark.asyncio
async def test_cancellation_closes_the_actual_http_stream():
    import asyncio

    read, closed = asyncio.Event(), asyncio.Event()

    class Bytes(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield (
                "data: "
                + json.dumps(
                    _chunk([{"index": 0, "delta": {"content": "partial"}, "finish_reason": None}])
                )
                + "\n\n"
            ).encode()
            read.set()
            await asyncio.Event().wait()

        async def aclose(self):
            closed.set()

    provider = GroqProvider(
        Settings(
            llm_provider="groq",
            llm_allow_live=True,
            llm_api_key="fake",
            llm_base_url="http://mock/v1",
        ),
        httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(
                    200, stream=Bytes(), headers={"content-type": "text/event-stream"}
                )
            )
        ),
    )

    async def consume():
        return [item async for item in provider.stream([{"role": "user", "content": "test"}])]

    task = asyncio.create_task(consume())
    await asyncio.wait_for(read.wait(), 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert closed.is_set()
    await provider.client.close()
    assert provider.client.is_closed()


@pytest.mark.parametrize(
    "code,expected", [("tool_use_failed", "tool_use_failed"), ("secret-raw-value", None)]
)
@pytest.mark.asyncio
async def test_stream_error_event_keeps_only_safe_provider_diagnostics(code, expected):
    body = "data: " + json.dumps({"error": {"message": "secret-raw-value", "code": code}}) + "\n\n"
    provider = GroqProvider(
        Settings(
            llm_provider="groq",
            llm_allow_live=True,
            llm_api_key="fake",
            llm_base_url="http://mock/v1",
        ),
        httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(
                    200,
                    text=body,
                    headers={"content-type": "text/event-stream"},
                    request=request,
                )
            )
        ),
    )
    try:
        with pytest.raises(ProviderError) as caught:
            _ = [item async for item in provider.stream([{"role": "user", "content": "test"}])]
        error = caught.value
        assert error.diagnostic_kind == "sdk_api_error"
        assert error.diagnostic_code == expected
        assert error.status_code is None and error.finish_reason is None
        assert "secret-raw-value" not in str(error)
        assert not error.retryable
    finally:
        await provider.client.close()
