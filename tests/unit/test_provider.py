import pytest

from app.llm.groq import GroqProvider, parse_tool_arguments
from app.llm.mock import MockProvider
from app.llm.models import ToolCall


@pytest.mark.asyncio
async def test_mock_generation() -> None:
    response = await MockProvider().generate([{"role": "user", "content": "hello"}])
    assert response.text == "Mock response: hello"


@pytest.mark.asyncio
async def test_mock_stream_has_content_and_completion() -> None:
    events = [
        event
        async for event in MockProvider(chunk_size=4).stream([{"role": "user", "content": "hello"}])
    ]
    assert "".join(event.text for event in events) == "Mock response: hello"
    assert events[-1].response is not None


@pytest.mark.asyncio
async def test_mock_tool_call_and_sequence() -> None:
    events = [
        event
        async for event in MockProvider(scenario="tool_sequence").stream(
            [{"role": "user", "content": "check this"}]
        )
    ]
    assert [item["name"] for item in events[0].tool_call_deltas] == [
        "search_knowledge",
        "get_account",
    ]
    assert events[0].response is not None


@pytest.mark.asyncio
async def test_mock_provider_failure_scenarios() -> None:
    with pytest.raises(RuntimeError, match="429"):
        await MockProvider(scenario="429").generate([{"role": "user", "content": "x"}])
    with pytest.raises(TimeoutError):
        await MockProvider(scenario="timeout").generate([{"role": "user", "content": "x"}])
    with pytest.raises(RuntimeError, match="5xx"):
        await MockProvider(scenario="500").generate([{"role": "user", "content": "x"}])


@pytest.mark.asyncio
async def test_mock_rate_limit_can_be_triggered_after_a_successful_warmup() -> None:
    provider = MockProvider(scenario="429_on_account")
    events = [
        event async for event in provider.stream([{"role": "user", "content": "Проверь корзину"}])
    ]
    assert events[-1].response is not None

    with pytest.raises(RuntimeError, match="429"):
        async for _ in provider.stream(
            [{"role": "user", "content": "Проверь актуальное состояние моего аккаунта"}]
        ):
            pass


@pytest.mark.asyncio
async def test_mock_stream_can_disconnect() -> None:
    with pytest.raises(ConnectionError, match="disconnected"):
        async for _ in MockProvider(scenario="broken_stream").stream(
            [{"role": "user", "content": "x"}]
        ):
            pass


def test_tool_argument_assembly_validation() -> None:
    call = ToolCall("call-1", "lookup", '{"id": 3}')
    assert parse_tool_arguments(call) == {"id": 3}
    with pytest.raises(ValueError, match="valid JSON"):
        parse_tool_arguments(ToolCall("call-2", "lookup", "{"))


def test_malformed_and_duplicate_call_ids_get_distinct_correlation_ids():
    calls = GroqProvider._normalize_tool_calls(
        [
            ToolCall("same", "get_account", "{}"),
            ToolCall("same", "", "not-json"),
            ToolCall("", "search_knowledge", "{}"),
        ]
    )
    assert len({call.id for call in calls}) == 3
    assert calls[1].name == "__invalid_tool_name__"
    assert calls[1].arguments == "not-json"
