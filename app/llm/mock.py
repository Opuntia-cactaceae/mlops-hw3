import asyncio
import json
from collections.abc import AsyncIterator, Sequence

from app.llm.groq import ProviderError
from app.llm.models import LLMResponse, StreamEvent, ToolCall


class MockProvider:
    """Deterministic infrastructure provider; it does not model support-agent quality."""

    def __init__(
        self, scenario: str = "success", chunk_size: int = 12, delay_per_chunk: float = 0
    ) -> None:
        self.scenario = scenario
        self.chunk_size = chunk_size
        self.delay_per_chunk = delay_per_chunk
        self.call_count = 0

    def _rate_limited(self, messages: Sequence[dict[str, str]]) -> bool:
        if self.scenario == "429":
            return True
        return self.scenario == "429_on_account" and any(
            message.get("role") == "user" and "аккаунта" in message.get("content", "").casefold()
            for message in messages
        )

    def _response(self, messages: Sequence[dict[str, str]]) -> LLMResponse:
        if self._rate_limited(messages):
            raise ProviderError("mock HTTP 429", 429, {"retry-after": "0"})
        if self.scenario == "500":
            raise ProviderError("mock HTTP 5xx", 503, retryable=True)
        if self.scenario == "timeout":
            raise TimeoutError("mock provider timed out")
        if self.scenario in {"tool_error_recovery", "unknown_tool_recovery"}:
            if any(
                message.get("role") == "tool"
                or "Invalid or unknown tool calls" in str(message.get("content", ""))
                for message in messages
            ):
                return LLMResponse(
                    text="Controlled tool error received; continuing with available evidence."
                )
            call = (
                ToolCall("fault-tool-1", "unknown_tool", "{}")
                if self.scenario == "unknown_tool_recovery"
                else ToolCall("fault-tool-1", "get_ticket", '{"ticket_id":"T999999999999999"}')
            )
            return LLMResponse(text="", tool_calls=[call])
        if self.scenario == "invalid":
            return LLMResponse(text="", tool_calls=[ToolCall("call-1", "unknown", "{")])
        if self.scenario in {"tool", "tool_sequence", "sequential_tools"}:
            completed_tools = [message for message in messages if message.get("role") == "tool"]
            if self.scenario == "tool" and not completed_tools:
                user_text = next(
                    (
                        message.get("content", "")
                        for message in reversed(messages)
                        if message.get("role") == "user"
                    ),
                    "",
                )
                return LLMResponse(
                    text="",
                    tool_calls=[
                        ToolCall(
                            "call-1", "search_knowledge", json.dumps({"query": user_text[:1000]})
                        )
                    ],
                )
            if self.scenario == "tool_sequence" and not completed_tools:
                return LLMResponse(
                    text="",
                    tool_calls=[
                        ToolCall(
                            "call-1", "search_knowledge", json.dumps({"query": "правила сервиса"})
                        ),
                        ToolCall("call-2", "get_account", "{}"),
                    ],
                )
            if self.scenario == "sequential_tools":
                if not completed_tools:
                    return LLMResponse(
                        text="",
                        tool_calls=[
                            ToolCall(
                                "call-1",
                                "search_knowledge",
                                json.dumps({"query": "правила сервиса"}),
                            )
                        ],
                    )
                if len(completed_tools) == 1:
                    return LLMResponse(
                        text="",
                        tool_calls=[ToolCall("call-2", "get_account", "{}")],
                    )
        if self.scenario == "malformed":
            return LLMResponse(text="", tool_calls=[ToolCall("call-1", "search_knowledge", "{")])
        if self.scenario == "broken_stream":
            return LLMResponse(text="", model="mock-v1")
        prompt = next(
            (message["content"] for message in reversed(messages) if message["role"] == "user"), ""
        )
        tool_context = (
            "; использованы результаты инструментов"
            if any(message.get("role") == "tool" for message in messages)
            else ""
        )
        return LLMResponse(text=f"Mock response: {prompt}{tool_context}".strip())

    async def generate(
        self, messages: Sequence[dict[str, str]], tools: list[dict] | None = None
    ) -> LLMResponse:
        self.call_count += 1
        if self.delay_per_chunk:
            await asyncio.sleep(self.delay_per_chunk)
        await asyncio.sleep(0)
        response = self._response(messages)
        response.http_attempts = 0
        return response

    async def stream(
        self, messages: Sequence[dict[str, str]], tools: list[dict] | None = None
    ) -> AsyncIterator[StreamEvent]:
        self.call_count += 1
        if self.scenario == "429_on_account" and self._rate_limited(messages):
            await asyncio.sleep(self.delay_per_chunk)
        response = self._response(messages)
        response.http_attempts = 0
        if response.tool_calls:
            yield StreamEvent(
                tool_call_deltas=[
                    {"index": index, "id": call.id, "name": call.name, "arguments": call.arguments}
                    for index, call in enumerate(response.tool_calls)
                ],
                response=response,
            )
            return
        if self.scenario == "broken_stream":
            raise ConnectionError("mock stream disconnected")
        for start in range(0, len(response.text), self.chunk_size):
            await asyncio.sleep(self.delay_per_chunk)
            yield StreamEvent(text=response.text[start : start + self.chunk_size])
        yield StreamEvent(response=response)
