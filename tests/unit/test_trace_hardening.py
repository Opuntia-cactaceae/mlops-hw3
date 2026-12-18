import json
from types import SimpleNamespace

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from app.model_inputs import evidence, safe_snapshot


def test_snapshot_contains_reviewed_context_without_raw_secrets():
    secret = "DO-NOT-EXPORT-46a13cdb"
    approved = "Поддерживает ли Team файл размером 1030 МиБ?"
    messages = [
        {"role": "user", "content": approved + " Bearer " + secret},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": secret,
                    "function": {
                        "name": "search_knowledge",
                        "arguments": json.dumps(
                            {
                                "query": approved,
                                "authorization": secret,
                            }
                        ),
                    },
                },
            ],
        },
        {
            "role": "tool",
            "tool_call_id": secret,
            "content": json.dumps(
                {
                    "ok": True,
                    "data": {"status": "found", "context": "Team — 1024 МиБ " + secret},
                }
            ),
        },
    ]
    tools = [{"function": {"name": "search_knowledge"}}]
    before = json.dumps(messages, sort_keys=True)
    snapshot = safe_snapshot(messages, tools, [approved])
    raw = json.dumps(snapshot, ensure_ascii=False)
    assert secret not in raw and "authorization" not in raw and "Bearer" not in raw
    assert approved in raw and "Team — 1024 МиБ" in raw
    assert (
        snapshot["messages"][1]["tool_calls"][0]["ref"] == snapshot["messages"][2]["tool_call_ref"]
    )
    assert json.dumps(messages, sort_keys=True) == before
    assert evidence(messages)["message_count"] == 3


def test_snapshot_size_is_bounded_and_omissions_are_explicit():
    phrase = "Публичный синтетический пример " * 20
    messages = [{"role": "user", "content": phrase} for _ in range(100)]
    snapshot = safe_snapshot(messages, [], [phrase])
    assert len(json.dumps(snapshot, ensure_ascii=False).encode()) <= 24000
    assert snapshot["omitted_messages"] > 0
    assert snapshot["omitted_messages"] + len(snapshot["messages"]) == 100
    assert snapshot["messages"][-1]["index"] == 99


@pytest.mark.asyncio
async def test_http_span_covers_stream_and_restores_deadline(monkeypatch):
    from app import main as api
    from app.runtime import DEADLINE

    provider = TracerProvider()
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("test")
    monkeypatch.setattr(api, "agent_tracer", tracer)
    sent = []

    async def downstream(scope, receive, send):
        assert DEADLINE.get() is None
        DEADLINE.set(12345.0)
        await send({"type": "http.response.start", "status": 200, "headers": []})
        with tracer.start_as_current_span("stream-child"):
            await send({"type": "http.response.body", "body": b"data", "more_body": True})
        await send({"type": "http.response.body", "body": b"", "more_body": False})

    async def send(message):
        assert not any(span.name == "agent.http" for span in exporter.get_finished_spans())
        sent.append(message)

    token = DEADLINE.set(999.0)
    try:
        scope = {"type": "http", "headers": [(b"x-request-id", b"test-id")]}
        await api.RequestIdMiddleware(downstream)(scope, None, send)
        assert DEADLINE.get() == 999.0
        assert (b"x-request-id", b"test-id") in sent[0]["headers"]
        spans = {span.name: span for span in exporter.get_finished_spans()}
        parent, child = spans["agent.http"], spans["stream-child"]
        assert (b"x-trace-id", f"{parent.context.trace_id:032x}".encode()) in sent[0]["headers"]
        assert child.parent.span_id == parent.context.span_id
        assert parent.start_time <= child.start_time <= child.end_time <= parent.end_time
    finally:
        DEADLINE.reset(token)
        provider.shutdown()


@pytest.mark.asyncio
async def test_attempt_trace_records_retry_usage_and_safe_error(monkeypatch):
    from app.config import Settings
    from app.llm import client as client_module
    from app.llm.groq import ProviderError
    from app.llm.models import LLMResponse, StreamEvent

    tracer_provider = TracerProvider()
    exporter = InMemorySpanExporter()
    tracer_provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(client_module, "tracer", tracer_provider.get_tracer("test"))

    class Ledger:
        async def admit(self, estimated):
            return SimpleNamespace(estimated_tokens=estimated)

        async def settle(self, charge, actual):
            pass

    class Provider:
        calls = 0

        async def stream(self, messages, tools):
            self.calls += 1
            if self.calls == 1:
                raise ProviderError("secret-NEVER-TRACE", 429, {"retry-after": "0"})
            yield StreamEvent(text="answer")
            yield StreamEvent(
                response=LLMResponse(
                    "answer",
                    prompt_tokens=10,
                    completion_tokens=4,
                    finish_reason="stop",
                )
            )

    settings = Settings(llm_model="openai/gpt-oss-20b", llm_max_retries=1)
    client = client_module.BudgetedLLMClient(Provider(), settings, Ledger())
    try:
        events = [event async for event in client.stream([{"role": "user", "content": "test"}])]
        assert events[-1].response.http_attempts == 2
        spans = sorted(
            exporter.get_finished_spans(), key=lambda span: span.attributes["llm.attempt"]
        )
        first, second = [span.attributes for span in spans]
        assert first["llm.status"] == "failed" and first["llm.http_status"] == 429
        assert first["llm.retry_scheduled"] and first["llm.usage_unknown"]
        assert first["llm.usage_source"] == "local_estimate"
        assert first["llm.cost_unavailable_reason"] == "provider_usage_missing_estimate_only"
        assert "llm.ttft_ms" not in first
        assert second["llm.status"] == "completed" and second["llm.is_retry"]
        assert second["llm.usage_source"] == "provider"
        assert second["llm.prompt_tokens"] == 10 and second["llm.completion_tokens"] == 4
        assert (
            second["llm.ttft_ms"] >= 0
            and second["llm.provider_elapsed_ms"] >= second["llm.ttft_ms"]
        )
        assert json.loads(second["llm.cost_estimate"])["usage_known"]
        assert all("secret-NEVER-TRACE" not in span.to_json() for span in spans)
    finally:
        tracer_provider.shutdown()


def test_generation_trace_parameters_match_provider_payload():
    from app.config import Settings
    from app.llm.client import generation_parameters
    from app.llm.groq import GroqProvider

    provider = GroqProvider.__new__(GroqProvider)
    provider.settings = Settings()
    tools = [{"function": {"name": "get_account"}}]
    params = provider._params([], tools)
    expected = {
        key: value
        for key, value in params.items()
        if key not in {"model", "messages", "tools", "extra_body"}
    }
    expected.update(params["extra_body"], stream=True, stream_options={"include_usage": True})
    assert generation_parameters(provider.settings, tools, streaming=True) == expected
