import asyncio
import json
import uuid

import httpx
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from app import main as api
from app.agent import engine
from app.llm.models import LLMResponse, StreamEvent, ToolCall
from app.rag import retrieval
from app.sse import StreamState, iter_events
from app.tools import nimbusdesk


async def test_stream_trace_covers_discard_rag_commit_and_done(monkeypatch):
    provider = TracerProvider()
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("test")
    monkeypatch.setattr(api, "agent_tracer", tracer)
    for module in (engine, retrieval, nimbusdesk):
        monkeypatch.setattr(module, "tracer", tracer)

    class TwoTurns:
        calls = 0

        async def stream(self, messages, tools):
            self.calls += 1
            if self.calls == 1:
                yield StreamEvent(text="Черновик")
                yield StreamEvent(
                    response=LLMResponse(
                        "Черновик",
                        tool_calls=[
                            ToolCall(
                                "test-call",
                                "search_knowledge",
                                json.dumps(
                                    {
                                        "query": "Каков лимит размера файла на Team?",
                                    }
                                ),
                            )
                        ],
                        finish_reason="tool_calls",
                    )
                )
                return
            await asyncio.sleep(0.01)
            yield StreamEvent(text="Итоговый ответ")
            yield StreamEvent(response=LLMResponse("Итоговый ответ", finish_reason="stop"))

    monkeypatch.setattr(api, "create_provider", lambda *_: TwoTurns())
    auth = {"Authorization": "Bearer test-token-alice"}
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api.app), base_url="http://agent"
        ) as client:
            dialog = (
                (await client.post("/v1/dialogs", json={}, headers=auth)).raise_for_status().json()
            )
            response = await client.post(
                f"/v1/dialogs/{dialog['conversation_id']}/messages",
                json={"message": "Лимит файла на Team TRACE-PRIVATE-9e7b4"},
                headers={**auth, "Idempotency-Key": str(uuid.uuid4())},
            )
            response.raise_for_status()
        events = list(iter_events(response.text.splitlines()))
        assert any(name == "discard" for name, _ in events)
        done = events[-1][1]
        assert events[-1][0] == "done" and done["status"] == "completed" and done["committed"]
        spans = [
            span
            for span in exporter.get_finished_spans()
            if f"{span.context.trace_id:032x}" == done["trace_id"]
        ]
        by_name = {span.name: span for span in spans}
        root = by_name["agent.http"]
        request = by_name["agent.user_request"]
        assert request.parent.span_id == root.context.span_id
        assert root.start_time <= request.start_time <= request.end_time <= root.end_time
        attrs = request.attributes
        assert (
            0
            <= attrs["agent.ttft_ms"]
            < attrs["agent.ttft_committed_ms"]
            <= attrs["agent.end_to_end_ms"]
        )
        assert attrs["agent.status"] == "completed"
        assert attrs["agent.response.committed"]
        assert by_name["agent.response.commit"].attributes["commit.status"] == "completed"
        turns = [span for span in spans if span.name == "agent.llm_turn"]
        assert len(turns) == 2
        assert {span.attributes["llm.call_number"] for span in turns} == {1, 2}
        assert all(len(span.attributes["llm.input_sha256"]) == 64 for span in turns)
        assert len({span.attributes["llm.input_sha256"] for span in turns}) == 2
        assert all("agent.context.safe_snapshot" in span.attributes for span in turns)
        rag = by_name["rag.retrieval"].attributes
        chunks = json.loads(rag["rag.retrieved_chunks"])
        context = json.loads(rag["rag.context_chunks"])

        def keys(rows):
            return {(r["document_id"], r["version"], r["chunk_id"]) for r in rows}

        assert chunks and keys(context) <= keys(chunks)
        assert all(
            "TRACE-PRIVATE-9e7b4" not in span.to_json() and "test-token-alice" not in span.to_json()
            for span in spans
        )
    finally:
        provider.shutdown()


async def test_streamed_fullwidth_citation_commits_canonical_answer(monkeypatch):
    class TwoTurns:
        calls = 0

        async def stream(self, messages, tools):
            self.calls += 1
            if self.calls == 1:
                yield StreamEvent(
                    response=LLMResponse(
                        "",
                        tool_calls=[
                            ToolCall(
                                "citation-search",
                                "search_knowledge",
                                json.dumps(
                                    {
                                        "query": "Каков лимит размера файла на Team?",
                                    }
                                ),
                            )
                        ],
                        finish_reason="tool_calls",
                    )
                )
                return
            sources = json.loads(messages[-1]["content"])["data"]["sources"]
            assert sources
            self.source = sources[0]
            text = f"Сведения: 【{self.source[1:-1]}】."
            yield StreamEvent(text=text)
            yield StreamEvent(response=LLMResponse(text, finish_reason="stop"))

    model = TwoTurns()
    monkeypatch.setattr(api, "create_provider", lambda *_: model)
    auth = {"Authorization": "Bearer test-token-alice"}
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url="http://agent"
    ) as client:
        dialog = (await client.post("/v1/dialogs", json={}, headers=auth)).raise_for_status().json()
        path = f"/v1/dialogs/{dialog['conversation_id']}"
        response = await client.post(
            path + "/messages",
            json={"message": "Каков лимит размера файла на Team?"},
            headers={**auth, "Idempotency-Key": str(uuid.uuid4())},
        )
        response.raise_for_status()
        persisted = (await client.get(path, headers=auth)).raise_for_status().json()
    events = list(iter_events(response.text.splitlines()))
    state = StreamState()
    for name, data in events:
        state.feed(name, data)
    assert model.calls == 2
    assert any(name == "delta" and "【" in data["text"] for name, data in events)
    assert any(name == "discard" and data["generation_id"] == "turn-2" for name, data in events)
    assert state.finish() == (True, None)
    assert state.committed_generation == "final"
    assert state.answer == f"Сведения: {model.source}."
    commit_id = next(data["message_id"] for name, data in events if name == "commit")
    row = next(row for row in persisted["messages"] if row["message_id"] == commit_id)
    assert row["content"] == state.answer and row["status"] == "completed"
