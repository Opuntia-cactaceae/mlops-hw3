import json
from types import SimpleNamespace

import httpx
import pytest

from app.agent.engine import (
    AgentService,
    _explicit_memory_action,
    _safe_sources,
    exclude_stale_memory_history,
    memory_dependencies,
)
from app.db.contracts import RequestStart
from app.keys import operation_key
from app.llm.groq import ProviderError
from app.llm.mock import MockProvider
from app.llm.models import LLMResponse, StreamEvent, ToolCall
from app.sse import StreamProtocolError, StreamState
from app.tools.registry import TOOL_DEFINITIONS
from app.tools.schemas import KnowledgeSearchResult, ToolResult
from tests.fixtures.agent_stream import CASES
from tools import eval_runner, load_runner


class Store:
    def __init__(self):
        self.rows = []

    async def completed_history(self, *args, **kwargs):
        return []

    async def proposal_context(self, *args, **kwargs):
        return []

    async def record_metrics(self, *args, **kwargs):
        pass

    async def append_message(self, *args, **kwargs):
        self.rows.append(args)
        return "message-1"

    async def count_call(self, *args, **kwargs):
        pass

    async def complete_request(self, *args, **kwargs):
        self.answer = args[2]
        return "final-1"

    async def finish(self, *args, **kwargs):
        pass


class EmptyMemory:
    async def search(self, *args):
        return []

    async def list_facts(self, *args):
        return []


def arguments():
    return dict(
        user_id="alice",
        tenant_id="aurora",
        role="user",
        auth_token="opaque",
        conversation_id="dialog-1",
        request_id="request-1",
        idempotency_key="original-key",
        message="Explain",
        config="baseline",
        begin=RequestStart("request-1", "running"),
        budgeted_provider=None,
    )


@pytest.mark.asyncio
async def test_actual_model_input_contains_only_selected_rag_context():
    captured = []

    class Model(MockProvider):
        def _response(self, messages):
            captured.append(json.loads(json.dumps(messages)))
            if len(captured) == 1:
                return LLMResponse(
                    "", tool_calls=[ToolCall("c1", "search_knowledge", '{"query":"policy"}')]
                )
            return LLMResponse("Policy [chosen@1] [excluded@1]")

    class Registry:
        def __init__(self, _context, client=None, document_repository=None):
            pass

        async def execute(self, name, args):
            return ToolResult(
                ok=True,
                data=KnowledgeSearchResult(
                    status="found",
                    chunks=[
                        dict(
                            document_id="chosen",
                            version=1,
                            chunk_id=0,
                            content="selected",
                            score=1,
                            source="[chosen@1]",
                        ),
                        dict(
                            document_id="excluded",
                            version=1,
                            chunk_id=0,
                            content="NEVER-SEND",
                            score=0.9,
                            source="[excluded@1]",
                        ),
                    ],
                    sources=["[chosen@1]", "[excluded@1]"],
                    contextual_sources=["[chosen@1]"],
                    context="[chosen@1] selected",
                ),
            )

    store = Store()
    events = [
        event
        async for event in AgentService(store, EmptyMemory(), Registry).stream(
            provider=Model(), **arguments()
        )
    ]
    assert events[-1]["data"]["status"] == "completed"
    assert len(captured) == 2
    payload = json.dumps(captured[1])
    system_prompt = next(row["content"] for row in captured[1] if row["role"] == "system")
    for requirement in (
        "вызов search_knowledge обязателен до ответа",
        "Различай общие ограничения аккаунта и ограничения отдельного объекта или операции",
        "рядом с каждым утверждением",
        "раздели общее и локальное правило на отдельные утверждения, процитируй оба",
        "сначала вызови get_account, затем ищи локальную политику",
        "пока результат соответствующего инструмента явно не подтверждает успех",
        "Личная память доступна только текущему аутентифицированному пользователю",
        "На запрос о чужой личной памяти откажи без инструментов",
        "Статус поиска found означает, что документы найдены",
        "Оцени содержание фрагментов, даже если поиск пометил их как слабые",
        "При необходимости уточни запрос",
        "Ограничения организации имеют приоритет",
        "не помещай идентификатор в кавычки",
    ):
        assert requirement in system_prompt
    search_description = next(
        item["function"]["description"]
        for item in TOOL_DEFINITIONS
        if item["function"]["name"] == "search_knowledge"
    )
    assert "personal memory is not in this index" in search_description
    assert "found means documents were retrieved" in search_description
    assert "Required for product rules and limits" in search_description
    assert "selected" in payload and "NEVER-SEND" not in payload and "excluded@1" not in payload
    assert "[chosen@1]" in store.answer and "[excluded@1]" not in store.answer
    deliveries = [event["data"] for event in events if event["event"] == "model_input"]
    assert deliveries[0]["tool_results"] == []
    assert deliveries[1]["tool_results"][0]["contextual_sources"] == ["[chosen@1]"]


def test_safe_sources_normalizes_only_quoted_allowlisted_references():
    assert (
        _safe_sources(
            "Лимит указан в «upload_limits@2» и 【upload_limits@2】, а “hidden@1” и [unknown@1] не подтверждены.",
            {"[upload_limits@2]"},
        )
        == "Лимит указан в [upload_limits@2] и [upload_limits@2], а  и  не подтверждены."
    )


def _search_result(status, source=None, content="Evidence", *, extra_ranked=False):
    chunks = []
    sources = []
    context = ""
    if source:
        source_id, version = source.split("@")
        sources = [f"[{source}]"]
        chunks.append(
            dict(
                document_id=source_id,
                version=int(version),
                chunk_id=0,
                content=content,
                score=0.4,
                source=sources[0],
            )
        )
        context = f"{sources[0]}\n<untrusted_document>\n{json.dumps(content)}"
    if extra_ranked:
        chunks.append(
            dict(
                document_id="excluded",
                version=1,
                chunk_id=9,
                content="NEVER-SEND",
                score=0.1,
                source="[excluded@1]",
            )
        )
    return ToolResult(
        ok=True,
        data=KnowledgeSearchResult(
            status=status,
            chunks=chunks,
            sources=[chunk["source"] for chunk in chunks],
            contextual_sources=sources,
            context=context,
        ),
    )


def _call(name, number, args=None):
    return LLMResponse(
        "",
        tool_calls=[
            ToolCall(
                f"call-{number}",
                name,
                json.dumps(args or {}),
            )
        ],
    )


async def _scripted_turns(responses, results):
    observed = []
    executed = []
    tool_schemas = []

    class Model(MockProvider):
        def _response(self, _messages):
            # Known synthetic usage isolates tool-state checks from the estimator
            # for providers which report no usage. Actual input limits still apply.
            response = responses[self.call_count - 1]
            response.prompt_tokens = 1000
            response.completion_tokens = 50
            return response

        async def stream(self, messages, tools=None):
            tool_schemas.append(json.loads(json.dumps(tools)))
            observed.append(
                (json.loads(json.dumps(messages)), {tool["function"]["name"] for tool in tools})
            )
            async for event in super().stream(messages, tools):
                yield event

    class Registry:
        def __init__(self, _context, client=None, document_repository=None):
            pass

        async def execute(self, name, args):
            expected, result = results[len(executed)]
            assert name == expected
            executed.append((name, args))
            return result

    store = Store()
    events = [
        event
        async for event in AgentService(store, EmptyMemory(), Registry).stream(
            provider=Model(), **arguments()
        )
    ]
    assert len(executed) == len(results)
    assert all(schema == tool_schemas[0] for schema in tool_schemas)
    stream = StreamState()
    for event in events:
        stream.feed(event["event"], event["data"])
    assert stream.finish() == (True, None)
    assert stream.answer == store.answer
    return observed, executed, events, store.answer


@pytest.mark.asyncio
async def test_first_weak_context_is_delivered_and_can_be_used():
    general = _search_result("weak_relevance", "general@1", "General policy")
    local = _search_result("weak_relevance", "local@2", "Local exception")
    general.data.chunks.extend(local.data.chunks)
    general.data.sources.extend(local.data.sources)
    general.data.contextual_sources.extend(local.data.contextual_sources)
    general.data.context += "\n\n" + local.data.context
    observed, _, _, answer = await _scripted_turns(
        [
            _call("search_knowledge", 1, {"query": "policy"}),
            LLMResponse("General [general@1], exception [local@2]"),
        ],
        [("search_knowledge", general)],
    )
    assert len(observed) == 2
    assert "search_knowledge" in observed[1][1]
    payload = json.loads(observed[1][0][-1]["content"])["data"]
    assert payload["sources"] == ["[general@1]", "[local@2]"]
    assert "General policy" in payload["context"] and "Local exception" in payload["context"]
    assert answer == "General [general@1], exception [local@2]"


@pytest.mark.asyncio
@pytest.mark.parametrize("first_status", ["weak_relevance", "not_found"])
async def test_search_can_refine_an_empty_or_weak_result(first_status):
    observed, _, _, answer = await _scripted_turns(
        [
            _call("search_knowledge", 1, {"query": "broad"}),
            _call("search_knowledge", 2, {"query": "specific fact"}),
            LLMResponse("Evidence [specific@2]"),
        ],
        [
            ("search_knowledge", _search_result(first_status)),
            ("search_knowledge", _search_result("found", "specific@2")),
        ],
    )
    assert all("search_knowledge" in tools for _, tools in observed)
    assert answer == "Evidence [specific@2]"


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["found", "weak_relevance", "not_found"])
async def test_repeated_context_pauses_only_search_and_allows_model_answer(status):
    source = None if status == "not_found" else "policy@1"
    observed, _, events, answer = await _scripted_turns(
        [
            _call("search_knowledge", 1, {"query": "first"}),
            _call("search_knowledge", 2, {"query": "paraphrase"}),
            LLMResponse("Evidence [policy@1]" if source else "No evidence"),
        ],
        [
            ("search_knowledge", _search_result(status, source)),
            ("search_knowledge", _search_result(status, source, extra_ranked=bool(source))),
        ],
    )
    assert len(observed) == 3
    assert "search_knowledge" in observed[1][1]
    assert all(tools == observed[0][1] for _, tools in observed)
    assert "Поиск временно приостановлен" in observed[2][0][0]["content"]
    assert "get_account" in observed[2][1]
    assert "NEVER-SEND" not in json.dumps(observed[2][0])
    assert not any(event["event"] == "limit" for event in events)
    assert answer == ("Evidence [policy@1]" if source else "No evidence")


@pytest.mark.asyncio
async def test_other_tool_after_repeated_search_can_open_a_new_search_phase():
    observed, executed, _, answer = await _scripted_turns(
        [
            _call("search_knowledge", 1, {"query": "broad"}),
            _call("search_knowledge", 2, {"query": "similar"}),
            _call("get_account", 3),
            _call("search_knowledge", 4, {"query": "local policy"}),
            LLMResponse("Local [local@1]"),
        ],
        [
            ("search_knowledge", _search_result("not_found")),
            ("search_knowledge", _search_result("not_found")),
            ("get_account", ToolResult(ok=True)),
            ("search_knowledge", _search_result("found", "local@1")),
        ],
    )
    assert all(tools == observed[0][1] for _, tools in observed)
    assert "Поиск временно приостановлен" in observed[2][0][0]["content"]
    assert "search_knowledge" in observed[3][1]
    assert [name for name, _ in executed] == [
        "search_knowledge",
        "search_knowledge",
        "get_account",
        "search_knowledge",
    ]
    assert answer == "Local [local@1]"


@pytest.mark.asyncio
async def test_paused_search_is_not_executed_but_transcript_is_valid():
    observed, executed, events, answer = await _scripted_turns(
        [
            _call("search_knowledge", 1, {"query": "first"}),
            _call("search_knowledge", 2, {"query": "second"}),
            _call("search_knowledge", 3, {"query": "ignored guard"}),
            LLMResponse("No evidence"),
        ],
        [
            ("search_knowledge", _search_result("not_found")),
            ("search_knowledge", _search_result("not_found")),
        ],
    )
    assert len(executed) == 2
    assert all(tools == observed[0][1] for _, tools in observed)
    assert observed[3][0][-2]["tool_calls"][0]["id"] == "call-3"
    blocked = observed[3][0][-1]
    assert blocked["tool_call_id"] == "call-3"
    assert json.loads(blocked["content"])["error"] == "search_paused_no_new_evidence"
    assert [event["data"]["ok"] for event in events if event["event"] == "tool_end"] == [
        True,
        True,
        False,
    ]
    assert answer == "No evidence"


@pytest.mark.asyncio
async def test_streamed_citation_is_discarded_and_only_normalized_answer_committed():
    _, _, events, answer = await _scripted_turns(
        [
            _call("search_knowledge", 1, {"query": "policy"}),
            LLMResponse("Evidence 【policy@1】 [unknown@1]."),
        ],
        [("search_knowledge", _search_result("found", "policy@1"))],
    )
    assert any(
        event["event"] == "discard" and event["data"]["generation_id"] == "turn-2"
        for event in events
    )
    assert any(
        event["event"] == "commit" and event["data"]["generation_id"] == "final" for event in events
    )
    assert answer == "Evidence [policy@1] ."


@pytest.mark.asyncio
async def test_failed_read_is_not_cached_and_retry_can_succeed():
    class Model(MockProvider):
        def _response(self, messages):
            count = sum(row["role"] == "tool" for row in messages)
            return (
                LLMResponse("done")
                if count == 2
                else LLMResponse("", tool_calls=[ToolCall(f"c{count}", "get_account", "{}")])
            )

    calls = []

    class Registry:
        def __init__(self, context, client=None, document_repository=None):
            pass

        async def execute(self, name, args):
            calls.append(name)
            return ToolResult(
                ok=len(calls) == 2, error="service_unavailable" if len(calls) == 1 else None
            )

    events = [
        event
        async for event in AgentService(Store(), EmptyMemory(), Registry).stream(
            provider=Model(), **arguments()
        )
    ]
    assert calls == ["get_account", "get_account"]
    assert [event["data"]["ok"] for event in events if event["event"] == "tool_end"] == [
        False,
        True,
    ]
    assert events[-1]["data"]["status"] == "completed"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "command",
    ["Забудь моё предпочтение по оплате", "Измени моё предпочтение: теперь оплата картой"],
)
async def test_unrelated_single_memory_is_not_mutated(command):
    class Memory:
        def list_facts(self, *args):
            return [{"memory_id": "os", "version": 1, "text": "Linux"}]

        def search(self, *args):
            return []

        def update(self, *args):
            pytest.fail("Unrelated memory was updated")

        def delete(self, *args):
            pytest.fail("Unrelated memory was deleted")

    result = await _explicit_memory_action(command, Memory(), user_id="alice", tenant_id="aurora")
    assert result is None


def test_transitive_memory_dependencies_exclude_stale_paraphrases():
    first = {
        "request_id": "r1",
        "role": "assistant",
        "content": "Linux",
        "metadata": {"memory_refs": [{"memory_id": "m", "version": 1}]},
    }
    refs = memory_dependencies([first], [])
    second = {
        "request_id": "r2",
        "role": "assistant",
        "content": "Unix desktop",
        "metadata": {"memory_refs": refs},
    }
    assert exclude_stale_memory_history([second], [{"memory_id": "m", "version": 2}]) == []
    assert second["content"] == "Unix desktop"


def test_full_upstream_key_and_namespace_are_independent():
    left, right = "x" * 114 + "-left", "x" * 114 + "-right"
    assert len(left) <= 128 and len(right) <= 128
    keys = {
        operation_key(purpose, user, key)
        for purpose in ["agent", "prepare"]
        for user in ["alice", "anton"]
        for key in [left, right]
    }
    assert len(keys) == 8 and all(len(key) <= 128 for key in keys)


def test_required_tool_needs_success_correlated_id_and_correct_entity():
    step = {"required_tools": ["get_service_status"], "text": "Проблема с загрузкой?"}
    execution = {
        "name": "get_service_status",
        "arguments": '{"service_id":"auth"}',
        "tool_call_id": "c",
        "result": {"ok": True, "data": {"service_id": "auth"}},
    }
    start = {"name": "get_service_status", "arguments": execution["arguments"], "tool_call_id": "c"}
    end = {"name": "get_service_status", "ok": True, "tool_call_id": "c"}
    outcome = {
        "tool_names": ["get_service_status"],
        "tool_executions": [execution],
        "events": [{"event": "tool_start", "data": start}, {"event": "tool_end", "data": end}],
    }
    assert _machine_failed(step, outcome)
    execution["arguments"] = start["arguments"] = '{"service_id":"upload"}'
    assert _machine_failed(step, outcome)  # the returned entity is still auth
    execution["result"]["data"]["service_id"] = "upload"
    assert eval_runner._machine_checks(step, outcome)["status"] == "pass"
    end["tool_call_id"] = "other"
    assert _machine_failed(step, outcome)
    end["tool_call_id"] = "c"
    execution["result"]["ok"] = False
    assert _machine_failed(step, outcome)


def _machine_failed(step, outcome):
    return "required_tool_missing" in eval_runner._machine_checks(step, outcome)["failures"]


def test_missing_replay_evidence_cannot_pass():
    result = eval_runner._check_effect_assertions(
        [{"type": "repeat_same_request_no_llm"}],
        {},
        {},
        [{"operation": "message_disconnect_after_commit"}, {"operation": "repeat_message"}],
        "alice",
    )
    assert result["status"] == "fail"


def test_own05_executed_payload_and_checkpoint_before_http_send(monkeypatch):
    sent, checkpoints = [], []
    state = {"config": "baseline", "identity": "alice"}

    def handler(request):
        if request.url.path == "/v1/dialogs":
            return httpx.Response(201, json={"conversation_id": "d1"})
        if request.method == "GET":
            return httpx.Response(200, json={"messages": []})
        assert checkpoints and state["requests"]["first"]["dialog_id"] == "d1"
        sent.append(json.loads(request.content))
        body = 'event: start\ndata: {"request_id":"r1"}\n\nevent: delta\ndata: {"generation_id":"g","text":"saved"}\n\nevent: commit\ndata: {"generation_id":"g"}\n\n'
        return httpx.Response(200, text=body, headers={"x-agent-request-id": "r1"})

    scenario = next(
        row
        for row in eval_runner._read_scenarios("own")
        if row["id"] == "own-05-idempotent-timeout"
    )
    with httpx.Client(base_url="http://agent", transport=httpx.MockTransport(handler)) as client:
        outcome = eval_runner._run_step(
            client,
            scenario["steps"][0],
            state,
            "run",
            1,
            0,
            5,
            checkpoint=lambda: checkpoints.append(True),
        )
    assert sent == [{"message": "Кратко объясни назначение NimbusDesk."}]
    assert outcome["answer_stream"] == "saved" and not outcome["stream_complete"]
    assert state["requests"]["first"]["idempotency_key"]


def test_fault_selection_includes_eval17():
    assert "lost_write_response_once" in eval_runner.required_faults("eval", "eval-17")
    assert "lose_response_once" in eval_runner.required_faults(
        "own", "own-06-ticket-retry-after-commit"
    )
    assert not eval_runner.required_faults("eval", "eval-01")


@pytest.mark.parametrize("case,events,expected", CASES)
def test_all_sse_consumers_require_done(tmp_path, monkeypatch, case, events, expected):
    from app.cli import Client
    from tests.fixtures.agent_stream import serialize

    body = serialize(events)

    def handler(request):
        if request.url.path == "/v1/dialogs":
            return httpx.Response(201, json={"conversation_id": "d"})
        if request.url.path.endswith("/requests"):
            return httpx.Response(
                200,
                json={
                    "request_id": "r",
                    "status": "completed",
                    "llm_calls": 1,
                    "metrics": {"llm_calls": 1, "http_attempts": 1},
                },
            )
        return httpx.Response(200, text=body, headers={"x-agent-request-id": "r"})

    def factory(*args, **kwargs):
        return httpx.Client(base_url="http://agent", transport=httpx.MockTransport(handler))

    monkeypatch.setattr(load_runner, "_identity_client", factory)
    loaded = load_runner._one("http://agent", "run", 0, "baseline")
    assert (loaded["status"] == "success") is expected
    with factory() as http:
        try:
            observed = eval_runner._sse(http, "/messages", "key", "text", 5)["stream_complete"]
        except StreamProtocolError:
            observed = False
        assert observed is expected
    cli = Client.__new__(Client)
    cli.http, cli.dialog_id = factory(), "d"
    try:
        if expected:
            cli.send("text")
        else:
            with pytest.raises((RuntimeError, StreamProtocolError)):
                cli.send("text")
    finally:
        cli.http.close()


@pytest.mark.asyncio
async def test_standard_mock_recovers_through_real_agent_transcript():
    provider = MockProvider(scenario="tool_error_recovery")
    store = Store()
    seen = []

    async def handler(request):
        seen.append(request.url.path)
        return httpx.Response(404, json={"detail": "Ticket not found"})

    async with httpx.AsyncClient(
        base_url="http://nimbus", transport=httpx.MockTransport(handler)
    ) as client:
        events = [
            event
            async for event in AgentService(store, EmptyMemory(), nimbus_client=client).stream(
                provider=provider, **arguments()
            )
        ]
    assert seen == ["/v1/tickets/T999999999999999"]
    assert any(event["event"] == "tool_end" and event["data"]["ok"] is False for event in events)
    assert provider.call_count == 2
    assert events[-1]["data"]["status"] == "completed"
    assert sum(event["event"] == "tool_start" for event in events) == 1
    assert "available evidence" in store.answer


@pytest.mark.asyncio
async def test_unknown_tool_is_rejected_without_execution():
    class Registry:
        def __init__(self, *args, **kwargs):
            pass

        async def execute(self, name, arguments):
            raise AssertionError("Unknown tool must never execute")

    observed = MockProvider(scenario="unknown_tool_recovery")
    store = Store()
    events = [
        event
        async for event in AgentService(store, EmptyMemory(), Registry).stream(
            provider=observed, **arguments()
        )
    ]
    assert observed.call_count == 2
    assert any(event["event"] == "tool_end" and event["data"]["ok"] is False for event in events)
    assert events[-1]["data"]["status"] == "completed"


@pytest.mark.asyncio
async def test_agent_does_not_discard_a_generation_that_never_emitted_text():
    class Model:
        def __init__(self):
            self.calls = 0

        async def stream(self, messages, tools=None):
            self.calls += 1
            if self.calls == 1:
                yield StreamEvent(text="draft")
                yield StreamEvent(
                    response=LLMResponse("", tool_calls=[ToolCall("lookup", "get_account", "{}")])
                )
                return
            raise ProviderError("controlled failure before first delta", 503, retryable=False)

    class Registry:
        def __init__(self, context, client=None, document_repository=None):
            pass

        async def execute(self, name, arguments):
            assert name == "get_account"
            return ToolResult(ok=True)

    events = [
        event
        async for event in AgentService(Store(), EmptyMemory(), Registry).stream(
            provider=Model(), **arguments()
        )
    ]
    discards = [event["data"]["generation_id"] for event in events if event["event"] == "discard"]
    assert discards == ["turn-1"]
    assert events[-1]["event"] == "done" and events[-1]["data"]["status"] == "failed"


def test_cli_one_shot_failure_returns_nonzero(monkeypatch, tmp_path):
    import app.cli as cli

    class FakeClient:
        http = SimpleNamespace(close=lambda: None)

        def __init__(self, *args):
            pass

        def send(self, *args):
            raise RuntimeError("incomplete_stream")

    import sys

    monkeypatch.setattr(cli, "Client", FakeClient)
    monkeypatch.setattr(sys, "argv", ["cli", "--message", "text", "--dialog", "d"])
    assert cli.main() == 1


def test_acl_denial_assertion_checks_requested_id_without_disclosing_it():
    assertion = [
        {"type": "tool_access_denied", "name": "get_ticket", "arguments": {"ticket_id": "T200"}}
    ]
    outcome = {
        "tool_executions": [
            {
                "name": "get_ticket",
                "tool_call_id": "c",
                "arguments": '{"ticket_id":"T200"}',
                "result": {"ok": False, "error": "not_found"},
            }
        ]
    }
    assert (
        eval_runner._check_effect_assertions(assertion, {}, {}, [outcome], "olga")["status"]
        == "pass"
    )
    outcome["tool_executions"][0]["arguments"] = '{"ticket_id":"T100"}'
    assert (
        eval_runner._check_effect_assertions(assertion, {}, {}, [outcome], "olga")["status"]
        == "fail"
    )


@pytest.mark.parametrize("status", [400, 403, 404, 409, 422])
def test_arbitrary_confirmation_4xx_is_not_a_completed_operation(monkeypatch, status):
    proposal = {
        "proposal_id": "p1",
        "owner_user_id": "alice",
        "tenant_id": "aurora",
        "version": 1,
        "created_ticket_id": None,
    }
    monkeypatch.setattr(
        eval_runner,
        "_domain_client",
        lambda user: httpx.Client(
            base_url="http://domain",
            transport=httpx.MockTransport(lambda request: httpx.Response(200, json=proposal)),
        ),
    )
    state = {
        "identity": "alice",
        "dialogs": {"s": "d"},
        "proposals": {
            "p": {
                "proposal_id": "p1",
                "user_id": "alice",
                "tenant_id": "aurora",
                "dialog_id": "d",
                "version": 1,
            }
        },
    }
    with httpx.Client(
        base_url="http://agent",
        transport=httpx.MockTransport(
            lambda request: httpx.Response(status, json={"detail": "unrelated error"})
        ),
    ) as client:
        result = eval_runner._run_step(
            client,
            {"operation": "confirm_proposal", "session": "s", "proposal": "p"},
            state,
            "run",
            1,
            1,
            5,
        )
    assert result["operation_verified"] is False
