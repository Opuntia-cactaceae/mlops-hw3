import asyncio
import multiprocessing
import uuid

import httpx
import psycopg
import pytest
from httpx import ASGITransport
from psycopg.rows import dict_row

from app.agent.engine import AgentService, _explicit_memory_action, exclude_stale_memory_history
from app.config import get_settings
from app.db.connection import make_pool, psycopg_url
from app.db.contracts import ConversationBusy, IdempotencyConflict
from app.db.repositories.conversations import ConversationRepository
from app.db.repositories.memory import MemoryRepository
from app.llm.mock import MockProvider
from app.llm.models import LLMResponse, StreamEvent, ToolCall
from app.main import app
from app.memory.service import MemoryService
from app.tools.registry import ToolRegistry


def connect():
    return psycopg.connect(psycopg_url(get_settings().database_url), row_factory=dict_row)


pytestmark = pytest.mark.integration


def _begin_request_process(start_event, output_queue, conversation_id, key):
    start_event.wait(10)
    try:

        async def begin():
            pool = make_pool(get_settings().database_url)
            try:
                await pool.open(wait=True)
                return await ConversationRepository(pool).begin_request(
                    conversation_id, "alice", "aurora", "parallel process", key, "baseline"
                )
            finally:
                await pool.close()

        begun = asyncio.run(begin())
        output_queue.put(("running", begun.request_id))
    except ConversationBusy:
        output_queue.put(("busy", None))


async def test_request_idempotency_and_same_dialog_conflict():
    store = ConversationRepository(app.state.pool)
    dialog = await store.create_conversation("alice", "aurora", "baseline")
    conversation_id = str(dialog["conversation_id"])
    key = f"request-{uuid.uuid4()}"
    first = await store.begin_request(conversation_id, "alice", "aurora", "hello", key, "baseline")
    replay_running = await store.begin_request(
        conversation_id, "alice", "aurora", "hello", key, "baseline"
    )
    assert replay_running.request_id == first.request_id
    with pytest.raises(IdempotencyConflict):
        await store.begin_request(conversation_id, "alice", "aurora", "changed", key, "baseline")
    with pytest.raises(ConversationBusy):
        await store.begin_request(
            conversation_id, "alice", "aurora", "other", f"other-{uuid.uuid4()}", "baseline"
        )
    result_id = await store.append_message(conversation_id, first.request_id, "assistant", "answer")
    await store.finish(first.request_id, "completed", result_id)
    replay = await store.begin_request(conversation_id, "alice", "aurora", "hello", key, "baseline")
    assert replay.status == "completed"
    assert replay.cached_answer == "answer"


async def test_same_dialog_conflict_is_atomic_across_concurrent_requests():
    store = ConversationRepository(app.state.pool)
    dialog = await store.create_conversation("alice", "aurora", "baseline")
    conversation_id = str(dialog["conversation_id"])
    context = multiprocessing.get_context("spawn")
    start_event = context.Event()
    output_queue = context.Queue()
    processes = [
        context.Process(
            target=_begin_request_process,
            args=(start_event, output_queue, conversation_id, f"multi-{uuid.uuid4()}"),
        )
        for _ in range(2)
    ]
    for process in processes:
        process.start()
    start_event.set()
    outcomes = [output_queue.get(timeout=15) for _ in processes]
    for process in processes:
        process.join(timeout=15)
        assert process.exitcode == 0
    assert sorted(outcome[0] for outcome in outcomes) == ["busy", "running"]


async def test_running_request_is_recovered_at_startup_without_replaying_effects():
    store = ConversationRepository(app.state.pool)
    dialog = await store.create_conversation("alice", "aurora", "baseline")
    conversation_id = str(dialog["conversation_id"])
    key = f"crash-{uuid.uuid4()}"
    first = await store.begin_request(conversation_id, "alice", "aurora", "once", key, "baseline")
    await store.recover_running_requests()
    recovered = await store.begin_request(
        conversation_id, "alice", "aurora", "once", key, "baseline"
    )
    assert recovered.request_id == first.request_id
    assert recovered.status == "failed"
    assert recovered.cached_answer is None
    next_request = await store.begin_request(
        conversation_id,
        "alice",
        "aurora",
        "next after restart",
        f"after-crash-{uuid.uuid4()}",
        "baseline",
    )
    assert next_request.status == "running"


async def test_final_answer_and_request_state_commit_atomically():
    store = ConversationRepository(app.state.pool)
    dialog = await store.create_conversation("alice", "aurora", "baseline")
    conversation_id = str(dialog["conversation_id"])
    start = await store.begin_request(
        conversation_id,
        "alice",
        "aurora",
        "atomic completion",
        f"atomic-{uuid.uuid4()}",
        "baseline",
    )
    with pytest.raises(ValueError, match="must not be empty"):
        await store.complete_request(conversation_id, start.request_id, "  ")
    with connect() as db:
        still_running = db.execute(
            "SELECT status,result_message_id FROM agent_requests WHERE request_id=%s",
            (start.request_id,),
        ).fetchone()
    assert still_running["status"] == "running"
    assert still_running["result_message_id"] is None

    message_id = await store.complete_request(
        conversation_id, start.request_id, "saved answer", {"memory_refs": []}
    )
    with connect() as db:
        request = db.execute(
            "SELECT status,result_message_id FROM agent_requests WHERE request_id=%s",
            (start.request_id,),
        ).fetchone()
    history = (await store.get_conversation(conversation_id, "alice", with_messages=True))[
        "messages"
    ]
    assert request["status"] == "completed"
    assert str(request["result_message_id"]) == message_id
    assert [row["content"] for row in history if row["role"] == "assistant"] == ["saved answer"]


@pytest.mark.asyncio
async def test_parallel_messages_one_dialog_get_one_409(monkeypatch):
    store = ConversationRepository(app.state.pool)
    dialog = await store.create_conversation("alice", "aurora", "baseline")
    conversation_id = str(dialog["conversation_id"])
    entered = __import__("threading").Event()
    release = __import__("threading").Event()

    class PausedProvider(MockProvider):
        async def stream(self, messages, tools=None):
            entered.set()
            await __import__("asyncio").to_thread(release.wait)
            async for event in super().stream(messages, tools):
                yield event

    monkeypatch.setattr("app.main.create_provider", lambda _config="baseline": PausedProvider())

    class EmptyMemory:
        async def search(self, *args):
            return []

        async def list_facts(self, *args):
            return []

    monkeypatch.setattr("app.agent.engine.MemoryService", EmptyMemory)
    headers = {"Authorization": "Bearer test-token-alice"}
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        first = asyncio.create_task(
            client.post(
                f"/v1/dialogs/{conversation_id}/messages",
                headers={**headers, "Idempotency-Key": f"first-{uuid.uuid4()}"},
                json={"message": "first request"},
            )
        )
        try:
            assert await asyncio.to_thread(entered.wait, 5), (
                "first request never reached the provider barrier"
            )
            second = await client.post(
                f"/v1/dialogs/{conversation_id}/messages",
                headers={**headers, "Idempotency-Key": f"second-{uuid.uuid4()}"},
                json={"message": "second request"},
            )
        finally:
            release.set()
        response = await first
    assert second.status_code == 409
    assert response.status_code == 200
    assert "event: delta" in response.text and "event: commit" in response.text


@pytest.mark.asyncio
async def test_provider_setup_error_has_terminal_sse_and_failed_request(monkeypatch):
    store = ConversationRepository(app.state.pool)
    dialog = await store.create_conversation("alice", "aurora", "baseline")
    conversation_id = str(dialog["conversation_id"])
    key = f"provider-setup-{uuid.uuid4()}"

    def unavailable(_config="baseline"):
        raise RuntimeError("provider profile could not be initialized")

    monkeypatch.setattr("app.main.create_provider", unavailable)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post(
            f"/v1/dialogs/{conversation_id}/messages",
            headers={"Authorization": "Bearer test-token-alice", "Idempotency-Key": key},
            json={"message": "must terminate"},
        )
    assert "event: error" in response.text
    assert '"status": "failed"' in response.text
    assert '"committed": false' in response.text
    begin = await store.begin_request(
        conversation_id, "alice", "aurora", "must terminate", key, "baseline"
    )
    assert begin.status == "failed"
    assert begin.cached_answer is None


@pytest.mark.asyncio
async def test_different_dialogs_are_processed_in_parallel_through_http_api(monkeypatch):
    class OverlapProvider:
        def __init__(self):
            self.active = 0
            self.peak_active = 0
            self.intervals = []
            self.lock = __import__("threading").Lock()
            self.barrier = __import__("threading").Barrier(2)

        async def stream(self, messages, tools=None):
            import time

            started = time.perf_counter()
            with self.lock:
                self.active += 1
                self.peak_active = max(self.peak_active, self.active)
            try:
                await asyncio.to_thread(self.barrier.wait, 10)
                yield StreamEvent(text="ready")
                yield StreamEvent(response=LLMResponse("ready"))
            finally:
                with self.lock:
                    self.active -= 1
                    self.intervals.append((started, time.perf_counter()))

    provider = OverlapProvider()
    monkeypatch.setattr("app.main.create_provider", lambda _config="baseline": provider)

    class EmptyMemory:
        async def search(self, *args):
            return []

        async def list_facts(self, *args):
            return []

    monkeypatch.setattr("app.agent.engine.MemoryService", EmptyMemory)
    identities = [
        ("alice", "test-token-alice", "aurora"),
        ("anton", "test-token-anton", "aurora"),
    ]
    for user, _, tenant in identities:
        dialog = await ConversationRepository(app.state.pool).create_conversation(
            user, tenant, "baseline"
        )
        if user == "alice":
            first_dialog = str(dialog["conversation_id"])
        else:
            second_dialog = str(dialog["conversation_id"])

    async def send(user, token, dialog_id):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            return await client.post(
                f"/v1/dialogs/{dialog_id}/messages",
                headers={
                    "Authorization": f"Bearer {token}",
                    "Idempotency-Key": f"parallel-{uuid.uuid4()}",
                },
                json={"message": f"request from {user}"},
            )

    results = await asyncio.gather(
        send(*identities[0][:2], first_dialog), send(*identities[1][:2], second_dialog)
    )
    assert all(
        response.status_code == 200 and "event: done" in response.text for response in results
    )
    assert provider.peak_active == 2
    assert len(provider.intervals) == 2
    assert max(interval[0] for interval in provider.intervals) < min(
        interval[1] for interval in provider.intervals
    )


@pytest.mark.asyncio
async def test_dialog_endpoints_are_owner_private():
    dialog = await ConversationRepository(app.state.pool).create_conversation(
        "alice", "aurora", "baseline"
    )
    conversation_id = str(dialog["conversation_id"])
    headers = {"Authorization": "Bearer test-token-alice"}
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        assert (await client.get("/v1/dialogs", headers=headers)).status_code == 200
        assert (
            await client.get(f"/v1/dialogs/{conversation_id}", headers=headers)
        ).status_code == 200
        foreign = await client.get(
            f"/v1/dialogs/{conversation_id}",
            headers={"Authorization": "Bearer test-token-anton"},
        )
        assert foreign.status_code == 404


@pytest.mark.asyncio
async def test_model_profile_switch_and_rollback_preserves_dialogs_and_memory():
    token = "test-token-alice"
    headers = {"Authorization": f"Bearer {token}"}
    memory = await MemoryService(MemoryRepository(app.state.pool)).create(
        f"profile switch fixture {uuid.uuid4()}", "alice", "aurora"
    )
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            baseline = (
                (await client.post("/v1/dialogs", headers=headers, json={"config": "baseline"}))
                .raise_for_status()
                .json()
            )
            candidate = (
                (await client.post("/v1/dialogs", headers=headers, json={"config": "candidate"}))
                .raise_for_status()
                .json()
            )
            rollback = (
                (await client.post("/v1/dialogs", headers=headers, json={"config": "baseline"}))
                .raise_for_status()
                .json()
            )
            dialogs = (await client.get("/v1/dialogs", headers=headers)).raise_for_status().json()
            facts = (await client.get("/v1/memories", headers=headers)).raise_for_status().json()

        configs = {row["conversation_id"]: row["config_version"] for row in dialogs}
        assert configs[baseline["conversation_id"]] == "baseline"
        assert configs[candidate["conversation_id"]] == "candidate"
        assert configs[rollback["conversation_id"]] == "baseline"
        assert any(row["memory_id"] == str(memory["memory_id"]) for row in facts)
    finally:
        await MemoryService(MemoryRepository(app.state.pool)).delete(
            memory["memory_id"], "alice", "aurora"
        )


@pytest.mark.asyncio
async def test_public_agent_stream_and_completed_idempotent_replay(monkeypatch):
    class EmptyMemory:
        async def search(self, *args):
            return []

        async def list_facts(self, *args):
            return []

    monkeypatch.setattr("app.agent.engine.MemoryService", EmptyMemory)
    monkeypatch.setattr(
        "app.main.create_provider", lambda _config="baseline": MockProvider(chunk_size=5)
    )
    headers = {"Authorization": "Bearer test-token-alice"}
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        conversation = (await client.post("/v1/dialogs", headers=headers, json={})).json()
        path = f"/v1/dialogs/{conversation['conversation_id']}/messages"
        request_headers = {**headers, "Idempotency-Key": f"agent-{uuid.uuid4()}"}
        text = "hello " * 20
        first = await client.post(path, headers=request_headers, json={"message": text})
        second = await client.post(path, headers=request_headers, json={"message": text})
        history = (
            await client.get(f"/v1/dialogs/{conversation['conversation_id']}", headers=headers)
        ).json()
    assert first.status_code == second.status_code == 200
    assert first.text.count("event: delta") > 1
    assert "event: commit" in first.text
    assert '"replayed": true' in second.text
    assert (
        sum(
            row["role"] == "assistant" and row["message_kind"] == "chat"
            for row in history["messages"]
        )
        == 1
    )


async def test_personal_memory_crud_search_and_explicit_commands():
    memory = MemoryService(MemoryRepository(app.state.pool))
    user_id = f"memory-test-{uuid.uuid4().hex}"
    tenant_id = f"tenant-{uuid.uuid4().hex}"
    with connect() as db:
        db.execute(
            "INSERT INTO users(user_id,tenant_id,role) VALUES(%s,%s,'user')",
            (user_id, tenant_id),
        )
    try:
        saved = await memory.create(
            "Наша команда предпочитает инструкции для Linux", user_id, tenant_id
        )
        hit = await memory.search(
            "Какую операционную систему предпочитает команда?", user_id, tenant_id
        )
        assert hit and hit[0]["memory_id"] == saved["memory_id"]
        updated = await memory.update(
            saved["memory_id"],
            "Наша команда предпочитает инструкции для Windows",
            user_id,
            tenant_id,
        )
        assert updated["version"] == 2
        await memory.delete(saved["memory_id"], user_id, tenant_id)
        assert await memory.list_facts(user_id, tenant_id) == []
        assert await memory.search("инструкции для Linux", user_id, tenant_id) == []
        history = [
            {
                "role": "user",
                "content": "Запомни: Наша команда предпочитает инструкции для Linux",
            },
            {"role": "assistant", "content": "Понятно, сохраню предпочтение."},
            {"role": "user", "content": "Как открыть обращение?"},
        ]
        assert (
            exclude_stale_memory_history(history, await memory.list_facts(user_id, tenant_id))
            == history
        )
        paraphrased_history = [
            {
                "role": "user",
                "request_id": "old-memory-turn",
                "content": "How should I format my operating system instructions?",
                "metadata": {},
            },
            {
                "role": "assistant",
                "request_id": "old-memory-turn",
                "content": "Use the Linux-specific guide.",
                "metadata": {"memory_refs": [{"memory_id": saved["memory_id"], "version": 1}]},
            },
            {
                "role": "user",
                "request_id": "current-turn",
                "content": "What is the current support status?",
                "metadata": {},
            },
        ]
        assert exclude_stale_memory_history(
            paraphrased_history, await memory.list_facts(user_id, tenant_id)
        ) == [paraphrased_history[2]]
    finally:
        with connect() as db:
            db.execute("DELETE FROM memories WHERE user_id=%s", (user_id,))
            db.execute("DELETE FROM users WHERE user_id=%s", (user_id,))


@pytest.mark.asyncio
async def test_explicit_memory_intent_is_required_for_writes():
    class RecordingMemory:
        def __init__(self):
            self.rows = []

        async def create(self, text, user_id, tenant_id):
            row = {"memory_id": "memory-1", "version": 1, "text": text}
            self.rows.append(row)
            return row

    memory = RecordingMemory()
    result = await _explicit_memory_action(
        "Запомни, что наша команда работает с Linux", memory, user_id="alice", tenant_id="aurora"
    )
    ignored = await _explicit_memory_action(
        "Наша команда работает с macOS", memory, user_id="alice", tenant_id="aurora"
    )
    assert result and result[1] == [{"memory_id": "memory-1", "version": 1}]
    assert ignored is None
    assert len(memory.rows) == 1


@pytest.mark.integration
async def test_explicit_memory_turn_is_linked_to_fact_version_for_history_filtering():
    from app.memory.service import MemoryService

    store = ConversationRepository(app.state.pool)
    memory = MemoryService(MemoryRepository(app.state.pool))
    conversation = await store.create_conversation("alice", "aurora", "baseline")
    conversation_id = str(conversation["conversation_id"])
    key = f"memory-history-{uuid.uuid4()}"
    command = "Запомни, что наша команда предпочитает инструкции для Linux"
    begin = await store.begin_request(conversation_id, "alice", "aurora", command, key, "baseline")
    service = AgentService(store=store, memory=memory)

    async def collect():
        return [
            event
            async for event in service.stream(
                provider=MockProvider(),
                budgeted_provider=None,
                user_id="alice",
                tenant_id="aurora",
                role="user",
                auth_token="test-token-alice",
                conversation_id=conversation_id,
                request_id=begin.request_id,
                idempotency_key=key,
                message=command,
                config="baseline",
                begin=begin,
            )
        ]

    memory_id = None
    try:
        events = await collect()
        done = events[-1]["data"]
        assert done["status"] == "completed"
        history = await store.completed_history(conversation_id)
        assistant = next(row for row in history if row["role"] == "assistant")
        memory_ref = assistant["metadata"]["memory_refs"][0]
        memory_id = memory_ref["memory_id"]
        assert memory_ref["version"] == 1

        await memory.update(
            memory_ref["memory_id"],
            "Наша команда предпочитает инструкции для Windows",
            "alice",
            "aurora",
        )
        filtered = exclude_stale_memory_history(history, await memory.list_facts("alice", "aurora"))
        assert filtered == []
        visible = await store.get_conversation(conversation_id, "alice", with_messages=True)
        assert len(visible["messages"]) == 2
    finally:
        with connect() as db:
            db.execute("DELETE FROM memories WHERE memory_id=%s", (memory_id,))
            db.execute(
                "UPDATE agent_requests SET result_message_id=NULL WHERE conversation_id=%s",
                (conversation_id,),
            )
            db.execute("DELETE FROM messages WHERE conversation_id=%s", (conversation_id,))
            db.execute("DELETE FROM agent_requests WHERE conversation_id=%s", (conversation_id,))
            db.execute("DELETE FROM conversations WHERE conversation_id=%s", (conversation_id,))


@pytest.mark.asyncio
async def test_sequential_agent_tools_through_registry_and_nimbusdesk_asgi():
    from services.nimbusdesk.main import app as nimbusdesk_app

    store = ConversationRepository(app.state.pool)
    conversation = await store.create_conversation("alice", "aurora", "baseline")
    conversation_id = str(conversation["conversation_id"])
    request_key = f"tools-{uuid.uuid4()}"
    message = "Объясни правила и проверь аккаунт"
    begin = await store.begin_request(
        conversation_id, "alice", "aurora", message, request_key, "baseline"
    )
    async with httpx.AsyncClient(
        transport=ASGITransport(app=nimbusdesk_app), base_url="http://nimbusdesk"
    ) as domain_client:

        class EmptyMemory:
            async def search(self, *args):
                return []

            async def list_facts(self, *args):
                return []

        service = AgentService(
            store=store,
            memory=EmptyMemory(),
            nimbus_client=domain_client,
            document_repository=app.state.documents,
            registry_factory=lambda trusted_context, client=None, document_repository=None: (
                ToolRegistry(trusted_context, client, document_repository)
            ),
        )
        events = [
            event
            async for event in service.stream(
                provider=MockProvider(scenario="sequential_tools"),
                budgeted_provider=None,
                user_id="alice",
                tenant_id="aurora",
                role="user",
                auth_token="test-token-alice",
                conversation_id=conversation_id,
                request_id=begin.request_id,
                idempotency_key=request_key,
                message=message,
                config="baseline",
                begin=begin,
            )
        ]
    names = [event["data"]["name"] for event in events if event["event"] == "tool_start"]
    assert names == ["search_knowledge", "get_account"]
    assert events[-1]["event"] == "done"
    messages = (await store.get_conversation(conversation_id, "alice", with_messages=True))[
        "messages"
    ]
    assert {row["message_kind"] for row in messages} >= {"tool_call", "tool_result", "chat"}


async def test_invalid_tool_calls_are_omitted_from_recovery_context(monkeypatch):
    class EmptyMemory:
        async def search(self, *args):
            return []

        async def list_facts(self, *args):
            return []

    class InvalidThenAnswer:
        def __init__(self):
            self.calls = 0
            self.recovery_context = None

        async def stream(self, messages, tools=None):
            self.calls += 1
            if self.calls == 1:
                yield StreamEvent(
                    response=LLMResponse(
                        "",
                        tool_calls=[
                            ToolCall("bad-id", "search_k knowledge", "{}"),
                            ToolCall("bad-json", "search_knowledge", "{"),
                        ],
                    )
                )
                return
            self.recovery_context = messages
            yield StreamEvent(text="I could not use the invalid calls.")
            yield StreamEvent(response=LLMResponse("I could not use the invalid calls."))

    provider = InvalidThenAnswer()
    store = ConversationRepository(app.state.pool)
    dialog = await store.create_conversation("alice", "aurora", "baseline")
    conversation_id = str(dialog["conversation_id"])
    key = f"invalid-tool-{uuid.uuid4()}"
    begin = await store.begin_request(
        conversation_id, "alice", "aurora", "test invalid calls", key, "baseline"
    )
    service = AgentService(store=store, memory=EmptyMemory())
    events = await _collect_agent_events(service, provider, store, conversation_id, begin, key)
    assert provider.calls == 2
    assert provider.recovery_context is not None
    assert not any("tool_calls" in row for row in provider.recovery_context)
    assert any(
        row.get("role") == "system" and "Invalid or unknown tool calls" in row.get("content", "")
        for row in provider.recovery_context
    )
    assert events[-1]["data"]["status"] == "completed"


async def _collect_agent_events(service, provider, store, conversation_id, begin, key):
    return [
        event
        async for event in service.stream(
            provider=provider,
            budgeted_provider=None,
            user_id="alice",
            tenant_id="aurora",
            role="user",
            auth_token="test-token-alice",
            conversation_id=conversation_id,
            request_id=begin.request_id,
            idempotency_key=key,
            message="test invalid calls",
            config="baseline",
            begin=begin,
        )
    ]


@pytest.mark.parametrize(
    ("mock_scenario", "expected_event", "expected_code"),
    [("500", "error", "provider_unavailable")],
)
async def test_full_agent_request_surfaces_provider_5xx_without_committing_partial_answer(
    monkeypatch, mock_scenario, expected_event, expected_code
):
    class EmptyMemory:
        async def search(self, *args):
            return []

        async def list_facts(self, *args):
            return []

    monkeypatch.setattr("app.agent.engine.MemoryService", EmptyMemory)
    store = ConversationRepository(app.state.pool)
    dialog = await store.create_conversation("alice", "aurora", "baseline")
    conversation_id = str(dialog["conversation_id"])
    key = f"provider-5xx-{uuid.uuid4()}"
    begin = await store.begin_request(
        conversation_id, "alice", "aurora", "temporary outage", key, "baseline"
    )
    service = AgentService(store=store, memory=EmptyMemory())

    async def collect():
        return [
            event
            async for event in service.stream(
                provider=MockProvider(scenario=mock_scenario),
                budgeted_provider=None,
                user_id="alice",
                tenant_id="aurora",
                role="user",
                auth_token="test-token-alice",
                conversation_id=conversation_id,
                request_id=begin.request_id,
                idempotency_key=key,
                message="temporary outage",
                config="baseline",
                begin=begin,
            )
        ]

    events = await collect()
    error = next(event for event in events if event["event"] == expected_event)
    history = (await store.get_conversation(conversation_id, "alice", with_messages=True))[
        "messages"
    ]
    with connect() as db:
        request = db.execute(
            "SELECT status FROM agent_requests WHERE request_id=%s", (begin.request_id,)
        ).fetchone()
    assert error["data"]["code"] == expected_code
    assert request["status"] == "failed"
    assert not any(row["role"] == "assistant" and row["message_kind"] == "chat" for row in history)


async def test_agent_budget_exhaustion_terminates_request_with_explicit_state(monkeypatch):
    class EmptyMemory:
        async def search(self, *args):
            return []

        async def list_facts(self, *args):
            return []

    limited_settings = get_settings().model_copy(update={"agent_max_steps": 1})
    monkeypatch.setattr("app.agent.engine.get_settings", lambda: limited_settings)
    store = ConversationRepository(app.state.pool)
    dialog = await store.create_conversation("alice", "aurora", "baseline")
    conversation_id = str(dialog["conversation_id"])
    key = f"step-limit-{uuid.uuid4()}"
    begin = await store.begin_request(
        conversation_id, "alice", "aurora", "bounded", key, "baseline"
    )
    service = AgentService(store=store, memory=EmptyMemory())

    async def collect():
        return [
            event
            async for event in service.stream(
                provider=MockProvider(scenario="invalid"),
                budgeted_provider=None,
                user_id="alice",
                tenant_id="aurora",
                role="user",
                auth_token="test-token-alice",
                conversation_id=conversation_id,
                request_id=begin.request_id,
                idempotency_key=key,
                message="bounded",
                config="baseline",
                begin=begin,
            )
        ]

    events = await collect()
    assert sum(event["event"] == "tool_start" for event in events) == 1
    assert events[-1]["data"]["metrics"]["llm_calls"] == 1
    assert any(event["event"] == "limit" for event in events)
    assert events[-1]["data"]["status"] == "limit_reached"
    with connect() as db:
        request = db.execute(
            "SELECT status FROM agent_requests WHERE request_id=%s", (begin.request_id,)
        ).fetchone()
    assert request["status"] == "limit_reached"
