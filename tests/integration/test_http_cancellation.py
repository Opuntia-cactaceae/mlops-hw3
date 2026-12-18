import asyncio
import socket
import uuid

import httpx
import psycopg
import pytest
import uvicorn
from psycopg.rows import dict_row

from app.config import get_settings
from app.db.connection import psycopg_url
from app.llm.mock import MockProvider
from app.llm.models import LLMResponse, StreamEvent
from app.main import app

pytestmark = pytest.mark.integration


def connect():
    return psycopg.connect(psycopg_url(get_settings().database_url), row_factory=dict_row)


@pytest.mark.asyncio
@pytest.mark.parametrize("emit_first_delta", [False, True])
async def test_real_http_disconnect_cancels_agent_and_allows_follow_up(
    monkeypatch,
    emit_first_delta,
):
    cancelled = asyncio.Event()
    stream_started = asyncio.Event()

    class SlowStream:
        async def stream(self, messages, tools=None):
            stream_started.set()
            if emit_first_delta:
                yield StreamEvent(text="incomplete answer")
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()
            yield StreamEvent(response=LLMResponse("unreachable"))

    class EmptyMemory:
        async def search(self, *args):
            return []

    providers = iter([SlowStream(), MockProvider(chunk_size=6)])
    monkeypatch.setattr("app.main.create_provider", lambda _config="baseline": next(providers))
    monkeypatch.setattr("app.agent.engine.MemoryService", EmptyMemory)

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    sock.listen(128)
    port = sock.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, log_level="error", lifespan="off"))
    serve_task = asyncio.create_task(server.serve(sockets=[sock]))
    try:
        for _ in range(100):
            if server.started:
                break
            await asyncio.sleep(0.02)
        assert server.started
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", timeout=5) as client:
            headers = {"Authorization": "Bearer test-token-alice"}
            dialog = (await client.post("/v1/dialogs", headers=headers, json={})).json()
            dialog_id = dialog["conversation_id"]
            first_key = f"disconnect-{uuid.uuid4()}"
            async with client.stream(
                "POST",
                f"/v1/dialogs/{dialog_id}/messages",
                headers={**headers, "Idempotency-Key": first_key},
                json={"message": "cancel this stream"},
            ) as response:
                assert response.status_code == 200
                saw_delta = False
                async for line in response.aiter_lines():
                    if emit_first_delta and line == "event: delta":
                        saw_delta = True
                        break
                    if not emit_first_delta and line == "event: start":
                        await asyncio.wait_for(stream_started.wait(), timeout=3)
                        break
                assert saw_delta is emit_first_delta
            await asyncio.wait_for(cancelled.wait(), timeout=3)
            request = None
            for _ in range(100):
                with connect() as db:
                    request = db.execute(
                        "SELECT request_id,status,result_message_id FROM agent_requests "
                        "WHERE user_id='alice' AND idempotency_key=%s",
                        (first_key,),
                    ).fetchone()
                    assistant = db.execute(
                        "SELECT count(*) n FROM messages WHERE request_id=%s AND role='assistant' "
                        "AND message_kind='chat' AND status='completed'",
                        (request["request_id"],),
                    ).fetchone()["n"]
                if request["status"] != "running":
                    break
                await asyncio.sleep(0.02)
            assert request["status"] == "cancelled"
            assert request["result_message_id"] is None
            assert assistant == 0

            second = await client.post(
                f"/v1/dialogs/{dialog_id}/messages",
                headers={**headers, "Idempotency-Key": f"after-cancel-{uuid.uuid4()}"},
                json={"message": "continue after cancellation"},
            )
            assert second.status_code == 200
            if "event: done" not in second.text:
                with connect() as db:
                    error = db.execute(
                        "SELECT error_code FROM agent_requests WHERE request_id=%s",
                        (second.headers["x-agent-request-id"],),
                    ).fetchone()
                pytest.fail(f"follow-up failed: {error}; events={second.text}")
    finally:
        server.should_exit = True
        await asyncio.wait_for(serve_task, timeout=5)
