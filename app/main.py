import asyncio
import json
import logging
import secrets
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import aclosing, asynccontextmanager
from decimal import Decimal
from functools import lru_cache

import httpx
import psycopg
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.propagate import extract, inject
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from psycopg_pool import PoolClosed, PoolTimeout
from pydantic import BaseModel, ConfigDict, Field, field_validator
from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Receive, Scope, Send

from app.config import get_settings
from app.db.connection import make_pool
from app.db.contracts import ConversationBusy, ConversationMissing, IdempotencyConflict
from app.db.repositories.conversations import ConversationRepository
from app.db.repositories.documents import DocumentRepository
from app.db.repositories.identity import IdentityRepository
from app.db.repositories.memory import MemoryRepository
from app.db.repositories.quota import QuotaRepository
from app.llm.client import BudgetedLLMClient
from app.llm.groq import GroqProvider
from app.llm.mock import MockProvider
from app.llm.provider import LLMProvider
from app.llm.quota import QuotaLedger
from app.memory.service import InvalidMemory, MemoryNotFound, MemoryService
from app.runtime import DEADLINE, cleanup, drain

settings = get_settings()
logging.basicConfig(level=settings.log_level)
logger = logging.getLogger("mlops_hw3")
agent_tracer = trace.get_tracer("mlops_hw3.agent")
_trace_provider: TracerProvider | None = None
_budgeted_clients: list[BudgetedLLMClient] = []
_llm_semaphore: asyncio.Semaphore | None = None
_quota_ledger: QuotaLedger | None = None


def setup_tracing() -> None:
    global _trace_provider
    if not settings.otel_enabled:
        return
    if trace.get_tracer_provider().__class__.__name__ != "ProxyTracerProvider":
        return
    provider = TracerProvider(
        resource=Resource.create({"service.name": settings.otel_service_name})
    )
    try:
        provider.add_span_processor(
            BatchSpanProcessor(
                OTLPSpanExporter(
                    endpoint=settings.otel_exporter_otlp_endpoint,
                    insecure=settings.otel_exporter_otlp_insecure,
                )
            )
        )
    except Exception:
        logger.warning("OpenTelemetry exporter could not be initialized")
    trace.set_tracer_provider(provider)
    _trace_provider = provider


def create_provider(config: str = "baseline") -> LLMProvider:
    if settings.llm_provider == "mock":
        import os

        return MockProvider(
            scenario=os.getenv("MOCK_SCENARIO", "success"),
            delay_per_chunk=float(os.getenv("MOCK_DELAY_PER_CHUNK", "0")),
        )
    from app.llm.profiles import profile_settings

    model_settings, _ = profile_settings(settings, config)
    return create_budgeted_provider(config).provider


@lru_cache
def create_budgeted_provider(config: str = "baseline") -> BudgetedLLMClient:
    from app.llm.profiles import profile_settings

    model_settings, _ = profile_settings(settings, config)
    if _quota_ledger is None:
        raise RuntimeError("Application database pool has not been initialized")
    client = BudgetedLLMClient(
        MockProvider() if settings.llm_provider == "mock" else GroqProvider(model_settings),
        model_settings,
        _quota_ledger,
        semaphore=_llm_semaphore,
    )
    _budgeted_clients.append(client)
    return client


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    global _llm_semaphore, _quota_ledger
    setup_tracing()
    pool = make_pool(settings.database_url)
    nimbus_client = None
    try:
        await pool.open(wait=True)
        nimbus_client = httpx.AsyncClient(
            base_url=settings.nimbusdesk_base_url,
            timeout=settings.nimbusdesk_timeout_seconds,
        )
        application.state.nimbus_client = nimbus_client
        _llm_semaphore = asyncio.Semaphore(settings.llm_max_concurrency)
        application.state.pool = pool
        application.state.identity = IdentityRepository(pool)
        application.state.conversations = ConversationRepository(pool)
        application.state.memory = MemoryService(MemoryRepository(pool))
        application.state.documents = DocumentRepository(pool)
        _quota_ledger = QuotaLedger(settings, QuotaRepository(pool))
        await application.state.conversations.recover_running_requests()
        yield
    finally:
        try:
            if nimbus_client is not None:
                await nimbus_client.aclose()
        finally:
            await pool.close()
        _quota_ledger = None
        _llm_semaphore = None
        if _trace_provider is not None:
            _trace_provider.force_flush(timeout_millis=5000)
            _trace_provider.shutdown()
        for client in _budgeted_clients:
            if hasattr(client.provider, "client"):
                await client.provider.client.close()
        _budgeted_clients.clear()
        create_budgeted_provider.cache_clear()


app = FastAPI(title="MLOps HW-3 API", version="0.1.0", lifespan=lifespan)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=8000)


class DialogRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    config: str | None = Field(default=None, pattern="^(baseline|candidate)$")


class MemoryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, max_length=1000)

    @field_validator("text")
    @classmethod
    def nonblank(cls, text):
        if not text.strip():
            raise ValueError("Memory text is blank")
        return text.strip()


class ProposalRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    service_id: str = Field(pattern="^(upload|auth|search)$")
    subject: str = Field(min_length=3, max_length=160)
    description: str = Field(min_length=3, max_length=4000)
    priority: str = Field(default="P3", pattern="^(P1|P2|P3)$")


class ConfirmRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: int = Field(ge=1)


async def _principal(
    authorization: str | None, repository: IdentityRepository
) -> tuple[str, str, str, str]:
    """Resolve identity from configured opaque credentials, never from request data."""
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(401, "Authentication required", headers={"WWW-Authenticate": "Bearer"})
    supplied = authorization[7:]
    match = None
    for user_id, secret in (
        ("alice", settings.nimbusdesk_token_alice),
        ("anton", settings.nimbusdesk_token_anton),
        ("olga", settings.nimbusdesk_token_olga),
        ("boris", settings.nimbusdesk_token_boris),
    ):
        if secret and secrets.compare_digest(supplied, secret.get_secret_value()):
            match = user_id
    if match is None:
        raise HTTPException(401, "Authentication required", headers={"WWW-Authenticate": "Bearer"})
    row = await repository.get_principal(match)
    if row is None:
        raise HTTPException(401, "Authentication required", headers={"WWW-Authenticate": "Bearer"})
    return row["user_id"], row["tenant_id"], row["role"], supplied


def _jsonable(value):
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    if isinstance(value, Decimal):
        return float(value)
    if hasattr(value, "isoformat"):
        return value.isoformat()
    if hasattr(value, "hex"):
        return str(value)
    return value


def _uuid_or_404(value: str) -> str:
    try:
        return str(uuid.UUID(value))
    except ValueError as exc:
        raise HTTPException(404, "Resource not found") from exc


@app.exception_handler(InvalidMemory)
async def memory_validation_handler(request, error):
    return JSONResponse({"detail": str(error)}, status_code=422)


@app.exception_handler(TimeoutError)
async def deadline_handler(request, error):
    return JSONResponse({"detail": "Request deadline exceeded"}, status_code=504)


@app.exception_handler(IdempotencyConflict)
async def idempotency_conflict_handler(request, error):
    return JSONResponse({"detail": "Idempotency key content conflict"}, status_code=409)


@app.exception_handler(PoolClosed)
@app.exception_handler(PoolTimeout)
@app.exception_handler(psycopg.Error)
async def database_error_handler(request, error):
    logger.warning("Database error type=%s", type(error).__name__)
    return JSONResponse(
        {"detail": "Service temporarily unavailable"},
        status_code=503,
    )


class RequestIdMiddleware:
    """One ASGI span for the complete HTTP exchange, including streamed bodies."""

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = Headers(scope=scope)
        request_id = headers.get("x-request-id") or str(uuid.uuid4())
        state = scope.setdefault("state", {})
        state["request_id"] = request_id
        state["received_at"] = time.perf_counter()
        deadline_token = DEADLINE.set(None)
        try:
            with agent_tracer.start_as_current_span(
                "agent.http",
                context=extract(headers),
                record_exception=False,
                set_status_on_exception=False,
            ) as span:

                async def send_with_id(message):
                    if message["type"] == "http.response.start":
                        MutableHeaders(scope=message)["X-Request-ID"] = request_id
                        span.set_attribute("http.status_code", message["status"])
                        span_context = span.get_span_context()
                        if span_context.is_valid:
                            MutableHeaders(scope=message)["X-Trace-ID"] = (
                                f"{span_context.trace_id:032x}"
                            )
                    await send(message)

                try:
                    await self.app(scope, receive, send_with_id)
                except BaseException as error:
                    span.set_attribute("http.error_type", type(error).__name__)
                    if isinstance(error, Exception):
                        span.set_status(trace.StatusCode.ERROR)
                    raise
        finally:
            DEADLINE.reset(deadline_token)


app.add_middleware(RequestIdMiddleware)


@app.get("/health")
async def health(request: Request) -> JSONResponse:
    from urllib.parse import urlsplit

    database = await request.app.state.identity.health()
    try:
        response = await request.app.state.nimbus_client.get(
            "/health",
            timeout=httpx.Timeout(1, connect=0.5),
        )
        domain = "available" if response.is_success else "unavailable"
    except (httpx.HTTPError, RuntimeError):
        domain = "unavailable"
    jaeger = "disabled"
    if settings.otel_enabled:
        endpoint = urlsplit(settings.otel_exporter_otlp_endpoint)
        try:
            _, writer = await asyncio.wait_for(
                asyncio.open_connection(endpoint.hostname, endpoint.port or 4317), timeout=0.5
            )
            writer.close()
            await writer.wait_closed()
            jaeger = "reachable"
        except (OSError, TimeoutError, RuntimeError):
            jaeger = "unavailable"
    result = {
        "status": "ok" if all(database.values()) and domain == "available" else "degraded",
        "database": database,
        "nimbusdesk": domain,
        "jaeger": jaeger,
        "llm": {
            "provider": settings.llm_provider,
            "configured": settings.llm_provider == "mock" or bool(settings.api_key),
            "live_enabled": settings.llm_allow_live,
            "availability": "offline" if settings.llm_provider == "mock" else "not_checked",
        },
    }
    ok = all(database.values()) and domain == "available"
    return JSONResponse(result, status_code=200 if ok else 503)


@app.post("/v1/dialogs", status_code=201)
async def create_dialog(
    body: DialogRequest,
    request: Request,
    authorization: str | None = Header(default=None),
) -> dict[str, object]:
    user_id, tenant_id, _, _ = await _principal(authorization, request.app.state.identity)
    config = body.config or settings.app_config
    if config not in {"baseline", "candidate"}:
        raise HTTPException(422, "Unknown agent configuration")
    return _jsonable(
        await request.app.state.conversations.create_conversation(user_id, tenant_id, config)
    )


@app.get("/v1/dialogs")
async def list_dialogs(
    request: Request, authorization: str | None = Header(default=None)
) -> list[dict[str, object]]:
    user_id, _, _, _ = await _principal(authorization, request.app.state.identity)
    return _jsonable(await request.app.state.conversations.list_conversations(user_id))


@app.get("/v1/dialogs/{conversation_id}")
async def get_dialog(
    conversation_id: str, request: Request, authorization: str | None = Header(default=None)
) -> dict[str, object]:
    user_id, _, _, _ = await _principal(authorization, request.app.state.identity)
    conversation_id = _uuid_or_404(conversation_id)
    try:
        return _jsonable(
            await request.app.state.conversations.get_conversation(
                conversation_id, user_id, with_messages=True
            )
        )
    except ConversationMissing as exc:
        raise HTTPException(404, "Dialog not found") from exc
    except Exception as exc:
        if isinstance(exc, ValueError):
            raise HTTPException(404, "Dialog not found") from exc
        raise


@app.get("/v1/dialogs/{conversation_id}/requests")
async def request_result(
    conversation_id: str,
    key: str,
    request: Request,
    authorization: str | None = Header(default=None),
):
    user, tenant, _, _ = await _principal(authorization, request.app.state.identity)
    try:
        return _jsonable(
            await request.app.state.conversations.request_result(
                _uuid_or_404(conversation_id), user, tenant, key
            )
        )
    except ConversationMissing as error:
        raise HTTPException(404, "Request not found") from error


@app.post("/v1/dialogs/{conversation_id}/messages")
async def send_dialog_message(
    conversation_id: str,
    body: ChatRequest,
    request: Request,
    authorization: str | None = Header(default=None),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
) -> StreamingResponse:
    from app.agent.engine import AgentService

    received_at = getattr(request.state, "received_at", time.perf_counter())
    deadline = time.monotonic() + settings.request_deadline_seconds
    DEADLINE.set(deadline)
    store = request.app.state.conversations
    begin = None
    owns_request = False
    stream_started = False

    async def finish_owned(status: str, error: str) -> None:
        nonlocal owns_request
        if owns_request and begin is not None and begin.status == "running":
            await cleanup(
                store.finish,
                begin.request_id,
                status,
                error=error,
            )
            owns_request = False

    try:
        async with asyncio.timeout_at(deadline):
            user_id, tenant_id, role, auth_token = await _principal(
                authorization, request.app.state.identity
            )
            conversation_id = _uuid_or_404(conversation_id)
            if not idempotency_key or not 8 <= len(idempotency_key) <= 128:
                raise HTTPException(400, "A valid Idempotency-Key header is required")
            try:
                dialog = await store.get_conversation(conversation_id, user_id)
                begin_task = asyncio.create_task(
                    store.begin_request(
                        conversation_id,
                        user_id,
                        tenant_id,
                        body.message,
                        idempotency_key,
                        dialog["config_version"],
                    )
                )
                try:
                    begin = await asyncio.shield(begin_task)
                except asyncio.CancelledError:
                    try:
                        begin = await drain(begin_task)
                    except Exception:
                        raise asyncio.CancelledError() from None
                    owns_request = not begin.existing
                    raise
            except ConversationMissing as exc:
                raise HTTPException(404, "Dialog not found") from exc
            except IdempotencyConflict as exc:
                raise HTTPException(
                    409, "Idempotency key was used with different request content"
                ) from exc
            except ConversationBusy as exc:
                raise HTTPException(409, "A request is already running in this dialog") from exc

            owns_request = not begin.existing
            begin = await store.recover_memory_result(
                conversation_id, begin, user_id, tenant_id, idempotency_key
            )
            if begin.existing and begin.status == "running":
                raise HTTPException(409, "The idempotent request is still running")
            service = AgentService(
                store=store,
                memory=request.app.state.memory,
                document_repository=request.app.state.documents,
                nimbus_client=request.app.state.nimbus_client,
            )

        def mark_stream_started() -> None:
            nonlocal stream_started
            stream_started = True

        request_span = None
        pending_event = None
        first_delta_at = None
        generation_first_delta = {}
        terminal_sent = False
        transport_error = None

        def encode_event(item):
            nonlocal pending_event
            pending_event = item
            return (
                f"event: {item['event']}\ndata: {json.dumps(item['data'], ensure_ascii=False)}\n\n"
            )

        async def events() -> AsyncIterator[str]:
            nonlocal request_span
            with agent_tracer.start_as_current_span(
                "agent.user_request", record_exception=False, set_status_on_exception=False
            ) as span:
                request_span = span
                span.set_attribute("request.id", begin.request_id)
                span.set_attribute("dialog.id", conversation_id)
                span.set_attribute("auth.user_id", user_id)
                span.set_attribute("agent.config", dialog["config_version"])
                try:
                    try:
                        provider = (
                            None if begin.existing else create_provider(dialog["config_version"])
                        )
                        budgeted_provider = (
                            None
                            if settings.llm_provider == "mock" or begin.existing
                            else create_budgeted_provider(dialog["config_version"])
                        )
                    except Exception as error:
                        await finish_owned("failed", type(error).__name__)
                        trace_context = span.get_span_context()
                        trace_id = (
                            f"{trace_context.trace_id:032x}" if trace_context.is_valid else None
                        )
                        code = (
                            "deadline_exceeded"
                            if isinstance(error, TimeoutError)
                            else "provider_error"
                        )
                        span.set_attribute("agent.status", "failed")
                        yield encode_event(
                            {
                                "event": "error",
                                "data": {
                                    "request_id": begin.request_id,
                                    "code": code,
                                    "quota_scope": getattr(error, "scope", None),
                                    "trace_id": trace_id,
                                },
                            }
                        )
                        yield encode_event(
                            {
                                "event": "done",
                                "data": {
                                    "request_id": begin.request_id,
                                    "status": "failed",
                                    "committed": False,
                                    "trace_id": trace_id,
                                },
                            }
                        )
                        return
                    stream = service.stream(
                        on_start=mark_stream_started,
                        provider=provider,
                        budgeted_provider=budgeted_provider,
                        user_id=user_id,
                        tenant_id=tenant_id,
                        role=role,
                        auth_token=auth_token,
                        conversation_id=conversation_id,
                        request_id=begin.request_id,
                        idempotency_key=idempotency_key,
                        message=body.message,
                        config=dialog["config_version"],
                        begin=begin,
                    )
                    async with aclosing(stream):
                        async for item in stream:
                            if item["event"] == "start":
                                context = span.get_span_context()
                                if context.is_valid:
                                    item["data"]["trace_id"] = f"{context.trace_id:032x}"
                            yield encode_event(item)
                finally:
                    span.set_attribute(
                        "agent.end_to_end_ms", (time.perf_counter() - received_at) * 1000
                    )
                    span.set_attribute(
                        "agent.stream.status",
                        "done_sent" if terminal_sent else "closed_before_done",
                    )
                    span.set_attribute("agent.stream.first_delta_sent", first_delta_at is not None)
                    if transport_error is not None:
                        span.set_attribute("agent.stream.error_type", transport_error)

        event_stream = events()

        class OwnedStreamingResponse(StreamingResponse):
            async def __call__(self, scope, receive, send):
                async def wait_for_disconnect():
                    while True:
                        message = await receive()
                        if message["type"] == "http.disconnect":
                            return

                async def measured_send(message):
                    nonlocal pending_event, first_delta_at, terminal_sent, transport_error
                    try:
                        await send(message)
                    except BaseException as error:
                        transport_error = type(error).__name__
                        raise
                    if message["type"] != "http.response.body" or pending_event is None:
                        return
                    item, pending_event = pending_event, None
                    if request_span is None:
                        return
                    event, data = item["event"], item["data"]
                    now = time.perf_counter()
                    if event == "delta" and data.get("text", "").strip():
                        generation_first_delta.setdefault(data.get("generation_id"), now)
                        if first_delta_at is None:
                            first_delta_at = now
                            elapsed = (now - received_at) * 1000
                            request_span.set_attribute("agent.ttft_ms", elapsed)
                            request_span.set_attribute("agent.ttft_preliminary_ms", elapsed)
                    elif event == "discard":
                        generation_first_delta.pop(data.get("generation_id"), None)
                        request_span.add_event("agent.response.discard_sent")
                    elif event == "commit":
                        first = generation_first_delta.get(data.get("generation_id"))
                        if first is not None:
                            request_span.set_attribute(
                                "agent.ttft_committed_ms", (first - received_at) * 1000
                            )
                        request_span.set_attribute("agent.response.commit_sent", True)
                        request_span.add_event("agent.response.commit_sent")
                    elif event == "done":
                        terminal_sent = True
                        request_span.set_attribute("agent.status", data["status"])
                        request_span.set_attribute(
                            "agent.response.committed", bool(data.get("committed"))
                        )
                        for key in (
                            "llm_calls",
                            "http_attempts",
                            "tool_calls",
                            "unknown_usage_calls",
                        ):
                            value = data.get("metrics", {}).get(key)
                            if value is not None:
                                request_span.set_attribute("agent." + key, value)
                        cost = data.get("metrics", {}).get("cost_estimate")
                        if cost is not None:
                            request_span.set_attribute(
                                "agent.cost_estimate", json.dumps(cost, sort_keys=True)
                            )
                        request_span.add_event("agent.response.done_sent")

                async def send_stream():
                    async with aclosing(event_stream):
                        await self.stream_response(measured_send)

                stream_task = asyncio.create_task(send_stream())
                disconnect_task = asyncio.create_task(wait_for_disconnect())
                try:
                    done, _ = await asyncio.wait(
                        (stream_task, disconnect_task),
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if stream_task in done:
                        disconnect_task.cancel()
                        await asyncio.gather(disconnect_task, return_exceptions=True)
                        stream_task.result()
                    else:
                        disconnect_task.result()
                        stream_task.cancel()
                        result = (await asyncio.gather(stream_task, return_exceptions=True))[0]
                        if isinstance(result, BaseException) and not isinstance(
                            result, asyncio.CancelledError
                        ):
                            raise result
                finally:
                    for task in (stream_task, disconnect_task):
                        if not task.done():
                            task.cancel()
                    for task in (stream_task, disconnect_task):
                        try:
                            await drain(task)
                        except BaseException:
                            pass
                    if not stream_started:
                        await finish_owned("cancelled", "client_disconnected")

        return OwnedStreamingResponse(
            event_stream,
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
                "X-Agent-Request-ID": begin.request_id,
            },
        )
    except asyncio.CancelledError:
        await finish_owned("cancelled", "client_disconnected")
        raise
    except Exception as error:
        await finish_owned("failed", type(error).__name__)
        raise


@app.get("/v1/memories")
async def list_memories(request: Request, authorization: str | None = Header(default=None)):
    user_id, tenant_id, _, _ = await _principal(authorization, request.app.state.identity)
    return _jsonable(await request.app.state.memory.list_facts(user_id, tenant_id))


@app.post("/v1/memories", status_code=201)
async def create_memory(
    body: MemoryRequest,
    request: Request,
    authorization: str | None = Header(default=None),
    idempotency_key: str = Header(alias="Idempotency-Key", min_length=8, max_length=128),
):
    user_id, tenant_id, _, _ = await _principal(authorization, request.app.state.identity)
    return _jsonable(
        await request.app.state.memory.create(
            body.text, user_id, tenant_id, operation_key=idempotency_key
        )
    )


@app.put("/v1/memories/{memory_id}")
async def update_memory(
    memory_id: str,
    body: MemoryRequest,
    request: Request,
    authorization: str | None = Header(default=None),
    idempotency_key: str = Header(alias="Idempotency-Key", min_length=8, max_length=128),
):
    user_id, tenant_id, _, _ = await _principal(authorization, request.app.state.identity)
    memory_id = _uuid_or_404(memory_id)
    try:
        return _jsonable(
            await request.app.state.memory.update(
                memory_id, body.text, user_id, tenant_id, operation_key=idempotency_key
            )
        )
    except MemoryNotFound as exc:
        raise HTTPException(404, "Memory not found") from exc


@app.delete("/v1/memories/{memory_id}", status_code=204)
async def delete_memory(
    memory_id: str,
    request: Request,
    authorization: str | None = Header(default=None),
    idempotency_key: str = Header(alias="Idempotency-Key", min_length=8, max_length=128),
):
    user_id, tenant_id, _, _ = await _principal(authorization, request.app.state.identity)
    memory_id = _uuid_or_404(memory_id)
    try:
        await request.app.state.memory.delete(
            memory_id, user_id, tenant_id, operation_key=idempotency_key
        )
    except MemoryNotFound as exc:
        raise HTTPException(404, "Memory not found") from exc


@app.post("/v1/memories/search")
async def search_memories(
    body: MemoryRequest, request: Request, authorization: str | None = Header(default=None)
):
    user_id, tenant_id, _, _ = await _principal(authorization, request.app.state.identity)
    return _jsonable(await request.app.state.memory.search(body.text, user_id, tenant_id))


@app.post("/v1/proposals", status_code=201)
async def create_proposal(
    body: ProposalRequest,
    request: Request,
    authorization: str | None = Header(default=None),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
):
    await _principal(authorization, request.app.state.identity)
    if not idempotency_key:
        raise HTTPException(400, "Idempotency-Key is required")
    return await _nimbus_request(
        request.app.state.nimbus_client,
        "POST",
        "/v1/proposals",
        authorization,
        headers={"Idempotency-Key": idempotency_key},
        json=body.model_dump(),
    )


class ProposalUpdateRequest(ProposalRequest):
    version: int = Field(ge=1)


@app.put("/v1/proposals/{proposal_id}")
async def update_proposal(
    proposal_id: str,
    body: ProposalUpdateRequest,
    request: Request,
    authorization: str | None = Header(default=None),
):
    await _principal(authorization, request.app.state.identity)
    return await _nimbus_request(
        request.app.state.nimbus_client,
        "PUT",
        f"/v1/proposals/{_uuid_or_404(proposal_id)}",
        authorization,
        json=body.model_dump(),
    )


@app.get("/v1/proposals/{proposal_id}")
async def get_proposal(
    proposal_id: str, request: Request, authorization: str | None = Header(default=None)
):
    await _principal(authorization, request.app.state.identity)
    return await _nimbus_request(
        request.app.state.nimbus_client,
        "GET",
        f"/v1/proposals/{proposal_id}",
        authorization,
    )


@app.post("/v1/proposals/{proposal_id}/confirm")
async def confirm_proposal(
    proposal_id: str,
    body: ConfirmRequest,
    request: Request,
    authorization: str | None = Header(default=None),
    test_fault: str | None = Header(default=None, alias="X-Test-Fault"),
):
    await _principal(authorization, request.app.state.identity)
    if test_fault is not None and (
        test_fault != "lose-response-once"
        or not settings.fault_injection_enabled
        or not settings.nimbusdesk_fault_lost_response
    ):
        raise HTTPException(404, "Not found")
    client = request.app.state.nimbus_client
    current = await _nimbus_request(client, "GET", f"/v1/proposals/{proposal_id}", authorization)
    if current["version"] != body.version:
        raise HTTPException(409, "Proposal version changed")
    if not current["confirmed"]:
        await _nimbus_request(
            client,
            "POST",
            f"/v1/proposals/{proposal_id}/confirm",
            authorization,
            json=body.model_dump(),
        )
    return await _nimbus_request(
        client,
        "POST",
        "/v1/tickets/from-proposal",
        authorization,
        headers={
            "Idempotency-Key": f"agent-confirm:{proposal_id}",
            **({"X-Test-Fault": test_fault} if test_fault else {}),
        },
        json={"proposal_id": proposal_id},
    )


async def _nimbus_request(
    client: httpx.AsyncClient,
    method: str,
    path: str,
    authorization: str | None,
    **kwargs,
):
    headers = {"Authorization": authorization or ""}
    headers.update(kwargs.pop("headers", {}))
    inject(headers)
    try:
        response = await client.request(method, path, headers=headers, **kwargs)
    except httpx.TimeoutException as exc:
        raise HTTPException(504, "Domain service timeout") from exc
    except httpx.HTTPError as exc:
        raise HTTPException(503, "Domain service unavailable") from exc
    if response.status_code >= 400:
        code = (
            response.status_code if response.status_code in {400, 401, 403, 404, 409, 422} else 503
        )
        raise HTTPException(code, "Domain service request failed")
    return response.json() if response.content else None
