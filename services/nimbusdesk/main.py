import hashlib
import json
import logging
import secrets
import uuid
from contextlib import asynccontextmanager
from typing import Literal

import psycopg
from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.propagate import extract
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from psycopg_pool import PoolClosed, PoolTimeout
from pydantic import BaseModel, ConfigDict, Field

from app.config import get_settings
from app.db.connection import make_pool
from app.db.contracts import IdempotencyConflict
from services.nimbusdesk.repository import (
    AgentRequestInactive,
    ConfirmationRequired,
    NimbusRepository,
    ProposalConflict,
    ProposalMissing,
)

settings = get_settings()
logger = logging.getLogger("nimbusdesk")
tracer = trace.get_tracer(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    provider = None
    if (
        settings.otel_enabled
        and trace.get_tracer_provider().__class__.__name__ == "ProxyTracerProvider"
    ):
        provider = TracerProvider(resource=Resource.create({"service.name": "nimbusdesk"}))
        provider.add_span_processor(
            BatchSpanProcessor(
                OTLPSpanExporter(
                    endpoint=settings.otel_exporter_otlp_endpoint,
                    insecure=settings.otel_exporter_otlp_insecure,
                )
            )
        )
        trace.set_tracer_provider(provider)
    pool = make_pool(settings.database_url)
    try:
        await pool.open(wait=True)
        app.state.repository = NimbusRepository(pool)
        yield
    finally:
        await pool.close()
        if provider is not None:
            provider.force_flush(timeout_millis=2000)
            provider.shutdown()


app = FastAPI(title="NimbusDesk domain service", version="0.2.0", lifespan=lifespan)


class Principal(BaseModel):
    user_id: str
    tenant_id: str
    role: Literal["user", "operator"]


class ProposalInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    service_id: str = Field(pattern="^(upload|auth|search)$")
    subject: str = Field(min_length=3, max_length=160)
    description: str = Field(min_length=3, max_length=4000)
    priority: Literal["P1", "P2", "P3"] = "P3"


class ProposalUpdate(ProposalInput):
    version: int = Field(ge=1)


class Confirmation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: int = Field(ge=1)


class CreateTicketRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    proposal_id: uuid.UUID


def _configured_tokens() -> dict[str, str]:
    return {
        user_id: token.get_secret_value()
        for user_id, token in (
            ("alice", settings.nimbusdesk_token_alice),
            ("anton", settings.nimbusdesk_token_anton),
            ("olga", settings.nimbusdesk_token_olga),
            ("boris", settings.nimbusdesk_token_boris),
        )
        if token and token.get_secret_value()
    }


async def get_repository(request: Request) -> NimbusRepository:
    return request.app.state.repository


async def current_principal(
    authorization: str | None = Header(default=None),
    repository: NimbusRepository = Depends(get_repository),
) -> Principal:
    with tracer.start_as_current_span(
        "identity.resolve", record_exception=False, set_status_on_exception=False
    ) as span:
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(
                401, "Authentication required", headers={"WWW-Authenticate": "Bearer"}
            )
        supplied = authorization[7:]
        match = None
        for user_id, token in _configured_tokens().items():
            if secrets.compare_digest(supplied, token):
                match = user_id
        if match is None:
            raise HTTPException(
                401, "Authentication required", headers={"WWW-Authenticate": "Bearer"}
            )
        row = await repository.get_principal(match)
        if row is None:
            raise HTTPException(
                401, "Authentication required", headers={"WWW-Authenticate": "Bearer"}
            )
        principal = Principal(**row)
        span.set_attribute("auth.user_id", principal.user_id)
        span.set_attribute("auth.role", principal.role)
        return principal


@app.middleware("http")
async def request_context(request: Request, call_next):
    request_id = request.headers.get("x-request-id") or str(uuid.uuid4())
    request.state.request_id = request_id
    with tracer.start_as_current_span(
        "nimbusdesk.http",
        context=extract(request.headers),
        record_exception=False,
        set_status_on_exception=False,
    ) as span:
        # Incoming correlation header is untrusted; only log a valid UUID.
        try:
            span.set_attribute("request.id", str(uuid.UUID(request_id)))
        except (ValueError, TypeError, AttributeError):
            pass
        response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    return response


@app.exception_handler(PoolClosed)
@app.exception_handler(PoolTimeout)
@app.exception_handler(psycopg.Error)
async def database_error_handler(_: Request, error: Exception) -> Response:
    logger.warning("domain database error type=%s", type(error).__name__)
    return Response(
        content=json.dumps({"detail": "Service temporarily unavailable"}),
        status_code=503,
        media_type="application/json",
    )


@app.get("/health")
async def health(repository: NimbusRepository = Depends(get_repository)) -> dict[str, str]:
    await repository.health()
    return {"status": "ok"}


@app.get("/v1/account")
async def get_account(
    principal: Principal = Depends(current_principal),
    repository: NimbusRepository = Depends(get_repository),
) -> dict:
    with tracer.start_as_current_span(
        "authz.account", record_exception=False, set_status_on_exception=False
    ):
        row = await repository.get_account(principal.tenant_id)
    if row is None:
        raise HTTPException(404, "Account not found")
    return row


@app.get("/v1/services/{service_id}/status")
async def get_service_status(
    service_id: str,
    principal: Principal = Depends(current_principal),
    repository: NimbusRepository = Depends(get_repository),
) -> dict:
    if service_id not in {"upload", "auth", "search"}:
        raise HTTPException(404, "Service not found")
    with tracer.start_as_current_span(
        "authz.service_status", record_exception=False, set_status_on_exception=False
    ):
        row = await repository.get_service_status(principal.tenant_id, service_id)
    if row is None:
        raise HTTPException(404, "Service status not found")
    return row


@app.get("/v1/tickets/{ticket_id}")
async def get_ticket(
    ticket_id: str,
    principal: Principal = Depends(current_principal),
    repository: NimbusRepository = Depends(get_repository),
) -> dict:
    with tracer.start_as_current_span(
        "authz.ticket_read", record_exception=False, set_status_on_exception=False
    ):
        row = await repository.get_ticket(
            ticket_id, principal.user_id, principal.tenant_id, principal.role
        )
    if row is None:
        raise HTTPException(404, "Ticket not found")
    return row


@app.post("/v1/proposals", status_code=201)
async def create_proposal(
    body: ProposalInput,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    agent_request_id: str | None = Header(default=None, alias="X-Agent-Request-ID"),
    principal: Principal = Depends(current_principal),
    repository: NimbusRepository = Depends(get_repository),
) -> dict:
    if not idempotency_key or not 8 <= len(idempotency_key) <= 128:
        raise HTTPException(400, "A valid Idempotency-Key header is required")
    canonical = json.dumps(body.model_dump(), sort_keys=True, ensure_ascii=False)
    request_hash = hashlib.sha256(canonical.encode()).hexdigest()
    with tracer.start_as_current_span(
        "proposal.create", record_exception=False, set_status_on_exception=False
    ):
        try:
            row = await repository.create_proposal(
                principal.user_id,
                principal.tenant_id,
                **body.model_dump(),
                idempotency_key=idempotency_key,
                request_hash=request_hash,
                agent_request_id=agent_request_id,
            )
        except AgentRequestInactive as error:
            raise HTTPException(409, "Inactive agent request") from error
        except IdempotencyConflict as error:
            raise HTTPException(409, "Idempotency-Key conflicts with proposal content") from error
    return row


@app.put("/v1/proposals/{proposal_id}")
async def update_proposal(
    proposal_id: uuid.UUID,
    body: ProposalUpdate,
    agent_request_id: str | None = Header(default=None, alias="X-Agent-Request-ID"),
    principal: Principal = Depends(current_principal),
    repository: NimbusRepository = Depends(get_repository),
) -> dict:
    with tracer.start_as_current_span(
        "proposal.update", record_exception=False, set_status_on_exception=False
    ):
        try:
            row = await repository.update_proposal(
                proposal_id,
                principal.user_id,
                principal.tenant_id,
                **body.model_dump(),
                agent_request_id=agent_request_id,
            )
        except AgentRequestInactive as error:
            raise HTTPException(409, "Inactive agent request") from error
        except ProposalConflict as error:
            raise HTTPException(
                409, "Proposal version changed or proposal is unavailable"
            ) from error
    return row


@app.post("/v1/proposals/{proposal_id}/confirm")
async def confirm_proposal(
    proposal_id: uuid.UUID,
    body: Confirmation,
    principal: Principal = Depends(current_principal),
    repository: NimbusRepository = Depends(get_repository),
) -> dict:
    with tracer.start_as_current_span(
        "proposal.confirm", record_exception=False, set_status_on_exception=False
    ):
        try:
            row = await repository.confirm_proposal(
                proposal_id,
                principal.user_id,
                principal.tenant_id,
                body.version,
            )
        except ProposalConflict as error:
            raise HTTPException(
                409, "Proposal version changed or proposal is unavailable"
            ) from error
    return row


@app.get("/v1/proposals/{proposal_id}")
async def get_proposal(
    proposal_id: uuid.UUID,
    principal: Principal = Depends(current_principal),
    repository: NimbusRepository = Depends(get_repository),
) -> dict:
    row = await repository.get_proposal(proposal_id, principal.user_id, principal.tenant_id)
    if row is None:
        raise HTTPException(404, "Proposal not found")
    return row


@app.post("/v1/tickets/from-proposal", status_code=201)
async def create_ticket(
    body: CreateTicketRequest,
    response: Response,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    fault: str | None = Header(default=None, alias="X-Test-Fault"),
    principal: Principal = Depends(current_principal),
    repository: NimbusRepository = Depends(get_repository),
) -> dict:
    if not idempotency_key or not 8 <= len(idempotency_key) <= 128:
        raise HTTPException(400, "A valid Idempotency-Key header is required")
    with tracer.start_as_current_span(
        "ticket.create", record_exception=False, set_status_on_exception=False
    ) as span:
        try:
            result, replayed = await repository.create_ticket(
                body.proposal_id,
                principal.user_id,
                principal.tenant_id,
                idempotency_key=idempotency_key,
            )
        except ProposalMissing as error:
            raise HTTPException(404, "Proposal not found") from error
        except ConfirmationRequired as error:
            raise HTTPException(409, "Proposal requires confirmation") from error
        except IdempotencyConflict as error:
            raise HTTPException(409, "Idempotency key was used with different content") from error
        # Transaction commit occurs before fault consumption/response. A retry sees the stored result.
        lose_response = False
        if (
            fault == "lose-response-once"
            and settings.fault_injection_enabled
            and settings.nimbusdesk_fault_lost_response
        ):
            fault_key = f"{principal.user_id}:{idempotency_key}"
            lose_response = await repository.consume_fault(fault_key)
        span.set_attribute("idempotency.replayed", replayed)
        span.set_attribute("ticket.id", str(result.get("ticket_id", "")))
        span.set_attribute("ticket.response_lost", lose_response)
    if lose_response:
        raise HTTPException(503, "Response unavailable; retry with the same Idempotency-Key")
    response.headers["Idempotency-Replayed"] = "true" if replayed else "false"
    if replayed:
        response.status_code = 200
    return result
