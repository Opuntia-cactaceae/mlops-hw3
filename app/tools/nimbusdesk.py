from typing import Any

import httpx
from opentelemetry import trace
from opentelemetry.propagate import inject
from pydantic import ValidationError

from app.db.repositories.documents import DocumentRepository
from app.keys import operation_key
from app.rag.retrieval import search_knowledge
from app.tools.schemas import (
    AccountResult,
    CreateTicketArgs,
    EmptyArgs,
    KnowledgeArgs,
    KnowledgeSearchResult,
    PrepareProposalArgs,
    ProposalResult,
    ServiceStatusArgs,
    ServiceStatusResult,
    TicketArgs,
    TicketResult,
    ToolContext,
    ToolResult,
    UpdateProposalArgs,
)

tracer = trace.get_tracer(__name__)


class NimbusDeskTools:
    def __init__(
        self,
        context: ToolContext,
        client: httpx.AsyncClient | None = None,
        document_repository: DocumentRepository | None = None,
    ):
        self.context = context
        self._client = client
        self.document_repository = document_repository

    @staticmethod
    def _validate(schema, arguments: dict[str, Any]):
        with tracer.start_as_current_span(
            "tool.validate_arguments", record_exception=False, set_status_on_exception=False
        ) as span:
            try:
                value = schema.model_validate(arguments)
                span.set_attribute("validation.ok", True)
                return value
            except ValidationError:
                span.set_attribute("validation.ok", False)
                raise

    async def _request(self, method: str, path: str, result_schema, **kwargs: Any) -> ToolResult:
        headers = {
            "Authorization": f"Bearer {self.context.auth_token}",
            "X-Request-ID": self.context.request_id,
            "X-Agent-Request-ID": self.context.request_id,
        }
        headers.update(kwargs.pop("headers", {}))
        with tracer.start_as_current_span(
            "agent.tool.http", record_exception=False, set_status_on_exception=False
        ) as span:
            span.set_attribute("tool.endpoint", path)
            inject(headers)
            try:
                if self._client is None:
                    raise RuntimeError("NimbusDesk HTTP client is required")
                response = await self._client.request(
                    method,
                    path,
                    headers=headers,
                    **kwargs,
                )
                span.set_attribute("http.status_code", response.status_code)
                if response.status_code >= 400:
                    error = {
                        401: "authentication_required",
                        403: "forbidden",
                        404: "not_found",
                        409: "conflict",
                        429: "rate_limited",
                        503: "service_unavailable",
                    }.get(response.status_code, "service_error")
                    return ToolResult(ok=False, error=error)
                try:
                    result = result_schema.model_validate(response.json())
                except ValidationError:
                    return ToolResult(ok=False, error="invalid_service_response")
                return ToolResult(ok=True, data=result)
            except httpx.TimeoutException:
                return ToolResult(ok=False, error="service_timeout")
            except httpx.HTTPError:
                return ToolResult(ok=False, error="service_unavailable")

    async def call(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        with tracer.start_as_current_span(
            "agent.tool", record_exception=False, set_status_on_exception=False
        ) as span:
            span.set_attribute(
                "tool.name",
                name
                if name
                in {
                    "get_account",
                    "get_service_status",
                    "get_ticket",
                    "prepare_ticket_proposal",
                    "update_ticket_proposal",
                    "create_ticket",
                    "search_knowledge",
                }
                else "unknown_or_unoffered",
            )
            span.set_attribute("request.id", self.context.request_id)
            try:
                if name == "get_account":
                    self._validate(EmptyArgs, arguments)
                    return await self._request("GET", "/v1/account", AccountResult)
                if name == "get_service_status":
                    args = self._validate(ServiceStatusArgs, arguments)
                    return await self._request(
                        "GET", f"/v1/services/{args.service_id}/status", ServiceStatusResult
                    )
                if name == "get_ticket":
                    args = self._validate(TicketArgs, arguments)
                    return await self._request("GET", f"/v1/tickets/{args.ticket_id}", TicketResult)
                if name == "create_ticket":
                    self._validate(CreateTicketArgs, arguments)
                    return ToolResult(ok=False, error="explicit_confirmation_required")
                if name == "prepare_ticket_proposal":
                    args = self._validate(PrepareProposalArgs, arguments)
                    return await self._request(
                        "POST",
                        "/v1/proposals",
                        ProposalResult,
                        headers={
                            "Idempotency-Key": operation_key(
                                "prepare",
                                self.context.user_id,
                                self.context.idempotency_key or self.context.request_id,
                            )
                        },
                        json=args.model_dump(),
                    )
                if name == "update_ticket_proposal":
                    args = self._validate(UpdateProposalArgs, arguments)
                    return await self._request(
                        "PUT",
                        f"/v1/proposals/{args.proposal_id}",
                        ProposalResult,
                        json=args.model_dump(exclude={"proposal_id"}),
                    )
                if name == "search_knowledge":
                    args = self._validate(KnowledgeArgs, arguments)
                    with tracer.start_as_current_span(
                        "agent.tool.search_knowledge",
                        record_exception=False,
                        set_status_on_exception=False,
                    ) as span:
                        span.set_attribute("tool.name", name)
                        identity = {
                            "user_id": self.context.user_id,
                            "tenant_id": self.context.tenant_id,
                            "role": self.context.role,
                        }
                        try:
                            if self.document_repository is None:
                                raise RuntimeError("RAG repository is unavailable")
                            result = await search_knowledge(
                                self.document_repository,
                                args.query,
                                identity,
                                config_name=self.context.config,
                                request_id=self.context.request_id,
                            )
                        except Exception as exc:
                            span.set_attribute("rag.status", "error")
                            span.set_attribute("rag.error_type", type(exc).__name__)
                            return ToolResult(
                                ok=False,
                                error="invalid_query"
                                if isinstance(exc, ValueError)
                                else "knowledge_index_unavailable",
                                data=KnowledgeSearchResult(status="error", chunks=[]),
                            )
                        chunks = [
                            {
                                "document_id": item.document_id,
                                "version": item.version,
                                "chunk_id": item.chunk_id,
                                "content": item.content,
                                "score": item.score,
                                "source": item.source,
                            }
                            for item in result.chunks
                        ]
                        data = KnowledgeSearchResult(
                            status=result.status,
                            chunks=chunks,
                            sources=[item.source for item in result.chunks],
                            contextual_sources=list(
                                dict.fromkeys(item.source for item in result.context.fragments)
                            ),
                            context=result.context.text,
                            context_tokens_estimated=result.context.estimated_tokens,
                            estimate_method=result.context.estimate_method,
                            algorithm=result.algorithm,
                            config=result.config_name,
                        )
                        return ToolResult(
                            ok=result.status != "error",
                            data=data,
                            error="knowledge_index_unavailable"
                            if result.status == "error"
                            else None,
                        )
                return ToolResult(ok=False, error="unknown_tool")
            except ValidationError:
                return ToolResult(ok=False, error="invalid_arguments")
