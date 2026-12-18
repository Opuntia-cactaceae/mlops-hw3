from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ToolContext(BaseModel):
    model_config = ConfigDict(extra="forbid")
    user_id: str
    tenant_id: str
    role: Literal["user", "operator"]
    auth_token: str = Field(repr=False)
    request_id: str
    config: Literal["baseline", "candidate"]
    idempotency_key: str | None = None


class EmptyArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ServiceStatusArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    service_id: Literal["upload", "auth", "search"]


class TicketArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ticket_id: str = Field(pattern="^T[0-9]+$", max_length=16)


class CreateTicketArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    proposal_id: str = Field(pattern="^[0-9a-fA-F-]{36}$")


class PrepareProposalArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    service_id: Literal["upload", "auth", "search"]
    subject: str = Field(min_length=3, max_length=160)
    description: str = Field(min_length=3, max_length=4000)
    priority: Literal["P1", "P2", "P3"] = "P3"


class UpdateProposalArgs(PrepareProposalArgs):
    proposal_id: str = Field(pattern="^[0-9a-fA-F-]{36}$")
    version: int = Field(ge=1)


class KnowledgeArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1, max_length=1000)


class AccountResult(BaseModel):
    tenant_id: str
    name: str
    plan: str
    region: str
    storage_used_gib: int
    storage_limit_gib: int


class ServiceStatusResult(BaseModel):
    service_id: str
    region: str
    status: str
    incident_id: str | None
    description: str


class TicketResult(BaseModel):
    proposal_id: str | None = None
    ticket_id: str
    user_id: str
    tenant_id: str
    service_id: str
    subject: str
    description: str
    priority: Literal["P1", "P2", "P3"]
    status: str
    created_at: datetime | None = None


class ProposalResult(BaseModel):
    proposal_id: str
    owner_user_id: str
    tenant_id: str
    service_id: str
    subject: str
    description: str
    priority: Literal["P1", "P2", "P3"]
    version: int
    confirmed: bool = False
    created_ticket_id: str | None = None


class KnowledgeChunkResult(BaseModel):
    document_id: str
    version: int
    chunk_id: int
    content: str
    score: float
    source: str


class KnowledgeSearchResult(BaseModel):
    status: Literal["found", "weak_relevance", "not_found", "error"]
    chunks: list[KnowledgeChunkResult]
    sources: list[str] = Field(default_factory=list)
    contextual_sources: list[str] = Field(default_factory=list)
    context: str = ""
    context_tokens_estimated: int = 0
    estimate_method: str = ""
    algorithm: str = ""
    config: str = ""
    evidence_assessment: str = "retrieval_does_not_determine_answer_sufficiency"


class ToolResult(BaseModel):
    ok: bool
    data: (
        AccountResult
        | ServiceStatusResult
        | TicketResult
        | ProposalResult
        | KnowledgeSearchResult
        | None
    ) = None
    error: str | None = None
