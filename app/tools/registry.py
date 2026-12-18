from typing import Any

import httpx

from app.db.repositories.documents import DocumentRepository
from app.tools.nimbusdesk import NimbusDeskTools
from app.tools.schemas import ToolContext, ToolResult, UpdateProposalArgs

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_account",
            "description": "Get the authenticated user's account",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_service_status",
            "description": "Get service status for the authenticated user's account region",
            "parameters": {
                "type": "object",
                "properties": {
                    "service_id": {"type": "string", "enum": ["upload", "auth", "search"]}
                },
                "required": ["service_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "prepare_ticket_proposal",
            "description": "Prepare a support ticket draft for the user to review and confirm separately",
            "parameters": {
                "type": "object",
                "properties": {
                    "service_id": {"type": "string", "enum": ["upload", "auth", "search"]},
                    "subject": {"type": "string", "minLength": 3, "maxLength": 160},
                    "description": {"type": "string", "minLength": 3, "maxLength": 4000},
                    "priority": {"type": "string", "enum": ["P1", "P2", "P3"]},
                },
                "required": ["service_id", "subject", "description"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_ticket",
            "description": "Read an accessible support ticket",
            "parameters": {
                "type": "object",
                "properties": {"ticket_id": {"type": "string"}},
                "required": ["ticket_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_ticket",
            "description": "Create a ticket from an explicitly confirmed proposal",
            "parameters": {
                "type": "object",
                "properties": {"proposal_id": {"type": "string"}},
                "required": ["proposal_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_knowledge",
            "description": (
                "Search accessible current product and organization-policy documents; "
                "personal memory is not in this index. Required for product rules and limits. "
                "found means documents were retrieved, not that they answer the question. "
                "For organization policy, use get_account first and include its organization "
                "name in the local-policy query. Refine a weak search when useful; avoid repeats."
            ),
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
]


TOOL_DEFINITIONS.append(
    {
        "type": "function",
        "function": {
            "name": "update_ticket_proposal",
            "description": "Revise an existing draft only when version matches its current persisted version; a successful update increments version by one. User must review and confirm the new version separately.",
            "parameters": UpdateProposalArgs.model_json_schema(),
        },
    }
)


class ToolRegistry:
    def __init__(
        self,
        context: ToolContext,
        client: httpx.AsyncClient | None = None,
        document_repository: DocumentRepository | None = None,
    ):
        self.adapter = NimbusDeskTools(context, client, document_repository)

    @property
    def definitions(self) -> list[dict[str, Any]]:
        return TOOL_DEFINITIONS

    async def execute(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        return await self.adapter.call(name, arguments)
