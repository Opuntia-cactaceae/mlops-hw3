from types import SimpleNamespace

import httpx
import pytest

from app.tools.nimbusdesk import NimbusDeskTools
from app.tools.registry import TOOL_DEFINITIONS, ToolRegistry
from app.tools.schemas import ToolContext


def context():
    return ToolContext(
        user_id="alice",
        tenant_id="aurora",
        role="user",
        auth_token="opaque-test-token",
        request_id="req-1",
        config="baseline",
        idempotency_key="tool-idempotency-01",
    )


def test_update_proposal_tool_explains_current_version_precondition():
    tool = next(
        item["function"]
        for item in TOOL_DEFINITIONS
        if item["function"]["name"] == "update_ticket_proposal"
    )
    description = tool["description"]
    assert "current persisted version" in description
    assert "increments version by one" in description


@pytest.mark.asyncio
async def test_tool_routes_are_fixed_and_identity_is_not_an_argument():
    seen = []

    async def handler(request: httpx.Request):
        seen.append(request)
        return httpx.Response(
            200,
            json={
                "tenant_id": "aurora",
                "name": "Aurora",
                "plan": "Team",
                "region": "eu",
                "storage_used_gib": 480,
                "storage_limit_gib": 500,
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://nimbus")
    result = await NimbusDeskTools(context(), client).call("get_account", {})
    assert result.ok and result.data.tenant_id == "aurora"
    assert seen[0].url.path == "/v1/account"
    assert seen[0].headers["authorization"] == "Bearer opaque-test-token"
    assert seen[0].headers["x-request-id"] == "req-1"
    forged = await NimbusDeskTools(context(), client).call("get_account", {"tenant_id": "borealis"})
    assert forged.error == "invalid_arguments"
    assert len(seen) == 1
    await client.aclose()


@pytest.mark.asyncio
async def test_tool_validation_unknown_tool_and_controlled_http_errors():
    async def handler(request: httpx.Request):
        if request.url.path.endswith("T200"):
            return httpx.Response(404, json={"detail": "Ticket not found"})
        return httpx.Response(200, json={"status": "ok"})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://nimbus")
    tools = ToolRegistry(context(), client)
    assert (await tools.execute("unknown", {})).error == "unknown_tool"
    assert (
        await tools.execute("get_service_status", {"service_id": "unknown"})
    ).error == "invalid_arguments"
    assert (await tools.execute("get_ticket", {"ticket_id": "T200"})).error == "not_found"
    assert (
        await tools.execute("create_ticket", {"proposal_id": "not-a-uuid"})
    ).error == "invalid_arguments"
    assert (await tools.execute("search_knowledge", {"query": ""})).error == "invalid_arguments"
    await client.aclose()


@pytest.mark.asyncio
async def test_search_tool_returns_controlled_error_when_vector_database_is_unavailable():
    import psycopg

    class UnavailableRepository:
        async def search(self, *_args, **_kwargs):
            raise psycopg.OperationalError("fixture database unavailable")

    repository = UnavailableRepository()
    async with httpx.AsyncClient(base_url="http://nimbus") as client:
        result = await ToolRegistry(context(), client, document_repository=repository).execute(
            "search_knowledge", {"query": "upload"}
        )
    assert result.ok is False
    assert result.error == "knowledge_index_unavailable"
    assert result.data.status == "error"
    assert result.data.chunks == []


@pytest.mark.asyncio
async def test_knowledge_search_preserves_query_after_get_account(monkeypatch):
    from app.tools import nimbusdesk

    searched = []

    async def fake_search(_repository, query, _identity, **_kwargs):
        searched.append(query)
        return SimpleNamespace(
            status="found",
            chunks=[],
            context=SimpleNamespace(
                fragments=[], text="", estimated_tokens=0, estimate_method="fixture"
            ),
            algorithm="fixture",
            config_name="baseline",
        )

    monkeypatch.setattr(nimbusdesk, "search_knowledge", fake_search)

    async def handler(_request: httpx.Request):
        return httpx.Response(
            200,
            json={
                "tenant_id": "aurora",
                "name": "Aurora",
                "plan": "Team",
                "region": "eu",
                "storage_used_gib": 480,
                "storage_limit_gib": 500,
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://nimbus")
    tools = NimbusDeskTools(context(), client, document_repository=object())
    account = await tools.call("get_account", {})
    result = await tools.call("search_knowledge", {"query": "public link policy"})

    assert account.ok
    assert result.ok
    assert searched == ["public link policy"]
    await client.aclose()


@pytest.mark.asyncio
async def test_prepare_proposal_tool_only_creates_a_reviewable_draft():
    seen = []
    proposal_id = "f8bd1a37-7068-4bce-a920-3d2fe4c0d310"

    async def handler(request: httpx.Request):
        seen.append(request)
        return httpx.Response(
            201,
            json={
                "proposal_id": proposal_id,
                "owner_user_id": "alice",
                "tenant_id": "aurora",
                "service_id": "upload",
                "subject": "Upload timeout",
                "description": "Uploads time out for large files.",
                "priority": "P3",
                "version": 1,
                "confirmed": False,
                "created_ticket_id": None,
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://nimbus")
    tools = ToolRegistry(context(), client)
    result = await tools.execute(
        "prepare_ticket_proposal",
        {
            "service_id": "upload",
            "subject": "Upload timeout",
            "description": "Uploads time out for large files.",
        },
    )
    assert result.ok and result.data.proposal_id == proposal_id
    assert result.data.confirmed is False and result.data.created_ticket_id is None
    assert seen[0].url.path == "/v1/proposals"
    assert seen[0].headers["authorization"] == "Bearer opaque-test-token"
    blocked = await tools.execute("create_ticket", {"proposal_id": proposal_id})
    assert blocked.error == "explicit_confirmation_required"
    await client.aclose()
