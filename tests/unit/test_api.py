import asyncio
import json
from decimal import Decimal
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from app.main import ConfirmRequest, _jsonable, app, confirm_proposal


def test_jsonable_converts_nested_decimals_before_json_encoding():
    payload = {
        "account": {"balance": Decimal("12.3400")},
        "items": [Decimal("0.5"), {"rate": Decimal("1E-7")}],
    }
    encoded = json.dumps(_jsonable(payload), allow_nan=False)
    assert json.loads(encoded) == {
        "account": {"balance": 12.34},
        "items": [0.5, {"rate": 1e-07}],
    }


def test_legacy_chat_routes_are_removed():
    paths = {route.path for route in app.routes}
    assert "/v1/chat" not in paths
    assert "/v1/chat/stream" not in paths
    assert "/v1/dialogs/{conversation_id}/messages" in paths


def test_confirmation_fault_injection_is_explicit_and_disabled_in_normal_mode(monkeypatch):
    async def principal(*_args):
        return "alice", "aurora", "user", "token"

    monkeypatch.setattr("app.main._principal", principal)
    monkeypatch.setattr("app.main.settings.fault_injection_enabled", False)
    monkeypatch.setattr("app.main.settings.nimbusdesk_fault_lost_response", False)
    with pytest.raises(HTTPException) as error:
        asyncio.run(
            confirm_proposal(
                "proposal-id",
                ConfirmRequest(version=1),
                SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(identity=None))),
                authorization="Bearer test",
                test_fault="lose-response-once",
            )
        )
    assert error.value.status_code == 404


def test_confirmation_forwards_enabled_fault_only_to_ticket_write(monkeypatch):
    calls = []

    async def principal(*_args):
        return "alice", "aurora", "user", "token"

    monkeypatch.setattr("app.main._principal", principal)
    monkeypatch.setattr("app.main.settings.fault_injection_enabled", True)
    monkeypatch.setattr("app.main.settings.nimbusdesk_fault_lost_response", True)

    async def fake_request(_client, method, path, _authorization, **kwargs):
        calls.append((method, path, kwargs))
        if method == "GET":
            return {"version": 1, "confirmed": True}
        return {"ticket_id": "T301"}

    monkeypatch.setattr("app.main._nimbus_request", fake_request)
    result = asyncio.run(
        confirm_proposal(
            "proposal-id",
            ConfirmRequest(version=1),
            SimpleNamespace(
                app=SimpleNamespace(state=SimpleNamespace(identity=None, nimbus_client=object()))
            ),
            authorization="Bearer test",
            test_fault="lose-response-once",
        )
    )
    assert result == {"ticket_id": "T301"}
    assert len(calls) == 2
    assert calls[-1][2]["headers"]["X-Test-Fault"] == "lose-response-once"
    assert "X-Test-Fault" not in calls[0][2].get("headers", {})
