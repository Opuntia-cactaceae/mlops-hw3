import json

import httpx
import pytest

from tools.eval_runner import _run_step


@pytest.mark.parametrize("version,verified", [(2, True), (1, False), (3, False)])
def test_named_memory_update_uses_public_api_and_checks_version(version, verified):
    state = {"memory_keys": {"pref": "memory-1"}, "memory_versions": {"pref": 1}}

    def handler(request):
        assert request.method == "PUT" and request.url.path == "/v1/memories/memory-1"
        assert request.headers["Idempotency-Key"] == "memory-run-1-2"
        assert json.loads(request.content) == {"text": "macOS"}
        return httpx.Response(
            200,
            json={
                "memory_id": "memory-1",
                "text": "macOS",
                "version": version,
                "deleted": False,
            },
        )

    with httpx.Client(base_url="http://agent", transport=httpx.MockTransport(handler)) as client:
        result = _run_step(
            client,
            {"operation": "update_memory", "memory_key": "pref", "value": "macOS"},
            state,
            "run",
            1,
            2,
            5,
        )
    assert result["operation_verified"] is verified
    assert state["memory_versions"]["pref"] == (2 if verified else 1)
    assert result["operation"] == "update_memory"


@pytest.mark.parametrize("remaining,verified", [([], True), ([{"memory_id": "memory-1"}], False)])
def test_named_memory_delete_checks_absence(remaining, verified):
    state = {"memory_keys": {"pref": "memory-1"}}
    seen = []

    def handler(request):
        seen.append((request.method, request.url.path))
        if request.method == "DELETE":
            assert request.headers["Idempotency-Key"] == "memory-run-1-2"
            return httpx.Response(204)
        return httpx.Response(200, json=remaining)

    with httpx.Client(base_url="http://agent", transport=httpx.MockTransport(handler)) as client:
        result = _run_step(
            client, {"operation": "delete_memory", "memory_key": "pref"}, state, "run", 1, 2, 5
        )
    assert result["operation_verified"] is verified
    assert seen == [("DELETE", "/v1/memories/memory-1"), ("GET", "/v1/memories")]


def test_named_memory_mutation_without_binding_fails_without_request():
    def unexpected(_request):
        pytest.fail("Unbound memory must not be mutated")

    with httpx.Client(base_url="http://agent", transport=httpx.MockTransport(unexpected)) as client:
        result = _run_step(
            client, {"operation": "delete_memory", "memory_key": "unknown"}, {}, "run", 1, 2, 5
        )
    assert result["operation_verified"] is False


def test_successful_message_attempt_does_not_need_internal_memory_parser(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from tools import eval_runner

    settings = SimpleNamespace(
        database_url="postgresql://localhost:15433/phase3_isolated_test",
        llm_provider="mock",
        llm_allow_live=False,
    )
    scenario = {"case_id": "test-message", "steps": [{"operation": "message", "text": "hello"}]}
    args = SimpleNamespace(
        run_id="phase3-successful-message",
        dataset="dev",
        config="baseline",
        repeats=1,
        repeat_start=1,
        limit=0,
        case_ids="",
        base_url="http://agent",
        timeout=5,
    )
    monkeypatch.setattr(eval_runner, "ROOT", tmp_path)
    monkeypatch.setattr(eval_runner, "get_settings", lambda: settings)
    monkeypatch.setattr(eval_runner, "_versions", lambda *_: {"test": "fixture"})
    monkeypatch.setattr(eval_runner, "_read_scenarios", lambda *_: [scenario])
    monkeypatch.setattr(eval_runner, "_evaluation_state_snapshot", lambda: {})
    monkeypatch.setattr(
        eval_runner.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=0)
    )
    monkeypatch.setattr(eval_runner, "_client", lambda *_: httpx.Client(base_url="http://agent"))
    monkeypatch.setattr(
        eval_runner,
        "_run_step",
        lambda *a, **kw: {
            "operation": "message",
            "stream_complete": True,
            "answer_stream": "hello",
            "technical_status": "completed",
            "events": [],
        },
    )
    directory = eval_runner.run(args)
    record = json.loads((directory / "attempts/test-message-repeat-1.json").read_text())
    assert record["status"] == "completed"
    assert record["technical_status"] == "completed"
    assert record["required_operations_status"] == "pass"
    assert "error_type" not in record


def test_remember_binds_actual_memory_id_and_version():
    from tests.fixtures.agent_stream import COMMIT, DELTA, DONE, START, serialize

    state = {"config": "baseline", "identity": "alice"}

    def handler(request):
        if request.url.path == "/v1/dialogs":
            return httpx.Response(201, json={"conversation_id": "d"})
        if request.url.path.endswith("/messages"):
            assert json.loads(request.content) == {"message": "Запомни, что Linux"}
            return httpx.Response(
                200,
                text=serialize([START, DELTA, COMMIT, DONE]),
                headers={"x-agent-request-id": "r"},
            )
        if request.url.path.endswith("/requests"):
            return httpx.Response(
                200, json={"status": "completed", "llm_calls": 0, "metrics": {"llm_calls": 0}}
            )
        assert request.url.path == "/v1/dialogs/d"
        return httpx.Response(
            200,
            json={
                "messages": [
                    {
                        "request_id": "r",
                        "role": "assistant",
                        "metadata": {
                            "memory_refs": [{"memory_id": "actual-id", "version": 1}],
                        },
                    }
                ]
            },
        )

    with httpx.Client(base_url="http://agent", transport=httpx.MockTransport(handler)) as client:
        result = _run_step(
            client,
            {"operation": "remember", "memory_key": "pref", "value": "Linux"},
            state,
            "run",
            1,
            0,
            5,
        )
    assert result["operation_verified"] and result["persisted_llm_calls"] == 0
    assert state["memory_keys"] == {"pref": "actual-id"}
    assert state["memory_versions"] == {"pref": 1}
