"""Regression cases for runner-only changes; no actual database or provider calls."""

from types import SimpleNamespace

import httpx
import pytest

from tests.fixtures.agent_stream import COMMIT, DELTA, DONE, START, serialize
from tools import eval_runner, load_runner


@pytest.mark.parametrize("failure", ["timeout", "http_error", "invalid_json", "missing_metrics"])
def test_diagnostic_failure_does_not_change_user_result_or_free_slot_twice(monkeypatch, failure):
    metrics = {"llm_calls": 1, "http_attempts": 1, "usage_complete": True}
    done = (DONE[0], DONE[1] | {"metrics": metrics})
    callbacks = []
    diagnostics = []

    def handler(request):
        if request.url.path == "/v1/dialogs":
            return httpx.Response(201, json={"conversation_id": "d"})
        if request.url.path.endswith("/messages"):
            return httpx.Response(
                200,
                text=serialize([START, DELTA, COMMIT, done]),
                headers={"x-agent-request-id": "r"},
            )
        diagnostics.append(request.url.path)
        assert callbacks == [(0, None)]
        if failure == "timeout":
            raise httpx.ReadTimeout("diagnostic timeout", request=request)
        if failure == "http_error":
            return httpx.Response(503)
        if failure == "invalid_json":
            return httpx.Response(200, text="not JSON")
        return httpx.Response(200, json={"request_id": "r", "status": "completed", "metrics": {}})

    monkeypatch.setattr(
        load_runner,
        "_identity_client",
        lambda *_: httpx.Client(base_url="http://agent", transport=httpx.MockTransport(handler)),
    )
    tracker = load_runner.ConcurrencyTracker()
    row = load_runner._one(
        "http://agent",
        "run",
        0,
        "baseline",
        tracker,
        lambda index, quota: callbacks.append((index, quota)),
    )
    assert row["status"] == "success" and row["completed"] is True
    assert row["request_metrics"] == metrics
    assert callbacks == [(0, None)] and tracker.active == 0
    assert len(diagnostics) == 1 and row["diagnostics_duration_ms"] >= 0
    assert row["client_ttft_first_nonempty_delta_ms"] is not None
    if failure != "missing_metrics":
        assert row["metrics_retrieval_error"]


@pytest.mark.parametrize(
    "metrics,expected",
    [
        ({}, None),
        ({"llm_calls": 0}, None),
        ({"llm_calls": 0, "http_attempts": 0}, 0.0),
        ({"llm_calls": 1, "usage_complete": False}, None),
        (
            {
                "llm_calls": 1,
                "usage_complete": True,
                "cost_estimate": {
                    "usage_known": True,
                    "currency": "USD",
                    "price_version": "groq-model-pages-2026-12-13-v2",
                    "known_cost_usd_estimate": "0.02",
                    "estimated_cost_usd_with_unknown_usage": "0.02",
                },
            },
            0.02,
        ),
    ],
)
def test_load_cost_requires_evidence(metrics, expected):
    result = load_runner._cost_summary([{"request_metrics": metrics}], 1)
    assert result["estimated_cost_per_success_usd"] == expected
    assert result["unknown_cost_requests"] == int(expected is None)
    assert result["cost_measurement_coverage"] == int(expected is not None)


def test_load_partial_cost_never_divides_known_cost_by_all_successes():
    known = {
        "llm_calls": 1,
        "usage_complete": True,
        "cost_estimate": {
            "usage_known": True,
            "currency": "USD",
            "price_version": "groq-model-pages-2026-12-13-v2",
            "known_cost_usd_estimate": "0.02",
            "estimated_cost_usd_with_unknown_usage": "0.02",
        },
    }
    result = load_runner._cost_summary([{"request_metrics": known}, {}], 2)
    assert result["known_cost_usd_sum"] == 0.02
    assert result["estimated_cost_usd"] is None
    assert result["estimated_cost_per_request_usd"] is None
    assert result["estimated_cost_per_success_usd"] is None
    assert result["cost_estimate_partial"] is True


@pytest.mark.parametrize(
    "health_ready,changed,expected_calls",
    [
        (True, False, 1),
        (False, True, 1),
        (False, False, 2),
    ],
)
def test_eval_connect_recovery_replays_only_after_unchanged_snapshot(
    tmp_path, monkeypatch, health_ready, changed, expected_calls
):
    args = SimpleNamespace(base_url="http://localhost:8001", run_id="fixture", timeout=5)
    step, state, record = {"operation": "message"}, {}, {}
    calls, snapshots, restarts = [], iter([{}, {"changed": 1} if changed else {}]), []
    path = tmp_path / "attempt.json"

    def execute(client, *_args, checkpoint):
        calls.append(str(client.base_url))
        checkpoint()
        if len(calls) == 1:
            raise httpx.ConnectError("offline")
        return {"operation": "message", "stream_complete": True}

    monkeypatch.setattr(eval_runner, "_client", lambda base, _user: httpx.Client(base_url=base))
    monkeypatch.setattr(eval_runner, "_run_step", execute)
    monkeypatch.setattr(
        eval_runner.httpx, "get", lambda *_a, **_kw: SimpleNamespace(is_success=health_ready)
    )
    monkeypatch.setattr(eval_runner, "_evaluation_state_snapshot", lambda: next(snapshots))
    monkeypatch.setenv("EVAL_BASE_URL", args.base_url)

    def restart(base, timeout):
        restarts.append((base, timeout))
        return {
            "base_url": "http://localhost:8002",
            "previous_base_url": base,
            "container_id": "fixture",
        }

    monkeypatch.setattr(eval_runner, "_restart_disposable_eval_api", restart)
    if health_ready:
        with pytest.raises(httpx.ConnectError):
            eval_runner._execute_step(args, step, state, 1, 0, record, path)
        assert not restarts
    elif changed:
        with pytest.raises(RuntimeError, match="api_recovery_changed_experimental_state"):
            eval_runner._execute_step(args, step, state, 1, 0, record, path)
    else:
        assert eval_runner._execute_step(args, step, state, 1, 0, record, path)["stream_complete"]
        assert args.base_url == "http://localhost:8002"
        assert record["api_recoveries"][0]["state_preserved"]
    assert len(calls) == expected_calls


def test_eval_quota_stop_is_not_hidden_by_skipped_steps():
    assert (
        eval_runner._attempt_quota_stop(
            [
                {"stream_error": "quota_exhausted", "quota_scope": "minute"},
                {"technical_status": "not_run"},
            ]
        )
        == "quota_exhausted:minute"
    )
    assert eval_runner._attempt_quota_stop([{"stream_complete": True}]) is None


def test_eval_pacing_is_live_only_and_not_applied_to_replay(monkeypatch):
    sleeps = []
    monkeypatch.setattr(eval_runner.time, "sleep", sleeps.append)
    assert eval_runner._pace_eval_step(SimpleNamespace(llm_provider="mock"), "message") == 0
    assert eval_runner._pace_eval_step(SimpleNamespace(llm_provider="groq"), "repeat_message") == 0
    eval_runner._pace_eval_step(SimpleNamespace(llm_provider="groq"), "message")
    assert sleeps == [eval_runner.EVAL_PACING_SECONDS]


@pytest.mark.parametrize("tokens_used,stop", [(1000, False), (179000, True)])
def test_eval_daily_preflight_does_not_submit_or_reserve(monkeypatch, tokens_used, stop):
    import asyncio

    from app.config import Settings

    settings = Settings()
    seen = []

    async def usage(day):
        seen.append(day)
        return {"tokens_used": tokens_used, "requests_used": 10}

    with asyncio.Runner() as runner:
        monkeypatch.setattr(eval_runner, "_database_runner", runner)
        monkeypatch.setattr(
            eval_runner, "_admin_repository", SimpleNamespace(daily_quota_usage=usage)
        )
        result = eval_runner._quota_preflight(settings, {"steps": [{"operation": "message"}]})
    assert len(seen) == 1 and seen[0].hour == 0
    assert (result is not None) is stop
    if stop:
        assert result["remaining_tokens"] == settings.llm_tokens_per_day - tokens_used


def test_daily_preflight_ignores_memory_and_idempotent_replay():
    from app.config import Settings

    settings = Settings(llm_provider="groq", llm_allow_live=True)
    scenario = {
        "steps": [
            {"operation": "remember"},
            {"operation": "repeat_message"},
        ]
    }
    assert eval_runner._quota_preflight(settings, scenario) is None


def test_daily_preflight_stops_before_attempt_file_or_reset(tmp_path, monkeypatch):
    import json

    from app.config import Settings

    settings = Settings(llm_provider="groq", llm_allow_live=True)
    args = SimpleNamespace(
        run_id="quota-preflight",
        dataset="dev",
        config="baseline",
        repeats=1,
        repeat_start=1,
        limit=0,
        case_ids="",
        base_url="http://agent",
        timeout=100,
    )
    monkeypatch.setattr(eval_runner, "ROOT", tmp_path)
    monkeypatch.setattr(eval_runner, "get_settings", lambda: settings)
    monkeypatch.setattr(eval_runner, "_scenario_file", lambda _: tmp_path / "cases.jsonl")
    monkeypatch.setattr(
        eval_runner,
        "_read_scenarios",
        lambda _: [
            {"case_id": "case-a", "steps": [{"operation": "message"}]},
        ],
    )
    monkeypatch.setattr(eval_runner, "_versions", lambda *_: {"git_commit": "fixture"})
    monkeypatch.setattr(eval_runner, "_quota_preflight", lambda *_: {"remaining_tokens": 100})
    monkeypatch.setattr(eval_runner, "reset_experimental_state", lambda *_: pytest.fail("reset"))
    monkeypatch.setattr(eval_runner, "_execute_step", lambda *_: pytest.fail("submitted"))
    directory = eval_runner.run(args)
    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest["stop_reason"] == "daily_quota_preflight"
    assert manifest["attempt_count"] == 0
    assert not list((directory / "attempts").glob("*.json"))
    assert (directory / "results.jsonl").read_text() == ""
