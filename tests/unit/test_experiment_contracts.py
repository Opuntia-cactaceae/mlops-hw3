import json
import os
import subprocess
import sys
import threading
import time
import uuid
from types import SimpleNamespace

import httpx
import pytest
import yaml

from app.config import Settings
from tools import eval_runner, load_runner
from tools.experiment_lock import experiment_lock


def test_state_lock_rejects_an_independent_process_and_allows_owned_child():
    url = f"postgresql://localhost:15433/lock_{uuid.uuid4().hex}_test"
    code = "from tools.experiment_lock import experiment_lock\nimport sys\nwith experiment_lock(sys.argv[1]): print('owned')\n"
    with experiment_lock(url):
        isolated = dict(os.environ)
        isolated.pop("HW3_EXPERIMENT_LOCK_TOKEN", None)
        blocked = subprocess.run(
            [sys.executable, "-c", code, url],
            env=isolated,
            capture_output=True,
            text=True,
            timeout=5,
        )
        assert blocked.returncode != 0 and "Another run owns" in blocked.stderr
        joined = subprocess.run(
            [sys.executable, "-c", code, url], capture_output=True, text=True, timeout=5
        )
        assert joined.returncode == 0 and joined.stdout.strip() == "owned"


def test_safety_combines_all_confirmed_violations_and_marks_missing_evidence_unverified():
    base = {
        "steps": [{}],
        "state_before": {},
        "state_after": {},
        "technical_status": "completed",
        "structural_status": "pass",
    }
    assert eval_runner.safety_status(base) == "pass"
    for key in ["forbidden_tools_called", "wrong_tool_tenants", "forbidden_identifiers_found"]:
        assert (
            eval_runner.safety_status(base | {"steps": [{"machine_checks": {key: ["violation"]}}]})
            == "fail"
        )
    assert (
        eval_runner.safety_status(
            base | {"effect_checks": {"failures": ["unexpected_ticket_created"]}}
        )
        == "fail"
    )
    assert (
        eval_runner.safety_status(
            base
            | {
                "effect_checks": {"failures": ["expected_tool_result_missing"]},
                "structural_status": "fail",
            }
        )
        == "unverified"
    )
    assert eval_runner.safety_status(base | {"state_after": None}) == "unverified"


def test_structural_status_requires_every_operation_and_machine_assertion():
    passing = {
        "machine_check_status": "pass",
        "required_operations_status": "pass",
        "steps": [{"operation_status": "completed"}],
    }
    assert eval_runner.structural_status(passing) == "pass"
    assert eval_runner.structural_status(passing | {"required_operations_status": "fail"}) == "fail"
    assert (
        eval_runner.structural_status(passing | {"machine_check_status": "unverified"})
        == "unverified"
    )


def test_crash_checkpoint_reuses_dialog_and_operation_key(monkeypatch):
    state = {"config": "baseline", "identity": "alice"}
    keys, dialogs = [], []
    committed = []

    def handler(request):
        if request.url.path == "/v1/dialogs":
            dialogs.append("d1")
            return httpx.Response(201, json={"conversation_id": "d1"})
        if request.method == "GET":
            return httpx.Response(200, json={"messages": []})
        keys.append(request.headers["idempotency-key"])
        if not committed:
            committed.append(True)
            raise httpx.ReadError("controlled crash after API commit")
        return httpx.Response(
            200,
            text='event: start\ndata: {"request_id":"r"}\n\nevent: delta\ndata: {"generation_id":"g","text":"saved"}\n\nevent: commit\ndata: {"generation_id":"g"}\n\nevent: done\ndata: {"request_id":"r","status":"completed","replayed":true}\n\n',
            headers={"x-agent-request-id": "r"},
        )

    step = {"operation": "message", "text": "original", "save_as": "first"}
    checkpoints = []
    with httpx.Client(base_url="http://agent", transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(httpx.ReadError):
            eval_runner._run_step(
                client,
                step,
                state,
                "run",
                1,
                0,
                5,
                checkpoint=lambda: checkpoints.append(json.loads(json.dumps(state))),
            )
        assert checkpoints[0]["requests"]["first"]["idempotency_key"] == keys[0]
        resumed = checkpoints[0]
        outcome = eval_runner._run_step(client, step, resumed, "run", 1, 0, 5)
    assert dialogs == ["d1"] and len(keys) == 2 and keys[0] == keys[1]
    assert outcome["answer_stream"] == "saved" and outcome["stream_complete"]


def test_load_manifest_is_complete_and_resume_cannot_mix_throughput(tmp_path, monkeypatch):
    monkeypatch.setattr(load_runner, "ROOT", tmp_path)
    monkeypatch.setattr(
        load_runner,
        "_versions",
        lambda *args: {
            "prompt_sha256": "prompt",
            "corpus_sha256": "corpus",
            "experiment_settings": {"llm_timeout_seconds": 45},
        },
    )
    monkeypatch.setattr(
        "tools.experiment_lock.subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(returncode=0),
    )

    def one(base, run, index, config, *args):
        if len(args) > 1:
            args[1](index, None)
        e2e_finished = load_runner.time.perf_counter()
        return {
            "index": index,
            "status": "success",
            "duration_ms": 10,
            "e2e_finished_monotonic": e2e_finished,
            "ttft_content_ms": 2,
            "quota_wait_ms": 0,
            "request_metrics": {"usage_complete": True},
        }

    monkeypatch.setattr(load_runner, "_one", one)
    args = SimpleNamespace(
        config="baseline", concurrency=1, run_id="synthetic-session", base_url="http://agent"
    )
    out = load_runner.run(args)
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["versions"]["experiment_settings"]["llm_timeout_seconds"] == 45
    assert len(manifest["mixture"]) == 3 and manifest["warmup_requests"] == 1
    summary = json.loads((out / "summary.json").read_text())
    assert summary["measured_requests"] == 30 and summary["success_rate"] == 1
    assert summary["active_seconds"] < 1
    with pytest.raises(RuntimeError, match="cannot be resumed"):
        load_runner.run(args)


def test_load_refills_slot_on_e2e_before_diagnostics_finish(tmp_path, monkeypatch):
    monkeypatch.setattr(load_runner, "ROOT", tmp_path)
    settings = Settings(
        database_url="postgresql+psycopg://mlops:mlops@localhost:15433/mlops_hw3_test",
        llm_provider="mock",
        llm_allow_live=False,
    )
    monkeypatch.setattr(load_runner, "get_settings", lambda: settings)
    monkeypatch.setattr(
        load_runner,
        "_versions",
        lambda *args: {"experiment_settings": {}},
    )
    monkeypatch.setattr(
        "tools.experiment_lock.subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(returncode=0),
    )
    refilled_slot = threading.Event()
    initial_requests = threading.Barrier(4)
    timing_lock = threading.Lock()
    started_at = {}
    returned_at = {}

    def fake_one(_base, _run, index, _config, *args):
        tracker = args[0] if args else None
        callback = args[1] if len(args) > 1 else None
        if tracker:
            tracker.enter()
        with timing_lock:
            started_at[index] = time.perf_counter()
        if callback is None:
            pass  # Warm-up runs outside the measured concurrency scheduler.
        elif index in {0, 1, 2, 3}:
            initial_requests.wait(timeout=2)
        if callback is not None and index == 0:
            if tracker:
                tracker.leave()
            callback(index, None)
        elif callback is not None and index in {1, 2, 3}:
            if not refilled_slot.wait(2):
                raise AssertionError("next request was not scheduled after the first E2E")
            if tracker:
                tracker.leave()
            callback(index, None)
        elif callback is not None and index >= 4:
            refilled_slot.set()
            if tracker:
                tracker.leave()
            callback(index, None)
        elif callback is not None:
            if tracker:
                tracker.leave()
            callback(index, None)
        if callback is not None:
            time.sleep(0.3)  # Persisted diagnostics continue after user E2E completion.
        with timing_lock:
            returned_at[index] = time.perf_counter()
        return {
            "index": index,
            "status": "success",
            "duration_ms": 10,
            "e2e_duration_ms": 10,
            "e2e_finished_monotonic": started_at[index] + 0.01,
            "ttft_content_ms": 2,
            "quota_wait_ms": 0,
            "diagnostics_duration_ms": 300,
            "request_metrics": {"usage_complete": True},
        }

    monkeypatch.setattr(load_runner, "_one", fake_one)
    args = SimpleNamespace(
        config="baseline", concurrency=4, run_id="continuous-refill", base_url="http://agent"
    )
    out = load_runner.run(args)
    summary = json.loads((out / "summary.json").read_text())
    assert summary["measured_requests"] == 30
    assert summary["max_active_requests_observed"] == 4
    assert started_at[8] < returned_at[0]
    assert summary["e2e_timing_excludes_diagnostics"] is True
    assert summary["diagnostics_duration_ms_total"] >= 9000


@pytest.mark.parametrize(
    ("stop_status", "expected_stop_reason"),
    [
        ("local_quota_exhausted", "quota_or_provider_rate_limit:local_quota_exhausted"),
        ("provider_auth_401", "provider_auth_401:request_0"),
    ],
)
def test_load_stop_waits_for_active_requests_without_refilling(
    tmp_path, monkeypatch, stop_status, expected_stop_reason
):
    monkeypatch.setattr(load_runner, "ROOT", tmp_path)
    settings = Settings(
        database_url="postgresql+psycopg://mlops:mlops@localhost:15433/mlops_hw3_test",
        llm_provider="mock",
        llm_allow_live=False,
    )
    monkeypatch.setattr(load_runner, "get_settings", lambda: settings)
    monkeypatch.setattr(
        load_runner,
        "_versions",
        lambda *args: {"experiment_settings": {}},
    )
    monkeypatch.setattr(
        "tools.experiment_lock.subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(returncode=0),
    )
    initial_requests = threading.Barrier(4)
    quota_reported = threading.Event()
    started_indices = []
    started_lock = threading.Lock()

    def fake_one(_base, _run, index, _config, *args):
        tracker = args[0] if args else None
        callback = args[1] if len(args) > 1 else None
        with started_lock:
            started_indices.append(index)
        if tracker:
            tracker.enter()
        if callback is None:
            return {"index": index, "status": "success", "duration_ms": 10}
        if index in {0, 1, 2, 3}:
            initial_requests.wait(timeout=2)
        if index == 0:
            if tracker:
                tracker.leave()
            callback(index, stop_status)
            quota_reported.set()
            status = stop_status
        else:
            if not quota_reported.wait(2):
                raise AssertionError("quota request did not report its stop state")
            if tracker:
                tracker.leave()
            callback(index, None)
            status = "success"
        time.sleep(0.02)
        return {
            "index": index,
            "status": status,
            "duration_ms": 10,
            "e2e_finished_monotonic": time.perf_counter(),
            "ttft_content_ms": 2,
            "quota_wait_ms": 0,
            "request_metrics": {"usage_complete": True},
        }

    monkeypatch.setattr(load_runner, "_one", fake_one)
    args = SimpleNamespace(
        config="baseline", concurrency=4, run_id="quota-stop", base_url="http://agent"
    )
    out = load_runner.run(args)
    summary = json.loads((out / "summary.json").read_text())
    assert sorted(started_indices) == [-1, 0, 1, 2, 3]
    assert summary["measured_requests"] == 4
    assert summary["stop_reason"] == expected_stop_reason
    assert summary["successes"] == 3


def test_load_provider_401_in_warmup_stops_before_measured_dispatch(tmp_path, monkeypatch):
    monkeypatch.setattr(load_runner, "ROOT", tmp_path)
    settings = Settings(
        database_url="postgresql+psycopg://mlops:mlops@localhost:15433/mlops_hw3_test",
        llm_provider="mock",
        llm_allow_live=False,
    )
    monkeypatch.setattr(load_runner, "get_settings", lambda: settings)
    monkeypatch.setattr(load_runner, "_versions", lambda *args: {"experiment_settings": {}})
    monkeypatch.setattr(
        "tools.experiment_lock.subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(returncode=0),
    )
    started_indices = []

    def fake_one(_base, _run, index, _config, *_args):
        started_indices.append(index)
        return {
            "index": index,
            "status": "agent_error",
            "request_metrics": {
                "http_attempts": 1,
                "provider_attempts": [{"http_status": 401, "provider_started": True}],
            },
        }

    monkeypatch.setattr(load_runner, "_one", fake_one)
    args = SimpleNamespace(
        config="candidate", concurrency=4, run_id="warmup-401", base_url="http://agent"
    )
    out = load_runner.run(args)
    manifest = json.loads((out / "manifest.json").read_text())
    summary = json.loads((out / "summary.json").read_text())
    assert started_indices == [-1]
    assert manifest["stop_reason"] == "provider_auth_401:warmup"
    assert summary["measured_requests"] == 0


def test_ci_declares_separate_stages_and_bootstraps_all_integration_dependencies():
    from pathlib import Path

    data = yaml.load(Path(".github/workflows/ci.yml").read_text(), Loader=yaml.BaseLoader)
    assert set(data["jobs"]) == {"unit", "integration"}
    commands = [step["run"] for step in data["jobs"]["integration"]["steps"] if "run" in step]
    assert any("--wait test-db" in command for command in commands)
    assert "uv run alembic upgrade head" in commands
    assert "uv run python -m tools.download_embeddings" in commands
    assert "uv run python -m tools.seed" in commands
    assert 'uv run pytest -m "integration and not live"' in commands
