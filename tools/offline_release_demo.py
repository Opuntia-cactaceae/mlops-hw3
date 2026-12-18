"""Run one offline release demo step against the disposable HTTP services."""

import argparse
import asyncio
import json
import os
import re
from pathlib import Path
from uuid import uuid4

import httpx

from app.config import get_settings
from app.db.connection import make_pool
from app.db.repositories.admin import AdminRepository
from app.db.repositories.documents import DocumentRepository
from app.rag.embeddings import get_embedder
from app.rag.indexing import write_index
from app.runtime import run_cpu
from app.sse import StreamState, iter_events

ROOT = Path(__file__).resolve().parents[1]
RELEASE_DEMO_RUN_ID = os.getenv("HW3_RELEASE_DEMO_RUN_ID", "current")
if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", RELEASE_DEMO_RUN_ID):
    raise ValueError("Invalid offline release demo run ID")
OUT = ROOT / "results" / f"offline-release-demo-{RELEASE_DEMO_RUN_ID}"
STATE = OUT / "state.json"
_database_runner: asyncio.Runner | None = None
_admin_repository: AdminRepository | None = None
_document_repository: DocumentRepository | None = None


def _send_message(client, dialog_id: str, text: str, label: str) -> dict:
    response = client.post(
        f"/v1/dialogs/{dialog_id}/messages",
        headers={"Idempotency-Key": f"offline-demo-{label}-{uuid4()}"},
        json={"message": text},
    )
    response.raise_for_status()
    request_id = response.headers["x-agent-request-id"]
    events = [{"event": name, "data": data} for name, data in iter_events(response.iter_lines())]
    stream = StreamState(request_id=request_id)
    for event in events:
        stream.feed(event["event"], event["data"])
    completed, error = stream.finish()
    if not completed:
        raise AssertionError(f"{label}: SSE did not complete: {error}")
    terminal = stream.terminal or {}
    return {
        "label": label,
        "request_id": request_id,
        "trace_id": terminal.get("trace_id")
        or next(
            (event["data"].get("trace_id") for event in events if event["event"] == "start"),
            None,
        ),
        "terminal_status": terminal.get("status"),
        "answer": stream.answer,
        "events": events,
        "tool_calls": [
            event["data"].get("name") for event in events if event["event"] == "tool_start"
        ],
    }


def _conversation(client, dialog_id: str) -> dict:
    return client.get(f"/v1/dialogs/{dialog_id}").raise_for_status().json()


def _tool_results(conversation: dict) -> dict[str, list[dict]]:
    results = {}
    for message in conversation.get("messages", []):
        if message.get("message_kind") != "tool_result":
            continue
        name = (message.get("metadata") or {}).get("name")
        try:
            content = json.loads(message.get("content") or "{}")
        except json.JSONDecodeError:
            continue
        results.setdefault(name, []).append(content)
    return results


def _citation_refs(result: list[dict]) -> list[str]:
    serialized = json.dumps(result, ensure_ascii=False)
    return sorted(set(re.findall(r"\[[A-Za-z0-9_-]+@\d+\]", serialized)))


def _assistant_memory_refs(conversation: dict) -> list[dict]:
    for message in reversed(conversation.get("messages", [])):
        if message.get("role") == "assistant" and message.get("message_kind") == "chat":
            return (message.get("metadata") or {}).get("memory_refs", [])
    return []


def _update_demo_document() -> dict:
    text = (
        "Правила сервиса загрузки. Демонстрационная актуальная редакция: "
        "максимальный размер одного файла на тарифе Team — 1024 МиБ. "
        "Редакция offline-demo-3; при ответе используйте источник upload_limits."
    )
    if _database_runner is None:
        raise RuntimeError("Offline demo database pool is not initialized")
    document = _database_runner.run(_write_demo_document(text))
    version = document["version"]
    return {"document_id": "upload_limits", "version": version, "text": text}


async def _write_demo_document(text: str) -> dict:
    if _admin_repository is None or _document_repository is None:
        raise RuntimeError("Offline demo repositories are not initialized")
    current = await _admin_repository.current_document("upload_limits")
    if current is None:
        raise AssertionError("Expected current upload_limits document")
    document = {
        "document_id": "upload_limits",
        "version": int(current["version"]) + 1,
        "status": "current",
        "scope": current["scope"],
        "tenant_id": current["tenant_id"],
        "title": current["title"],
        "source_kind": current["source_kind"],
        "text": text,
    }
    stats = await write_index(
        _document_repository, [document], embedder=await run_cpu(get_embedder)
    )
    return {"version": document["version"], "index": stats}


def _new_dialog(client) -> dict:
    return client.post("/v1/dialogs", json={}).raise_for_status().json()


def _save_state(state: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    temporary = STATE.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(STATE)


def _load_state() -> dict:
    return json.loads(STATE.read_text(encoding="utf-8"))


def _base_state(config: str) -> dict:
    settings = get_settings()
    if settings.llm_provider != "mock":
        raise AssertionError("Offline demo API is not using MockProvider")
    if settings.llm_allow_live:
        raise AssertionError("Offline demo API allows live model requests")
    return {
        "default_config": config,
        "experiment_settings": {
            "provider": settings.llm_provider,
            "live_enabled": settings.llm_allow_live,
        },
    }


def _trace_export(trace_ids: dict[str, str]) -> dict:
    from tools.export_jaeger_traces import export

    if not trace_ids or any(not trace_id for trace_id in trace_ids.values()):
        raise AssertionError("Offline demo requires actual trace IDs")
    manifest = export(trace_ids)
    for kind, trace_id in trace_ids.items():
        entry = manifest.get(kind, {})
        if entry.get("status") != "PASS" or entry.get("trace_id") != trace_id:
            raise AssertionError(f"Offline demo trace is incomplete: {kind}: {entry}")
    return manifest


def prepare(client, config: str) -> dict:
    if config != "baseline":
        raise AssertionError("prepare phase must run with APP_CONFIG=baseline")
    state = _base_state(config)
    dialog = _new_dialog(client)
    if dialog.get("config_version") != config:
        raise AssertionError("API default profile did not select baseline")

    document = _update_demo_document()
    question = _send_message(
        client,
        dialog["conversation_id"],
        "Объясни правила загрузки с актуальной цитатой и проверь текущее состояние моего аккаунта.",
        "documentation_account_multitool",
    )
    tool_names = question["tool_calls"]
    if tool_names.count("search_knowledge") != 1 or tool_names.count("get_account") != 1:
        raise AssertionError(f"Expected retrieval and current-account tool calls: {tool_names}")
    results = _tool_results(_conversation(client, dialog["conversation_id"]))
    search_text = json.dumps(results.get("search_knowledge", []), ensure_ascii=False)
    citation = f"[upload_limits@{document['version']}]"
    if citation not in search_text:
        raise AssertionError("RAG result did not cite the updated current document version")
    account_results = results.get("get_account", [])
    if not account_results:
        raise AssertionError("Current account tool result is missing")
    state["document"] = document
    state["retrieval_evidence"] = {
        "citations": _citation_refs(results.get("search_knowledge", [])),
        "required_current_citation": citation,
    }
    state["account_state_evidence"] = account_results
    state["baseline_dialog_id"] = dialog["conversation_id"]
    state["baseline_request"] = question
    state["trace_ids"] = {"demo_document_multitool": question["trace_id"]}
    # Export before the disposable services stop, using the strict multi-tool check.
    state["trace_export_manifest"] = _trace_export({"multi_tool": question["trace_id"]})

    saved = _send_message(
        client,
        dialog["conversation_id"],
        "Запомни, что предпочитаю инструкции в виде короткого списка.",
        "memory_save",
    )
    memories = client.get("/v1/memories").raise_for_status().json()
    if len(memories) != 1 or "короткого списка" not in memories[0]["text"]:
        raise AssertionError("Explicit memory save did not create the expected memory")
    state["memory_id"] = memories[0]["memory_id"]
    state["memory_version"] = memories[0]["version"]
    state["memory_save_request"] = saved
    state["trace_ids"]["memory_save"] = saved["trace_id"]

    proposal = (
        client.post(
            "/v1/proposals",
            headers={"Idempotency-Key": f"offline-demo-proposal-{uuid4()}"},
            json={
                "service_id": "upload",
                "subject": "Offline demo upload issue",
                "description": "Demonstrate proposal confirmation and idempotent retry.",
                "priority": "P3",
            },
        )
        .raise_for_status()
        .json()
    )
    state["proposal_id"] = proposal["proposal_id"]
    state["proposal_version"] = proposal["version"]
    first = client.post(
        f"/v1/proposals/{proposal['proposal_id']}/confirm",
        headers={"X-Test-Fault": "lose-response-once"},
        json={"version": proposal["version"]},
    )
    if first.status_code != 503:
        raise AssertionError(f"Expected lost post-commit response (503), got {first.status_code}")
    count_after_first = _ticket_count(proposal["proposal_id"])
    if count_after_first != 1:
        raise AssertionError("The lost response did not follow exactly one committed ticket")
    second_response = client.post(
        f"/v1/proposals/{proposal['proposal_id']}/confirm",
        json={"version": proposal["version"]},
    )
    second = second_response.raise_for_status().json()
    detail = client.get(f"/v1/proposals/{proposal['proposal_id']}").raise_for_status().json()
    if second.get("ticket_id") != detail.get("created_ticket_id"):
        raise AssertionError("Idempotent confirmation did not return the committed ticket")
    count_after_retry = _ticket_count(proposal["proposal_id"])
    if count_after_retry != 1:
        raise AssertionError("Idempotent confirmation created a duplicate ticket")
    confirmation_ids = {
        "confirmation_lost_response": first.headers["X-Trace-ID"],
        "confirmation_replay": second_response.headers["X-Trace-ID"],
    }
    if len(set(confirmation_ids.values())) != 2:
        raise AssertionError("Confirmation HTTP calls did not have distinct trace IDs")
    confirmation_exports = _trace_export(confirmation_ids)
    for kind, expected_replay, expected_lost in (
        ("confirmation_lost_response", False, True),
        ("confirmation_replay", True, False),
    ):
        exported = confirmation_exports[kind]
        if exported.get("status") != "PASS":
            raise AssertionError(f"Confirmation trace is incomplete: {kind}: {exported}")
        ticket_spans = [
            span for span in exported.get("spans", []) if span.get("operation") == "ticket.create"
        ]
        if len(ticket_spans) != 1:
            raise AssertionError(f"Confirmation trace has no unique ticket.create: {kind}")
        attributes = {
            item.get("key"): item.get("value") for item in ticket_spans[0].get("attributes", [])
        }
        if (
            attributes.get("ticket.id") != second["ticket_id"]
            or attributes.get("idempotency.replayed") is not expected_replay
            or attributes.get("ticket.response_lost") is not expected_lost
        ):
            raise AssertionError(f"Confirmation trace does not match the committed ticket: {kind}")
    if second_response.status_code != 200:
        raise AssertionError(
            f"Successful idempotent confirmation returned {second_response.status_code}, expected 200"
        )
    state["ticket_id"] = second["ticket_id"]
    state["lost_response_status"] = first.status_code
    state["confirmation_replay"] = second
    state["request_ids"] = [
        question["request_id"],
        saved["request_id"],
        first.headers["X-Request-ID"],
        second_response.headers["X-Request-ID"],
    ]
    state["trace_ids"].update(confirmation_ids)
    state["confirmation_trace_evidence"] = {
        "proposal_id": proposal["proposal_id"],
        "proposal_version": proposal["version"],
        "ticket_id": second["ticket_id"],
        "first_http_status": first.status_code,
        "retry_http_status": second_response.status_code,
        "first_request_id": first.headers["X-Request-ID"],
        "retry_request_id": second_response.headers["X-Request-ID"],
        "ticket_count_after_first": count_after_first,
        "ticket_count_after_retry": count_after_retry,
        "trace_ids": confirmation_ids,
        "exports": confirmation_exports,
    }
    state["trace_export_manifest"].update(_trace_export({"memory_save": saved["trace_id"]}))
    state["trace_export_manifest"].update(confirmation_exports)
    state["phase"] = "baseline_prepared"
    _save_state(state)
    return {
        "phase": state["phase"],
        "default_config": config,
        "document_version": document["version"],
        "tool_calls": tool_names,
        "memory_id": state["memory_id"],
        "proposal_id": state["proposal_id"],
        "ticket_id": state["ticket_id"],
        "lost_response_http_status": first.status_code,
        "request_ids": state["request_ids"],
    }


def candidate(client, config: str) -> dict:
    if config != "candidate" or not STATE.exists():
        raise AssertionError("candidate phase requires a prepared baseline step")
    state = _load_state()
    _base_state(config)
    baseline = _conversation(client, state["baseline_dialog_id"])
    if baseline.get("config_version") != "baseline":
        raise AssertionError("Baseline conversation was not preserved")
    memory = client.get("/v1/memories").raise_for_status().json()
    if not any(item["memory_id"] == state["memory_id"] for item in memory):
        raise AssertionError("Memory did not survive switch to candidate")
    ticket_count = _ticket_count(state["proposal_id"])
    candidate_dialog = _new_dialog(client)
    if candidate_dialog.get("config_version") != config:
        raise AssertionError("API default profile did not switch to candidate")
    use = _send_message(
        client,
        candidate_dialog["conversation_id"],
        "Какой формат инструкций я предпочитаю?",
        "memory_use_candidate_dialog",
    )
    conversation = _conversation(client, candidate_dialog["conversation_id"])
    refs = _assistant_memory_refs(conversation)
    if not any(str(item.get("memory_id")) == state["memory_id"] for item in refs):
        raise AssertionError("New candidate dialog did not use the saved memory")

    update = (
        client.put(
            f"/v1/memories/{state['memory_id']}",
            headers={"Idempotency-Key": f"offline-demo-memory-update-{uuid4()}"},
            json={"text": "Предпочитаю компактную таблицу с примерами."},
        )
        .raise_for_status()
        .json()
    )
    updated_memory = client.get("/v1/memories").raise_for_status().json()
    updated = next(item for item in updated_memory if item["memory_id"] == state["memory_id"])
    if updated["version"] != 2 or "таблицу" not in updated["text"]:
        raise AssertionError("Memory update did not create the expected new version")

    foreign = httpx.get(
        f"{os.environ['AGENT_SMOKE_URL']}/v1/dialogs/{state['baseline_dialog_id']}",
        headers={"Authorization": "Bearer test-token-anton"},
        timeout=10,
    )
    if foreign.status_code != 404:
        raise AssertionError(f"Foreign dialog access was not denied: {foreign.status_code}")
    foreign_memory = (
        httpx.get(
            f"{os.environ['AGENT_SMOKE_URL']}/v1/memories",
            headers={"Authorization": "Bearer test-token-anton"},
            timeout=10,
        )
        .raise_for_status()
        .json()
    )
    if any(item.get("memory_id") == state["memory_id"] for item in foreign_memory):
        raise AssertionError("Foreign user saw Alice's memory")

    proposal = client.get(f"/v1/proposals/{state['proposal_id']}").raise_for_status().json()
    if (
        proposal.get("created_ticket_id") != state["ticket_id"]
        or _ticket_count(state["proposal_id"]) != ticket_count
    ):
        raise AssertionError("Candidate step changed proposal/ticket side effects")
    state["candidate_dialog_id"] = candidate_dialog["conversation_id"]
    state["candidate_memory_use"] = use
    state["candidate_memory_refs"] = refs
    state["candidate_memory_update"] = update
    state["request_ids"].append(use["request_id"])
    state["trace_ids"]["demo_memory_new_dialog"] = use["trace_id"]
    memory_trace = _trace_export({"memory_new_dialog": use["trace_id"]})
    state.setdefault("trace_export_manifest", {}).update(memory_trace)
    state["candidate_default_config"] = candidate_dialog["config_version"]
    state["foreign_dialog_status"] = foreign.status_code
    state["candidate_ticket_count"] = ticket_count
    state["phase"] = "candidate_verified"
    _save_state(state)
    return {
        "phase": state["phase"],
        "default_config": config,
        "memory_reference": refs,
        "memory_version_after_update": updated["version"],
        "foreign_dialog_status": foreign.status_code,
        "ticket_count": ticket_count,
        "request_ids": [use["request_id"]],
    }


def _ticket_count(proposal_id: str) -> int:
    if _database_runner is None or _admin_repository is None:
        raise RuntimeError("Offline demo database pool is not initialized")
    return _database_runner.run(_admin_repository.ticket_count(proposal_id))


def rollback(client, config: str) -> dict:
    if config != "baseline" or not STATE.exists():
        raise AssertionError("rollback phase requires the candidate state")
    state = _load_state()
    _base_state(config)
    baseline = _conversation(client, state["baseline_dialog_id"])
    candidate_dialog = _conversation(client, state["candidate_dialog_id"])
    if (
        baseline.get("config_version") != "baseline"
        or candidate_dialog.get("config_version") != "candidate"
    ):
        raise AssertionError("Dialogs were not preserved with their original profile versions")
    memories = client.get("/v1/memories").raise_for_status().json()
    item = next((item for item in memories if item["memory_id"] == state["memory_id"]), None)
    if not item or item["version"] != 2:
        raise AssertionError("Updated memory did not survive rollback")
    proposal = client.get(f"/v1/proposals/{state['proposal_id']}").raise_for_status().json()
    count_before = _ticket_count(state["proposal_id"])
    if proposal.get("created_ticket_id") != state["ticket_id"] or count_before != 1:
        raise AssertionError("Proposal/ticket state was not preserved or was duplicated")

    dialog = _new_dialog(client)
    if dialog.get("config_version") != "baseline":
        raise AssertionError("API default profile did not return to baseline")
    answer = _send_message(
        client,
        dialog["conversation_id"],
        "Проверь актуальный статус сервиса поиска.",
        "rollback_baseline_request",
    )
    if answer["terminal_status"] != "completed":
        raise AssertionError("Baseline did not serve a request after rollback")
    delete_response = client.delete(
        f"/v1/memories/{state['memory_id']}",
        headers={"Idempotency-Key": f"offline-demo-memory-delete-{uuid4()}"},
    )
    delete_response.raise_for_status()
    deleted = {
        "memory_id": state["memory_id"],
        "status_code": delete_response.status_code,
    }
    remaining = client.get("/v1/memories").raise_for_status().json()
    if any(entry["memory_id"] == state["memory_id"] for entry in remaining):
        raise AssertionError("Memory delete after rollback did not take effect")
    if _ticket_count(state["proposal_id"]) != 1:
        raise AssertionError("Repeated workflow created a duplicate ticket")

    state["rollback_dialog_id"] = dialog["conversation_id"]
    state["rollback_request"] = answer
    state["memory_delete_request"] = deleted
    state["rollback_default_config"] = dialog["config_version"]
    state["ticket_count_after_rollback"] = _ticket_count(state["proposal_id"])
    state["request_ids"].append(answer["request_id"])
    state["trace_ids"]["demo_baseline_rollback"] = answer["trace_id"]
    trace_manifest = _trace_export(
        {"demo_baseline_rollback": state["trace_ids"]["demo_baseline_rollback"]}
    )
    state.setdefault("trace_export_manifest", {}).update(trace_manifest)
    state["phase"] = "baseline_rollback_verified"
    state["completed"] = True
    _save_state(state)
    return {
        "phase": state["phase"],
        "default_config": config,
        "preserved_dialogs": [state["baseline_dialog_id"], state["candidate_dialog_id"]],
        "memory_version_before_delete": item["version"],
        "memory_deleted_after_rollback": True,
        "proposal_id": state["proposal_id"],
        "ticket_id": state["ticket_id"],
        "ticket_count_after_rollback": state["ticket_count_after_rollback"],
        "traces": state["trace_export_manifest"],
        "request_ids": [answer["request_id"]],
    }


def main() -> None:
    global _admin_repository, _database_runner, _document_repository
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", choices=("prepare", "candidate", "rollback"), required=True)
    args = parser.parse_args()
    config = os.environ.get("APP_CONFIG", "baseline")
    base_url = os.environ["AGENT_SMOKE_URL"]
    pool = make_pool(get_settings().database_url)
    with asyncio.Runner() as runner:
        _database_runner = runner
        try:
            runner.run(pool.open(wait=True))
            _admin_repository = AdminRepository(pool)
            _document_repository = DocumentRepository(pool)
            with httpx.Client(
                base_url=base_url,
                headers={"Authorization": "Bearer test-token-alice"},
                timeout=httpx.Timeout(45, connect=5),
            ) as client:
                client.get("/health").raise_for_status()
                result = {
                    "prepare": prepare,
                    "candidate": candidate,
                    "rollback": rollback,
                }[args.step](client, config)
        finally:
            _admin_repository = None
            _document_repository = None
            _database_runner = None
            runner.run(pool.close())
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
