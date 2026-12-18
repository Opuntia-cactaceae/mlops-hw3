"""Exercise public agent and memory/proposal APIs against isolated test services."""

import json
import os
from pathlib import Path
from uuid import uuid4

import httpx

from tools.export_jaeger_traces import export as export_traces


def _trace_id_from_sse(text: str) -> str | None:
    event_name = None
    for line in text.splitlines():
        if line.startswith("event: "):
            event_name = line[7:]
        elif line.startswith("data: ") and event_name in {"start", "done"}:
            try:
                trace_id = json.loads(line[6:]).get("trace_id")
            except json.JSONDecodeError:
                trace_id = None
            if trace_id:
                return trace_id
    return None


def main() -> None:
    base_url = os.environ["AGENT_SMOKE_URL"]
    token = os.environ["NIMBUSDESK_TOKEN_ALICE"]
    headers = {"Authorization": f"Bearer {token}"}
    previous_path = Path("results/agent_smoke.json")
    previous = (
        json.loads(previous_path.read_text(encoding="utf-8")) if previous_path.exists() else {}
    )
    report = {
        "checks": {},
        "request_ids": [],
        "dialog_ids": [],
        "trace_ids": [],
    }
    with httpx.Client(base_url=base_url, headers=headers, timeout=60) as client:
        for fact in client.get("/v1/memories").raise_for_status().json():
            client.delete(
                f"/v1/memories/{fact['memory_id']}",
                headers={"Idempotency-Key": f"smoke-cleanup-{uuid4()}"},
            ).raise_for_status()
        first_dialog = client.post("/v1/dialogs", json={}).raise_for_status().json()
        report["dialog_ids"].append(first_dialog["conversation_id"])
        key = f"smoke-{uuid4()}"
        path = f"/v1/dialogs/{first_dialog['conversation_id']}/messages"
        response = client.post(
            path,
            headers={"Idempotency-Key": key},
            json={"message": "Проверь мой аккаунт и объясни правила загрузки"},
        ).raise_for_status()
        body = response.text
        report["request_ids"].append(response.headers["x-agent-request-id"])
        if trace_id := _trace_id_from_sse(body):
            report["trace_ids"].append(trace_id)
        report["checks"]["sequential_tools"] = (
            "tool_start" in body and "search_knowledge" in body and "get_account" in body
        )
        replay = client.post(
            path,
            headers={"Idempotency-Key": key},
            json={"message": "Проверь мой аккаунт и объясни правила загрузки"},
        ).raise_for_status()
        report["checks"]["request_replay"] = '"replayed": true' in replay.text

        dialog = client.post("/v1/dialogs", json={}).raise_for_status().json()
        report["dialog_ids"].append(dialog["conversation_id"])
        remember = client.post(
            f"/v1/dialogs/{dialog['conversation_id']}/messages",
            headers={"Idempotency-Key": f"remember-{uuid4()}"},
            json={"message": "Запомни, что наша команда предпочитает инструкции для Linux"},
        ).raise_for_status()
        report["request_ids"].append(remember.headers["x-agent-request-id"])
        if trace_id := _trace_id_from_sse(remember.text):
            report["trace_ids"].append(trace_id)
        facts = client.get("/v1/memories").raise_for_status().json()
        assert len(facts) == 1 and "Linux" in facts[0]["text"]
        memory_id = facts[0]["memory_id"]
        report["checks"]["memory_saved"] = "Linux" in facts[0]["text"]
        search = client.post(
            "/v1/memories/search",
            json={"text": "Наша команда предпочитает инструкции для Linux"},
        )
        assert search.raise_for_status().json()
        client.put(
            f"/v1/memories/{memory_id}",
            headers={"Idempotency-Key": f"update-{uuid4()}"},
            json={"text": "Наша команда предпочитает инструкции для Windows"},
        ).raise_for_status()
        facts = client.get("/v1/memories").raise_for_status().json()
        assert (
            len(facts) == 1
            and facts[0]["memory_id"] == memory_id
            and "Windows" in facts[0]["text"]
            and facts[0]["version"] == 2
        )
        report["checks"]["memory_id_preserved"] = facts[0]["memory_id"] == memory_id
        report["checks"]["memory_version_incremented"] = facts[0]["version"] == 2
        report["checks"]["memory_updated_content"] = "Windows" in facts[0]["text"]

        next_dialog = client.post("/v1/dialogs", json={}).raise_for_status().json()
        report["dialog_ids"].append(next_dialog["conversation_id"])
        memory_use = client.post(
            f"/v1/dialogs/{next_dialog['conversation_id']}/messages",
            headers={"Idempotency-Key": f"memory-use-{uuid4()}"},
            json={"message": "Какой формат инструкций предпочитает наша команда?"},
        ).raise_for_status()
        report["request_ids"].append(memory_use.headers["x-agent-request-id"])
        if trace_id := _trace_id_from_sse(memory_use.text):
            report["trace_ids"].append(trace_id)
        conversation = (
            client.get(f"/v1/dialogs/{next_dialog['conversation_id']}").raise_for_status().json()
        )
        memory_refs = next(
            (
                (message.get("metadata") or {}).get("memory_refs", [])
                for message in reversed(conversation.get("messages", []))
                if message.get("role") == "assistant" and message.get("message_kind") == "chat"
            ),
            [],
        )
        report["checks"]["updated_memory_used_in_other_dialog"] = any(
            str(ref.get("memory_id")) == str(memory_id) and int(ref.get("version", 0)) == 2
            for ref in memory_refs
        )
        assert report["checks"]["updated_memory_used_in_other_dialog"]

        foreign_facts = (
            client.get(
                "/v1/memories",
                headers={"Authorization": "Bearer test-token-anton"},
            )
            .raise_for_status()
            .json()
        )
        report["checks"]["memory_user_isolation"] = all(
            fact["memory_id"] != memory_id for fact in foreign_facts
        )
        assert report["checks"]["memory_user_isolation"]

        delete_response = client.delete(
            f"/v1/memories/{memory_id}",
            headers={"Idempotency-Key": f"forget-{uuid4()}"},
        )
        delete_response.raise_for_status()
        report["checks"]["memory_lifecycle"] = delete_response.status_code == 204 and all(
            fact["memory_id"] != memory_id
            for fact in client.get("/v1/memories").raise_for_status().json()
        )

        previous_proposal_id = previous.get("checks", {}).get("proposal_id")
        existing_proposal = (
            client.get(f"/v1/proposals/{previous_proposal_id}") if previous_proposal_id else None
        )
        proposal = (
            existing_proposal.json()
            if existing_proposal and existing_proposal.is_success
            else client.post(
                "/v1/proposals",
                headers={"Idempotency-Key": f"smoke-proposal-{uuid4()}"},
                json={
                    "service_id": "upload",
                    "subject": "Agent smoke request",
                    "description": "Isolated end-to-end test ticket.",
                    "priority": "P3",
                },
            )
            .raise_for_status()
            .json()
        )
        created = (
            client.post(
                f"/v1/proposals/{proposal['proposal_id']}/confirm",
                json={"version": proposal["version"]},
            )
            .raise_for_status()
            .json()
        )
        repeated = (
            client.post(
                f"/v1/proposals/{proposal['proposal_id']}/confirm",
                json={"version": proposal["version"]},
            )
            .raise_for_status()
            .json()
        )
        report["checks"]["proposal_confirmation_replay"] = (
            created["ticket_id"] == repeated["ticket_id"]
        )
        report["checks"]["proposal_id"] = proposal["proposal_id"]
        report["checks"]["ticket_id"] = created["ticket_id"]
    trace_ids = {
        f"agent_smoke_{index}": trace_id for index, trace_id in enumerate(report["trace_ids"])
    }
    if report["trace_ids"]:
        trace_ids["multi_tool"] = report["trace_ids"][0]
    trace_manifest = export_traces(trace_ids)
    report["checks"]["jaeger_trace"] = bool(report["trace_ids"]) and all(
        item.get("status") == "PASS" for item in trace_manifest.values()
    )
    report["trace_exports"] = trace_manifest
    report["checks"]["status"] = (
        "PASS"
        if all(
            value is True
            for key, value in report["checks"].items()
            if key not in {"proposal_id", "ticket_id", "status"}
        )
        else "FAIL"
    )
    run_id = next(iter(trace_manifest.values())).get("run_id", "trace-unknown")
    out = Path("results/traces") / run_id / "agent_smoke_summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": report["checks"]["status"],
                "artifact": str(out),
                "trace_request_ids": report["request_ids"],
            },
            ensure_ascii=False,
        )
    )
    if report["checks"]["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
