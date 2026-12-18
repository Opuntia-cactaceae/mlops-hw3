"""Capture ordinary RAG or controlled tool-error recovery traces with mock."""

import argparse
import json
import os
from pathlib import Path
from uuid import uuid4

import httpx

from app.sse import StreamState, iter_events
from tools.export_jaeger_traces import export as export_traces

ROOT = Path(__file__).resolve().parents[1]
SECRET_MARKERS = (
    "TRACE_AUDIT_API_KEY_6F72D4",
    "TRACE_AUDIT_PASSWORD_A91C03",
    "TRACE_AUDIT_BEARER_4C8E12",
)
RAG_QUERY = "Каков максимальный размер файла на тарифе Team?"
RECOVERY_QUERY = "Run the controlled tool error recovery fixture"


def main(*, recovery: bool = False) -> None:
    kind = "recovery" if recovery else "ordinary_rag"
    query = RECOVERY_QUERY if recovery else RAG_QUERY
    message = (
        query
        if recovery
        else (
            f"{query} API_KEY={SECRET_MARKERS[0]} password={SECRET_MARKERS[1]} "
            f"Bearer {SECRET_MARKERS[2]}"
        )
    )
    with httpx.Client(
        base_url=os.environ["AGENT_SMOKE_URL"],
        headers={"Authorization": "Bearer test-token-alice"},
        timeout=30,
    ) as client:
        dialog = client.post("/v1/dialogs", json={}).raise_for_status().json()
        response = client.post(
            f"/v1/dialogs/{dialog['conversation_id']}/messages",
            headers={"Idempotency-Key": f"{kind}-{uuid4()}"},
            json={"message": message},
        ).raise_for_status()
    frames = list(iter_events(response.iter_lines()))
    state = StreamState(request_id=response.headers["x-agent-request-id"])
    for name, data in frames:
        state.feed(name, data)
    if not state.finish()[0]:
        raise AssertionError(f"{kind}: streaming response did not complete")
    done = state.terminal or {}
    trace_id = done.get("trace_id") or next(
        (data.get("trace_id") for name, data in frames if name == "start"), None
    )
    if not trace_id:
        raise AssertionError(f"{kind}: missing trace ID")
    if recovery:
        # StreamState rejects events after done; a failed tool must precede completion.
        if not any(
            name == "tool_end" and data.get("name") == "get_ticket" and data.get("ok") is False
            for name, data in frames
        ):
            raise AssertionError("The controlled tool error did not occur")
    elif not any(
        name == "tool_start" and data.get("name") == "search_knowledge" for name, data in frames
    ):
        raise AssertionError("Ordinary RAG scenario did not call retrieval")
    exported = export_traces({kind: trace_id})[kind]
    if exported["status"] != "PASS":
        raise AssertionError(f"{kind} trace is incomplete: {exported}")
    if not recovery:
        jaeger_url = os.getenv("JAEGER_URL", "http://127.0.0.1:16686").rstrip("/")
        raw_trace = httpx.get(f"{jaeger_url}/api/traces/{trace_id}", timeout=15)
        raw_trace.raise_for_status()
        raw_json = json.dumps(raw_trace.json(), ensure_ascii=False)
        if any(marker in raw_json for marker in SECRET_MARKERS):
            raise AssertionError("Synthetic credential marker reached raw Jaeger telemetry")
    result = {
        "status": "PASS",
        "provider": "mock",
        "request_id": response.headers["x-agent-request-id"],
        "trace_id": trace_id,
        "config": "baseline",
        "query": query if recovery else f"{query} [synthetic credential markers omitted]",
        "trace": exported,
        "trace_json": exported["path"],
    }
    if recovery:
        result.update(
            failed_tool_event=True,
            final_request_state=done.get("status"),
            tool_calls=sum(name == "tool_start" for name, _ in frames),
        )
    else:
        result.update(stream_fragments=sum(name == "delta" for name, _ in frames), committed=True)
    path = (ROOT / exported["path"]).with_name(f"{kind}_summary.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--recovery", action="store_true")
    main(recovery=parser.parse_args().recovery)
