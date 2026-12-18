"""Shared client-side SSE evidence and timing for eval and load."""

import time

from app.sse import StreamProtocolError, StreamState, iter_events


def observe_stream(
    response, started, state: StreamState, events: list, *, disconnect_after_commit=False
):
    first_text = committed_text_at = commit_at = None
    committed_raw_at = None
    raw_first, text_first = {}, {}
    trace_id = quota_scope = protocol_error = error_type = None
    metrics = {}
    event_count = 0
    offending_event = None
    try:
        for name, data in iter_events(response.iter_lines()):
            event = {"event": name, "data": data}
            events.append(event)
            offending_event = event
            state.feed(name, data)
            offending_event = None
            event_count += 1
            elapsed = (time.perf_counter() - started) * 1000
            generation = data.get("generation_id")
            if name in {"start", "done"}:
                trace_id = data.get("trace_id") or trace_id
            if name == "delta":
                raw_first.setdefault(generation, elapsed)
                if data["text"].strip():
                    text_first.setdefault(generation, elapsed)
                    if first_text is None:
                        first_text = elapsed
            elif name == "discard":
                raw_first.pop(generation, None)
                text_first.pop(generation, None)
            elif name == "commit":
                committed_raw_at = raw_first.get(generation)
                committed_text_at = text_first.get(generation)
                commit_at = elapsed
                if disconnect_after_commit:
                    break
            elif name == "error":
                quota_scope = data.get("quota_scope")
                error_type = data.get("error_type")
            elif name == "done":
                metrics = data.get("metrics", {})
    except StreamProtocolError as error:
        protocol_error = str(error)
    completed, error = (False, protocol_error) if protocol_error else state.finish()
    return {
        "completed": completed,
        "stream_error": error,
        "protocol_error": protocol_error,
        "offending_event": offending_event,
        "event_count": event_count,
        "answer": state.answer,
        "trace_id": trace_id,
        "agent_status": state.terminal.get("status") if state.terminal else None,
        "error_code": state.error_code,
        "quota_scope": quota_scope,
        "error_type": error_type,
        "metrics": metrics,
        "first_text_ms": first_text,
        "committed_text_ms": committed_text_at,
        "committed_raw_ms": committed_raw_at,
        "commit_ms": commit_at,
    }


def rounded_ms(value, offset=0.0):
    return round(value + offset, 2) if value is not None else None
