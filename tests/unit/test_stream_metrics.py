import json

import pytest

from app.sse import StreamState
from tools import stream_metrics


class Response:
    def __init__(self, events):
        self.events = events

    def iter_lines(self):
        for name, data in self.events:
            yield f"event: {name}"
            yield f"data: {json.dumps(data)}"
            yield ""


START = ("start", {"request_id": "r", "trace_id": "trace"})
DONE = ("done", {"request_id": "r", "status": "completed", "committed": True})


def observe(monkeypatch, frames, **options):
    ticks = iter(i / 100 for i in range(len(frames)))
    monkeypatch.setattr(stream_metrics.time, "perf_counter", lambda: next(ticks))
    events = []
    result = stream_metrics.observe_stream(Response(frames), 0, StreamState("r"), events, **options)
    return result, events


def test_shared_timing_ignores_whitespace_and_discard_for_committed_text(monkeypatch):
    result, events = observe(
        monkeypatch,
        [
            START,
            ("delta", {"generation_id": "draft", "text": "wrong"}),
            ("discard", {"generation_id": "draft"}),
            ("delta", {"generation_id": "final", "text": " "}),
            ("delta", {"generation_id": "final", "text": "right"}),
            ("commit", {"generation_id": "final"}),
            DONE,
        ],
    )
    assert result["completed"] and result["answer"] == " right"
    assert result["first_text_ms"] == pytest.approx(10)
    assert result["committed_raw_ms"] == pytest.approx(30)
    assert result["committed_text_ms"] == pytest.approx(40)
    assert result["commit_ms"] == pytest.approx(50)
    assert len(events) == result["event_count"] == 7
    assert stream_metrics.rounded_ms(0) == 0
    assert stream_metrics.rounded_ms(None, 10) is None


def test_shared_protocol_error_keeps_offending_event_and_committed_text(monkeypatch):
    result, events = observe(
        monkeypatch,
        [
            START,
            ("delta", {"generation_id": "g", "text": "answer"}),
            ("commit", {"generation_id": "g"}),
            DONE,
            DONE,
        ],
    )
    assert not result["completed"]
    assert result["protocol_error"] == "event_after_done"
    assert result["offending_event"] == events[-1]
    assert result["answer"] == "answer"
    assert result["trace_id"] == "trace"


def test_shared_disconnect_stops_after_commit_without_claiming_done(monkeypatch):
    result, events = observe(
        monkeypatch,
        [
            START,
            ("delta", {"generation_id": "g", "text": "answer"}),
            ("commit", {"generation_id": "g"}),
            DONE,
        ],
        disconnect_after_commit=True,
    )
    assert not result["completed"] and result["stream_error"] == "incomplete_stream"
    assert result["answer"] == "answer" and len(events) == 3


def test_shared_quota_error_and_no_text(monkeypatch):
    result, _ = observe(
        monkeypatch,
        [
            START,
            ("error", {"code": "quota_exhausted", "quota_scope": "day"}),
            ("done", {"request_id": "r", "status": "failed", "metrics": {"http_attempts": 2}}),
        ],
    )
    assert not result["completed"] and result["error_code"] == "quota_exhausted"
    assert result["quota_scope"] == "day" and result["first_text_ms"] is None
    assert result["metrics"] == {"http_attempts": 2}


def test_shared_malformed_frame_keeps_previous_evidence(monkeypatch):
    class BrokenResponse:
        def iter_lines(self):
            yield from Response([START]).iter_lines()
            yield 'data: {"broken":'
            yield ""

    monkeypatch.setattr(stream_metrics.time, "perf_counter", lambda: 0.0)
    events = []
    result = stream_metrics.observe_stream(BrokenResponse(), 0, StreamState("r"), events)
    assert result["protocol_error"] == "invalid_sse_json"
    assert result["trace_id"] == "trace" and len(events) == 1
