import json

import httpx
import pytest

from tools import normal_trace_smoke


@pytest.mark.parametrize(
    "mode", ["ordinary_rag", "recovery", "missing_error", "wrong_tool", "incomplete"]
)
def test_trace_smoke_modes(tmp_path, monkeypatch, mode):
    recovery = mode in {"recovery", "missing_error", "wrong_tool"}
    kind = "recovery" if recovery else "ordinary_rag"
    trace_id = "a" * 32
    frames = [("start", {"request_id": "r", "trace_id": trace_id})]
    if recovery:
        if mode != "missing_error":
            name = "unknown_tool" if mode == "wrong_tool" else "get_ticket"
            frames += [("tool_start", {"name": name}), ("tool_end", {"name": name, "ok": False})]
    else:
        frames.append(("tool_start", {"name": "search_knowledge"}))
    frames += [
        ("delta", {"generation_id": "g", "text": "answer"}),
        ("commit", {"generation_id": "g"}),
        ("done", {"request_id": "r", "status": "completed", "committed": True}),
    ]
    body = "".join(f"event: {name}\ndata: {json.dumps(data)}\n\n" for name, data in frames)
    factory = httpx.Client

    def handler(request):
        if request.url.path == "/v1/dialogs":
            return httpx.Response(201, json={"conversation_id": "d"})
        message = json.loads(request.content)["message"]
        query = normal_trace_smoke.RECOVERY_QUERY if recovery else normal_trace_smoke.RAG_QUERY
        assert message.startswith(query)
        assert (normal_trace_smoke.SECRET_MARKERS[0] in message) is not recovery
        return httpx.Response(200, text=body, headers={"x-agent-request-id": "r"})

    def export(traces):
        assert traces == {kind: trace_id}
        return {
            kind: {
                "status": "INCOMPLETE" if mode == "incomplete" else "PASS",
                "trace_id": trace_id,
                "path": f"results/{kind}-{trace_id}.json",
            }
        }

    raw_calls = []

    def raw_get(url, **kwargs):
        raw_calls.append(url)
        return httpx.Response(200, json={"data": []}, request=httpx.Request("GET", url))

    monkeypatch.setenv("AGENT_SMOKE_URL", "http://mock-agent")
    monkeypatch.setattr(normal_trace_smoke, "ROOT", tmp_path)
    monkeypatch.setattr(normal_trace_smoke, "export_traces", export)
    monkeypatch.setattr(
        httpx, "Client", lambda **kwargs: factory(transport=httpx.MockTransport(handler), **kwargs)
    )
    monkeypatch.setattr(httpx, "get", raw_get)
    path = tmp_path / "results" / f"{kind}_summary.json"
    if mode in {"missing_error", "wrong_tool", "incomplete"}:
        with pytest.raises(AssertionError):
            normal_trace_smoke.main(recovery=recovery)
        assert not path.exists()
        assert not raw_calls
    else:
        normal_trace_smoke.main(recovery=recovery)
        report = json.loads(path.read_text())
        assert report["trace_id"] == trace_id and report["status"] == "PASS"
        assert bool(raw_calls) is not recovery
        if recovery:
            assert report["failed_tool_event"] and report["final_request_state"] == "completed"
        else:
            assert report["committed"] and report["stream_fragments"] == 1
