from copy import deepcopy

import httpx

from tools import export_jaeger_traces
from tools.smoke_agent_client import _trace_id_from_sse

TRACE_ID = "a" * 32


def _span(name, span_id, parent=None, *, process="api", **attributes):
    return {
        "traceID": TRACE_ID,
        "spanID": span_id,
        "operationName": name,
        "processID": process,
        "references": []
        if parent is None
        else [
            {
                "refType": "CHILD_OF",
                "traceID": TRACE_ID,
                "spanID": parent,
            }
        ],
        "tags": [{"key": key, "value": value} for key, value in attributes.items()],
    }


def _multi_service_trace():
    spans = [
        _span("agent.http", "root", http_status=200),
        _span("agent.user_request", "request", "root", **{"agent.status": "completed"}),
        _span("agent.llm_turn", "llm", "request"),
        _span(
            "rag.retrieval",
            "rag",
            "request",
            **{
                "rag.status": "found",
                "rag.context_sources": ["upload_limits@3"],
            },
        ),
        _span(
            "agent.tool.execute",
            "search-tool",
            "request",
            **{
                "tool.name": "search_knowledge",
                "tool.ok": True,
            },
        ),
        _span(
            "agent.tool.execute",
            "account-tool",
            "request",
            **{
                "tool.name": "get_account",
                "tool.ok": True,
            },
        ),
        _span(
            "agent.tool.http",
            "domain-call",
            "account-tool",
            **{
                "tool.endpoint": "/v1/account",
                "http.status_code": 200,
            },
        ),
        _span(
            "GET /v1/account",
            "domain-server",
            "domain-call",
            process="nimbus",
            **{
                "span.kind": "server",
                "url.path": "/v1/account",
                "http.response.status_code": 200,
            },
        ),
        _span("nimbusdesk.http", "domain-http", "domain-server", process="nimbus"),
    ]
    for span in spans:
        if span["operationName"] == "agent.http":
            span["tags"] = [{"key": "http.status_code", "value": 200}]
    return {
        "traceID": TRACE_ID,
        "spans": spans,
        "processes": {
            "api": {"serviceName": "agent-smoke"},
            "nimbus": {"serviceName": "nimbusdesk"},
        },
    }


def _confirmation_trace(replay):
    status = 200 if replay else 503
    return {
        "traceID": TRACE_ID,
        "processes": {
            "api": {"serviceName": "agent-smoke"},
            "nimbus": {"serviceName": "nimbusdesk"},
        },
        "spans": [
            _span("agent.http", "root", **{"http.status_code": status}),
            _span(
                "POST /v1/tickets/from-proposal",
                "server",
                "root",
                process="nimbus",
                **{
                    "span.kind": "server",
                    "url.path": "/v1/tickets/from-proposal",
                    "http.response.status_code": status,
                },
            ),
            _span("nimbusdesk.http", "domain-http", "root", process="nimbus"),
            _span(
                "ticket.create",
                "create",
                "domain-http",
                process="nimbus",
                **{
                    "idempotency.replayed": replay,
                    "ticket.response_lost": not replay,
                    "ticket.id": "T-42",
                },
            ),
        ],
    }


class _SequenceClient:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.calls = 0

    def get(self, *_args, **_kwargs):
        self.calls += 1
        return next(self.responses)


class _Response:
    def __init__(self, status, *traces):
        self.status_code = status
        self.traces = traces

    def json(self):
        return {"data": list(self.traces)}

    def raise_for_status(self):
        return None


def test_sse_trace_parser_uses_explicit_request_trace_id():
    trace_id = "c" * 32
    stream = (
        'event: start\ndata: {"request_id":"req","trace_id":"'
        + trace_id
        + '"}\n\nevent: delta\ndata: {"text":"answer"}\n\n'
    )
    assert _trace_id_from_sse(stream) == trace_id


def test_trace_export_uses_exact_id_and_redacts_sensitive_tags(monkeypatch, tmp_path):
    client_factory = httpx.Client
    seen = []
    payload = _multi_service_trace()
    payload["spans"][2]["tags"].append(
        {"key": "http.request.header.authorization", "value": "Bearer secret"}
    )
    wrong = deepcopy(payload)
    wrong["traceID"] = "b" * 32

    def handler(request):
        seen.append(request.url.path)
        return httpx.Response(200, json={"data": [wrong, payload]})

    monkeypatch.setattr(httpx, "Client", lambda **kwargs: _Client(handler, client_factory))
    monkeypatch.setattr(export_jaeger_traces, "ROOT", tmp_path)
    manifest = export_jaeger_traces.export({"multi_tool": TRACE_ID})
    assert seen == [f"/api/traces/{TRACE_ID}"]
    assert manifest["multi_tool"]["status"] == "PASS"
    exported = (tmp_path / manifest["multi_tool"]["path"]).read_text()
    assert "Bearer secret" not in exported
    assert "authorization" in exported


def test_trace_export_checks_required_nimbusdesk_branch():
    trace = _multi_service_trace()
    assert export_jaeger_traces._trace_issues(trace, TRACE_ID, "multi_tool") == []

    trace["spans"] = [span for span in trace["spans"] if span["spanID"] != "domain-http"]
    assert "missing_nimbusdesk_branch:domain-call" in export_jaeger_traces._trace_issues(
        trace, TRACE_ID, "multi_tool"
    )

    duplicate = _multi_service_trace()
    duplicate["spans"].append(deepcopy(duplicate["spans"][0]))
    assert "duplicate_span_id" in export_jaeger_traces._trace_issues(
        duplicate, TRACE_ID, "multi_tool"
    )


def test_unrelated_nimbusdesk_branch_does_not_satisfy_http_call():
    trace = _multi_service_trace()
    server = next(span for span in trace["spans"] if span["spanID"] == "domain-server")
    server["references"][0]["spanID"] = "root"
    assert "missing_nimbusdesk_branch:domain-call" in export_jaeger_traces._trace_issues(
        trace, TRACE_ID, "multi_tool"
    )


def test_incomplete_http_200_is_polled_until_exact_trace_is_complete(monkeypatch):
    partial = deepcopy(_multi_service_trace())
    partial["spans"] = partial["spans"][:-2]
    client = _SequenceClient(
        _Response(404),
        _Response(200),
        _Response(200, partial),
        _Response(200, _multi_service_trace()),
    )
    monkeypatch.setattr(export_jaeger_traces.time, "sleep", lambda _seconds: None)
    trace, checks, issues, status = export_jaeger_traces._poll_trace(
        client, "http://jaeger", TRACE_ID, "multi_tool", budget=2
    )
    assert status == "PASS" and not issues
    assert checks["scenario_stages"] is True
    assert trace["spans"][-1]["spanID"] == "domain-http"
    assert client.calls == 4


def test_incomplete_trace_exhausts_polling_without_becoming_pass(monkeypatch):
    partial = deepcopy(_multi_service_trace())
    partial["spans"] = partial["spans"][:-2]
    client = _SequenceClient(_Response(200, partial))
    monkeypatch.setattr(export_jaeger_traces.time, "sleep", lambda _seconds: None)
    trace, _checks, issues, status = export_jaeger_traces._poll_trace(
        client, "http://jaeger", TRACE_ID, "multi_tool", budget=0
    )
    assert status == "INCOMPLETE"
    assert trace == partial
    assert "missing_nimbusdesk_branch:domain-call" in issues
    assert client.calls == 1


def test_wrong_trace_id_is_not_substituted(monkeypatch, tmp_path):
    wrong = deepcopy(_multi_service_trace())
    wrong["traceID"] = "b" * 32
    client_factory = httpx.Client
    monkeypatch.setattr(
        httpx,
        "Client",
        lambda **kwargs: _Client(
            lambda _request: httpx.Response(200, json={"data": [wrong]}), client_factory
        ),
    )
    monkeypatch.setattr(export_jaeger_traces, "ROOT", tmp_path)
    monkeypatch.setattr(export_jaeger_traces, "TRACE_POLL_BUDGET_SECONDS", 0)
    result = export_jaeger_traces.export({"missing": TRACE_ID})["missing"]
    assert result["status"] == "NOT_TESTED"
    assert result["trace_id"] == TRACE_ID
    assert "path" not in result

    wrong_span = _multi_service_trace()
    wrong_span["spans"][0]["traceID"] = "b" * 32
    assert "span_trace_id_mismatch" in export_jaeger_traces._trace_issues(
        wrong_span, TRACE_ID, "multi_tool"
    )


def test_rest_confirmation_lost_response_and_replay_need_no_llm_spans():
    lost = _confirmation_trace(False)
    replay = _confirmation_trace(True)
    for trace, kind in (
        (lost, "confirmation_lost_response"),
        (replay, "confirmation_replay"),
    ):
        checks, _reason = export_jaeger_traces._trace_checks(trace, kind)
        assert checks["scenario_stages"] is True
        assert export_jaeger_traces._trace_issues(trace, TRACE_ID, kind) == []
        assert "agent.llm_turn" not in [span["operationName"] for span in trace["spans"]]


def test_generic_memory_save_does_not_require_llm_turn():
    trace = {
        "traceID": TRACE_ID,
        "processes": {"api": {"serviceName": "agent-smoke"}},
        "spans": [
            _span("agent.http", "root", **{"http.status_code": 200}),
            _span("agent.user_request", "request", "root", **{"agent.status": "completed"}),
        ],
    }
    checks, _reason = export_jaeger_traces._trace_checks(trace, "memory_save")
    issues = export_jaeger_traces._trace_issues(trace, TRACE_ID, "memory_save")
    assert checks["scenario_stages"] is True
    assert issues == []


class _Client:
    def __init__(self, handler, client_factory):
        self.client = client_factory(transport=httpx.MockTransport(handler))

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.client.close()

    def get(self, *args, **kwargs):
        return self.client.get(*args, **kwargs)
