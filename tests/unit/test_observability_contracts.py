import json

import httpx
import pytest

from tools import export_jaeger_traces, normal_trace_smoke


class FakePool:
    async def open(self, wait=True):
        return None

    async def close(self):
        return None


@pytest.mark.parametrize(
    "value",
    [
        {"key": "api_key", "value": "sensitive-value"},
        {"key": "database.password", "value": {"stringValue": "sensitive-value"}},
        {"key": "exception.message", "value": "failed: password='sensitive value'"},
        {"key": "exception.stacktrace", "value": '{"api_key":"sensitive-value"}'},
        {"nested": [{"authorization": "Bearer sensitive-value"}]},
    ],
)
def test_structured_secrets_are_redacted(value):
    result = json.dumps(export_jaeger_traces._safe(value))
    assert "sensitive-value" not in result and "sensitive value" not in result
    assert "REDACTED" in result


def test_ordinary_trace_entrypoint_creates_missing_directory(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_SMOKE_URL", "http://mock-agent")
    factory = httpx.Client

    def handler(request):
        if request.url.path == "/v1/dialogs":
            return httpx.Response(201, json={"conversation_id": "d"})
        text = (
            'event: start\ndata: {"request_id":"r","trace_id":"0123456789abcdef"}\n\n'
            'event: tool_start\ndata: {"name":"search_knowledge"}\n\n'
            'event: delta\ndata: {"generation_id":"g","text":"answer"}\n\n'
            'event: commit\ndata: {"generation_id":"g"}\n\n'
            'event: done\ndata: {"request_id":"r","status":"completed","trace_id":"0123456789abcdef"}\n\n'
        )
        return httpx.Response(200, text=text, headers={"x-agent-request-id": "r"})

    monkeypatch.setattr(normal_trace_smoke, "ROOT", tmp_path)
    monkeypatch.setattr(
        normal_trace_smoke.httpx,
        "get",
        lambda *args, **kwargs: httpx.Response(
            200,
            json={"data": []},
            request=httpx.Request("GET", "http://jaeger/api/traces/0123456789abcdef"),
        ),
    )
    monkeypatch.setattr(
        normal_trace_smoke,
        "export_traces",
        lambda traces: {
            "ordinary_rag": {
                "status": "PASS",
                "trace_id": traces["ordinary_rag"],
                "path": "results/traces/run/ordinary_rag-0123456789abcdef.json",
            }
        },
    )
    monkeypatch.setattr(
        httpx, "Client", lambda **kwargs: factory(transport=httpx.MockTransport(handler), **kwargs)
    )
    normal_trace_smoke.main()
    path = tmp_path / "results/traces/run/ordinary_rag_summary.json"
    assert json.loads(path.read_text())["request_id"] == "r"


def test_trace_export_requires_nonempty_exact_scenario_spans():
    trace = {
        "spans": [
            {"operationName": "agent.http", "tags": []},
            {
                "operationName": "agent.user_request",
                "tags": [
                    {"key": "agent.status", "value": "completed"},
                ],
            },
            {"operationName": "agent.llm_turn", "tags": []},
            {
                "operationName": "rag.retrieval",
                "tags": [
                    {"key": "rag.status", "value": "found"},
                    {"key": "rag.context_sources", "value": '["upload_limits@2"]'},
                ],
            },
            {
                "operationName": "agent.tool.execute",
                "tags": [
                    {"key": "tool.name", "value": "search_knowledge"},
                ],
            },
        ]
    }
    checks, reason = export_jaeger_traces._trace_checks(trace, "ordinary_rag")
    assert checks["scenario_stages"] and reason is None
    checks, reason = export_jaeger_traces._trace_checks({"spans": []}, "ordinary_rag")
    assert checks["non_empty_spans"] is False and reason == "trace has no spans"


@pytest.mark.asyncio
async def test_nimbus_otel_disabled_does_not_construct_exporter(monkeypatch):
    from services.nimbusdesk import main as domain

    monkeypatch.setattr(domain, "make_pool", lambda _url: FakePool())
    monkeypatch.setattr(
        domain, "settings", domain.settings.model_copy(update={"otel_enabled": False})
    )

    def unexpected(*args, **kwargs):
        pytest.fail("Disabled OTel constructed telemetry")

    monkeypatch.setattr(domain, "TracerProvider", unexpected)
    monkeypatch.setattr(domain, "OTLPSpanExporter", unexpected)
    async with domain.lifespan(domain.app):
        pass


@pytest.mark.asyncio
async def test_nimbus_otel_enabled_flushes_and_shuts_down_owned_exporter(monkeypatch):
    from services.nimbusdesk import main as domain

    monkeypatch.setattr(domain, "make_pool", lambda _url: FakePool())
    calls = []

    class Provider:
        def __init__(self, **kwargs):
            calls.append("create")

        def add_span_processor(self, processor):
            calls.append("processor")

        def force_flush(self, **kwargs):
            calls.append("flush")

        def shutdown(self):
            calls.append("shutdown")

    monkeypatch.setattr(
        domain, "settings", domain.settings.model_copy(update={"otel_enabled": True})
    )
    monkeypatch.setattr(domain, "TracerProvider", Provider)
    monkeypatch.setattr(domain, "OTLPSpanExporter", lambda **kwargs: object())
    monkeypatch.setattr(domain, "BatchSpanProcessor", lambda exporter: object())
    monkeypatch.setattr(
        domain.trace, "get_tracer_provider", lambda: type("ProxyTracerProvider", (), {})()
    )
    monkeypatch.setattr(domain.trace, "set_tracer_provider", lambda provider: None)
    async with domain.lifespan(domain.app):
        assert calls == ["create", "processor"]
    assert calls == ["create", "processor", "flush", "shutdown"]


@pytest.mark.asyncio
async def test_health_reports_live_model_availability_as_unchecked(monkeypatch):
    from types import SimpleNamespace

    import app.main as api

    factory = httpx.AsyncClient
    monkeypatch.setattr(
        api,
        "settings",
        api.settings.model_copy(
            update={"llm_provider": "groq", "llm_allow_live": True, "otel_enabled": False}
        ),
    )
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: factory(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(200, json={"status": "ok"})
            ),
            **kwargs,
        ),
    )

    class Identity:
        async def health(self):
            return {"postgres": True, "pgvector": True}

    nimbus_client = api.httpx.AsyncClient(base_url="http://nimbusdesk.test")
    request = SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(identity=Identity(), nimbus_client=nimbus_client))
    )
    result = await api.health(request)
    await nimbus_client.aclose()
    payload = json.loads(result.body)
    assert payload["llm"]["availability"] == "not_checked"
    assert payload["nimbusdesk"] == "available" and payload["jaeger"] == "disabled"
