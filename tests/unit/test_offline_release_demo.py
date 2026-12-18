import pytest

from tools.offline_release_demo import _citation_refs


def test_offline_demo_captures_unique_document_citation_refs():
    results = [
        {"citation": "[upload_limits@3]", "title": "Upload limits"},
        {"citation": "[support_priority@2]", "title": "Support priority"},
        {"citation": "[upload_limits@3]", "title": "Repeated source"},
    ]

    assert _citation_refs(results) == ["[support_priority@2]", "[upload_limits@3]"]


@pytest.mark.parametrize(
    "status,returned_id",
    [("PASS", "id"), ("INCOMPLETE", "id"), ("NOT_TESTED", "id"), ("PASS", "other")],
)
def test_offline_demo_requires_complete_exact_trace(monkeypatch, status, returned_id):
    from tools import export_jaeger_traces, offline_release_demo

    entry = {"status": status, "trace_id": returned_id}
    monkeypatch.setattr(export_jaeger_traces, "export", lambda ids: {"multi_tool": entry})
    if status == "PASS" and returned_id == "id":
        assert offline_release_demo._trace_export({"multi_tool": "id"}) == {"multi_tool": entry}
    else:
        with pytest.raises(AssertionError, match="incomplete"):
            offline_release_demo._trace_export({"multi_tool": "id"})
