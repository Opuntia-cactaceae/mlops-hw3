"""Export Jaeger traces by an explicit trace ID; never substitute a recent trace."""

import argparse
import json
import os
import re
import time
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import httpx

ROOT = Path(__file__).resolve().parents[1]
SENSITIVE_PARTS = (
    "authorization",
    "api_key",
    "groq_api_key",
    "llm_api_key",
    "auth_token",
    "password",
    "apikey",
    "api-key",
    "secret",
    "access_token",
    "refresh_token",
    "exception.message",
    "exception.stacktrace",
)
BEARER = re.compile(r"(?i)bearer\s+[^\s,;]+")


ASSIGNMENT = re.compile(
    r"(?i)(api[_-]?key|password|authorization|auth[_-]?token)\s*[=:]\s*(?:\"[^\"]*\"|'[^']*'|[^\s,;]+)"
)

COMMON_SPANS = {"agent.http", "agent.user_request", "agent.llm_turn"}
TRACE_POLL_BUDGET_SECONDS = 20.0
TRACE_POLL_INTERVAL_SECONDS = 0.5
TRACE_HTTP_TIMEOUT_SECONDS = 3.0


def _span_tags(span):
    return {item.get("key"): item.get("value") for item in span.get("tags", [])}


def _trace_checks(trace, kind):
    spans = trace.get("spans")
    if not isinstance(spans, list) or not spans:
        return {"non_empty_spans": False}, "trace has no spans"
    names = [span.get("operationName") for span in spans]
    tags = [_span_tags(span) for span in spans]
    checks = {"non_empty_spans": True, "http_span": "agent.http" in names}
    if kind not in {"confirmation_lost_response", "confirmation_replay"}:
        checks.update(
            user_request_span="agent.user_request" in names,
            llm_turn_span="agent.llm_turn" in names,
        )
    tool_rows = [
        attrs for name, attrs in zip(names, tags, strict=True) if name == "agent.tool.execute"
    ]
    if kind in {"confirmation_lost_response", "confirmation_replay"}:
        replay = kind == "confirmation_replay"
        expected_status = 200 if replay else 503
        roots = [attrs for name, attrs in zip(names, tags, strict=True) if name == "agent.http"]
        writes = [attrs for name, attrs in zip(names, tags, strict=True) if name == "ticket.create"]
        checks["confirmation_http_status"] = (
            len(roots) == 1 and roots[0].get("http.status_code") == expected_status
        )
        checks["ticket_create_span"] = len(writes) == 1
        if len(writes) == 1:
            checks["idempotency_replayed"] = writes[0].get("idempotency.replayed") is replay
            checks["response_lost"] = writes[0].get("ticket.response_lost") is (not replay)
            checks["ticket_id"] = bool(writes[0].get("ticket.id"))
        checks["scenario_stages"] = all(
            checks.get(name) is True
            for name in (
                "confirmation_http_status",
                "ticket_create_span",
                "idempotency_replayed",
                "response_lost",
                "ticket_id",
            )
        )
    elif kind in {"ordinary_rag", "normal_rag"}:
        rag_rows = [
            attrs for name, attrs in zip(names, tags, strict=True) if name == "rag.retrieval"
        ]
        checks["retrieval_span"] = bool(rag_rows)
        checks["retrieval_found_context"] = any(
            row.get("rag.status") == "found" and bool(row.get("rag.context_sources"))
            for row in rag_rows
        )
        checks["search_tool_span"] = any(
            row.get("tool.name") == "search_knowledge" for row in tool_rows
        )
        checks["completed_request"] = any(row.get("agent.status") == "completed" for row in tags)
        checks["scenario_stages"] = (
            checks["http_span"]
            and checks["user_request_span"]
            and checks["llm_turn_span"]
            and checks["retrieval_span"]
            and checks["retrieval_found_context"]
            and checks["search_tool_span"]
            and checks["completed_request"]
        )
    elif kind == "multi_tool":
        tool_names = {row.get("tool.name") for row in tool_rows}
        rag_rows = [
            attrs for name, attrs in zip(names, tags, strict=True) if name == "rag.retrieval"
        ]
        checks["retrieval_span"] = bool(rag_rows)
        checks["retrieval_found_context"] = any(
            row.get("rag.status") == "found" and bool(row.get("rag.context_sources"))
            for row in rag_rows
        )
        checks["multiple_tool_spans"] = len(tool_rows) >= 2
        checks["search_and_account_tools"] = {"search_knowledge", "get_account"} <= tool_names
        checks["completed_request"] = any(row.get("agent.status") == "completed" for row in tags)
        checks["scenario_stages"] = (
            checks["http_span"]
            and checks["user_request_span"]
            and checks["llm_turn_span"]
            and checks["retrieval_span"]
            and checks["retrieval_found_context"]
            and checks["multiple_tool_spans"]
            and checks["search_and_account_tools"]
            and checks["completed_request"]
        )
    elif kind == "recovery":
        checks["failed_tool_span"] = any(row.get("tool.ok") is False for row in tool_rows)
        checks["continued_llm_turn"] = names.count("agent.llm_turn") >= 2
        checks["completed_request"] = any(row.get("agent.status") == "completed" for row in tags)
        checks["scenario_stages"] = (
            checks["http_span"]
            and checks["user_request_span"]
            and checks["llm_turn_span"]
            and checks["failed_tool_span"]
            and checks["continued_llm_turn"]
            and checks["completed_request"]
        )
    elif kind in {"cancellation", "cancelled_request"}:
        checks["cancelled_status"] = any(row.get("agent.status") == "cancelled" for row in tags)
        checks["scenario_stages"] = (
            checks["http_span"]
            and checks["user_request_span"]
            and checks["llm_turn_span"]
            and checks["cancelled_status"]
        )
    else:
        checks["scenario_stages"] = checks["http_span"] and checks["user_request_span"]
    missing = [
        key
        for key, value in checks.items()
        if key not in {"non_empty_spans", "scenario_stages"} and value is not True
    ]
    return checks, ", ".join(missing) if missing else None


def _trace_issues(trace, trace_id, kind):
    spans = trace.get("spans") or []
    if trace.get("traceID", "").lower() != trace_id.lower() or not spans:
        return ["missing_exact_trace_or_spans"]
    by_id = {span.get("spanID"): span for span in spans}
    processes = trace.get("processes") or {}
    issues = []
    if len(by_id) != len(spans):
        issues.append("duplicate_span_id")

    def parents(span):
        return [
            reference.get("spanID")
            for reference in span.get("references", [])
            if reference.get("refType") == "CHILD_OF"
            and reference.get("traceID", "").lower() == trace_id.lower()
        ]

    def under(span, ancestor_id):
        pending = parents(span)
        seen = set()
        while pending:
            parent_id = pending.pop()
            if parent_id == ancestor_id:
                return True
            if parent_id not in seen and parent_id in by_id:
                seen.add(parent_id)
                pending.extend(parents(by_id[parent_id]))
        return False

    def is_domain(span):
        process = processes.get(span.get("processID"), {})
        return process.get("serviceName") == "nimbusdesk"

    for span in spans:
        if span.get("traceID", "").lower() != trace_id.lower():
            issues.append("span_trace_id_mismatch")
        for reference in span.get("references", []):
            if reference.get("traceID", "").lower() == trace_id.lower():
                if reference.get("spanID") not in by_id:
                    issues.append(f"missing_parent:{span.get('spanID')}")

    # A transport failure before an HTTP response has no corresponding domain span.
    for call in spans:
        if call.get("operationName") != "agent.tool.http":
            continue
        attrs = _span_tags(call)
        endpoint = attrs.get("tool.endpoint")
        status = attrs.get("http.status_code")
        if status is None:
            continue
        branch = [span for span in spans if is_domain(span) and under(span, call.get("spanID"))]
        server = [
            span
            for span in branch
            if _span_tags(span).get("span.kind") == "server"
            and _span_tags(span).get("url.path") == endpoint
            and _span_tags(span).get("http.response.status_code") == status
        ]
        if not server or not any(span.get("operationName") == "nimbusdesk.http" for span in branch):
            issues.append(f"missing_nimbusdesk_branch:{call.get('spanID')}")

    if kind in {"confirmation_lost_response", "confirmation_replay"}:
        replay = kind == "confirmation_replay"
        status = 200 if replay else 503
        roots = [span for span in spans if span.get("operationName") == "agent.http"]
        root = roots[0] if len(roots) == 1 else None
        endpoint_spans = [
            span
            for span in spans
            if is_domain(span)
            and root is not None
            and under(span, root.get("spanID"))
            and _span_tags(span).get("span.kind") == "server"
            and _span_tags(span).get("url.path") == "/v1/tickets/from-proposal"
            and _span_tags(span).get("http.response.status_code") == status
        ]
        if not endpoint_spans:
            issues.append("confirmation_domain_http_status")
        writes = [
            span
            for span in spans
            if span.get("operationName") == "ticket.create"
            and is_domain(span)
            and root is not None
            and under(span, root.get("spanID"))
        ]
        if len(writes) != 1:
            issues.append("confirmation_ticket_create_span")
        else:
            attrs = _span_tags(writes[0])
            if attrs.get("idempotency.replayed") is not replay:
                issues.append("confirmation_replay_flag")
            if attrs.get("ticket.response_lost") is not (not replay):
                issues.append("confirmation_response_lost_flag")
            if not attrs.get("ticket.id"):
                issues.append("confirmation_ticket_id")
            domain_http = [
                span
                for span in spans
                if is_domain(span)
                and span.get("operationName") == "nimbusdesk.http"
                and root is not None
                and under(span, root.get("spanID"))
            ]
            if not endpoint_spans or not any(
                under(writes[0], span.get("spanID")) for span in domain_http
            ):
                issues.append("confirmation_ticket_create_branch")
        if root is None or _span_tags(root).get("http.status_code") != status:
            issues.append("confirmation_http_status")
    return sorted(set(issues))


def _poll_trace(client, base, trace_id, kind, *, budget=None):
    budget = TRACE_POLL_BUDGET_SECONDS if budget is None else budget
    deadline = time.monotonic() + budget
    last_trace = None
    checks = {}
    issues = ["trace_not_found"]
    attempts = max(1, int(budget / TRACE_POLL_INTERVAL_SECONDS) + 1)
    for attempt in range(attempts):
        remaining = deadline - time.monotonic()
        if attempt and remaining <= 0:
            break
        timeout = max(0.1, min(TRACE_HTTP_TIMEOUT_SECONDS, remaining))
        response = client.get(f"{base}/api/traces/{trace_id}", timeout=timeout)
        if response.status_code != 404:
            response.raise_for_status()
            last_trace = next(
                (
                    item
                    for item in response.json().get("data", [])
                    if item.get("traceID", "").lower() == trace_id.lower()
                ),
                None,
            )
            if last_trace is not None:
                issues = _trace_issues(last_trace, trace_id, kind)
                checks, _reason = _trace_checks(last_trace, kind)
                if checks.get("scenario_stages") is not True:
                    issues.extend(
                        name
                        for name, passed in checks.items()
                        if name not in {"non_empty_spans", "scenario_stages"} and passed is not True
                    )
                    issues.append("scenario_stages")
                if not issues:
                    return last_trace, checks, [], "PASS"
        remaining = deadline - time.monotonic()
        if attempt + 1 < attempts and remaining > 0:
            time.sleep(min(TRACE_POLL_INTERVAL_SECONDS, remaining))
    status = "NOT_TESTED" if last_trace is None else "INCOMPLETE"
    return last_trace, checks, sorted(set(issues)), status


def _safe(value):
    if isinstance(value, dict):
        # OTLP/Jaeger attributes use a key/value pair, not the attribute name
        # as a dictionary key. Inspect that name before traversing the value.
        name = str(value.get("key", "")).casefold()
        secret_attribute = any(part in name for part in SENSITIVE_PARTS)
        return {
            key: "[REDACTED]"
            if (secret_attribute and key == "value")
            or any(part in key.casefold() for part in SENSITIVE_PARTS)
            else _safe(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_safe(item) for item in value]
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except (ValueError, TypeError):
            parsed = None
        if isinstance(parsed, (dict, list)):
            return json.dumps(_safe(parsed), ensure_ascii=False)
        return ASSIGNMENT.sub(
            lambda match: match.group(1) + "=[REDACTED]", BEARER.sub("Bearer [REDACTED]", value)
        )
    return value


def export(trace_ids: dict[str, str]) -> dict:
    base = os.getenv("JAEGER_URL", "http://127.0.0.1:16686").rstrip("/")
    run_id = os.getenv("HW3_TRACE_RUN_ID") or (
        f"trace-{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    )
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", run_id):
        raise ValueError("Invalid trace run ID")
    out = ROOT / "results" / "traces" / run_id
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.json"
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            manifest = {}
    else:
        manifest = {}
    current = {}
    with httpx.Client(timeout=TRACE_HTTP_TIMEOUT_SECONDS) as client:
        for kind, trace_id in trace_ids.items():
            if not re.fullmatch(r"[0-9a-fA-F]{16,32}", trace_id):
                raise ValueError(f"Invalid Jaeger trace ID for {kind}")
            trace, checks, issues, status = _poll_trace(client, base, trace_id, kind)
            reason = ", ".join(issues) if issues else None
            entry = {
                "status": status,
                "trace_id": trace_id,
                "run_id": run_id,
                "manifest_path": str(manifest_path.relative_to(ROOT)),
                "checks": checks,
                "reason": reason,
            }
            if trace is not None:
                confirmed = manifest.get(kind, {}).get("status") == "PASS"
                if status == "PASS":
                    path = out / f"{kind}-{trace_id}.json"
                elif confirmed or (out / f"{kind}-{trace_id}.json").exists():
                    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
                    path = out / f"{kind}-{trace_id}-incomplete-{stamp}.json"
                else:
                    path = out / f"{kind}-{trace_id}.json"
                path.write_text(
                    json.dumps(_safe(trace), ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
                entry.update(
                    path=str(path.relative_to(ROOT)),
                    span_count=len(trace.get("spans", [])),
                    span_names=[span.get("operationName") for span in trace.get("spans", [])],
                    spans=[
                        {
                            "span_id": span.get("spanID"),
                            "parent_references": [
                                {
                                    "trace_id": reference.get("traceID"),
                                    "span_id": reference.get("spanID"),
                                    "type": reference.get("refType"),
                                }
                                for reference in span.get("references", [])
                            ],
                            "operation": span.get("operationName"),
                            "start_time_us": span.get("startTime"),
                            "duration_us": span.get("duration"),
                            "attributes": _safe(span.get("tags", [])),
                        }
                        for span in trace.get("spans", [])
                    ],
                )
            previous = manifest.get(kind)
            if previous is None:
                manifest[kind] = entry
            elif previous.get("trace_id", "").lower() != trace_id.lower():
                key = f"{kind}__{trace_id}"
                manifest.setdefault(key, entry)
            elif previous.get("status") == "PASS" and status != "PASS":
                previous["latest_observation"] = entry
            elif previous.get("status") == "PASS" and status == "PASS":
                pass
            else:
                manifest[kind] = entry
            current[kind] = entry
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return current


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", action="append", default=[], metavar="KIND=TRACE_ID")
    args = parser.parse_args()
    trace_ids = {}
    for item in args.trace:
        kind, separator, trace_id = item.partition("=")
        if not separator or not kind:
            parser.error("--trace format is KIND=TRACE_ID")
        trace_ids[kind] = trace_id
    manifest = export(trace_ids)
    print(json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    main()
