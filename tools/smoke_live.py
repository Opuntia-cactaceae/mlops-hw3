"""Small opt-in Groq smoke; every HTTP attempt passes through the quota ledger."""

import argparse
import asyncio
import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from app.config import Settings, get_settings
from app.db.connection import make_pool
from app.db.repositories.quota import QuotaRepository
from app.llm.client import BudgetedLLMClient, _safe_rate_headers
from app.llm.groq import GroqProvider, parse_tool_arguments
from app.llm.profiles import profile_settings
from app.llm.quota import QuotaLedger
from app.metrics import attempt_usage, estimate_cost

ROOT = Path(__file__).resolve().parents[1]
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "lookup_plan",
            "description": "Return the fixed local smoke-test plan value.",
            "parameters": {
                "type": "object",
                "properties": {"key": {"type": "string", "enum": ["demo"]}},
                "required": ["key"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lookup_status",
            "description": "Return the fixed local smoke-test status value.",
            "parameters": {
                "type": "object",
                "properties": {"key": {"type": "string", "enum": ["demo"]}},
                "required": ["key"],
                "additionalProperties": False,
            },
        },
    },
]
FIXTURES = {
    "lookup_plan": {"plan": "Team"},
    "lookup_status": {"status": "operational"},
}


def _append(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(row, ensure_ascii=False) + "\n")
        file.flush()
        os.fsync(file.fileno())


def _call_diagnostics(model: str, *, response=None, error=None) -> dict:
    attempts = list(
        getattr(response, "attempts", None)
        if response is not None
        else getattr(error, "attempts", None) or []
    )
    provider_attempts = [item for item in attempts if item.get("provider_started") is True]
    usage = attempt_usage(provider_attempts)
    safe_attempts = []
    for item in attempts:
        row = dict(item)
        row["rate_limit_headers"] = _safe_rate_headers(row.get("rate_limit_headers") or {})
        if row.get("provider_started") is True:
            known = (
                row.get("prompt_tokens") is not None and row.get("completion_tokens") is not None
            )
            row["cost_status"] = "known" if known else "unknown"
            row["cost_estimate"] = estimate_cost(
                model,
                prompt_tokens=row.get("prompt_tokens"),
                completion_tokens=row.get("completion_tokens"),
                cached_prompt_tokens=row.get("cached_prompt_tokens"),
                unknown_tokens_estimate=0 if known else row.get("estimated_tokens", 0),
            )
        else:
            row["cost_status"] = "not_sent"
            row["cost_estimate"] = None
        safe_attempts.append(row)

    provider_attempt_count = len(provider_attempts)
    if provider_attempt_count == 0:
        cost_status = "not_sent"
        total_cost = None
    else:
        unknown_calls = usage["unknown_usage_calls"]
        cost_status = "partial" if unknown_calls else "known"
        total_cost = estimate_cost(
            model,
            prompt_tokens=usage["prompt_tokens"] if usage["known_usage_calls"] else None,
            completion_tokens=usage["completion_tokens"] if usage["known_usage_calls"] else None,
            cached_prompt_tokens=usage["cached_tokens"]
            if usage["known_usage_calls"]
            and usage["cached_usage_unknown_calls"] < usage["known_usage_calls"]
            else None,
            unknown_tokens_estimate=usage["unknown_tokens_estimate"],
        )

    headers = (
        response.rate_limit_headers if response is not None else getattr(error, "headers", {}) or {}
    )
    return {
        "finish_reason": (
            getattr(response, "finish_reason", None)
            if response is not None
            else next(
                (
                    item.get("finish_reason")
                    for item in reversed(attempts)
                    if item.get("finish_reason")
                ),
                None,
            )
        ),
        "error_type": type(error).__name__ if error is not None else None,
        "http_status": getattr(error, "status_code", None) if error is not None else 200,
        "quota_scope": getattr(error, "scope", None) if error is not None else None,
        "http_attempts": provider_attempt_count,
        "retry_statuses": list(
            getattr(response, "retry_statuses", None)
            if response is not None
            else getattr(error, "retry_statuses", None) or []
        ),
        "quota_wait_seconds": (
            getattr(response, "quota_wait_seconds", 0.0)
            if response is not None
            else getattr(error, "waited_seconds", 0.0)
        ),
        "request_not_sent": provider_attempt_count == 0,
        "rate_limit_headers": _safe_rate_headers(headers),
        "attempts": safe_attempts,
        "usage": usage,
        "usage_coverage": (
            usage["known_usage_calls"] / provider_attempt_count if provider_attempt_count else None
        ),
        "cost_status": cost_status,
        "cost_estimate": total_cost,
    }


async def _run_profile(config: str, path: Path, quota_repository: QuotaRepository) -> dict:
    base = Settings()
    if not base.api_key:
        raise RuntimeError("No LLM API key is configured")
    settings, profile = profile_settings(base, config)
    settings = settings.model_copy(
        update={
            "llm_requests_per_day": min(settings.llm_requests_per_day, 40),
            "llm_tokens_per_day": min(settings.llm_tokens_per_day, 50_000),
        }
    )
    provider = GroqProvider(settings)
    budgeted = BudgetedLLMClient(provider, settings, QuotaLedger(settings, quota_repository))
    run_id = f"live-smoke-{config}-{uuid4().hex[:10]}"
    calls = 0
    started = time.perf_counter()
    output = {"profile": config, "model": profile.model_id, "checks": [], "status": "running"}

    async def save_call(name: str, operation, *, streaming: bool = False):
        nonlocal calls
        calls += 1
        call_id = f"{run_id}-{calls}"
        began = time.perf_counter()
        row = {
            "run_id": run_id,
            "profile": config,
            "model": profile.model_id,
            "call_id": call_id,
            "operation": name,
            "status": "running",
        }
        _append(path, row)
        try:
            if not streaming:
                response = await budgeted.generate(
                    operation["messages"],
                    operation.get("tools"),
                    request_id=call_id,
                    call_number=1,
                )
                ttft = None
            else:
                pieces = []
                first_content_ms = None
                response = None
                async for event in budgeted.stream(
                    operation["messages"],
                    operation.get("tools"),
                    request_id=call_id,
                    call_number=1,
                ):
                    if event.text:
                        pieces.append(event.text)
                        if first_content_ms is None:
                            first_content_ms = (time.perf_counter() - began) * 1000
                    if event.response:
                        response = event.response
                if response is None:
                    raise RuntimeError("stream ended without a final usage/response event")
                if pieces:
                    response.text = "".join(pieces)
                ttft = round(first_content_ms, 2) if first_content_ms is not None else None
            if response.prompt_tokens is None or response.completion_tokens is None:
                raise RuntimeError("Groq response did not include token usage")
            result = {
                "run_id": run_id,
                "profile": config,
                "model": profile.model_id,
                "call_id": call_id,
                "operation": name,
                "status": "completed",
                "text": response.text,
                "tool_calls": [
                    {
                        "id": item.id,
                        "name": item.name,
                        "arguments": item.arguments,
                    }
                    for item in response.tool_calls
                ],
                "prompt_tokens": response.prompt_tokens,
                "cached_prompt_tokens": response.cached_prompt_tokens,
                "cached_token_usage_observed": response.cached_prompt_tokens is not None,
                "completion_tokens": response.completion_tokens,
                "reasoning_tokens": response.reasoning_tokens,
                "total_tokens": response.total_tokens,
                "ttft_content_ms": ttft,
                "duration_ms": round((time.perf_counter() - began) * 1000, 2),
                **_call_diagnostics(profile.model_id, response=response),
            }
            _append(path, result)
            return response, result
        except Exception as error:
            _append(
                path,
                {
                    **row,
                    "status": "failed",
                    "duration_ms": round((time.perf_counter() - began) * 1000, 2),
                    **_call_diagnostics(profile.model_id, error=error),
                },
            )
            raise

    try:
        prompt = [{"role": "user", "content": "Reply with the single word ready."}]
        response, record = await save_call("plain_generation", {"messages": prompt})
        output["checks"].append(
            {"name": "plain_generation", "pass": bool(response.text.strip()), "call": record}
        )

        stream_prompt = [{"role": "user", "content": "Reply with the single word stream."}]
        streamed, stream_record = await save_call(
            "plain_streaming", {"messages": stream_prompt}, streaming=True
        )
        output["checks"].append(
            {
                "name": "plain_streaming",
                "pass": bool(streamed.text.strip()),
                "call": stream_record,
            }
        )

        messages = [
            {
                "role": "system",
                "content": (
                    "Use the local lookup tools. Retrieve both the plan and status values. "
                    "Do not guess their values."
                ),
            },
            {"role": "user", "content": "Get the plan and current status for demo."},
        ]
        tool_response, tool_record = await save_call(
            "streaming_tool_calls", {"messages": messages, "tools": TOOLS}, streaming=True
        )
        received = []
        used = set()
        for call in tool_response.tool_calls:
            if call.name not in FIXTURES:
                raise RuntimeError("model requested an unknown smoke tool")
            arguments = parse_tool_arguments(call)
            if arguments != {"key": "demo"}:
                raise RuntimeError("model returned invalid smoke tool arguments")
            used.add(call.name)
            received.append(
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": call.arguments},
                }
            )
        expected_count = 2 if profile.parallel_tool_calls else 1
        if not received:
            raise RuntimeError("model did not call the user-defined smoke tools")
        if profile.parallel_tool_calls and used != set(FIXTURES):
            raise RuntimeError("candidate profile did not return both calls in one model response")

        followup_messages = messages + [
            {"role": "assistant", "content": None, "tool_calls": received}
        ]
        for call in tool_response.tool_calls:
            followup_messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": json.dumps(FIXTURES[call.name], ensure_ascii=False),
                }
            )
        if len(used) < len(FIXTURES):
            missing_name = next(name for name in FIXTURES if name not in used)
            remaining = followup_messages + [
                {"role": "user", "content": f"Also retrieve {missing_name} for demo."}
            ]
            second_response, second_record = await save_call(
                "sequential_second_tool", {"messages": remaining, "tools": TOOLS}, streaming=True
            )
            if not second_response.tool_calls or second_response.tool_calls[0].name != missing_name:
                raise RuntimeError("baseline profile did not request the second tool sequentially")
            second_call = second_response.tool_calls[0]
            if parse_tool_arguments(second_call) != {"key": "demo"}:
                raise RuntimeError("baseline returned invalid second-tool arguments")
            used.add(second_call.name)
            followup_messages = remaining[:-1] + [
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": second_call.id,
                            "type": "function",
                            "function": {
                                "name": second_call.name,
                                "arguments": second_call.arguments,
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": second_call.id,
                    "content": json.dumps(FIXTURES[second_call.name], ensure_ascii=False),
                },
            ]
            tool_record["sequential_followup"] = second_record
        if used != set(FIXTURES):
            raise RuntimeError("not all local tool fixtures were executed")

        final_response, final_record = await save_call(
            "tool_result_followup", {"messages": followup_messages, "tools": TOOLS}
        )
        output["checks"].append(
            {
                "name": "tool_call_and_result",
                "pass": bool(final_response.text.strip()) and used == set(FIXTURES),
                "calls_in_first_response": len(received),
                "expected_calls_in_first_response": expected_count,
                "tools_executed": sorted(used),
                "initial_call": tool_record,
                "final_call": final_record,
            }
        )
        output["status"] = (
            "completed" if all(check.get("pass") for check in output["checks"]) else "failed"
        )
    except Exception as error:
        output["status"] = "failed"
        output["error_type"] = type(error).__name__
    finally:
        output["provider_calls"] = calls
        output["duration_ms"] = round((time.perf_counter() - started) * 1000, 2)
        _append(path, {"summary": output, "recorded_at": datetime.now(UTC).isoformat()})
        await provider.client.close()
    return output


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=["baseline", "candidate", "both"], default="both")
    args = parser.parse_args()
    if os.getenv("LLM_ALLOW_LIVE", "false").lower() != "true":
        raise SystemExit("Set LLM_ALLOW_LIVE=true only after confirming Groq Free Plan.")
    configs = ["baseline", "candidate"] if args.config == "both" else [args.config]
    outdir = ROOT / "results" / "live"
    outdir.mkdir(parents=True, exist_ok=True)
    results = []
    pool = make_pool(get_settings().database_url)
    try:
        await pool.open(wait=True)
        quota_repository = QuotaRepository(pool)
        for config in configs:
            path = outdir / f"smoke-{config}.jsonl"
            results.append(await _run_profile(config, path, quota_repository))
    finally:
        await pool.close()
    print(json.dumps({"results": results, "artifacts": str(outdir)}, ensure_ascii=False))
    if any(result["status"] != "completed" for result in results):
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())
