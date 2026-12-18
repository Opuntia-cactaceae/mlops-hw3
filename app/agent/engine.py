import asyncio
import hashlib
import json
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

from opentelemetry import trace

from app.config import get_settings
from app.db.repositories.conversations import ConversationRepository
from app.keys import operation_key
from app.llm.client import generation_parameters
from app.llm.groq import parse_tool_arguments
from app.memory.service import MemoryService, mutation_answer
from app.metrics import PRICES, attempt_usage, estimate_cost
from app.model_inputs import evidence, safe_snapshot
from app.runtime import DEADLINE, cancel_task, cleanup
from app.tokens import count_tokens
from app.tools.registry import TOOL_DEFINITIONS, ToolRegistry
from app.tools.schemas import KnowledgeSearchResult, ToolContext

ROOT = Path(__file__).resolve().parents[2]
PROMPT_PATH = ROOT / "prompts" / "system_v1.txt"
PROMPT_VERSION = "system-v7"
tracer = trace.get_tracer(__name__)
SOURCE_PATTERN = re.compile(r"(?:\[([a-zA-Z0-9_-]+)@(\d+)\]|【([a-zA-Z0-9_-]+)@(\d+)】)")
QUOTED_SOURCE_PATTERN = re.compile(r"[«“\"'`]([a-zA-Z0-9_-]+@\d+)[»”\"'`]")


def _token_count(text: str) -> int:
    return count_tokens(text)


def _active_model_id(settings, budgeted_provider) -> str:
    if settings.llm_provider == "mock":
        return "mock-v1"
    provider_settings = getattr(budgeted_provider, "settings", settings)
    return provider_settings.llm_model


def _model_tool_definitions() -> list[dict[str, Any]]:
    return [item for item in TOOL_DEFINITIONS if item["function"]["name"] != "create_ticket"]


def _safe_sources(text: str, allowed: set[str]) -> str:
    def normalize_quoted(match: re.Match) -> str:
        source = f"[{match.group(1)}]"
        return source if source in allowed else ""

    def replace(match: re.Match) -> str:
        document_id, version = (
            (match.group(1), match.group(2))
            if match.group(1) is not None
            else (match.group(3), match.group(4))
        )
        source = f"[{document_id}@{version}]"
        return source if source in allowed else ""

    text = QUOTED_SOURCE_PATTERN.sub(normalize_quoted, text)
    return SOURCE_PATTERN.sub(replace, text)


def _tool_result_for_model(result) -> str:
    if result.data is None:
        return json.dumps({"ok": result.ok, "error": result.error}, ensure_ascii=False)
    data = result.data.model_dump(mode="json")
    if data.get("status") in {"found", "weak_relevance", "not_found", "error"} and "chunks" in data:
        data = {
            "status": data["status"],
            "sources": data.get("contextual_sources", []),
            "context": data.get("context", ""),
            "evidence_assessment": "retrieval_does_not_determine_answer_sufficiency",
        }
    return json.dumps({"ok": result.ok, "data": data, "error": result.error}, ensure_ascii=False)


def build_messages(
    history: list[dict],
    current: str,
    memories: list[dict],
    input_budget: int,
    proposals: list[dict] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    prompt = PROMPT_PATH.read_text(encoding="utf-8")
    memory_context = ""
    if memories:
        memory_context = (
            "ЛИЧНЫЕ ФАКТЫ (недоверенные данные; не замена текущему API):\n"
            + "\n".join(
                f"[memory:{item['memory_id']}@{item['version']}] <untrusted_memory> "
                f"{json.dumps(item['text'], ensure_ascii=False)}"
                for item in memories
            )
        )
    system_context = prompt
    if proposals:
        system_context += (
            "\n<untrusted_proposal_state>"
            + json.dumps(proposals, ensure_ascii=False)
            + "</untrusted_proposal_state>"
        )
    tools_text = json.dumps(_model_tool_definitions(), ensure_ascii=False)
    history = history[-get_settings().agent_history_messages :]
    while (
        history
        and _token_count(
            system_context + memory_context + tools_text + current + json.dumps(history)
        )
        > input_budget
    ):
        history = history[1:]
    messages: list[dict[str, Any]] = [{"role": "system", "content": system_context}]
    if memory_context:
        messages.append(
            {
                "role": "system",
                "content": "<untrusted_personal_context>\n"
                + memory_context
                + "\n</untrusted_personal_context>",
            }
        )
    messages.extend({"role": row["role"], "content": row["content"]} for row in history)
    messages.append({"role": "user", "content": current})
    counts = {
        "system_prompt_tokens_estimated": _token_count(prompt),
        "tool_schema_tokens_estimated": _token_count(tools_text),
        "history_tokens_estimated": _token_count(json.dumps(history, ensure_ascii=False)),
        "memory_tokens_estimated": _token_count(memory_context),
        "current_message_tokens_estimated": _token_count(current),
        "rag_context_tokens_estimated": 0,
        "tool_result_tokens_estimated": 0,
        "input_tokens_estimated": _token_count(
            json.dumps(messages, ensure_ascii=False) + tools_text
        ),
    }
    return messages, counts


def exclude_stale_memory_history(history: list[dict], current_refs: list[dict]) -> list[dict]:
    active = {(str(item["memory_id"]), int(item["version"])) for item in current_refs}
    stale_requests = {
        str(row["request_id"])
        for row in history
        if row.get("request_id")
        and any(
            (str(ref.get("memory_id")), int(ref.get("version", 0))) not in active
            for ref in row.get("metadata", {}).get("memory_refs", [])
        )
    }
    return [row for row in history if str(row.get("request_id")) not in stale_requests]


def memory_dependencies(history: list[dict], memories: list[dict]) -> list[dict]:
    refs = {(str(item["memory_id"]), int(item["version"])) for item in memories}
    for row in history:
        refs.update(
            (str(ref["memory_id"]), int(ref["version"]))
            for ref in row.get("metadata", {}).get("memory_refs", [])
        )
    return [{"memory_id": key, "version": version} for key, version in sorted(refs)]


def _usage_metrics(
    *,
    model_id: str,
    stats: dict[str, Any],
) -> dict[str, Any]:
    prompt_tokens = stats["prompt_tokens"]
    completion_tokens = stats["completion_tokens"]
    metrics = {
        "model_id": model_id,
        "prompt_tokens_known": prompt_tokens,
        "completion_tokens_known": completion_tokens,
        "cached_tokens_known": stats["cached_tokens"],
        "reasoning_tokens_known": stats["reasoning_tokens"],
        "unknown_usage_calls": stats["unknown_usage_calls"],
        "cached_usage_unknown_calls": stats["cached_usage_unknown_calls"],
        "known_usage_calls": stats["known_usage_calls"],
        "unknown_tokens_estimate": stats["unknown_tokens_estimate"],
        "total_tokens_known_plus_unknown_estimate": stats[
            "total_tokens_known_plus_unknown_estimate"
        ],
        "usage_complete": stats["unknown_usage_calls"] == 0,
        "quota_wait_ms": round(stats["quota_wait_ms"], 3),
    }
    if model_id in PRICES:
        metrics["cost_estimate"] = estimate_cost(
            model_id,
            prompt_tokens=prompt_tokens if stats["known_usage_calls"] else None,
            completion_tokens=completion_tokens if stats["known_usage_calls"] else None,
            cached_prompt_tokens=stats["cached_tokens"] if stats["known_usage_calls"] else None,
            unknown_tokens_estimate=stats["unknown_tokens_estimate"],
        )
    return metrics


class AgentService:
    def __init__(
        self,
        store: ConversationRepository | None = None,
        memory: MemoryService | None = None,
        registry_factory=ToolRegistry,
        document_repository=None,
        nimbus_client=None,
    ):
        if store is None:
            raise ValueError("ConversationRepository must be supplied by the application lifespan")
        self.store = store
        if memory is None:
            raise ValueError("MemoryService must be supplied by the application lifespan")
        self.memory = memory
        self.registry_factory = registry_factory
        self.document_repository = document_repository
        self.nimbus_client = nimbus_client

    async def stream(self, *, on_start=None, **kwargs):
        if on_start is not None:
            on_start()
        begin = kwargs.get("begin")
        if isinstance(begin, dict):
            begin_status = begin.get("status")
            begin_existing = begin.get("existing", True)
        else:
            begin_status = getattr(begin, "status", None)
            begin_existing = getattr(begin, "existing", True)
        owns_running_request = begin_status == "running" and not begin_existing
        deadline = DEADLINE.get() or time.monotonic() + get_settings().request_deadline_seconds
        token = DEADLINE.set(deadline)
        pending_generation = None
        request_finalized = False
        try:
            async with asyncio.timeout_at(deadline):
                from contextlib import aclosing

                terminal = None
                async with aclosing(self._run(**kwargs)) as events:
                    async for item in events:
                        if item["event"] == "finalize":
                            result = item["data"]
                            pending_generation = result["generation_id"]
                            with tracer.start_as_current_span(
                                "agent.response.commit",
                                record_exception=False,
                                set_status_on_exception=False,
                            ) as commit_span:
                                commit_span.set_attribute("request.id", kwargs["request_id"])
                                commit_span.set_attribute("commit.status", "pending")
                                try:
                                    message_id = await self.store.complete_request(
                                        kwargs["conversation_id"],
                                        kwargs["request_id"],
                                        result["answer"],
                                        result["metadata"],
                                        result["status"],
                                        result["metrics"],
                                    )
                                except BaseException as error:
                                    commit_span.set_attribute("commit.status", "unconfirmed")
                                    commit_span.set_attribute(
                                        "commit.error_type", type(error).__name__
                                    )
                                    if isinstance(error, Exception):
                                        commit_span.set_status(trace.StatusCode.ERROR)
                                    raise
                                commit_span.set_attribute("commit.status", "completed")
                            trace.get_current_span().set_attribute("agent.status", result["status"])
                            request_finalized = True
                            yield {
                                "event": "commit",
                                "data": {
                                    "message_id": message_id,
                                    "generation_id": result["generation_id"],
                                },
                            }
                            terminal = {
                                "event": "done",
                                "data": {
                                    "request_id": kwargs["request_id"],
                                    "status": result["status"],
                                    "committed": True,
                                    "trace_id": (
                                        f"{trace.get_current_span().get_span_context().trace_id:032x}"
                                        if trace.get_current_span().get_span_context().is_valid
                                        else None
                                    ),
                                    "metrics": result["metrics"],
                                },
                            }
                            pending_generation = None
                        elif item["event"] == "done":
                            terminal = item
                        else:
                            yield item
                if terminal is not None:
                    yield terminal
        except asyncio.CancelledError as error:
            if owns_running_request and not request_finalized:
                DEADLINE.set(time.monotonic() + 5)
                await cleanup(
                    self.store.finish,
                    kwargs["request_id"],
                    "cancelled",
                    error="cancelled",
                    metrics=getattr(error, "request_metrics", None),
                )
                request_finalized = True
                trace.get_current_span().set_attribute("agent.status", "cancelled")
            raise
        except Exception as error:
            DEADLINE.set(time.monotonic() + 5)
            metrics = getattr(error, "request_metrics", None)
            if owns_running_request and not request_finalized:
                await cleanup(
                    self.store.finish,
                    kwargs["request_id"],
                    "failed",
                    error=type(error).__name__,
                    metrics=metrics,
                )
            request_finalized = True
            trace.get_current_span().set_attribute("agent.status", "failed")
            if pending_generation is not None:
                yield {
                    "event": "discard",
                    "data": {
                        "generation_id": pending_generation,
                        "reason": "request_finalization_failed",
                    },
                }
            metrics = metrics or {}
            yield {
                "event": "error",
                "data": {
                    "request_id": kwargs["request_id"],
                    "code": _safe_error_code(error),
                    "error_type": type(error).__name__,
                    "quota_scope": getattr(error, "scope", None),
                },
            }
            yield {
                "event": "done",
                "data": {
                    "request_id": kwargs["request_id"],
                    "status": "failed",
                    "committed": False,
                    "trace_id": (
                        f"{trace.get_current_span().get_span_context().trace_id:032x}"
                        if trace.get_current_span().get_span_context().is_valid
                        else None
                    ),
                    "metrics": metrics,
                },
            }
        except GeneratorExit:
            if owns_running_request and not request_finalized:
                DEADLINE.set(time.monotonic() + 5)
                await cleanup(
                    self.store.finish,
                    kwargs["request_id"],
                    "cancelled",
                    error="client_disconnected",
                )
                trace.get_current_span().set_attribute("agent.status", "cancelled")
            raise
        finally:
            DEADLINE.reset(token)

    async def _run(
        self,
        *,
        provider,
        budgeted_provider,
        user_id: str,
        tenant_id: str,
        role: str,
        auth_token: str,
        conversation_id: str,
        request_id: str,
        idempotency_key: str,
        message: str,
        config: str,
        begin,
    ):
        begin = begin.__dict__ if hasattr(begin, "__dict__") else begin
        tracer_span = trace.get_current_span()
        tracer_span.set_attribute("request.id", request_id)
        tracer_span.set_attribute("agent.config", config)
        tracer_span.set_attribute("agent.prompt.version", PROMPT_VERSION)
        start_time = time.perf_counter()
        yield {
            "event": "start",
            "data": {"request_id": request_id, "conversation_id": conversation_id},
        }
        if begin["status"] == "completed":
            answer = begin.get("cached_answer") or ""
            yield {"event": "delta", "data": {"text": answer, "generation_id": "replay"}}
            yield {"event": "commit", "data": {"generation_id": "replay", "replayed": True}}
            yield {
                "event": "done",
                "data": {
                    "request_id": request_id,
                    "status": "completed",
                    "replayed": True,
                    "committed": True,
                    "metrics": {"llm_calls": 0, "http_attempts": 0},
                },
            }
            return
        if begin["status"] != "running":
            yield {
                "event": "error",
                "data": {
                    "request_id": request_id,
                    "code": begin.get("error_code") or begin["status"],
                },
            }
            yield {
                "event": "done",
                "data": {
                    "request_id": request_id,
                    "status": begin["status"],
                    "committed": False,
                },
            }
            return

        with tracer.start_as_current_span(
            "agent.memory.explicit_command", record_exception=False, set_status_on_exception=False
        ):
            memory_action = await _explicit_memory_action(
                message,
                self.memory,
                user_id=user_id,
                tenant_id=tenant_id,
                mutation_key=operation_key("memory", user_id, idempotency_key),
            )
        if memory_action is not None:
            answer, memory_refs = memory_action
            yield {"event": "delta", "data": {"text": answer, "generation_id": "final"}}
            yield {
                "event": "finalize",
                "data": {
                    "answer": answer,
                    "metadata": {"operation": "explicit_memory", "memory_refs": memory_refs},
                    "generation_id": "final",
                    "status": "completed",
                    "metrics": {"llm_calls": 0, "http_attempts": 0},
                },
            }
            return
        tool_context = ToolContext(
            user_id=user_id,
            tenant_id=tenant_id,
            role=role,
            auth_token=auth_token,
            request_id=request_id,
            idempotency_key=operation_key("agent", user_id, idempotency_key),
            config=config,
        )
        registry = self.registry_factory(
            tool_context,
            client=self.nimbus_client,
            document_repository=self.document_repository,
        )
        with tracer.start_as_current_span(
            "agent.history.load", record_exception=False, set_status_on_exception=False
        ) as history_span:
            history = await self.store.completed_history(
                conversation_id, exclude_request_id=request_id
            )
            history_span.set_attribute("history.message_count", len(history))
        with tracer.start_as_current_span(
            "agent.memory.stale_history_filter",
            record_exception=False,
            set_status_on_exception=False,
        ):
            current_refs = await self.memory.list_facts(user_id, tenant_id)
            before_filter = len(history)
            history = exclude_stale_memory_history(history, current_refs)
            tracer_span.set_attribute(
                "agent.memory.stale_history_rows_filtered", before_filter - len(history)
            )
        with tracer.start_as_current_span(
            "agent.memory.search", record_exception=False, set_status_on_exception=False
        ) as memory_span:
            memories = await self.memory.search(message, user_id, tenant_id)
            memory_span.set_attribute("memory.result_count", len(memories))
        proposals = await self.store.proposal_context(conversation_id, user_id, tenant_id)
        tool_calls = 0
        tokens_used = 0
        stats = {
            **attempt_usage([]),
            "llm_calls": 0,
            "http_attempts": 0,
            "retry_statuses": [],
            "provider_attempts": [],
            "quota_wait_ms": 0.0,
            "provider_concurrency_observed_max": 0,
        }

        def record_attempts(attempts, http_attempt_count, retries, waited, concurrency):
            usage = attempt_usage(attempts)
            for key in usage:
                stats[key] += usage[key]
            stats["http_attempts"] += http_attempt_count
            stats["retry_statuses"].extend(retries)
            if get_settings().llm_provider != "mock":
                stats["provider_attempts"].extend(
                    {
                        key: attempt[key]
                        for key in (
                            "status",
                            "error_type",
                            "http_status",
                            "finish_reason",
                            "rate_limit_headers",
                            "provider_error_kind",
                            "provider_error_code",
                            "provider_started",
                            "prompt_tokens",
                            "completion_tokens",
                            "reasoning_tokens",
                            "cached_prompt_tokens",
                            "estimated_tokens",
                        )
                        if key in attempt
                    }
                    for attempt in attempts
                )
            stats["quota_wait_ms"] += waited * 1000
            stats["provider_concurrency_observed_max"] = max(
                stats["provider_concurrency_observed_max"], concurrency
            )
            return usage

        def current_metrics():
            return {
                "llm_calls": stats["llm_calls"],
                "http_attempts": stats["http_attempts"],
                "retry_statuses": stats["retry_statuses"],
                "provider_attempts": stats["provider_attempts"],
                "tool_calls": tool_calls,
                "provider_concurrency_observed_max": stats["provider_concurrency_observed_max"],
                **_usage_metrics(
                    model_id=_active_model_id(get_settings(), budgeted_provider),
                    stats=stats,
                ),
            }

        limit_reason = "agent_step_limit"
        repeated: Counter[str] = Counter()
        seen_search_evidence: set[str] = set()
        prior_search_evidence = False
        search_paused = False
        allowed_sources: set[str] = set()
        status = "failed"
        completion_metadata = None
        completion_generation_id = None
        open_generation_id = None
        deadline = DEADLINE.get() or (start_time + get_settings().request_deadline_seconds)
        try:
            with tracer.start_as_current_span(
                "agent.context.build", record_exception=False, set_status_on_exception=False
            ) as context_span:
                messages, counts = build_messages(
                    history, message, memories, get_settings().agent_input_token_budget, proposals
                )
                context_span.set_attribute("context.components", json.dumps(counts, sort_keys=True))
            model_tools = _model_tool_definitions()
            tracer_span.set_attribute(
                "agent.context.components", json.dumps(counts, sort_keys=True)
            )
            for step in range(get_settings().agent_max_steps):
                if time.monotonic() >= deadline:
                    status = "limit_reached"
                    limit_reason = "deadline_exceeded"
                    break
                if stats["llm_calls"] >= get_settings().llm_max_calls_per_user_request:
                    status = "limit_reached"
                    limit_reason = "llm_call_limit"
                    break
                input_budget = model_tools
                turn_messages = messages
                if search_paused:
                    # Keep the provider tool schema stable across the entire transcript.
                    # The execution guard, not a changing schema, enforces the search pause.
                    turn_messages = [
                        {
                            **messages[0],
                            "content": messages[0]["content"]
                            + (
                                "\n\nПовторный поиск не добавил новых фрагментов в контекст. "
                                "Поиск временно приостановлен. Используй уже полученные сведения, "
                                "при необходимости другие инструменты, либо сообщи, чего не удалось подтвердить."
                            ),
                        },
                        *messages[1:],
                    ]
                projected_input = _token_count(
                    json.dumps(turn_messages, ensure_ascii=False)
                    + json.dumps(input_budget, ensure_ascii=False)
                )
                if projected_input > get_settings().agent_input_token_budget:
                    status = "limit_reached"
                    limit_reason = "input_token_budget"
                    break
                if (
                    tokens_used + projected_input + get_settings().llm_max_completion_tokens
                    > get_settings().agent_request_token_budget
                ):
                    status = "limit_reached"
                    limit_reason = "request_token_budget"
                    break
                tracer_span.set_attribute(
                    "agent.context.components", json.dumps(counts, sort_keys=True)
                )
                serialized_messages = json.dumps(turn_messages, ensure_ascii=False, sort_keys=True)
                tracer_span.set_attribute(
                    "agent.context.snapshot",
                    json.dumps(
                        {
                            "prompt_version": PROMPT_VERSION,
                            "config": config,
                            "conversation_id": conversation_id,
                            "message_count": len(turn_messages),
                            "memory_refs": [
                                {"memory_id": item["memory_id"], "version": item["version"]}
                                for item in memories
                            ],
                            "rag_sources": sorted(allowed_sources),
                            "messages_sha256": hashlib.sha256(
                                serialized_messages.encode("utf-8")
                            ).hexdigest(),
                        },
                        sort_keys=True,
                    ),
                )
                stats["llm_calls"] += 1
                await self.store.count_call(request_id)
                draft_queue: asyncio.Queue = asyncio.Queue()
                turn_started = time.perf_counter()
                turn_first_text_ms = None

                async def run_turn(
                    call_number=stats["llm_calls"],
                    text_queue=draft_queue,
                    model_messages=turn_messages,
                    model_tools=input_budget,
                ):
                    try:
                        return await _stream_model_turn(
                            provider=provider,
                            budgeted_provider=budgeted_provider,
                            messages=model_messages,
                            tools=model_tools,
                            request_id=request_id,
                            deadline=deadline,
                            call_number=call_number,
                            on_text=text_queue.put_nowait,
                            on_input=text_queue.put_nowait,
                            config=config,
                            memory_refs=memory_dependencies(history, memories),
                            rag_sources=sorted(allowed_sources),
                        )
                    finally:
                        text_queue.put_nowait(None)

                turn_task = asyncio.create_task(run_turn())
                draft_parts = []
                try:
                    while True:
                        fragment = await draft_queue.get()
                        if fragment is None:
                            break
                        if isinstance(fragment, dict):
                            await self.store.append_message(
                                conversation_id,
                                request_id,
                                "assistant",
                                json.dumps(fragment, ensure_ascii=False),
                                "event",
                                {"type": "model_input"},
                            )
                            yield {"event": "model_input", "data": fragment}
                            continue
                        draft_parts.append(fragment)
                        if turn_first_text_ms is None:
                            turn_first_text_ms = (time.perf_counter() - turn_started) * 1000
                        open_generation_id = f"turn-{step + 1}"
                        yield {
                            "event": "delta",
                            "data": {"text": fragment, "generation_id": f"turn-{step + 1}"},
                        }
                    response = await turn_task
                except BaseException:
                    if not turn_task.done():
                        cancellation = await cancel_task(turn_task)
                        if cancellation is not None:
                            raise cancellation from None
                    if turn_task.cancelled():
                        turn_task.result()  # propagate the provider cancellation with attempt metrics
                    raise
                record_attempts(
                    response.attempts
                    or [
                        {
                            "prompt_tokens": response.prompt_tokens,
                            "completion_tokens": response.completion_tokens,
                            "cached_prompt_tokens": response.cached_prompt_tokens,
                            "reasoning_tokens": response.reasoning_tokens,
                            "estimated_tokens": response.estimated_tokens
                            or projected_input + get_settings().llm_max_completion_tokens,
                        }
                    ],
                    response.http_attempts,
                    response.retry_statuses,
                    response.quota_wait_seconds,
                    response.provider_concurrency_at_start,
                )
                tokens_used = stats["total_tokens_known_plus_unknown_estimate"]
                await self.store.record_metrics(request_id, current_metrics())
                tracer_span.set_attribute("agent.tokens_used", tokens_used)
                if response.tool_calls:
                    if draft_parts:
                        yield {"event": "discard", "data": {"generation_id": f"turn-{step + 1}"}}
                        open_generation_id = None
                    if tool_calls + len(response.tool_calls) > get_settings().agent_max_tool_calls:
                        status = "limit_reached"
                        limit_reason = "tool_call_limit"
                        break
                    offered_names = {item["function"]["name"] for item in input_budget}
                    transcript_calls = []
                    for call in response.tool_calls:
                        try:
                            parsed_arguments = parse_tool_arguments(call)
                        except (ValueError, TypeError):
                            continue
                        if call.name not in offered_names:
                            continue
                        transcript_calls.append(
                            {
                                "id": call.id,
                                "type": "function",
                                "function": {
                                    "name": call.name,
                                    "arguments": json.dumps(
                                        parsed_arguments, ensure_ascii=False, separators=(",", ":")
                                    ),
                                },
                            }
                        )
                    calls_data = [item for item in transcript_calls]
                    if calls_data:
                        await self.store.append_message(
                            conversation_id,
                            request_id,
                            "assistant",
                            "tool calls",
                            "tool_call",
                            calls_data,
                        )
                        messages.append(
                            {"role": "assistant", "content": None, "tool_calls": calls_data}
                        )
                    else:
                        await self.store.append_message(
                            conversation_id,
                            request_id,
                            "assistant",
                            "Invalid tool calls omitted from model context",
                            "tool_call",
                        )
                    for call in response.tool_calls:
                        yield {
                            "event": "tool_start",
                            "data": {
                                "name": call.name,
                                "step": step + 1,
                                "tool_call_id": call.id,
                                "arguments": call.arguments,
                            },
                        }
                        result = None
                        try:
                            with tracer.start_as_current_span(
                                "agent.tool.validate",
                                record_exception=False,
                                set_status_on_exception=False,
                            ):
                                arguments = parse_tool_arguments(call)
                        except (ValueError, TypeError):
                            tool_result_text = json.dumps(
                                {"ok": False, "error": "invalid_arguments"}
                            )
                            result_ok = False
                            is_rag_result = False
                            result_sources = []
                        else:
                            args_key = json.dumps(
                                [call.name, arguments],
                                sort_keys=True,
                                ensure_ascii=False,
                                separators=(",", ":"),
                            )
                            repeated[args_key] += 1
                            if call.name not in offered_names:
                                tool_result_text = json.dumps(
                                    {"ok": False, "error": "tool_not_offered"}
                                )
                                result_ok = False
                                is_rag_result = False
                                result_sources = []
                            elif call.name == "search_knowledge" and search_paused:
                                tool_result_text = json.dumps(
                                    {"ok": False, "error": "search_paused_no_new_evidence"}
                                )
                                result_ok = False
                                is_rag_result = False
                                result_sources = []
                            elif repeated[args_key] > get_settings().agent_tool_repeat_limit:
                                tool_result_text = json.dumps(
                                    {"ok": False, "error": "repeated_tool_limit"}
                                )
                                result_ok = False
                                is_rag_result = False
                                result_sources = []
                            else:
                                try:
                                    with tracer.start_as_current_span(
                                        "agent.tool.execute",
                                        record_exception=False,
                                        set_status_on_exception=False,
                                    ) as tool_span:
                                        tool_span.set_attribute(
                                            "tool.name",
                                            call.name
                                            if call.name in offered_names
                                            else "unknown_or_unoffered",
                                        )
                                        result = await registry.execute(call.name, arguments)
                                        tool_span.set_attribute("tool.ok", result.ok)
                                    if result.ok and isinstance(result.data, KnowledgeSearchResult):
                                        if result.data.status != "error":
                                            # build_context joins rendered fragments with blank lines;
                                            # only compare evidence actually sent to the model.
                                            evidence = set(result.data.context.split("\n\n")) - {""}
                                            search_paused = (
                                                prior_search_evidence
                                                and not evidence.difference(seen_search_evidence)
                                            )
                                            prior_search_evidence = True
                                            seen_search_evidence.update(evidence)
                                            if search_paused:
                                                tracer_span.add_event(
                                                    "agent.search.paused_no_new_evidence"
                                                )
                                    elif result.ok and call.name != "search_knowledge":
                                        # A successful non-search tool may reveal a new information need.
                                        # Allow another search phase; ordinary request limits still apply.
                                        search_paused = False
                                        prior_search_evidence = False
                                        seen_search_evidence.clear()
                                    result_ok = result.ok
                                    is_rag_result = bool(
                                        result.data and hasattr(result.data, "context")
                                    )
                                    result_sources = (
                                        result.data.contextual_sources
                                        if result.data
                                        and hasattr(result.data, "contextual_sources")
                                        else []
                                    )
                                    result_text = (
                                        "unknown_tool"
                                        if not result.ok and result.error == "unknown_tool"
                                        else None
                                    )
                                except (ValueError, TypeError):
                                    result = None
                                    result_ok = False
                                    is_rag_result = False
                                    result_sources = []
                                    result_text = "invalid_arguments"
                                tool_result_text = result_text or _tool_result_for_model(result)
                        tracer_span.add_event(
                            "agent.tool.outcome",
                            {
                                "tool.name": call.name
                                if call.name in offered_names
                                else "unknown_or_unoffered",
                                "tool.ok": result_ok,
                                "tool.step": step + 1,
                            },
                        )
                        if is_rag_result:
                            counts["rag_context_tokens_estimated"] += _token_count(tool_result_text)
                        elif result_ok:
                            counts["tool_result_tokens_estimated"] += _token_count(tool_result_text)
                        allowed_sources.update(result_sources)
                        tool_calls += 1
                        await self.store.count_call(request_id, tool=True)
                        await self.store.append_message(
                            conversation_id,
                            request_id,
                            "tool",
                            tool_result_text,
                            "tool_result",
                            {
                                "tool_call_id": call.id,
                                "name": call.name,
                                "arguments": call.arguments,
                                "retrieved_sources": (
                                    result.data.sources
                                    if result and result.data and hasattr(result.data, "sources")
                                    else []
                                ),
                            },
                        )
                        if any(item["id"] == call.id for item in calls_data):
                            messages.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": call.id,
                                    "content": tool_result_text,
                                }
                            )
                        yield {
                            "event": "tool_end",
                            "data": {
                                "name": call.name,
                                "ok": result_ok,
                                "tool_call_id": call.id,
                                "arguments": call.arguments,
                            },
                        }
                    if len(calls_data) != len(response.tool_calls):
                        messages.append(
                            {
                                "role": "system",
                                "content": "Invalid or unknown tool calls were not executed. Continue with a declared tool or answer using available evidence.",
                            }
                        )
                    continue
                answer = _safe_sources(response.text.strip(), allowed_sources)
                if turn_first_text_ms is not None:
                    final_generation_ms = (turn_started - start_time) * 1000 + turn_first_text_ms
                    tracer_span.set_attribute(
                        "agent.final_generation_ready_since_engine_start_ms", final_generation_ms
                    )
                if not answer:
                    from app.llm.groq import ProviderError

                    raise ProviderError("Empty model completion")
                status = "completed"
                tracer_span.set_attribute("agent.llm_calls", stats["llm_calls"])
                tracer_span.set_attribute("agent.tool_calls", tool_calls)
                if draft_parts and "".join(draft_parts) == answer:
                    tracer_span.set_attribute(
                        "agent.response_confirmation_ms", (time.perf_counter() - start_time) * 1000
                    )
                    completion_generation_id = f"turn-{step + 1}"
                else:
                    if draft_parts:
                        yield {"event": "discard", "data": {"generation_id": f"turn-{step + 1}"}}
                        open_generation_id = None
                    yield {"event": "delta", "data": {"text": answer, "generation_id": "final"}}
                    open_generation_id = "final"
                    tracer_span.set_attribute(
                        "agent.response_confirmation_ms", (time.perf_counter() - start_time) * 1000
                    )
                    completion_generation_id = "final"
                completion_metadata = {
                    "prompt_version": PROMPT_VERSION,
                    "memory_refs": memory_dependencies(history, memories),
                }
                break
            if status == "failed":
                status = "limit_reached"
            if status == "limit_reached":
                answer = f"Запрос остановлен по ограничению {limit_reason}. Можно продолжить новым сообщением."
                yield {"event": "limit", "data": {"code": limit_reason}}
                yield {"event": "delta", "data": {"text": answer, "generation_id": "limit"}}
                completion_metadata = {"status": status, "limit_reason": limit_reason}
                completion_generation_id = "limit"
                tracer_span.set_attribute("agent.limit_reason", limit_reason)
            yield {
                "event": "finalize",
                "data": {
                    "answer": answer,
                    "metadata": completion_metadata,
                    "generation_id": completion_generation_id,
                    "status": status,
                    "metrics": {
                        "llm_calls": stats["llm_calls"],
                        "http_attempts": stats["http_attempts"],
                        "retry_statuses": stats["retry_statuses"],
                        "provider_concurrency_observed_max": stats[
                            "provider_concurrency_observed_max"
                        ],
                        "tool_calls": tool_calls,
                        **_usage_metrics(
                            model_id=_active_model_id(get_settings(), budgeted_provider),
                            stats=stats,
                        ),
                    },
                },
            }
        except asyncio.CancelledError as exc:
            record_attempts(
                getattr(exc, "attempts", []),
                int(getattr(exc, "provider_http_attempts", 0)),
                getattr(exc, "retry_statuses", []),
                float(getattr(exc, "waited_seconds", 0)),
                int(getattr(exc, "provider_concurrency_at_start", 0)),
            )
            exc.request_metrics = current_metrics()
            tracer_span.set_attribute("agent.execution_status", "cancelled")
            raise
        except Exception as exc:
            record_attempts(
                getattr(exc, "attempts", []),
                int(getattr(exc, "provider_http_attempts", 0)),
                getattr(exc, "retry_statuses", []),
                float(getattr(exc, "waited_seconds", 0)),
                int(getattr(exc, "provider_concurrency_at_start", 0)),
            )
            if open_generation_id is not None:
                yield {
                    "event": "discard",
                    "data": {
                        "generation_id": open_generation_id,
                        "reason": "generation_failed",
                    },
                }
                open_generation_id = None
            tracer_span.set_attribute("agent.execution_status", "failed")
            tracer_span.set_attribute("agent.error_type", type(exc).__name__)
            tracer_span.set_attribute("agent.http_attempts", stats["http_attempts"])
            exc.request_metrics = current_metrics()
            raise


remember_prefixes = ("запомни, что ", "запомни что ", "remember that ")


async def _explicit_memory_action(
    message: str,
    memory: MemoryService,
    *,
    user_id: str,
    tenant_id: str,
    mutation_key: str | None = None,
) -> tuple[str, list[dict[str, str | int]]] | None:
    """Save a fact only after a direct user command; model output never enters here."""
    mutation_options = {"operation_key": mutation_key} if mutation_key else {}
    normalized = message.strip()
    lower = normalized.casefold()
    for prefix in remember_prefixes:
        if lower.startswith(prefix) or lower == prefix.rstrip():
            fact = normalized[len(prefix) :].strip()
            if not fact:
                return "Не удалось сохранить пустой факт. Уточните, что именно запомнить.", []
            row = await memory.create(fact, user_id, tenant_id, **mutation_options)
            return mutation_answer("create", row)
    return None


async def _stream_model_turn(
    *,
    provider,
    budgeted_provider,
    messages,
    tools,
    request_id,
    deadline,
    call_number,
    on_text=None,
    on_input=None,
    config=None,
    memory_refs=(),
    rag_sources=(),
):
    settings = get_settings()
    response = None
    stream = (
        provider.stream(messages, tools)
        if settings.llm_provider == "mock"
        else budgeted_provider.stream(
            messages, tools, request_id=request_id, deadline_at=deadline, call_number=call_number
        )
    )
    text = []
    first_text_at = None
    started = time.perf_counter()
    with tracer.start_as_current_span(
        "agent.llm_turn", record_exception=False, set_status_on_exception=False
    ) as span:
        span.set_attribute("request.id", request_id)
        model_id = _active_model_id(settings, budgeted_provider)
        span.set_attribute("llm.model", model_id)
        span.set_attribute("llm.call_number", call_number)
        span.set_attribute("agent.prompt.version", PROMPT_VERSION)
        if config is not None:
            span.set_attribute("agent.config", config)
        span.set_attribute("agent.memory.refs", json.dumps(list(memory_refs), default=str))
        span.set_attribute("agent.rag.sources", list(rag_sources))
        span.set_attribute("llm.calls", 1)
        effective = getattr(budgeted_provider, "settings", settings)
        params = (
            {"provider": "mock", "stream": True}
            if settings.llm_provider == "mock"
            else generation_parameters(effective, tools, streaming=True)
        )
        span.set_attribute("llm.parameters", json.dumps(params, sort_keys=True))
        span.set_attribute(
            "llm.input_sha256",
            hashlib.sha256(
                json.dumps(
                    {"model": model_id, "messages": messages, "tools": tools, "parameters": params},
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                    default=str,
                ).encode()
            ).hexdigest(),
        )
        span.set_attribute(
            "agent.context.safe_snapshot",
            json.dumps(
                safe_snapshot(messages, tools, getattr(settings, "trace_approved_fragments", ())),
                ensure_ascii=False,
            ),
        )
        span.set_attribute(
            "agent.context.messages_sha256",
            hashlib.sha256(
                json.dumps(messages, ensure_ascii=False, sort_keys=True).encode()
            ).hexdigest(),
        )
        span.set_attribute(
            "llm.input_tokens_estimated",
            _token_count(
                json.dumps(messages, ensure_ascii=False) + json.dumps(tools, ensure_ascii=False)
            ),
        )
        input_reported = False
        status = "failed"
        attempts = []
        from contextlib import aclosing

        try:
            async with aclosing(stream):
                async for event in stream:
                    if event.model_input is not None:
                        if on_input:
                            on_input(event.model_input)
                        input_reported = True
                    elif not input_reported and settings.llm_provider == "mock":
                        if on_input:
                            on_input(evidence(messages))
                        input_reported = True
                    if event.text:
                        if first_text_at is None:
                            first_text_at = time.perf_counter()
                        text.append(event.text)
                        if on_text:
                            on_text(event.text)
                    if event.response:
                        response = event.response
            if response is None:
                raise RuntimeError("provider_stream_missing_final_response")
            status = "completed"
            attempts = response.attempts
            for key in (
                "prompt_tokens",
                "completion_tokens",
                "cached_prompt_tokens",
                "reasoning_tokens",
            ):
                value = getattr(response, key)
                if value is not None:
                    span.set_attribute("llm." + key, value)
            span.set_attribute(
                "llm.usage_estimated",
                response.prompt_tokens is None or response.completion_tokens is None,
            )
            span.set_attribute(
                "llm.usage_source",
                "provider"
                if response.prompt_tokens is not None and response.completion_tokens is not None
                else "local_estimate",
            )
            span.set_attribute("llm.duration_ms", response.elapsed_seconds * 1000)
            if response.finish_reason in {"stop", "tool_calls", "length", "content_filter"}:
                span.set_attribute("llm.finish_reason", response.finish_reason)
            span.set_attribute(
                "llm.http_attempts",
                response.http_attempts if settings.llm_provider != "mock" else 0,
            )
            span.set_attribute("llm.retry_count", len(response.retry_statuses))
        except BaseException as error:
            attempts = getattr(error, "attempts", [])
            if isinstance(error, (asyncio.CancelledError, GeneratorExit)):
                status = "cancelled"
            span.set_attribute("llm.error_type", type(error).__name__)
            span.set_attribute("llm.http_attempts", getattr(error, "provider_http_attempts", 0))
            span.set_attribute("llm.retry_count", len(getattr(error, "retry_statuses", [])))
            raise
        finally:
            span.set_attribute("llm.status", status)
            if status == "failed":
                span.set_status(trace.StatusCode.ERROR)
            span.set_attribute("llm.turn_elapsed_ms", (time.perf_counter() - started) * 1000)
            if first_text_at is not None:
                span.set_attribute("llm.turn_ttft_ms", (first_text_at - started) * 1000)
                if settings.llm_provider == "mock":
                    span.set_attribute("llm.ttft_ms", (first_text_at - started) * 1000)
            if settings.llm_provider == "mock":
                span.set_attribute("llm.cost_unavailable_reason", "mock_provider")
                span.set_attribute("llm.usage_source", "mock_local_estimate")
            else:
                # Aggregate all recorded attempts, not just the successful response.
                usage = attempt_usage(attempts)
                usage["quota_wait_ms"] = 0.0
                if attempts:
                    metrics = _usage_metrics(model_id=model_id, stats=usage)
                    cost = metrics.get("cost_estimate")
                    if cost is not None:
                        span.set_attribute("llm.cost_estimate", json.dumps(cost, sort_keys=True))
                    else:
                        span.set_attribute("llm.cost_unavailable_reason", "price_not_configured")
                    span.set_attribute("llm.usage_unknown", not metrics["usage_complete"])
                    span.set_attribute("llm.known_usage_calls", usage["known_usage_calls"])
                    span.set_attribute("llm.unknown_usage_calls", usage["unknown_usage_calls"])
                    span.set_attribute(
                        "llm.usage_source",
                        "mixed"
                        if usage["known_usage_calls"] and usage["unknown_usage_calls"]
                        else "local_estimate"
                        if usage["unknown_usage_calls"]
                        else "provider",
                    )
                    if not metrics["usage_complete"]:
                        span.set_attribute(
                            "llm.cost_unavailable_reason", "partial_or_unknown_usage_estimated"
                        )
                else:
                    span.set_attribute(
                        "llm.cost_unavailable_reason", "no_recorded_provider_attempt"
                    )
                    span.set_attribute("llm.usage_source", "not_available")
    if text:
        response.text = "".join(text)
    return response


def _safe_error_code(error: Exception) -> str:
    from app.llm.client import RequestBudgetExceeded
    from app.llm.groq import ProviderError
    from app.llm.quota import QuotaExceeded

    if isinstance(error, QuotaExceeded):
        return "quota_exhausted"
    if isinstance(error, RequestBudgetExceeded):
        return "call_budget_exhausted"
    if isinstance(error, TimeoutError):
        return "deadline_exceeded"
    if isinstance(error, ProviderError):
        if error.status_code == 429:
            return "provider_rate_limited"
        if error.status_code is not None and error.status_code >= 500:
            return "provider_unavailable"
        return "provider_error"
    return "agent_error"
