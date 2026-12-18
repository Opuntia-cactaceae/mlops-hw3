from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str


@dataclass
class LLMResponse:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    reasoning_tokens: int | None = None
    cached_prompt_tokens: int | None = None
    total_tokens: int | None = None
    rate_limit_headers: dict[str, str] = field(default_factory=dict)
    model: str = "mock-v1"
    finish_reason: str | None = None
    elapsed_seconds: float = 0
    quota_wait_seconds: float = 0
    attempts: list[dict[str, Any]] = field(default_factory=list)
    http_attempts: int = 1
    retry_statuses: list[str] = field(default_factory=list)
    provider_concurrency_at_start: int = 0
    estimated_tokens: int | None = None


@dataclass
class StreamEvent:
    model_input: dict[str, Any] | None = None
    text: str = ""
    tool_call_deltas: list[dict[str, Any]] = field(default_factory=list)
    response: LLMResponse | None = None
