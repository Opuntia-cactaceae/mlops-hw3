from collections.abc import AsyncIterator, Sequence
from typing import Any, Protocol

from app.llm.models import LLMResponse, StreamEvent


class LLMProvider(Protocol):
    async def generate(
        self, messages: Sequence[dict[str, str]], tools: list[dict[str, Any]] | None = None
    ) -> LLMResponse: ...

    def stream(
        self, messages: Sequence[dict[str, str]], tools: list[dict[str, Any]] | None = None
    ) -> AsyncIterator[StreamEvent]: ...
