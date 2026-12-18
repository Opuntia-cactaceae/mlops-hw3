"""One-process minute limits plus repository-backed daily counters."""

import asyncio
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from app.config import Settings
from app.db.repositories.quota import QuotaRepository


class QuotaExceeded(RuntimeError):
    def __init__(self, retry_after_seconds: float, scope: str = "day"):
        self.retry_after_seconds = retry_after_seconds
        self.scope = scope
        super().__init__("LLM quota exhausted")


@dataclass(frozen=True)
class QuotaCharge:
    day_start: datetime
    minute_start: datetime
    estimated_tokens: int


class QuotaLedger:
    """Shared process limiter; only daily counters are persisted in PostgreSQL."""

    def __init__(
        self, settings: Settings, repository: QuotaRepository, clock=lambda: datetime.now(UTC)
    ):
        self.settings = settings
        self.repository = repository
        self.clock = clock
        self.lock = asyncio.Lock()
        self.minute_start: datetime | None = None
        self.minute_requests = 0
        self.minute_tokens = 0

    async def admit(self, estimated_tokens: int) -> QuotaCharge:
        if estimated_tokens < 1:
            raise ValueError("estimated_tokens must be positive")
        if estimated_tokens > self.settings.llm_tokens_per_minute:
            raise QuotaExceeded(0, "reservation_too_large")

        async with self.lock:
            now = self.clock().astimezone(UTC)
            minute = now.replace(second=0, microsecond=0)
            day = now.replace(hour=0, minute=0, second=0, microsecond=0)
            if self.minute_start != minute:
                self.minute_start = minute
                self.minute_requests = 0
                self.minute_tokens = 0
            if (
                self.minute_requests >= self.settings.llm_requests_per_minute
                or self.minute_tokens + estimated_tokens > self.settings.llm_tokens_per_minute
            ):
                retry_after = max(0.1, (minute + timedelta(minutes=1) - now).total_seconds())
                raise QuotaExceeded(retry_after, "minute")

            admission = asyncio.create_task(
                self.repository.admit_day(
                    day,
                    estimated_tokens,
                    self.settings.llm_requests_per_day,
                    self.settings.llm_tokens_per_day,
                )
            )
            try:
                allowed = await asyncio.shield(admission)
            except asyncio.CancelledError:
                try:
                    allowed = await asyncio.shield(admission)
                except asyncio.CancelledError:
                    allowed = await admission
                if allowed:
                    self.minute_requests += 1
                    self.minute_tokens += estimated_tokens
                raise
            if not allowed:
                reset = day + timedelta(days=1)
                raise QuotaExceeded(max(0.1, (reset - now).total_seconds()), "day")

            self.minute_requests += 1
            self.minute_tokens += estimated_tokens
        return QuotaCharge(day, minute, estimated_tokens)

    async def settle(self, charge: QuotaCharge, actual_tokens: int | None) -> None:
        if actual_tokens is None:
            return
        delta = max(0, actual_tokens) - charge.estimated_tokens
        if not delta:
            return
        async with self.lock:
            now = self.clock().astimezone(UTC)
            minute = now.replace(second=0, microsecond=0)
            if self.minute_start == charge.minute_start == minute:
                self.minute_tokens = max(0, self.minute_tokens + delta)
        settlement = asyncio.create_task(self.repository.settle_day(charge.day_start, delta))
        try:
            await asyncio.shield(settlement)
        except asyncio.CancelledError:
            try:
                await asyncio.shield(settlement)
            except asyncio.CancelledError:
                await settlement
            raise
