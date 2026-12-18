import asyncio
import os
import uuid
from datetime import UTC, datetime, timedelta

import pytest

from app.config import Settings
from app.db.repositories.quota import QuotaRepository
from app.llm.quota import QuotaExceeded, QuotaLedger
from app.main import app


def future_time():
    return datetime.now(UTC) + timedelta(days=3000 + uuid.uuid4().int % 100000)


def ledger(now, **limits):
    settings = Settings(
        database_url=os.environ["DATABASE_URL"],
        llm_requests_per_minute=limits.get("requests_per_minute", 10),
        llm_requests_per_day=limits.get("requests_per_day", 10),
        llm_tokens_per_minute=limits.get("tokens_per_minute", 100),
        llm_tokens_per_day=limits.get("tokens_per_day", 1000),
    )
    return QuotaLedger(settings, QuotaRepository(app.state.pool), clock=lambda: now)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_daily_limit_persists_after_restart_and_settles_actual_usage():
    now = future_time()
    current = ledger(now, requests_per_day=1, tokens_per_day=100)
    charge = await current.admit(60)
    await current.settle(charge, 30)
    with pytest.raises(QuotaExceeded):
        await ledger(now, requests_per_day=1, tokens_per_day=100).admit(10)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_parallel_local_token_admission_is_atomic():
    current = ledger(
        future_time(),
        requests_per_minute=20,
        requests_per_day=20,
        tokens_per_minute=100,
        tokens_per_day=100,
    )
    outcomes = await asyncio.gather(current.admit(60), current.admit(60), return_exceptions=True)
    assert sum(not isinstance(item, Exception) for item in outcomes) == 1
    assert sum(isinstance(item, QuotaExceeded) for item in outcomes) == 1


@pytest.mark.integration
@pytest.mark.asyncio
async def test_unknown_usage_keeps_conservative_minute_tokens():
    current = ledger(
        future_time(),
        requests_per_minute=10,
        requests_per_day=10,
        tokens_per_minute=100,
        tokens_per_day=1000,
    )
    charge = await current.admit(60)
    await current.settle(charge, None)
    with pytest.raises(QuotaExceeded):
        await current.admit(41)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_minute_request_limit():
    current = ledger(
        future_time(),
        requests_per_minute=1,
        requests_per_day=10,
        tokens_per_minute=100,
        tokens_per_day=1000,
    )
    await current.admit(1)
    with pytest.raises(QuotaExceeded):
        await current.admit(1)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_cancelled_admission_drains_committed_daily_charge():
    now = future_time()
    settings = Settings(
        database_url=os.environ["DATABASE_URL"],
        llm_requests_per_minute=10,
        llm_requests_per_day=1,
        llm_tokens_per_minute=100,
        llm_tokens_per_day=100,
    )
    entered, release = asyncio.Event(), asyncio.Event()

    class DelayedRepository:
        def __init__(self):
            self.repository = QuotaRepository(app.state.pool)

        async def admit_day(self, *args):
            allowed = await self.repository.admit_day(*args)
            entered.set()
            await release.wait()
            return allowed

        async def settle_day(self, *args):
            await self.repository.settle_day(*args)

    current = QuotaLedger(settings, DelayedRepository(), clock=lambda: now)
    task = asyncio.create_task(current.admit(10))
    await entered.wait()
    task.cancel()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert current.minute_requests == 1 and current.minute_tokens == 10
    with pytest.raises(QuotaExceeded):
        await ledger(now, requests_per_day=1, tokens_per_day=100).admit(1)
