import asyncio

import pytest
from psycopg_pool import AsyncConnectionPool, PoolTimeout

from app.config import get_settings
from app.db.connection import transaction
from app.main import app


@pytest.mark.integration
@pytest.mark.asyncio
async def test_postgres_and_pgvector_are_available() -> None:
    assert await app.state.identity.health() == {"postgres": True, "pgvector": True}


@pytest.mark.integration
@pytest.mark.asyncio
async def test_pool_timeout_and_connection_reuse():
    database_url = get_settings().database_url.replace("postgresql+psycopg://", "postgresql://", 1)
    pool = AsyncConnectionPool(database_url, min_size=1, max_size=1, timeout=0.1, open=False)
    try:
        await pool.open(wait=True)
        async with pool.connection() as first:
            with pytest.raises(PoolTimeout):
                async with pool.connection():
                    pass
            assert await (await first.execute("SELECT 1")).fetchone() == (1,)
        async with pool.connection() as returned:
            assert await (await returned.execute("SELECT 1")).fetchone() == (1,)
    finally:
        await pool.close()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_async_transaction_rolls_back_and_returns_connection_after_cancel():
    pool = app.state.pool
    async with transaction(pool) as db:
        original = await (
            await db.execute("SELECT name FROM nimbus_accounts WHERE tenant_id='aurora'")
        ).fetchone()
    assert original is not None

    with pytest.raises(RuntimeError, match="rollback fixture"):
        async with transaction(pool) as db:
            await db.execute(
                "UPDATE nimbus_accounts SET name='rollback fixture' WHERE tenant_id='aurora'"
            )
            raise RuntimeError("rollback fixture")

    entered = asyncio.Event()
    release = asyncio.Event()

    async def cancelled_transaction():
        async with transaction(pool) as db:
            await db.execute(
                "UPDATE nimbus_accounts SET name='cancel fixture' WHERE tenant_id='aurora'"
            )
            entered.set()
            await release.wait()

    task = asyncio.create_task(cancelled_transaction())
    await entered.wait()
    task.cancel()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task

    async with transaction(pool) as db:
        current = await (
            await db.execute("SELECT name FROM nimbus_accounts WHERE tenant_id='aurora'")
        ).fetchone()
    assert current["name"] == original["name"]
