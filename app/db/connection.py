"""One pool per service process, created and opened in that service's lifespan."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from psycopg import AsyncConnection
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool


def psycopg_url(url: str) -> str:
    return url.replace("postgresql+psycopg://", "postgresql://", 1)


def make_pool(database_url: str, *, max_size: int = 8) -> AsyncConnectionPool:
    return AsyncConnectionPool(
        conninfo=psycopg_url(database_url),
        min_size=1,
        max_size=max_size,
        timeout=5,
        open=False,
        kwargs={
            "row_factory": dict_row,
            "connect_timeout": 3,
            "options": "-c statement_timeout=5000 -c lock_timeout=2000 -c idle_in_transaction_session_timeout=5000",
        },
    )


@asynccontextmanager
async def transaction(pool: AsyncConnectionPool) -> AsyncIterator[AsyncConnection]:
    """One short operation; pool context commits or rolls back on exit.

    Overall request deadline is enforced by the caller via asyncio.timeout.
    Do not hold this context across LLM, HTTP or embedding work.
    """
    async with pool.connection() as db:
        yield db


async def one(db: AsyncConnection, query, params=()):
    cursor = await db.execute(query, params)
    return await cursor.fetchone()


async def many(db: AsyncConnection, query, params=()):
    cursor = await db.execute(query, params)
    return await cursor.fetchall()
