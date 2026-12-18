import psycopg
from psycopg_pool import PoolClosed, PoolTimeout

from app.db.connection import one, transaction


class IdentityRepository:
    def __init__(self, pool):
        self.pool = pool

    async def get_principal(self, user_id: str) -> dict | None:
        async with transaction(self.pool) as db:
            return await one(
                db, "SELECT user_id,tenant_id,role FROM users WHERE user_id=%s", (user_id,)
            )

    async def health(self) -> dict[str, bool]:
        try:
            async with transaction(self.pool) as db:
                await db.execute("SELECT 1")
                row = await one(
                    db,
                    "SELECT EXISTS (SELECT 1 FROM pg_extension WHERE extname='vector') AS enabled",
                )
            return {"postgres": True, "pgvector": bool(row["enabled"])}
        except (psycopg.Error, PoolClosed, PoolTimeout):
            return {"postgres": False, "pgvector": False}
