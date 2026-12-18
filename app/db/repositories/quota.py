"""Persistent daily counters only. RPM/TPM and retry policy belong in QuotaLedger."""

from app.db.connection import one, transaction


class QuotaRepository:
    def __init__(self, pool):
        self.pool = pool

    async def admit_day(
        self, day, estimated_tokens: int, max_requests: int, max_tokens: int
    ) -> bool:
        if estimated_tokens < 1:
            raise ValueError("estimated_tokens must be positive")
        # Enforce limits for the first insert, not just the conflict/update path.
        if max_requests < 1 or estimated_tokens > max_tokens:
            return False
        async with transaction(self.pool) as db:
            row = await one(
                db,
                """INSERT INTO llm_quota_windows(window_start,requests_used,tokens_used) VALUES(%s,1,%s)
                ON CONFLICT(window_start) DO UPDATE SET requests_used=llm_quota_windows.requests_used+1,
                tokens_used=llm_quota_windows.tokens_used+EXCLUDED.tokens_used
                WHERE llm_quota_windows.requests_used < %s AND llm_quota_windows.tokens_used+EXCLUDED.tokens_used <= %s
                RETURNING requests_used""",
                (day, estimated_tokens, max_requests, max_tokens),
            )
        return row is not None

    async def settle_day(self, day, delta: int):
        if delta:
            async with transaction(self.pool) as db:
                await db.execute(
                    "UPDATE llm_quota_windows SET tokens_used=GREATEST(0,tokens_used+%s) WHERE window_start=%s",
                    (delta, day),
                )
