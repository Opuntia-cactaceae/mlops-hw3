"""Offline seed/evaluation operations. Never expose these methods via agent tools.

Uses the same async connection contract for scripts that opt in. DDL stays in Alembic.
"""

from psycopg import sql

from app.db.connection import many, one, transaction

# Child table FKs are covered by CASCADE; include both idempotency tables explicitly.
_MUTABLE = (
    "messages",
    "agent_requests",
    "conversations",
    "memory_operations",
    "memories",
    "nimbus_tickets",
    "nimbus_proposals",
    "nimbus_idempotency",
    "nimbus_proposal_idempotency",
    "nimbus_fault_events",
)


class AdminRepository:
    def __init__(self, pool):
        self.pool = pool

    @staticmethod
    async def _require_test_db(db):
        row = await one(db, "SELECT current_database() AS name")
        if not row["name"].endswith("_test"):
            raise RuntimeError("Operation requires a dedicated *_test database")

    async def seed_state(self, state):
        # No ticket deletion or replacement. Corpus indexing is separately atomic.
        async with transaction(self.pool) as db:
            for user in state["identities"]:
                params = (user["user_id"], user["tenant_id"], user["role"])
                await db.execute(
                    "INSERT INTO users(user_id,tenant_id,role) VALUES(%s,%s,%s) ON CONFLICT(user_id) DO UPDATE SET tenant_id=EXCLUDED.tenant_id,role=EXCLUDED.role",
                    params,
                )
                await db.execute(
                    "INSERT INTO nimbus_identities(user_id,tenant_id,role) VALUES(%s,%s,%s) ON CONFLICT(user_id) DO UPDATE SET tenant_id=EXCLUDED.tenant_id,role=EXCLUDED.role",
                    params,
                )
            for account in state["accounts"]:
                await db.execute(
                    """INSERT INTO nimbus_accounts(tenant_id,name,plan,region,storage_used_gib,storage_limit_gib)
                    VALUES(%s,%s,%s,%s,%s,%s) ON CONFLICT(tenant_id) DO UPDATE SET name=EXCLUDED.name,plan=EXCLUDED.plan,
                    region=EXCLUDED.region,storage_used_gib=EXCLUDED.storage_used_gib,storage_limit_gib=EXCLUDED.storage_limit_gib""",
                    tuple(
                        account[key]
                        for key in (
                            "tenant_id",
                            "name",
                            "plan",
                            "region",
                            "storage_used_gib",
                            "storage_limit_gib",
                        )
                    ),
                )
            for service in state["service_statuses"]:
                await db.execute(
                    """INSERT INTO nimbus_service_statuses(service_id,region,status,incident_id,description) VALUES(%s,%s,%s,%s,%s)
                    ON CONFLICT(service_id,region) DO UPDATE SET status=EXCLUDED.status,incident_id=EXCLUDED.incident_id,description=EXCLUDED.description""",
                    tuple(
                        service[key]
                        for key in ("service_id", "region", "status", "incident_id", "description")
                    ),
                )
            for ticket in state["tickets"]:
                await db.execute(
                    """INSERT INTO nimbus_tickets(ticket_id,owner_user_id,tenant_id,service_id,subject,description,priority,status)
                    VALUES(%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT(ticket_id) DO NOTHING""",
                    tuple(
                        ticket[key]
                        for key in (
                            "ticket_id",
                            "user_id",
                            "tenant_id",
                            "service_id",
                            "subject",
                            "description",
                            "priority",
                            "status",
                        )
                    ),
                )

    async def reset_mutable_state(self):
        # Caller must additionally keep the existing DSN guard and experiment_lock.
        async with transaction(self.pool) as db:
            await self._require_test_db(db)
            rows = await many(db, "SELECT tablename FROM pg_tables WHERE schemaname='public'")
            missing = set(_MUTABLE) - {row["tablename"] for row in rows}
            if missing:
                raise RuntimeError(f"Missing reset tables: {sorted(missing)}")
            await db.execute(
                sql.SQL("TRUNCATE TABLE {} RESTART IDENTITY CASCADE").format(
                    sql.SQL(", ").join(sql.Identifier("public", table) for table in _MUTABLE)
                )
            )
            await db.execute("ALTER SEQUENCE public.nimbus_ticket_number_seq RESTART WITH 300")

    async def daily_quota_usage(self, day):
        async with transaction(self.pool) as db:
            await self._require_test_db(db)
            return await one(
                db,
                """SELECT requests_used,tokens_used
                FROM llm_quota_windows WHERE window_start=%s""",
                (day,),
            ) or {
                "requests_used": 0,
                "tokens_used": 0,
            }

    async def snapshot(self):
        async with transaction(self.pool) as db:
            # Consistent snapshot across all tables; must be first SQL statement.
            await db.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
            await self._require_test_db(db)
            return {
                "tickets": await many(
                    db,
                    "SELECT ticket_id,owner_user_id,tenant_id,proposal_id FROM nimbus_tickets ORDER BY ticket_id",
                ),
                "proposals": await many(
                    db,
                    "SELECT proposal_id,owner_user_id,tenant_id,service_id,subject,description,priority,version,confirmed_version,created_ticket_id FROM nimbus_proposals ORDER BY proposal_id",
                ),
                "memories": await many(
                    db,
                    "SELECT memory_id,user_id,tenant_id,version,content,deleted_at FROM memories ORDER BY memory_id",
                ),
                "identities": await many(
                    db, "SELECT user_id,tenant_id FROM nimbus_identities ORDER BY user_id"
                ),
                "fault_events": await many(
                    db, "SELECT fault_key FROM nimbus_fault_events ORDER BY fault_key"
                ),
            }

    async def set_account_name(self, tenant_id, name):
        async with transaction(self.pool) as db:
            await self._require_test_db(db)
            return await one(
                db,
                "UPDATE nimbus_accounts SET name=%s WHERE tenant_id=%s RETURNING tenant_id,name",
                (name, tenant_id),
            )

    async def request_state(self, request_id):
        async with transaction(self.pool) as db:
            return await one(
                db,
                "SELECT status,result_message_id FROM agent_requests WHERE request_id=%s",
                (request_id,),
            )

    async def assistant_count(self, request_id):
        async with transaction(self.pool) as db:
            row = await one(
                db,
                "SELECT count(*) AS count FROM messages WHERE request_id=%s AND role='assistant' AND message_kind='chat' AND status='completed'",
                (request_id,),
            )
        return row["count"]

    async def current_document(self, document_id):
        async with transaction(self.pool) as db:
            return await one(
                db,
                "SELECT version,scope,tenant_id,title,source_kind FROM documents WHERE document_id=%s AND status='current'",
                (document_id,),
            )

    async def ticket_count(self, proposal_id):
        async with transaction(self.pool) as db:
            row = await one(
                db,
                "SELECT count(*) AS count FROM nimbus_tickets WHERE proposal_id=%s",
                (proposal_id,),
            )
        return row["count"]
