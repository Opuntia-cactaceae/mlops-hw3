"""Conversations, messages and request lifecycle share one transaction boundary."""

import hashlib
import json
import uuid

import psycopg
from psycopg.types.json import Jsonb

from app.db.connection import many, one, transaction
from app.db.contracts import (
    ConversationBusy,
    ConversationMissing,
    IdempotencyConflict,
    RequestStart,
    mutation_answer,
)
from app.keys import operation_key

_FIELDS = "conversation_id,user_id,tenant_id,config_version,created_at,updated_at"


class ConversationRepository:
    def __init__(self, pool):
        self.pool = pool

    async def create_conversation(self, user_id: str, tenant_id: str, config: str) -> dict:
        async with transaction(self.pool) as db:
            return await one(
                db,
                f"INSERT INTO conversations(conversation_id,user_id,tenant_id,config_version) VALUES(%s,%s,%s,%s) RETURNING {_FIELDS}",
                (uuid.uuid4(), user_id, tenant_id, config),
            )

    async def list_conversations(self, user_id: str) -> list[dict]:
        async with transaction(self.pool) as db:
            return await many(
                db,
                f"SELECT {_FIELDS} FROM conversations WHERE user_id=%s AND tenant_id=(SELECT tenant_id FROM users WHERE user_id=%s) ORDER BY updated_at DESC LIMIT 100",
                (user_id, user_id),
            )

    async def get_conversation(
        self, conversation_id: str, user_id: str, with_messages: bool = False
    ) -> dict:
        async with transaction(self.pool) as db:
            row = await one(
                db,
                f"SELECT {_FIELDS} FROM conversations WHERE conversation_id=%s AND user_id=%s AND tenant_id=(SELECT tenant_id FROM users WHERE user_id=%s)",
                (conversation_id, user_id, user_id),
            )
            if row is None:
                raise ConversationMissing
            if with_messages:
                row["messages"] = await many(
                    db,
                    """SELECT message_id,conversation_id,request_id,sequence_number,role,message_kind,
                    content,status,metadata,created_at FROM messages WHERE conversation_id=%s ORDER BY sequence_number""",
                    (conversation_id,),
                )
            return row

    @staticmethod
    def _request_hash(conversation_id, message, config):
        raw = json.dumps(
            {"conversation_id": conversation_id, "message": message, "config": config},
            ensure_ascii=False,
            sort_keys=True,
        )
        return hashlib.sha256(raw.encode()).hexdigest()

    @staticmethod
    async def _lock_conversation(db, conversation_id):
        row = await one(
            db,
            "SELECT conversation_id FROM conversations WHERE conversation_id=%s FOR UPDATE",
            (conversation_id,),
        )
        if row is None:
            raise ConversationMissing

    @staticmethod
    async def _insert_message(
        db,
        conversation_id,
        request_id,
        role,
        content,
        kind="chat",
        metadata=None,
        status="completed",
    ):
        # Caller holds the conversation lock. All sequence allocations use this method.
        message_id = uuid.uuid4()
        await db.execute(
            """INSERT INTO messages(message_id,conversation_id,role,content,status,request_id,sequence_number,message_kind,metadata)
            SELECT %s,%s,%s,%s,%s,%s,coalesce(max(sequence_number),0)+1,%s,%s
            FROM messages WHERE conversation_id=%s""",
            (
                message_id,
                conversation_id,
                role,
                content,
                status,
                request_id,
                kind,
                Jsonb(metadata or {}),
                conversation_id,
            ),
        )
        return message_id

    @staticmethod
    async def _touch(db, conversation_id):
        await db.execute(
            "UPDATE conversations SET updated_at=now() WHERE conversation_id=%s", (conversation_id,)
        )

    async def begin_request(
        self,
        conversation_id: str,
        user_id: str,
        tenant_id: str,
        message: str,
        idempotency_key: str,
        config: str,
    ) -> RequestStart:
        digest = self._request_hash(conversation_id, message, config)
        request_id = uuid.uuid4()
        try:
            async with transaction(self.pool) as db:
                await db.execute(
                    "SELECT pg_advisory_xact_lock(hashtextextended(%s,0))",
                    (f"{user_id}:{idempotency_key}",),
                )
                # Lock in the same order as append, complete and Nimbus fence.
                owned = await one(
                    db,
                    "SELECT conversation_id FROM conversations WHERE conversation_id=%s AND user_id=%s AND tenant_id=%s FOR UPDATE",
                    (conversation_id, user_id, tenant_id),
                )
                if owned is None:
                    raise ConversationMissing
                prior = await one(
                    db,
                    "SELECT request_id,request_hash,status,result_message_id,error_code FROM agent_requests WHERE user_id=%s AND idempotency_key=%s FOR UPDATE",
                    (user_id, idempotency_key),
                )
                if prior:
                    if prior["request_hash"] != digest:
                        raise IdempotencyConflict
                    answer = None
                    if prior["status"] == "completed" and prior["result_message_id"]:
                        result = await one(
                            db,
                            "SELECT content FROM messages WHERE message_id=%s",
                            (prior["result_message_id"],),
                        )
                        answer = result["content"] if result else ""
                    return RequestStart(str(prior["request_id"]), prior["status"], answer, True)
                await db.execute(
                    """INSERT INTO agent_requests(request_id,user_id,conversation_id,idempotency_key,request_hash,config_version,status)
                    VALUES(%s,%s,%s,%s,%s,%s,'running')""",
                    (request_id, user_id, conversation_id, idempotency_key, digest, config),
                )
                await self._insert_message(db, conversation_id, request_id, "user", message)
                await self._touch(db, conversation_id)
        except psycopg.errors.UniqueViolation as error:
            if error.diag.constraint_name == "uq_agent_active_conversation":
                raise ConversationBusy from error
            raise
        return RequestStart(str(request_id), "running")

    async def recover_running_requests(self):
        # Only at startup of the single agent process, never in Nimbus startup.
        async with transaction(self.pool) as db:
            await db.execute(
                "UPDATE agent_requests SET status='failed',finished_at=now(),error_code='worker_interrupted' WHERE status='running'"
            )

    async def request_result(self, conversation_id, user_id, tenant_id, key):
        async with transaction(self.pool) as db:
            row = await one(
                db,
                """SELECT r.request_id,r.status,r.llm_calls,r.tool_calls,r.metrics,r.result_message_id,m.content AS answer
                FROM agent_requests r JOIN conversations c USING(conversation_id) LEFT JOIN messages m ON m.message_id=r.result_message_id
                WHERE r.conversation_id=%s AND r.user_id=%s AND c.tenant_id=%s AND r.idempotency_key=%s""",
                (conversation_id, user_id, tenant_id, key),
            )
        if row is None:
            raise ConversationMissing
        return row

    async def recover_memory_result(self, conversation_id, begin, user_id, tenant_id, key):
        if not begin.existing or begin.status not in {"failed", "cancelled"}:
            return begin
        async with transaction(self.pool) as db:
            owned = await one(
                db,
                "SELECT conversation_id FROM conversations WHERE conversation_id=%s AND user_id=%s AND tenant_id=%s FOR UPDATE",
                (conversation_id, user_id, tenant_id),
            )
            if owned is None:
                raise ConversationMissing
            request = await one(
                db,
                "SELECT status,result_message_id FROM agent_requests WHERE request_id=%s AND user_id=%s AND conversation_id=%s FOR UPDATE",
                (begin.request_id, user_id, conversation_id),
            )
            if request and request["status"] == "completed" and request["result_message_id"]:
                saved = await one(
                    db,
                    "SELECT content FROM messages WHERE message_id=%s",
                    (request["result_message_id"],),
                )
                return RequestStart(
                    begin.request_id, "completed", saved["content"] if saved else "", True
                )
            if not request or request["status"] not in {"failed", "cancelled"}:
                return begin
            operation = await one(
                db,
                "SELECT action,result FROM memory_operations WHERE user_id=%s AND tenant_id=%s AND operation_key=%s",
                (user_id, tenant_id, operation_key("memory", user_id, key)),
            )
            if operation is None:
                return begin
            answer, refs = mutation_answer(operation["action"], operation["result"])
            message_id = await self._insert_message(
                db,
                conversation_id,
                begin.request_id,
                "assistant",
                answer,
                metadata={"operation": "explicit_memory", "memory_refs": refs},
            )
            await db.execute(
                "UPDATE agent_requests SET status='completed',result_message_id=%s,error_code=NULL,finished_at=now() WHERE request_id=%s",
                (message_id, begin.request_id),
            )
            await self._touch(db, conversation_id)
            return RequestStart(begin.request_id, "completed", answer, True)

    async def proposal_context(self, conversation_id: str, user_id: str, tenant_id: str):
        async with transaction(self.pool) as db:
            rows = await many(
                db,
                """SELECT m.content FROM messages m JOIN conversations c USING(conversation_id)
                WHERE m.conversation_id=%s AND c.user_id=%s AND c.tenant_id=%s AND m.message_kind='tool_result'
                AND m.metadata->>'name' IN ('prepare_ticket_proposal','update_ticket_proposal') ORDER BY m.sequence_number DESC LIMIT 5""",
                (conversation_id, user_id, tenant_id),
            )
        for row in rows:
            payload = json.loads(row["content"])
            proposal = payload.get("data") or {}
            if (
                payload.get("ok")
                and proposal.get("owner_user_id") == user_id
                and proposal.get("tenant_id") == tenant_id
            ):
                return [
                    {
                        key: proposal[key]
                        for key in (
                            "proposal_id",
                            "version",
                            "service_id",
                            "subject",
                            "description",
                            "priority",
                        )
                    }
                ]
        return []

    async def completed_history(
        self, conversation_id: str, limit: int = 12, exclude_request_id: str | None = None
    ) -> list[dict]:
        async with transaction(self.pool) as db:
            rows = await many(
                db,
                """SELECT role,content,request_id,metadata FROM messages WHERE conversation_id=%s AND status='completed'
                AND message_kind='chat' AND role IN ('user','assistant') AND (request_id IS NULL OR EXISTS
                (SELECT 1 FROM agent_requests r WHERE r.request_id=messages.request_id AND r.status='completed'))
                AND request_id IS DISTINCT FROM %s ORDER BY sequence_number DESC LIMIT %s""",
                (conversation_id, exclude_request_id, limit),
            )
        for row in rows:
            row["request_id"] = str(row["request_id"]) if row["request_id"] else None
        return list(reversed(rows))

    async def append_message(
        self,
        conversation_id: str,
        request_id: str,
        role: str,
        content: str,
        kind: str = "chat",
        metadata=None,
        status: str = "completed",
    ) -> str:
        async with transaction(self.pool) as db:
            await self._lock_conversation(db, conversation_id)
            message_id = await self._insert_message(
                db, conversation_id, request_id, role, content, kind, metadata, status
            )
            await self._touch(db, conversation_id)
        return str(message_id)

    async def finish(
        self, request_id: str, status: str, result_message_id=None, error=None, metrics=None
    ):
        async with transaction(self.pool) as db:
            await db.execute(
                """UPDATE agent_requests SET status=%s,finished_at=now(),result_message_id=%s,error_code=%s,
                metrics=COALESCE(%s::jsonb,metrics) WHERE request_id=%s AND status='running'""",
                (
                    status,
                    result_message_id,
                    error,
                    Jsonb(metrics) if metrics is not None else None,
                    request_id,
                ),
            )

    async def complete_request(
        self,
        conversation_id: str,
        request_id: str,
        answer: str,
        metadata=None,
        status="completed",
        metrics=None,
    ) -> str:
        if not answer.strip():
            raise ValueError("A completed assistant response must not be empty")
        async with transaction(self.pool) as db:
            await self._lock_conversation(db, conversation_id)
            row = await one(
                db,
                "SELECT status FROM agent_requests WHERE request_id=%s AND conversation_id=%s FOR UPDATE",
                (request_id, conversation_id),
            )
            if row is None or row["status"] != "running":
                raise RuntimeError("Request is no longer running")
            message_id = await self._insert_message(
                db, conversation_id, request_id, "assistant", answer, metadata=metadata
            )
            updated = await one(
                db,
                """UPDATE agent_requests SET status=%s,finished_at=now(),result_message_id=%s,error_code=NULL,metrics=%s::jsonb
                WHERE request_id=%s AND status='running' RETURNING request_id""",
                (status, message_id, Jsonb(metrics or {}), request_id),
            )
            if updated is None:
                raise RuntimeError("Request completion lost its running state")
            await self._touch(db, conversation_id)
        return str(message_id)

    async def record_metrics(self, request_id: str, metrics: dict):
        async with transaction(self.pool) as db:
            await db.execute(
                "UPDATE agent_requests SET metrics=%s::jsonb WHERE request_id=%s",
                (Jsonb(metrics), request_id),
            )

    async def count_call(self, request_id: str, tool: bool = False):
        query = (
            "UPDATE agent_requests SET tool_calls=tool_calls+1 WHERE request_id=%s"
            if tool
            else "UPDATE agent_requests SET llm_calls=llm_calls+1 WHERE request_id=%s"
        )
        async with transaction(self.pool) as db:
            await db.execute(query, (request_id,))
