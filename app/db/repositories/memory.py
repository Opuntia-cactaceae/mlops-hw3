"""Memory persistence; the caller computes embeddings before acquiring a connection."""

import hashlib
import json
import uuid

from psycopg.types.json import Jsonb

from app.db.connection import many, one, transaction
from app.db.contracts import IdempotencyConflict, MemoryNotFound

_FIELDS = "memory_id,user_id,tenant_id,version,content,deleted_at,source,created_at,updated_at"


def _fact(row):
    return {
        "memory_id": str(row["memory_id"]),
        "user_id": row["user_id"],
        "tenant_id": row["tenant_id"],
        "text": row["content"],
        "version": row["version"],
        "deleted": row["deleted_at"] is not None,
        "source": row["source"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


class MemoryRepository:
    def __init__(self, pool):
        self.pool = pool

    async def list_facts(self, user_id, tenant_id):
        async with transaction(self.pool) as db:
            rows = await many(
                db,
                f"SELECT {_FIELDS} FROM memories WHERE user_id=%s AND tenant_id=%s AND deleted_at IS NULL ORDER BY updated_at DESC",
                (user_id, tenant_id),
            )
        return [_fact(row) for row in rows]

    async def get(self, memory_id, user_id, tenant_id):
        async with transaction(self.pool) as db:
            row = await one(
                db,
                f"SELECT {_FIELDS} FROM memories WHERE memory_id=%s AND user_id=%s AND tenant_id=%s AND deleted_at IS NULL",
                (memory_id, user_id, tenant_id),
            )
        if row is None:
            raise MemoryNotFound
        return _fact(row)

    @staticmethod
    def request_hash(action, memory_id, content):
        return hashlib.sha256(
            json.dumps([action, memory_id, content], ensure_ascii=False).encode()
        ).hexdigest()

    @staticmethod
    async def _prior(db, user_id, tenant_id, key, digest):
        row = await one(
            db,
            "SELECT request_hash,result FROM memory_operations WHERE user_id=%s AND tenant_id=%s AND operation_key=%s",
            (user_id, tenant_id, key),
        )
        if row is not None:
            if row["request_hash"] != digest:
                raise IdempotencyConflict
            return row["result"]
        return None

    async def replay(self, action, memory_id, content, user_id, tenant_id, operation_key):
        """Optional fast path before expensive embedding; mutation rechecks under lock."""
        if not operation_key:
            return None
        async with transaction(self.pool) as db:
            return await self._prior(
                db, user_id, tenant_id, operation_key, self.request_hash(action, memory_id, content)
            )

    async def mutate(
        self, action, memory_id, content, user_id, tenant_id, *, vector=None, operation_key=None
    ):
        if action not in {"create", "update", "delete"}:
            raise ValueError("Unknown memory action")
        if action != "delete" and (not content or vector is None):
            raise ValueError("Validated content and embedding required")
        if action != "create" and memory_id is None:
            raise ValueError("memory_id required")
        key = operation_key or str(uuid.uuid4())
        digest = self.request_hash(action, memory_id, content)
        async with transaction(self.pool) as db:
            await db.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended(%s,0))",
                (f"memory:{user_id}:{tenant_id}:{key}",),
            )
            prior = await self._prior(db, user_id, tenant_id, key, digest)
            if prior is not None:
                return prior
            if action == "create":
                row = await one(
                    db,
                    f"""INSERT INTO memories(memory_id,user_id,tenant_id,version,content,embedding,source,indexed_version)
                    VALUES(%s,%s,%s,1,%s,%s::vector,'explicit_user',1) RETURNING {_FIELDS}""",
                    (uuid.uuid4(), user_id, tenant_id, content, str(vector)),
                )
            elif action == "update":
                # UPDATE itself locks the row and rechecks the ownership/deletion predicate.
                row = await one(
                    db,
                    f"""UPDATE memories SET content=%s,embedding=%s::vector,version=version+1,indexed_version=version+1,updated_at=now()
                    WHERE memory_id=%s AND user_id=%s AND tenant_id=%s AND deleted_at IS NULL RETURNING {_FIELDS}""",
                    (content, str(vector), memory_id, user_id, tenant_id),
                )
            else:
                row = await one(
                    db,
                    f"""UPDATE memories SET deleted_at=now(),version=version+1,indexed_version=version+1,updated_at=now()
                    WHERE memory_id=%s AND user_id=%s AND tenant_id=%s AND deleted_at IS NULL RETURNING {_FIELDS}""",
                    (memory_id, user_id, tenant_id),
                )
            if row is None:
                raise MemoryNotFound
            result = json.loads(json.dumps(_fact(row), default=lambda value: value.isoformat()))
            await db.execute(
                """INSERT INTO memory_operations(user_id,tenant_id,operation_key,action,request_hash,result)
                VALUES(%s,%s,%s,%s,%s,%s)""",
                (user_id, tenant_id, key, action, digest, Jsonb(result)),
            )
            return result

    async def search(self, vector, user_id, tenant_id, top_k, threshold):
        value = str(vector)
        async with transaction(self.pool) as db:
            rows = await many(
                db,
                """SELECT memory_id,version,content,1-(embedding <=> %s::vector) AS score
                FROM memories WHERE user_id=%s AND tenant_id=%s AND deleted_at IS NULL AND embedding IS NOT NULL AND indexed_version=version
                ORDER BY embedding <=> %s::vector,memory_id LIMIT %s""",
                (value, user_id, tenant_id, value, top_k),
            )
        return [
            {
                "memory_id": str(row["memory_id"]),
                "version": row["version"],
                "text": row["content"],
                "score": float(row["score"]),
            }
            for row in rows
            if float(row["score"]) >= threshold
        ]

    async def stale_embeddings(self):
        async with transaction(self.pool) as db:
            return await many(
                db,
                """SELECT memory_id,content,version FROM memories WHERE deleted_at IS NULL
                AND (embedding IS NULL OR indexed_version<>version) ORDER BY memory_id""",
            )

    async def replace_embeddings(self, rows, vectors):
        pairs = list(zip(rows, vectors, strict=True))
        count = 0
        async with transaction(self.pool) as db:
            for row, vector in pairs:
                cursor = await db.execute(
                    """UPDATE memories SET embedding=%s::vector,indexed_version=version
                    WHERE memory_id=%s AND version=%s AND deleted_at IS NULL""",
                    (str(vector), row["memory_id"], row["version"]),
                )
                count += cursor.rowcount
        return count
