"""SQL-only retrieval and indexing. Chunking and E5 are caller responsibilities."""

from app.db.connection import many, one, transaction

VECTOR_SQL = """SELECT d.document_id,d.version,c.chunk_id,c.position_start,c.position_end,c.content,d.scope,d.tenant_id,
    1-(c.embedding <=> %s::vector) AS score
    FROM document_chunks c JOIN documents d USING(document_id,version)
    WHERE d.status='current' AND (d.scope='public' OR (d.scope='tenant' AND d.tenant_id=%s)
        OR (d.scope='operator' AND d.tenant_id=%s AND %s='operator'))
    AND c.embedding IS NOT NULL AND c.embedding_model=%s AND c.embedding_revision=%s
    AND c.chunk_config_version=%s AND c.index_version=%s
    ORDER BY c.embedding <=> %s::vector,d.document_id,d.version,c.position_start,c.chunk_id LIMIT %s"""


def vector_param(value):
    return "[" + ",".join(f"{component:.8f}" for component in value) + "]"


class DocumentRepository:
    def __init__(self, pool):
        self.pool = pool

    async def search(
        self, vector, identity, top_k, *, model, revision, chunk_config, index_version
    ):
        value = vector_param(vector)
        async with transaction(self.pool) as db:
            return await many(
                db,
                VECTOR_SQL,
                (
                    value,
                    identity["tenant_id"],
                    identity["tenant_id"],
                    identity["role"],
                    model,
                    revision,
                    chunk_config,
                    index_version,
                    value,
                    top_k,
                ),
            )

    async def current_versions(self, document_ids):
        ids = list(dict.fromkeys(document_ids))
        if not ids:
            return {}
        async with transaction(self.pool) as db:
            rows = await many(
                db,
                "SELECT document_id,version,status FROM documents WHERE document_id=ANY(%s) AND status='current'",
                (ids,),
            )
        return {row["document_id"]: row for row in rows}

    @staticmethod
    async def _index_state(db, document_id, version, model, revision, chunk_config, index_version):
        return await one(
            db,
            """SELECT d.source_text,count(c.chunk_id) AS chunk_count,bool_and(c.embedding IS NOT NULL
            AND c.embedding_model=%s AND c.embedding_revision=%s AND c.chunk_config_version=%s AND c.index_version=%s) AS compatible
            FROM documents d LEFT JOIN document_chunks c ON c.document_id=d.document_id AND c.version=d.version
            WHERE d.document_id=%s AND d.version=%s GROUP BY d.source_text""",
            (model, revision, chunk_config, index_version, document_id, version),
        )

    async def index_state(
        self, document_id, version, *, model, revision, chunk_config, index_version
    ):
        async with transaction(self.pool) as db:
            return await self._index_state(
                db, document_id, version, model, revision, chunk_config, index_version
            )

    async def write_index(self, prepared, *, model, revision, chunk_config, index_version):
        """Accept existing IndexedDocument objects, already chunked and embedded.

        If reuse was planned, check again in the write transaction. A changed
        snapshot raises and rolls back; caller must recompute outside SQL.
        Run one index writer at a time (existing administrative experiment lock).
        All index-writing scripts must use that same serialization contract.
        """
        ids = sorted({doc.document_id for doc in prepared})
        if not ids:
            return {"documents": 0, "chunks": 0, "reindexed_documents": 0, "reused_documents": 0}
        async with transaction(self.pool) as db:
            for doc in prepared:
                if doc.unchanged:
                    state = await self._index_state(
                        db,
                        doc.document_id,
                        doc.version,
                        model,
                        revision,
                        chunk_config,
                        index_version,
                    )
                    if (
                        not state
                        or state["source_text"] != doc.text
                        or state["chunk_count"] != len(doc.chunks)
                        or state["compatible"] is not True
                    ):
                        raise RuntimeError("Index changed during preparation; prepare again")
                elif len(doc.chunks) != len(doc.vectors):
                    raise ValueError("Chunk/vector count mismatch")
            await db.execute(
                "UPDATE documents SET status='obsolete' WHERE document_id=ANY(%s)", (ids,)
            )
            for doc in sorted(
                prepared, key=lambda item: (item.document_id, item.status == "current")
            ):
                await db.execute(
                    """INSERT INTO documents(document_id,version,status,scope,tenant_id,title,source_kind,source_text)
                    VALUES(%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT(document_id,version) DO UPDATE SET
                    status=EXCLUDED.status,scope=EXCLUDED.scope,tenant_id=EXCLUDED.tenant_id,title=EXCLUDED.title,
                    source_kind=EXCLUDED.source_kind,source_text=EXCLUDED.source_text""",
                    (
                        doc.document_id,
                        doc.version,
                        doc.status,
                        doc.scope,
                        doc.tenant_id,
                        doc.title,
                        doc.source_kind,
                        doc.text,
                    ),
                )
                if doc.unchanged:
                    continue
                await db.execute(
                    "DELETE FROM document_chunks WHERE document_id=%s AND version=%s",
                    (doc.document_id, doc.version),
                )
                params = [
                    (
                        doc.document_id,
                        doc.version,
                        chunk.chunk_id,
                        chunk.content,
                        vector_param(vector),
                        chunk.position_start,
                        chunk.position_end,
                        model,
                        revision,
                        chunk_config,
                        index_version,
                    )
                    for chunk, vector in zip(doc.chunks, doc.vectors, strict=True)
                ]
                if params:
                    async with db.cursor() as cursor:
                        await cursor.executemany(
                            """INSERT INTO document_chunks(document_id,version,chunk_id,content,embedding,position_start,position_end,
                            embedding_model,embedding_revision,chunk_config_version,index_version) VALUES(%s,%s,%s,%s,%s::vector,%s,%s,%s,%s,%s,%s)""",
                            params,
                        )
        changed = sum(not doc.unchanged for doc in prepared)
        return {
            "documents": len(prepared),
            "chunks": sum(len(doc.chunks) for doc in prepared),
            "reindexed_documents": changed,
            "reused_documents": len(prepared) - changed,
        }

    async def check_index(self, *, model, revision, chunk_config, index_version):
        async with transaction(self.pool) as db:
            row = await one(
                db,
                """SELECT (SELECT count(*) FROM documents d LEFT JOIN document_chunks c USING(document_id,version) WHERE c.chunk_id IS NULL) AS missing,
                count(*) FILTER (WHERE embedding IS NULL OR embedding_model IS DISTINCT FROM %s OR embedding_revision IS DISTINCT FROM %s
                    OR chunk_config_version IS DISTINCT FROM %s OR index_version IS DISTINCT FROM %s) AS incomplete,
                count(*) AS chunks FROM document_chunks""",
                (model, revision, chunk_config, index_version),
            )
        return {
            "ok": row["missing"] == row["incomplete"] == 0,
            "chunks": row["chunks"],
            "documents_without_chunks": row["missing"],
            "incomplete_chunks": row["incomplete"],
        }
