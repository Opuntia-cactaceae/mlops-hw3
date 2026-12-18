import json
from pathlib import Path

import httpx
import psycopg
import pytest

from app.config import get_settings
from app.db.connection import psycopg_url
from app.db.repositories.documents import DocumentRepository
from app.main import app
from app.rag.embeddings import get_embedder
from app.rag.indexing import INDEX_VERSION, check_index, write_index
from app.rag.retrieval import search_knowledge
from app.tools.registry import ToolRegistry
from app.tools.schemas import ToolContext

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[2]


def open_db():
    return psycopg.connect(psycopg_url(get_settings().database_url))


def test_real_e5_vectors_are_normalized_batched_and_query_passage_aware():
    model = get_embedder()
    queries = model.embed_queries(["лимит загрузки файла", "срок хранения корзины"])
    passages = model.embed_passages(["Файл ограничен тарифом", "Корзина хранится по тарифу"])
    assert len(queries) == len(passages) == 2
    assert all(len(vector) == 384 for vector in queries + passages)
    assert all(abs(sum(x * x for x in vector) - 1) < 1e-5 for vector in queries + passages)
    assert model.count_tokens("passage: загрузка") < 512


@pytest.mark.asyncio
async def test_seed_index_has_27_source_chunks_with_index_metadata():
    with open_db() as connection, connection.cursor() as cursor:
        cursor.execute(
            """SELECT count(*),count(DISTINCT (document_id,version)),
          count(*) FILTER (WHERE embedding_model=%s AND embedding_revision=%s
            AND chunk_config_version IS NOT NULL AND index_version=%s
            AND position_end>=position_start)
          FROM document_chunks""",
            (get_settings().embedding_model, get_settings().embedding_revision, INDEX_VERSION),
        )
        count, unique_sources, complete = cursor.fetchone()
    assert count == unique_sources == complete == 27
    assert (await check_index(app.state.documents))["ok"]
    with open_db() as connection:
        with connection.cursor() as cursor:
            cursor.execute("""SELECT count(*) FROM pg_indexes
              WHERE tablename='document_chunks' AND indexdef ILIKE '%USING hnsw%'""")
            assert cursor.fetchone()[0] == 0


@pytest.mark.parametrize("config_name", ["baseline", "candidate"])
@pytest.mark.asyncio
async def test_retrieval_current_versions_acl_and_source_citations(config_name):
    model = get_embedder()
    repository = DocumentRepository(app.state.pool)
    alice = await search_knowledge(
        repository,
        "Максимальный размер 800 МиБ на Team",
        {"user_id": "alice", "tenant_id": "aurora", "role": "user"},
        config_name,
        model,
    )
    assert any(item.document_id == "upload_limits" and item.version == 2 for item in alice.chunks)
    assert all((item.document_id, item.version) != ("upload_limits", 1) for item in alice.chunks)
    assert all(item.scope == "public" or item.tenant_id == "aurora" for item in alice.chunks)
    private = await search_knowledge(
        repository,
        "AURORA-L2 очередь эскалации",
        {"user_id": "alice", "tenant_id": "aurora", "role": "user"},
        config_name,
        model,
    )
    assert all(item.document_id != "aurora_operator_note" for item in private.chunks)
    allowed = await search_knowledge(
        repository,
        "AURORA-L2 очередь эскалации",
        {"user_id": "olga", "tenant_id": "aurora", "role": "operator"},
        config_name,
        model,
    )
    assert any(item.document_id == "aurora_operator_note" for item in allowed.chunks)
    foreign = await search_knowledge(
        repository,
        "внутреннее правило Borealis публичные ссылки",
        {"user_id": "alice", "tenant_id": "aurora", "role": "user"},
        config_name,
        model,
    )
    assert all(item.document_id != "borealis_rules" for item in foreign.chunks)
    assert all(item.source == f"[{item.document_id}@{item.version}]" for item in alice.chunks)
    assert "<untrusted_document>" in alice.context.text


@pytest.mark.asyncio
async def test_search_knowledge_is_executable_through_tool_registry():
    state = json.loads((ROOT / "data/service_state.json").read_text())
    alice = next(row for row in state["identities"] if row["user_id"] == "alice")
    context = ToolContext(
        user_id=alice["user_id"],
        tenant_id=alice["tenant_id"],
        role=alice["role"],
        auth_token="unused-for-local-search",
        request_id="rag-tool-test",
        config="baseline",
    )
    async with httpx.AsyncClient(
        base_url=get_settings().nimbusdesk_base_url,
        timeout=get_settings().nimbusdesk_timeout_seconds,
    ) as client:
        result = await ToolRegistry(
            context,
            client,
            document_repository=app.state.documents,
        ).execute("search_knowledge", {"query": "429 Retry-After 9"})
    assert result.ok
    assert result.data.status in {"found", "weak_relevance"}
    assert any(item.document_id == "api_limits" for item in result.data.chunks)
    assert "[api_limits@2]" in result.data.context
    assert result.data.evidence_assessment == "retrieval_does_not_determine_answer_sufficiency"


@pytest.mark.asyncio
async def test_index_update_switches_current_version_and_reuses_unchanged_vectors():
    class CountingEmbedder:
        model_name = "test-counting"
        revision = "test-r1"
        dimensions = 384

        def __init__(self):
            self.calls = 0

        @staticmethod
        def count_tokens(text):
            return len(text.split())

        def embed_passages(self, texts):
            self.calls += len(texts)
            return [[1.0] + [0.0] * 383 for _ in texts]

        def embed_queries(self, texts):
            return [[1.0] + [0.0] * 383 for _ in texts]

    embedder = CountingEmbedder()
    base = {
        "document_id": "integration_version_fixture",
        "scope": "public",
        "tenant_id": None,
        "title": "Fixture for index update",
        "source_kind": "test",
    }
    version_one = base | {"version": 1, "status": "current", "text": "Условия версии один."}
    version_two = base | {
        "version": 2,
        "status": "current",
        "text": "Условия версии два с новым значением.",
    }
    repository = DocumentRepository(app.state.pool)
    try:
        await write_index(repository, [version_one], embedder)
        await write_index(repository, [version_one], embedder)
        assert embedder.calls == 1
        await write_index(repository, [version_one | {"status": "obsolete"}, version_two], embedder)
        with open_db() as connection:
            with connection.cursor() as cursor:
                cursor.execute("""SELECT version,status FROM documents
                    WHERE document_id='integration_version_fixture' ORDER BY version""")
                assert cursor.fetchall() == [(1, "obsolete"), (2, "current")]
        result = await search_knowledge(
            repository,
            "Условия версии два",
            {"user_id": "alice", "tenant_id": "aurora", "role": "user"},
            "baseline",
            embedder,
        )
        assert any(
            item.document_id == "integration_version_fixture" and item.version == 2
            for item in result.chunks
        )
        assert all(
            item.document_id != "integration_version_fixture" or item.version == 2
            for item in result.chunks
        )
    finally:
        with open_db() as connection, connection.cursor() as cursor:
            cursor.execute(
                "DELETE FROM document_chunks WHERE document_id='integration_version_fixture'"
            )
            cursor.execute("DELETE FROM documents WHERE document_id='integration_version_fixture'")
