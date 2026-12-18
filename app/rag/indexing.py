"""RAG preparation and async repository orchestration."""

from dataclasses import dataclass

from app.config import Settings, get_settings
from app.db.repositories.documents import DocumentRepository
from app.rag.chunking import CHUNK_CONFIG_VERSION, TextChunk, chunk_document
from app.rag.embeddings import Embedder, get_embedder
from app.runtime import run_cpu

INDEX_VERSION = "e5-cosine-v1"


@dataclass(frozen=True)
class IndexedDocument:
    document_id: str
    version: int
    status: str
    scope: str
    tenant_id: str | None
    title: str
    source_kind: str
    text: str
    chunks: list[TextChunk]
    vectors: list[list[float]]
    unchanged: bool


async def prepare_documents(
    rows: list[dict],
    repository: DocumentRepository,
    embedder: Embedder,
    settings: Settings | None = None,
) -> list[IndexedDocument]:
    settings = settings or get_settings()
    chunk_config = f"{CHUNK_CONFIG_VERSION}-tokens{settings.rag_chunk_size}"
    prepared = []
    changed = []
    for row in rows:
        chunks = await run_cpu(chunk_document, row["text"], embedder, settings.rag_chunk_size)
        state = await repository.index_state(
            row["document_id"],
            row["version"],
            model=embedder.model_name,
            revision=embedder.revision,
            chunk_config=chunk_config,
            index_version=INDEX_VERSION,
        )
        unchanged = bool(
            state
            and state["source_text"] == row["text"]
            and state["chunk_count"] == len(chunks)
            and state["compatible"] is True
        )
        item = IndexedDocument(
            row["document_id"],
            row["version"],
            row["status"],
            row["scope"],
            row["tenant_id"],
            row["title"],
            row["source_kind"],
            row["text"],
            chunks,
            [],
            unchanged,
        )
        prepared.append(item)
        if not unchanged:
            changed.append((len(prepared) - 1, chunks))
    for index, chunks in changed:
        vectors = await run_cpu(embedder.embed_passages, [chunk.content for chunk in chunks])
        if len(vectors) != len(chunks):
            raise ValueError("Embedder returned a different number of vectors than chunks")
        current = prepared[index]
        prepared[index] = IndexedDocument(
            current.document_id,
            current.version,
            current.status,
            current.scope,
            current.tenant_id,
            current.title,
            current.source_kind,
            current.text,
            current.chunks,
            vectors,
            current.unchanged,
        )
    return prepared


async def write_index(
    repository: DocumentRepository,
    rows: list[dict],
    embedder: Embedder | None = None,
    settings_override: Settings | None = None,
) -> dict[str, int]:
    settings = settings_override or get_settings()
    embedder = embedder or await run_cpu(get_embedder)
    prepared = await prepare_documents(rows, repository, embedder, settings)
    return await repository.write_index(
        prepared,
        model=embedder.model_name,
        revision=embedder.revision,
        chunk_config=f"{CHUNK_CONFIG_VERSION}-tokens{settings.rag_chunk_size}",
        index_version=INDEX_VERSION,
    )


async def check_index(repository: DocumentRepository) -> dict[str, int | bool]:
    settings = get_settings()
    return await repository.check_index(
        model=settings.embedding_model,
        revision=settings.embedding_revision,
        chunk_config=f"{CHUNK_CONFIG_VERSION}-tokens{settings.rag_chunk_size}",
        index_version=INDEX_VERSION,
    )
