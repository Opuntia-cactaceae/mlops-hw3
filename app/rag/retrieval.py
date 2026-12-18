import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import psycopg
import yaml
from opentelemetry import trace
from psycopg_pool import PoolClosed, PoolTimeout

from app.config import get_settings
from app.db.repositories.documents import DocumentRepository
from app.rag.chunking import CHUNK_CONFIG_VERSION
from app.rag.context import ContextFragment, ContextResult, build_context
from app.rag.embeddings import Embedder, get_embedder
from app.rag.indexing import INDEX_VERSION
from app.runtime import run_cpu

tracer = trace.get_tracer(__name__)
ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class RankedChunk:
    document_id: str
    version: int
    chunk_id: int
    position_start: int
    position_end: int
    content: str
    scope: str
    tenant_id: str | None
    score: float

    @property
    def source(self) -> str:
        return f"[{self.document_id}@{self.version}]"


@dataclass(frozen=True)
class RetrievalResult:
    status: Literal["found", "weak_relevance", "not_found", "error"]
    algorithm: str
    config_name: str
    index_version: str
    embedding_model: str
    embedding_revision: str
    chunks: list[RankedChunk]
    context: ContextResult
    duration_ms: float
    error: str | None = None


def load_config(config_name: str | None = None) -> dict:
    settings = get_settings()
    name = config_name or settings.app_config
    if name not in {"baseline", "candidate"}:
        raise ValueError("Unknown retrieval config")
    with (ROOT / "configs" / f"{name}.yaml").open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    config["name"] = name
    return config


async def _run_search(
    repository: DocumentRepository,
    query: str,
    identity: dict[str, str],
    top_k: int,
    embedder: Embedder,
) -> list[RankedChunk]:
    vector = await run_cpu(embedder.embed_queries, [query])
    settings = get_settings()
    rows = await repository.search(
        vector[0],
        identity,
        top_k,
        model=embedder.model_name,
        revision=embedder.revision,
        chunk_config=f"{CHUNK_CONFIG_VERSION}-tokens{settings.rag_chunk_size}",
        index_version=INDEX_VERSION,
    )
    return [RankedChunk(**{**row, "score": float(row["score"])}) for row in rows]


async def search_knowledge(
    repository: DocumentRepository,
    query: str,
    identity: dict[str, str],
    config_name: str | None = None,
    embedder: Embedder | None = None,
    top_k_override: int | None = None,
    request_id: str | None = None,
) -> RetrievalResult:
    if not query.strip():
        raise ValueError("Search query must not be empty")
    settings = get_settings()
    config = load_config(config_name)
    retrieval = config["retrieval"]
    mode = "vector_cosine_exact"
    top_k = min(max(1, int(top_k_override or retrieval.get("top_k", settings.rag_top_k))), 10)
    embedder = embedder or await run_cpu(get_embedder)
    max_per_doc = int(
        retrieval.get("max_chunks_per_document", settings.rag_max_chunks_per_document)
    )
    budget = int(retrieval.get("context_token_budget", settings.rag_context_token_budget))
    threshold = float(retrieval.get("min_score", settings.rag_min_score))
    started = time.perf_counter()
    with tracer.start_as_current_span(
        "rag.retrieval", record_exception=False, set_status_on_exception=False
    ) as span:
        span.set_attribute("rag.top_k", top_k)
        span.set_attribute("rag.min_score", threshold)
        span.set_attribute("rag.context_token_budget", budget)
        span.set_attribute("rag.max_chunks_per_document", max_per_doc)
        span.set_attribute("rag.config", config["name"])
        if request_id:
            span.set_attribute("request.id", request_id)
        span.set_attribute("rag.algorithm", mode)
        span.set_attribute("rag.index_version", INDEX_VERSION)
        span.set_attribute("rag.embedding_model", embedder.model_name)
        span.set_attribute("rag.embedding_revision", embedder.revision)
        span.set_attribute("rag.filter.current_only", True)
        span.set_attribute("rag.filter.scope", "public,matching_tenant,operator_same_tenant")
        span.set_attribute("rag.filter.tenant_id", identity["tenant_id"])
        span.set_attribute("rag.filter.role", identity["role"])
        try:
            ranked = await _run_search(
                repository,
                query,
                identity,
                top_k,
                embedder,
            )
        except (psycopg.Error, PoolClosed, PoolTimeout, OSError, RuntimeError) as error:
            span.set_status(trace.StatusCode.ERROR)
            span.set_attribute("rag.status", "error")
            span.set_attribute("rag.error_type", type(error).__name__)
            duration = (time.perf_counter() - started) * 1000
            span.set_attribute("rag.duration_ms", duration)
            return RetrievalResult(
                "error",
                mode,
                config["name"],
                INDEX_VERSION,
                embedder.model_name,
                embedder.revision,
                [],
                ContextResult("", [], 0, "tiktoken-o200k-approx"),
                duration,
                "storage_unavailable",
            )
        selected = ranked
        context = build_context(
            [
                ContextFragment(
                    x.document_id, x.version, x.chunk_id, x.position_start, x.content, x.score
                )
                for x in selected
            ],
            budget=budget,
            max_per_document=max_per_doc,
        )
        semantic_signal = max((item.score for item in selected), default=0.0)
        if not selected:
            status = "not_found"
        elif not context.fragments or semantic_signal < threshold:
            status = "weak_relevance"
        else:
            status = "found"
        span.set_attribute("rag.status", status)
        span.set_attribute("rag.result_count", len(selected))
        span.set_attribute("rag.result_sources", json.dumps([x.source for x in selected]))
        span.set_attribute("rag.result_scores", json.dumps([x.score for x in selected]))
        span.set_attribute("rag.context_sources", json.dumps([x.source for x in context.fragments]))
        span.set_attribute(
            "rag.retrieved_chunks",
            json.dumps(
                [
                    {
                        "document_id": x.document_id,
                        "version": x.version,
                        "chunk_id": x.chunk_id,
                        "score": x.score,
                    }
                    for x in selected
                ]
            ),
        )
        span.set_attribute(
            "rag.context_chunks",
            json.dumps(
                [
                    {"document_id": x.document_id, "version": x.version, "chunk_id": x.chunk_id}
                    for x in context.fragments
                ]
            ),
        )
        span.set_attribute("rag.context_tokens_estimated", context.estimated_tokens)
        duration = (time.perf_counter() - started) * 1000
        span.set_attribute("rag.duration_ms", duration)
        return RetrievalResult(
            status,
            mode,
            config["name"],
            INDEX_VERSION,
            embedder.model_name,
            embedder.revision,
            selected,
            context,
            duration,
        )
