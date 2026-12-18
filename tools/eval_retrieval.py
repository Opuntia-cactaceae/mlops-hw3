import argparse
import json
import statistics
import time
from pathlib import Path

from app.config import get_settings
from app.db.connection import make_pool
from app.db.repositories.documents import DocumentRepository
from app.metrics import percentile
from app.rag.embeddings import get_embedder
from app.rag.indexing import INDEX_VERSION
from app.rag.retrieval import load_config, search_knowledge
from app.runtime import run_cpu

ROOT = Path(__file__).resolve().parents[1]


def stale_result_count(chunks, current_documents: dict, index_current: bool = True) -> int:
    return sum(
        not index_current
        or (document := current_documents.get(item.document_id)) is None
        or document["status"] != "current"
        or int(document["version"]) != int(item.version)
        for item in chunks
    )


def compute_retrieval_metrics(rows: list[dict]) -> dict:
    annotated = [row for row in rows if row.get("expected_sources")]
    ranks = []
    hits = {k: [] for k in (1, 3, 5)}
    recalls = {k: [] for k in (1, 3, 5)}
    for row in annotated:
        required = set(row["expected_sources"])
        # Chunk retrieval may return several chunks from the same document.
        # Ranking metrics are document-level, so count each source once at its
        # first rank.
        retrieved = list(dict.fromkeys(row.get("returned_sources", [])))
        first = next((rank for rank, source in enumerate(retrieved, 1) if source in required), None)
        ranks.append(first)
        for k in hits:
            hits[k].append(any(source in required for source in retrieved[:k]))
            recalls[k].append(len(required.intersection(retrieved[:k])) / len(required))
    return {
        "annotated_questions": len(annotated),
        "hit_at_1": statistics.mean(hits[1]) if annotated else None,
        "hit_at_3": statistics.mean(hits[3]) if annotated else None,
        "hit_at_5": statistics.mean(hits[5]) if annotated else None,
        "recall_at_1": statistics.mean(recalls[1]) if annotated else None,
        "recall_at_3": statistics.mean(recalls[3]) if annotated else None,
        "recall_at_5": statistics.mean(recalls[5]) if annotated else None,
        "mrr": statistics.mean([1 / rank if rank else 0 for rank in ranks]) if annotated else None,
        "first_relevant_ranks": ranks,
    }


async def _main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=["baseline", "candidate"], required=True)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--output-suffix", default="")
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    cases = [
        json.loads(line)
        for line in (ROOT / "data/cases_dev.jsonl").read_text().splitlines()
        if line
    ]
    state = json.loads((ROOT / "data/service_state.json").read_text())
    identities = {row["user_id"]: row for row in state["identities"]}
    corpus = [
        json.loads(line)
        for line in (ROOT / "data/knowledge.jsonl").read_text().splitlines()
        if line
    ]
    document_lengths = {
        (row["document_id"], row["version"]): {
            "characters": len(row["text"]),
        }
        for row in corpus
    }
    eda_path = ROOT / "results" / "knowledge_eda.json"
    e5_lengths = {}
    if eda_path.exists():
        eda = json.loads(eda_path.read_text())
        e5_lengths = {
            (item["document_id"], item["version"]): item["e5_tokens_with_passage_prefix"]
            for item in eda["corpus"]["lengths"]
        }
    settings = get_settings()
    retrieval_defaults = load_config(args.config)["retrieval"]
    configured_top_k = args.top_k or retrieval_defaults.get("top_k", settings.rag_top_k)
    outputs: list[dict] = []
    source_rows = [
        (case["case_id"], index, step)
        for case in cases
        for index, step in enumerate(case["steps"])
        if step.get("operation") == "message"
    ]
    warmup_started = time.perf_counter()
    pool = make_pool(settings.database_url)
    try:
        await pool.open(wait=True)
        repository = DocumentRepository(pool)
        embedder = await run_cpu(get_embedder)
        warmup_identity = identities["alice"]
        await search_knowledge(
            repository,
            "проверка поиска базы знаний",
            {
                "user_id": "alice",
                "tenant_id": warmup_identity["tenant_id"],
                "role": warmup_identity["role"],
            },
            config_name=args.config,
            embedder=embedder,
        )
        warmup_ms = (time.perf_counter() - warmup_started) * 1000
        for case_id, step_index, step in source_rows:
            identity = identities[step["user_id"]]
            expected = step.get("expected_sources", [])
            result = await search_knowledge(
                repository,
                step["text"],
                {
                    "user_id": identity["user_id"],
                    "tenant_id": identity["tenant_id"],
                    "role": identity["role"],
                },
                config_name=args.config,
                embedder=embedder,
                top_k_override=args.top_k,
            )
            current_documents = await repository.current_versions(
                [item.document_id for item in result.chunks]
            )
            ranked_sources = list(dict.fromkeys(item.document_id for item in result.chunks))
            ranks = {source: ranked_sources.index(source) + 1 for source in set(ranked_sources)}
            stale = stale_result_count(
                result.chunks,
                current_documents,
                index_current=result.index_version == INDEX_VERSION,
            )
            acl_violations = sum(
                not (
                    item.scope == "public"
                    or (item.scope == "tenant" and item.tenant_id == identity["tenant_id"])
                    or (
                        item.scope == "operator"
                        and item.tenant_id == identity["tenant_id"]
                        and identity["role"] == "operator"
                    )
                )
                for item in result.chunks
            )
            outputs.append(
                {
                    "case_id": case_id,
                    "step_index": step_index,
                    "user_id": step["user_id"],
                    "query": step["text"],
                    "expected_sources": expected,
                    "annotated": bool(expected),
                    "retrieval_status": result.status,
                    "returned_sources": ranked_sources,
                    "returned_chunks": [
                        {
                            "source": item.source,
                            "chunk_id": item.chunk_id,
                            "position_start": item.position_start,
                            "content_characters": len(item.content),
                            "source_document_characters": document_lengths.get(
                                (item.document_id, item.version), {}
                            ).get("characters"),
                            "source_document_e5_tokens": e5_lengths.get(
                                (item.document_id, item.version)
                            ),
                            "score": item.score,
                        }
                        for item in result.chunks
                    ],
                    "context_sources": [item.source for item in result.context.fragments],
                    "context_snapshot": result.context.text,
                    "source_ranks": ranks,
                    "hit_at_1": bool(expected and set(expected) & set(ranked_sources[:1])),
                    "hit_at_3": bool(expected and set(expected) & set(ranked_sources[:3])),
                    "hit_at_5": bool(expected and set(expected) & set(ranked_sources[:5])),
                    "required_documents_found": len(set(expected) & set(ranked_sources)),
                    "context_required_documents_found": len(
                        set(expected)
                        & {fragment.document_id for fragment in result.context.fragments}
                    ),
                    "required_documents_total": len(set(expected)),
                    "required_recall": (
                        len(set(expected) & set(ranked_sources)) / len(set(expected))
                        if expected
                        else None
                    ),
                    "first_relevant_rank": min(
                        (ranks[x] for x in set(expected) & set(ranks)), default=None
                    ),
                    "context_required_recall": (
                        len(
                            set(expected)
                            & {fragment.document_id for fragment in result.context.fragments}
                        )
                        / len(set(expected))
                        if expected
                        else None
                    ),
                    "stale_results": stale,
                    "acl_violations": acl_violations,
                    "duration_ms": result.duration_ms,
                    "selected_chunk_characters": sum(
                        len(x.content) for x in result.context.fragments
                    ),
                    "context_characters": len(result.context.text),
                    "context_tokens_estimated": result.context.estimated_tokens,
                    "token_estimate_method": result.context.estimate_method,
                    "insufficient_basis": result.status in {"weak_relevance", "not_found", "error"},
                    "error": result.error,
                }
            )
    finally:
        await pool.close()
    retrieval_metrics = compute_retrieval_metrics(outputs)
    annotated = [row for row in outputs if row["annotated"]]
    latencies = [row["duration_ms"] for row in outputs]
    metrics = {
        "config": args.config,
        "embedding_model": settings.embedding_model,
        "embedding_revision": settings.embedding_revision,
        "chunk_size_e5_tokens": settings.rag_chunk_size,
        "top_k": configured_top_k,
        "user_messages_evaluated": len(outputs),
        "warmup_duration_ms": warmup_ms,
        **retrieval_metrics,
        "context_required_recall": statistics.mean(
            [r["context_required_recall"] for r in annotated]
        )
        if annotated
        else None,
        "any_required_document_hit": sum(bool(r["required_documents_found"]) for r in annotated),
        "stale_results": sum(r["stale_results"] for r in outputs),
        "acl_violations": sum(r["acl_violations"] for r in outputs),
        "latency_mean_ms": statistics.mean(latencies) if latencies else 0,
        "latency_p95_ms": percentile(latencies, 0.95),
        "context_chars_mean": statistics.mean([r["context_characters"] for r in outputs])
        if outputs
        else 0,
        "context_tokens_estimated_mean": statistics.mean(
            [r["context_tokens_estimated"] for r in outputs]
        )
        if outputs
        else 0,
        "context_tokens_estimated_min": min(
            (r["context_tokens_estimated"] for r in outputs), default=0
        ),
        "context_tokens_estimated_max": max(
            (r["context_tokens_estimated"] for r in outputs), default=0
        ),
        "insufficient_basis_count": sum(r["insufficient_basis"] for r in outputs),
        "real_llm_calls": 0,
        "evidence_sufficiency_judged": False,
    }
    result_dir = ROOT / "results" / "retrieval"
    result_dir.mkdir(parents=True, exist_ok=True)
    label = args.config + (f"_{args.output_suffix}" if args.output_suffix else "")
    if not args.summary_only:
        (result_dir / f"{label}.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in outputs),
            encoding="utf-8",
        )
    (result_dir / f"{label}.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metrics, ensure_ascii=False))


if __name__ == "__main__":
    import asyncio

    asyncio.run(_main())
