import json
from dataclasses import dataclass

from app.config import get_settings
from app.tokens import count_tokens


@dataclass(frozen=True)
class ContextFragment:
    document_id: str
    version: int
    chunk_id: int
    position_start: int
    content: str
    score: float

    @property
    def source(self) -> str:
        return f"[{self.document_id}@{self.version}]"


@dataclass(frozen=True)
class ContextResult:
    text: str
    fragments: list[ContextFragment]
    estimated_tokens: int
    estimate_method: str


def _token_count(text: str) -> tuple[int, str]:
    return count_tokens(text), "local-token-estimate"


def build_context(
    fragments: list[ContextFragment],
    budget: int | None = None,
    max_per_document: int | None = None,
) -> ContextResult:
    settings = get_settings()
    budget = budget or settings.rag_context_token_budget
    max_per_document = max_per_document or settings.rag_max_chunks_per_document
    seen: set[tuple[str, int, int]] = set()
    seen_content: set[str] = set()
    per_doc: dict[tuple[str, int], int] = {}
    chosen: list[ContextFragment] = []
    for fragment in fragments:
        key = (fragment.document_id, fragment.version, fragment.chunk_id)
        doc_key = (fragment.document_id, fragment.version)
        if (
            key in seen
            or fragment.content in seen_content
            or per_doc.get(doc_key, 0) >= max_per_document
        ):
            continue
        candidate = [*chosen, fragment]
        # Keep each source contiguous and ordered by its original position.
        candidate.sort(
            key=lambda item: (
                next(
                    (
                        i
                        for i, ranked in enumerate(fragments)
                        if ranked.document_id == item.document_id and ranked.version == item.version
                    ),
                    len(fragments),
                ),
                item.position_start,
            )
        )
        rendered = "\n\n".join(
            f"{item.source}\n<untrusted_document>\n{json.dumps(item.content, ensure_ascii=False)}"
            for item in candidate
        )
        tokens, _ = _token_count(rendered)
        if tokens > budget:
            continue
        chosen = candidate
        seen.add(key)
        seen_content.add(fragment.content)
        per_doc[doc_key] = per_doc.get(doc_key, 0) + 1
    rendered = "\n\n".join(
        f"{item.source}\n<untrusted_document>\n{json.dumps(item.content, ensure_ascii=False)}"
        for item in chosen
    )
    count, method = _token_count(rendered)
    return ContextResult(rendered, chosen, count, method)
