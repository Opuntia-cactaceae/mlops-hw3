from dataclasses import dataclass

from app.config import get_settings
from app.rag.embeddings import Embedder

CHUNK_CONFIG_VERSION = "sequential-token-budget-v1"


@dataclass(frozen=True)
class TextChunk:
    chunk_id: int
    position_start: int
    position_end: int
    content: str


def chunk_document(text: str, embedder: Embedder, max_tokens: int | None = None) -> list[TextChunk]:
    settings = get_settings()
    max_size = max_tokens if max_tokens is not None else settings.rag_chunk_size
    if max_size < 1:
        raise ValueError("RAG_CHUNK_SIZE must be positive")
    if max_size > 508:
        raise ValueError("RAG_CHUNK_SIZE must leave room for E5 prefix and special tokens")

    words = []
    cursor = 0
    for word in text.split():
        start = text.find(word, cursor)
        words.append((start, start + len(word), word))
        cursor = start + len(word)

    pieces: list[tuple[int, int, str]] = []
    current_words: list[tuple[int, int, str]] = []
    for start, end, word in words:
        candidate_start = current_words[0][0] if current_words else start
        candidate = text[candidate_start:end]
        if current_words and embedder.count_tokens("passage: " + candidate) > max_size:
            chunk_start, chunk_end = current_words[0][0], current_words[-1][1]
            pieces.append((chunk_start, chunk_end, text[chunk_start:chunk_end]))
            current_words = []

        if embedder.count_tokens("passage: " + word) <= max_size:
            current_words.append((start, end, word))
            continue

        if current_words:
            chunk_start, chunk_end = current_words[0][0], current_words[-1][1]
            pieces.append((chunk_start, chunk_end, text[chunk_start:chunk_end]))
            current_words = []
        offset = start
        while offset < end:
            part_end = offset
            while part_end < end:
                proposed = text[offset : part_end + 1]
                if embedder.count_tokens("passage: " + proposed) > max_size:
                    break
                part_end += 1
            if part_end == offset:
                raise ValueError("Chunk budget cannot fit one character")
            pieces.append((offset, part_end, text[offset:part_end]))
            offset = part_end

    if current_words:
        chunk_start, chunk_end = current_words[0][0], current_words[-1][1]
        pieces.append((chunk_start, chunk_end, text[chunk_start:chunk_end]))

    return [
        TextChunk(index, start, end, content) for index, (start, end, content) in enumerate(pieces)
    ]
