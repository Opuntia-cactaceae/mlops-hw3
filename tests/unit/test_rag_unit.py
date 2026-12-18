from app.rag.chunking import chunk_document
from app.rag.context import ContextFragment, build_context
from tools.eval_retrieval import stale_result_count


class DeterministicEmbedder:
    model_name = "test-embedder"
    revision = "test"
    dimensions = 4

    @staticmethod
    def count_tokens(text: str) -> int:
        return len(text.split())

    def embed_queries(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]


def test_chunk_ids_are_stable_and_short_document_is_whole():
    embedder = DeterministicEmbedder()
    text = "Максимум файла 1024 МиБ. Граница включается."
    first = chunk_document(text, embedder)
    second = chunk_document(text, embedder)
    assert len(first) == 1
    assert first == second
    assert first[0].content == text
    assert (first[0].position_start, first[0].position_end) == (0, len(text))


def test_long_text_is_split_without_dropping_sentences():
    embedder = DeterministicEmbedder()
    text = "Первое важное правило. Второе важное исключение. Третье условие остается вместе."
    chunks = chunk_document(text, embedder, max_tokens=6)
    assert len(chunks) > 1
    joined = " ".join(chunk.content for chunk in chunks)
    for sentence in text.split(". "):
        assert sentence.rstrip(".") in joined
    assert all(chunk.chunk_id == index for index, chunk in enumerate(chunks))


def test_long_nonfirst_sentence_is_split_without_text_loss():
    class CharacterTokenizer(DeterministicEmbedder):
        @staticmethod
        def count_tokens(text: str) -> int:
            return len(text)

    text = "Short. " + "x" * 600 + "."
    chunks = chunk_document(text, CharacterTokenizer(), max_tokens=100)
    assert len(chunks) > 2
    assert all(
        CharacterTokenizer.count_tokens("passage: " + item.content) <= 100 for item in chunks
    )
    assert "".join(item.content for item in chunks).replace(" ", "") == text.replace(" ", "")
    assert all(text[item.position_start : item.position_end] == item.content for item in chunks)


def test_context_deduplicates_bounds_per_document_and_marks_data_untrusted():
    items = [
        ContextFragment("d1", 2, 0, 0, "Надежная справка", 0.9),
        ContextFragment("d2", 1, 0, 0, "Надежная справка", 0.8),
        ContextFragment("d1", 2, 1, 15, "Второй фрагмент", 0.7),
    ]
    result = build_context(items, budget=80, max_per_document=1)
    assert len(result.fragments) == 1
    assert "[d1@2]" in result.text
    assert "<untrusted_document>" in result.text
    assert "Надежная справка" in result.text


def test_retrieval_metric_counts_missing_inactive_and_outdated_documents():
    class RetrievedChunk:
        def __init__(self, document_id, version):
            self.document_id = document_id
            self.version = version

    chunks = [
        RetrievedChunk("current", 3),
        RetrievedChunk("outdated", 1),
        RetrievedChunk("missing", 1),
    ]
    current = {
        "current": {"version": 3, "status": "current"},
        "outdated": {"version": 2, "status": "current"},
        "missing": {"version": 1, "status": "obsolete"},
    }
    assert stale_result_count(chunks, current) == 2
    assert stale_result_count(chunks, current, index_current=False) == 3
