"""Memory validation and embedding orchestration over the async repository."""

from app.config import get_settings
from app.db.contracts import IdempotencyConflict, MemoryNotFound, mutation_answer
from app.db.repositories.memory import MemoryRepository
from app.rag.embeddings import get_embedder
from app.runtime import run_cpu


class InvalidMemory(ValueError):
    pass


class MemoryService:
    def __init__(self, repository: MemoryRepository):
        self.repository = repository

    async def list_facts(self, user_id: str, tenant_id: str) -> list[dict]:
        return await self.repository.list_facts(user_id, tenant_id)

    async def get(self, memory_id: str, user_id: str, tenant_id: str) -> dict:
        return await self.repository.get(memory_id, user_id, tenant_id)

    @staticmethod
    async def _embed_content(content: str) -> list[float]:
        def embed():
            embedder = get_embedder()
            if embedder.count_tokens("passage: " + content) > 512:
                raise InvalidMemory("Memory fact exceeds E5's 512-token limit")
            return embedder.embed_passages([content])[0]

        return await run_cpu(embed)

    async def _mutate(
        self,
        action: str,
        memory_id: str | None,
        text: str | None,
        user_id: str,
        tenant_id: str,
        operation_key: str | None,
    ) -> dict:
        content = text.strip() if text is not None else None
        if action != "delete":
            if not content or len(content) > 1000:
                raise InvalidMemory("Memory text must contain 1..1000 non-whitespace characters")
            replay = await self.repository.replay(
                action, memory_id, content, user_id, tenant_id, operation_key
            )
            if replay is not None:
                return replay
            vector = await self._embed_content(content)
        else:
            vector = None
        return await self.repository.mutate(
            action,
            memory_id,
            content,
            user_id,
            tenant_id,
            vector=vector,
            operation_key=operation_key,
        )

    async def create(self, text: str, user_id: str, tenant_id: str, *, operation_key=None) -> dict:
        return await self._mutate("create", None, text, user_id, tenant_id, operation_key)

    async def update(
        self, memory_id: str, text: str, user_id: str, tenant_id: str, *, operation_key=None
    ) -> dict:
        return await self._mutate("update", memory_id, text, user_id, tenant_id, operation_key)

    async def delete(
        self, memory_id: str, user_id: str, tenant_id: str, *, operation_key=None
    ) -> dict:
        return await self._mutate("delete", memory_id, None, user_id, tenant_id, operation_key)

    async def search(self, text: str, user_id: str, tenant_id: str) -> list[dict]:
        query = text.strip()
        if not query:
            return []
        vector = await run_cpu(lambda: get_embedder().embed_queries([query])[0])
        settings = get_settings()
        return await self.repository.search(
            vector, user_id, tenant_id, settings.memory_top_k, settings.memory_min_score
        )

    async def rebuild_index(self) -> int:
        rows = await self.repository.stale_embeddings()
        if not rows:
            return 0
        vectors = await run_cpu(
            lambda: get_embedder().embed_passages([row["content"] for row in rows])
        )
        return await self.repository.replace_embeddings(rows, vectors)


__all__ = [
    "IdempotencyConflict",
    "InvalidMemory",
    "MemoryNotFound",
    "MemoryService",
    "mutation_answer",
]
