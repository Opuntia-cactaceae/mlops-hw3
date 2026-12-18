import asyncio
import json
import uuid

import httpx
from opentelemetry import trace

from app.config import get_settings
from app.db.connection import make_pool
from app.db.repositories.documents import DocumentRepository
from app.db.repositories.identity import IdentityRepository
from app.main import setup_tracing
from app.tools.registry import ToolRegistry
from app.tools.schemas import ToolContext


async def main() -> None:
    settings = get_settings()
    pool = make_pool(settings.database_url)
    try:
        await pool.open(wait=True)
        row = await IdentityRepository(pool).get_principal("alice")
        if row is None:
            raise SystemExit("Fixture user is not seeded; run make seed first")
        setup_tracing()
        context = ToolContext(
            user_id="alice",
            tenant_id=row["tenant_id"],
            role=row["role"],
            auth_token="test-smoke-placeholder",
            request_id=f"rag-smoke-{uuid.uuid4()}",
            config=settings.app_config,
        )
        async with httpx.AsyncClient(
            base_url=settings.nimbusdesk_base_url,
            timeout=settings.nimbusdesk_timeout_seconds,
        ) as client:
            result = await ToolRegistry(
                context,
                client,
                document_repository=DocumentRepository(pool),
            ).execute(
                "search_knowledge", {"query": "Какой максимальный размер файла на Team 1024 МиБ?"}
            )
        provider = trace.get_tracer_provider()
        flushed = provider.force_flush() if hasattr(provider, "force_flush") else True
        if not result.ok or not any(
            item.document_id == "upload_limits" for item in result.data.chunks
        ):
            raise SystemExit(f"Retrieval smoke failed: {result.error or result.data.status}")
        if not flushed:
            raise SystemExit("OpenTelemetry spans did not flush")
        print(
            json.dumps(
                {
                    "status": result.data.status,
                    "sources": result.data.sources,
                    "context_tokens_estimated": result.data.context_tokens_estimated,
                    "trace_flushed": True,
                },
                ensure_ascii=False,
            )
        )
    finally:
        await pool.close()


if __name__ == "__main__":
    asyncio.run(main())
