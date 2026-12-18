import asyncio
import json

from app.config import get_settings
from app.db.connection import make_pool
from app.db.repositories.documents import DocumentRepository
from app.rag.indexing import check_index


async def _check() -> dict:
    pool = make_pool(get_settings().database_url)
    try:
        await pool.open(wait=True)
        return await check_index(DocumentRepository(pool))
    finally:
        await pool.close()


def main() -> None:
    result = asyncio.run(_check())
    print(json.dumps(result, ensure_ascii=False))
    if not result["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
