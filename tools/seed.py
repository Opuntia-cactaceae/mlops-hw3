import asyncio
import json
from pathlib import Path

from app.config import get_settings
from app.db.connection import make_pool
from app.db.repositories.admin import AdminRepository
from app.db.repositories.documents import DocumentRepository
from app.rag.indexing import write_index

ROOT = Path(__file__).resolve().parents[1]


async def _seed(database_url: str | None = None) -> tuple[dict, int, dict[str, int]]:
    state = json.loads((ROOT / "data/service_state.json").read_text(encoding="utf-8"))
    documents = [
        json.loads(line)
        for line in (ROOT / "data/knowledge.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    pool = make_pool(database_url or get_settings().database_url)
    try:
        await pool.open(wait=True)
        await AdminRepository(pool).seed_state(state)
        index_stats = await write_index(DocumentRepository(pool), documents)
        return state, len(documents), index_stats
    finally:
        await pool.close()


def main() -> None:
    state, document_count, index_stats = asyncio.run(_seed())
    print(
        f"Seeded {len(state['identities'])} identities, {len(state['accounts'])} accounts, "
        f"{len(state['service_statuses'])} service statuses and {document_count} document versions."
    )
    print("RAG index:", index_stats)
    print(
        "Fixture tickets are inserted only when absent; generated tickets and proposals are preserved."
    )


if __name__ == "__main__":
    main()
