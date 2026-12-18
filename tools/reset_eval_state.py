"""Reset only mutable scenario data in a dedicated evaluation database."""

import asyncio
import os
from urllib.parse import unquote, urlsplit

from app.config import get_settings
from app.db.connection import make_pool
from app.db.repositories.admin import AdminRepository
from tools.seed import _seed


def validate_database_name(database: str) -> None:
    if not database.endswith("_test"):
        raise RuntimeError("Evaluation state reset is permitted only in a *_test database")


async def _reset_and_seed(database_url: str) -> str:
    database = unquote(urlsplit(database_url).path.rsplit("/", 1)[-1])
    validate_database_name(database)
    pool = make_pool(database_url)
    try:
        await pool.open(wait=True)
        await AdminRepository(pool).reset_mutable_state()
    finally:
        await pool.close()
    await _seed(database_url)
    return database


def reset_mutable_state(database_url: str | None = None) -> str:
    from tools.experiment_lock import experiment_lock, guard_reset

    database_url = database_url or get_settings().database_url
    with experiment_lock(database_url):
        guard_reset(os.getenv("HW3_RESET_OWNER_RUN_ID"))
        return asyncio.run(_reset_and_seed(database_url))


def main() -> None:
    print(f"Reset mutable eval state in {reset_mutable_state()}; quota and corpus tables preserved")


if __name__ == "__main__":
    main()
