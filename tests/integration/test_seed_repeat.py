import uuid

import psycopg
import pytest

from app.config import get_settings
from app.db.connection import psycopg_url
from tools.seed import _seed


@pytest.mark.integration
@pytest.mark.asyncio
async def test_repeated_seed_preserves_generated_tickets_and_state():
    generated_id = f"T{uuid.uuid4().int % 10**12}"
    with psycopg.connect(psycopg_url(get_settings().database_url)) as connection:
        connection.execute(
            "INSERT INTO nimbus_tickets(ticket_id,owner_user_id,tenant_id,service_id,subject,description,priority,status) "
            "VALUES (%s,'alice','aurora','upload','generated','created after initial seed','P3','closed')",
            (generated_id,),
        )
        connection.execute("UPDATE nimbus_tickets SET status='closed' WHERE ticket_id='T100'")
    await _seed()
    with psycopg.connect(psycopg_url(get_settings().database_url)) as connection:
        generated = connection.execute(
            "SELECT status FROM nimbus_tickets WHERE ticket_id=%s", (generated_id,)
        ).fetchone()
        original = connection.execute(
            "SELECT status FROM nimbus_tickets WHERE ticket_id='T100'"
        ).fetchone()
    assert generated == ("closed",)
    assert original == ("closed",)
