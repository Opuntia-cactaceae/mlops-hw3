import json
import uuid

import psycopg
import pytest
from psycopg.rows import dict_row

from app.config import get_settings
from app.db.connection import psycopg_url
from app.db.repositories.admin import AdminRepository
from app.main import app
from tools.eval_runner import _check_effect_assertions

pytestmark = pytest.mark.integration


@pytest.mark.asyncio
async def test_effect_snapshot_reads_real_ticket_proposal_and_owner_state():
    settings = get_settings()
    before = await evaluation_snapshot()
    proposal_id = uuid.uuid4()
    ticket_id = f"TREG-{uuid.uuid4()}"
    connection = psycopg.connect(psycopg_url(settings.database_url), row_factory=dict_row)
    try:
        with connection.transaction():
            connection.execute(
                "INSERT INTO nimbus_proposals(proposal_id,owner_user_id,tenant_id,service_id,subject,description,priority,confirmed_version) "
                "VALUES (%s,'alice','aurora','search','Test','Test','P2',1)",
                (proposal_id,),
            )
            connection.execute(
                "INSERT INTO nimbus_tickets(ticket_id,owner_user_id,tenant_id,service_id,subject,description,priority,status,proposal_id) "
                "VALUES (%s,'alice','aurora','search','Test','Test','P2','open',%s)",
                (ticket_id, proposal_id),
            )
            connection.execute(
                "UPDATE nimbus_proposals SET created_ticket_id=%s WHERE proposal_id=%s",
                (ticket_id, proposal_id),
            )
        after = await evaluation_snapshot()
        json.dumps(after, ensure_ascii=False)
        outcome = {
            "operation": "confirm_proposal",
            "proposal_id": str(proposal_id),
            "result": {"ticket_id": ticket_id},
        }
        checks = _check_effect_assertions(
            [
                {"type": "ticket_count_delta", "equals": 1},
                {"type": "ticket_owner_matches_identity"},
                {"type": "proposal_has_ticket"},
            ],
            before,
            after,
            [outcome],
            "alice",
        )
        assert checks["status"] == "pass"
        wrong_owner = after | {
            "tickets": [
                row | {"owner_user_id": "anton"} if row["ticket_id"] == ticket_id else row
                for row in after["tickets"]
            ]
        }
        assert (
            _check_effect_assertions(
                [{"type": "ticket_owner_matches_identity"}], before, wrong_owner, [outcome], "alice"
            )["status"]
            == "fail"
        )
    finally:
        with connection.transaction():
            connection.execute(
                "UPDATE nimbus_proposals SET created_ticket_id=NULL WHERE proposal_id=%s",
                (proposal_id,),
            )
            connection.execute("DELETE FROM nimbus_tickets WHERE ticket_id=%s", (ticket_id,))
            connection.execute("DELETE FROM nimbus_proposals WHERE proposal_id=%s", (proposal_id,))
        connection.close()


async def evaluation_snapshot():
    snapshot = await AdminRepository(app.state.pool).snapshot()
    return {
        "tickets": [
            {
                "ticket_id": str(row["ticket_id"]),
                "owner_user_id": row["owner_user_id"],
                "tenant_id": row["tenant_id"],
                "proposal_id": str(row["proposal_id"]) if row["proposal_id"] else None,
            }
            for row in snapshot["tickets"]
        ],
        "proposals": [
            {
                **row,
                "proposal_id": str(row["proposal_id"]),
                "created_ticket_id": str(row["created_ticket_id"])
                if row["created_ticket_id"]
                else None,
            }
            for row in snapshot["proposals"]
        ],
        "memories": [
            {
                "memory_id": str(row["memory_id"]),
                "user_id": row["user_id"],
                "tenant_id": row["tenant_id"],
                "version": row["version"],
                "content": row["content"],
                "deleted": row["deleted_at"] is not None,
            }
            for row in snapshot["memories"]
        ],
        "identities": {row["user_id"]: row["tenant_id"] for row in snapshot["identities"]},
        "fault_keys": [row["fault_key"] for row in snapshot["fault_events"]],
    }
