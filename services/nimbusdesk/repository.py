"""NimbusDesk storage. HTTP/auth/fault responses remain in the service.

Checked against the original NimbusDesk main.py and SQL inventory N01–N25.
The service passes validated fields and authenticated principal.
"""

import hashlib
import json
import uuid

from psycopg.types.json import Jsonb

from app.db.connection import one, transaction
from app.db.contracts import IdempotencyConflict


class ProposalConflict(Exception):
    """Missing, stale or already used proposal. Map to existing HTTP contract."""


class ProposalMissing(Exception):
    pass


class AgentRequestInactive(Exception):
    pass


class ConfirmationRequired(Exception):
    pass


_TICKET = "ticket_id,owner_user_id AS user_id,tenant_id,service_id,subject,description,priority,status,created_at"


class NimbusRepository:
    def __init__(self, pool):
        self.pool = pool

    async def health(self):
        async with transaction(self.pool) as db:
            await db.execute("SELECT 1")
        return True

    async def get_principal(self, user_id):
        async with transaction(self.pool) as db:
            return await one(
                db,
                "SELECT user_id,tenant_id,role FROM nimbus_identities WHERE user_id=%s",
                (user_id,),
            )

    async def get_account(self, tenant_id):
        async with transaction(self.pool) as db:
            return await one(
                db,
                "SELECT tenant_id,name,plan,region,storage_used_gib,storage_limit_gib FROM nimbus_accounts WHERE tenant_id=%s",
                (tenant_id,),
            )

    async def get_service_status(self, tenant_id, service_id):
        async with transaction(self.pool) as db:
            return await one(
                db,
                """SELECT s.service_id,s.region,s.status,s.incident_id,s.description FROM nimbus_service_statuses s
                JOIN nimbus_accounts a USING(region) WHERE s.service_id=%s AND a.tenant_id=%s""",
                (service_id, tenant_id),
            )

    async def get_ticket(self, ticket_id, user_id, tenant_id, role):
        # role must come from server authentication, never from model arguments.
        async with transaction(self.pool) as db:
            if role == "operator":
                return await one(
                    db,
                    f"SELECT {_TICKET},proposal_id FROM nimbus_tickets WHERE ticket_id=%s AND tenant_id=%s",
                    (ticket_id, tenant_id),
                )
            return await one(
                db,
                f"SELECT {_TICKET},proposal_id FROM nimbus_tickets WHERE ticket_id=%s AND owner_user_id=%s AND tenant_id=%s",
                (ticket_id, user_id, tenant_id),
            )

    @staticmethod
    async def _fence(db, request_id, user_id, tenant_id):
        """Fence agent-originated proposal writes against a terminal request.

        Lock order matches ConversationRepository: conversation then request.
        None is only for an authenticated standalone API operation, not a way
        for the model to bypass an agent-originated request fence.
        """
        if request_id is None:
            return
        try:
            request_id = uuid.UUID(str(request_id))
        except (ValueError, TypeError) as error:
            raise AgentRequestInactive from error
        request = await one(
            db,
            "SELECT conversation_id FROM agent_requests WHERE request_id=%s AND user_id=%s",
            (request_id, user_id),
        )
        if request is None:
            raise AgentRequestInactive
        owned = await one(
            db,
            "SELECT conversation_id FROM conversations WHERE conversation_id=%s AND user_id=%s AND tenant_id=%s FOR UPDATE",
            (request["conversation_id"], user_id, tenant_id),
        )
        if owned is None:
            raise AgentRequestInactive
        active = await one(
            db,
            """SELECT request_id FROM agent_requests WHERE request_id=%s AND user_id=%s AND conversation_id=%s
            AND status='running' FOR UPDATE""",
            (request_id, user_id, request["conversation_id"]),
        )
        if active is None:
            raise AgentRequestInactive

    async def create_proposal(
        self,
        user_id,
        tenant_id,
        *,
        service_id,
        subject,
        description,
        priority,
        idempotency_key,
        request_hash,
        agent_request_id=None,
    ):
        if not idempotency_key or not 8 <= len(idempotency_key) <= 128:
            raise ValueError("A valid Idempotency-Key header is required")
        async with transaction(self.pool) as db:
            await self._fence(db, agent_request_id, user_id, tenant_id)
            await db.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended(%s,0))",
                (f"proposal:{user_id}:{idempotency_key}",),
            )
            prior = await one(
                db,
                """SELECT p.*,i.request_hash FROM nimbus_proposal_idempotency i JOIN nimbus_proposals p USING(proposal_id)
                WHERE i.owner_user_id=%s AND i.idempotency_key=%s FOR UPDATE""",
                (user_id, idempotency_key),
            )
            if prior:
                if prior["request_hash"] != request_hash or prior["tenant_id"] != tenant_id:
                    raise IdempotencyConflict
                # Internal hash is not part of the proposal's public schema.
                prior.pop("request_hash")
                return prior
            row = await one(
                db,
                """INSERT INTO nimbus_proposals(proposal_id,owner_user_id,tenant_id,service_id,subject,description,priority)
                VALUES(%s,%s,%s,%s,%s,%s,%s) RETURNING *""",
                (uuid.uuid4(), user_id, tenant_id, service_id, subject, description, priority),
            )
            await db.execute(
                "INSERT INTO nimbus_proposal_idempotency(owner_user_id,idempotency_key,request_hash,proposal_id) VALUES(%s,%s,%s,%s)",
                (user_id, idempotency_key, request_hash, row["proposal_id"]),
            )
            return row

    async def update_proposal(
        self,
        proposal_id,
        user_id,
        tenant_id,
        version,
        *,
        service_id,
        subject,
        description,
        priority,
        agent_request_id=None,
    ):
        async with transaction(self.pool) as db:
            await self._fence(db, agent_request_id, user_id, tenant_id)
            row = await one(
                db,
                """UPDATE nimbus_proposals SET service_id=%s,subject=%s,description=%s,priority=%s,
                version=version+1,confirmed_version=NULL,confirmed_at=NULL,updated_at=now()
                WHERE proposal_id=%s AND owner_user_id=%s AND tenant_id=%s AND version=%s AND created_ticket_id IS NULL RETURNING *""",
                (
                    service_id,
                    subject,
                    description,
                    priority,
                    proposal_id,
                    user_id,
                    tenant_id,
                    version,
                ),
            )
            if row is None:
                raise ProposalConflict
            return row

    async def confirm_proposal(self, proposal_id, user_id, tenant_id, version):
        # Only the dedicated authenticated confirmation endpoint may invoke this.
        async with transaction(self.pool) as db:
            row = await one(
                db,
                """UPDATE nimbus_proposals SET confirmed_version=version,confirmed_at=now(),updated_at=now()
                WHERE proposal_id=%s AND owner_user_id=%s AND tenant_id=%s AND version=%s AND created_ticket_id IS NULL
                RETURNING proposal_id,version,confirmed_version,confirmed_at""",
                (proposal_id, user_id, tenant_id, version),
            )
            if row is None:
                raise ProposalConflict
            return row

    async def get_proposal(self, proposal_id, user_id, tenant_id):
        async with transaction(self.pool) as db:
            return await one(
                db,
                """SELECT proposal_id,owner_user_id,tenant_id,service_id,subject,description,priority,version,
                (confirmed_version=version) AS confirmed,created_ticket_id,created_at,updated_at FROM nimbus_proposals
                WHERE proposal_id=%s AND owner_user_id=%s AND tenant_id=%s""",
                (proposal_id, user_id, tenant_id),
            )

    @staticmethod
    def _ticket_hash(proposal):
        # Preserve the exact legacy hash, calculated from the locked proposal.
        canonical = json.dumps(
            {
                "proposal_id": str(proposal["proposal_id"]),
                **{
                    key: proposal[key]
                    for key in ("version", "service_id", "subject", "description", "priority")
                },
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode()).hexdigest()

    async def create_ticket(self, proposal_id, user_id, tenant_id, *, idempotency_key):
        """Return (ticket JSON, replayed). No separate read or client version/hash.

        The proposal, confirmation, hash, ticket and idempotency result are
        handled in one transaction. Fault injection is strictly post-commit.
        """
        if not idempotency_key or not 8 <= len(idempotency_key) <= 128:
            raise ValueError("A valid Idempotency-Key header is required")
        async with transaction(self.pool) as db:
            proposal = await one(
                db,
                "SELECT * FROM nimbus_proposals WHERE proposal_id=%s AND owner_user_id=%s AND tenant_id=%s FOR UPDATE",
                (proposal_id, user_id, tenant_id),
            )
            if not proposal:
                raise ProposalMissing
            if proposal["confirmed_version"] != proposal["version"]:
                raise ConfirmationRequired
            request_hash = self._ticket_hash(proposal)
            claimed = await one(
                db,
                """INSERT INTO nimbus_idempotency(owner_user_id,idempotency_key,request_hash,response_json)
                VALUES(%s,%s,%s,'{}'::jsonb) ON CONFLICT DO NOTHING RETURNING owner_user_id""",
                (user_id, idempotency_key, request_hash),
            )
            if claimed is None:
                prior = await one(
                    db,
                    "SELECT request_hash,response_json FROM nimbus_idempotency WHERE owner_user_id=%s AND idempotency_key=%s FOR UPDATE",
                    (user_id, idempotency_key),
                )
                if not prior or prior["request_hash"] != request_hash:
                    raise IdempotencyConflict
                result = prior["response_json"]
                if isinstance(result, str):
                    result = json.loads(result)
                if result.get("tenant_id") != tenant_id or result.get("user_id") != user_id:
                    raise IdempotencyConflict
                return result, True
            if proposal["created_ticket_id"]:
                row = await one(
                    db,
                    f"SELECT {_TICKET} FROM nimbus_tickets WHERE ticket_id=%s AND owner_user_id=%s AND tenant_id=%s",
                    (proposal["created_ticket_id"], user_id, tenant_id),
                )
                if row is None:
                    raise RuntimeError("Missing ticket referenced by proposal")
            else:
                seq = await one(db, "SELECT nextval('nimbus_ticket_number_seq') AS number")
                row = await one(
                    db,
                    f"""INSERT INTO nimbus_tickets(ticket_id,owner_user_id,tenant_id,service_id,subject,description,priority,status,proposal_id)
                    VALUES(%s,%s,%s,%s,%s,%s,%s,'open',%s) ON CONFLICT(proposal_id) DO UPDATE SET proposal_id=EXCLUDED.proposal_id RETURNING {_TICKET}""",
                    (
                        f"T{seq['number']}",
                        user_id,
                        tenant_id,
                        proposal["service_id"],
                        proposal["subject"],
                        proposal["description"],
                        proposal["priority"],
                        proposal["proposal_id"],
                    ),
                )
                await db.execute(
                    "UPDATE nimbus_proposals SET created_ticket_id=%s WHERE proposal_id=%s",
                    (row["ticket_id"], proposal["proposal_id"]),
                )
            response = dict(row)
            response["proposal_id"] = str(proposal["proposal_id"])
            if response.get("created_at"):
                response["created_at"] = response["created_at"].isoformat()
            await db.execute(
                "UPDATE nimbus_idempotency SET response_json=%s WHERE owner_user_id=%s AND idempotency_key=%s",
                (Jsonb(response), user_id, idempotency_key),
            )
            # New key for an already-created proposal is still a fresh key,
            # matching the original 201 / replayed=False contract.
            return response, False

    async def consume_fault(self, fault_key):
        """Call only AFTER create_ticket has committed. Never raise fault inside ticket tx."""
        async with transaction(self.pool) as db:
            row = await one(
                db,
                "INSERT INTO nimbus_fault_events(fault_key) VALUES(%s) ON CONFLICT DO NOTHING RETURNING fault_key",
                (fault_key,),
            )
        return row is not None
