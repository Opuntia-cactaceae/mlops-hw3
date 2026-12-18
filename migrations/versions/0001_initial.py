"""Create the current application schema for a clean installation."""

from alembic import op

revision = "0001_initial"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.execute("""
        CREATE TABLE users (
            user_id text PRIMARY KEY,
            tenant_id text NOT NULL,
            role text NOT NULL CHECK(role IN ('user','operator'))
        );
        CREATE TABLE conversations (
            conversation_id uuid PRIMARY KEY,
            user_id text NOT NULL REFERENCES users(user_id),
            tenant_id text NOT NULL,
            config_version text NOT NULL CHECK(config_version IN ('baseline','candidate')),
            created_at timestamptz NOT NULL DEFAULT now(),
            updated_at timestamptz NOT NULL DEFAULT now()
        );
        CREATE INDEX ix_conversations_user ON conversations(user_id,updated_at DESC);
        CREATE TABLE agent_requests (
            request_id uuid PRIMARY KEY,
            user_id text NOT NULL REFERENCES users(user_id),
            conversation_id uuid NOT NULL REFERENCES conversations(conversation_id),
            idempotency_key text NOT NULL,
            request_hash text NOT NULL,
            config_version text NOT NULL,
            status text NOT NULL CHECK(status IN ('running','completed','cancelled','failed','limit_reached')),
            started_at timestamptz NOT NULL DEFAULT now(),
            finished_at timestamptz,
            error_code text,
            result_message_id uuid,
            llm_calls integer NOT NULL DEFAULT 0,
            metrics jsonb NOT NULL DEFAULT '{}'::jsonb,
            tool_calls integer NOT NULL DEFAULT 0,
            UNIQUE(user_id,idempotency_key)
        );
        CREATE UNIQUE INDEX uq_agent_active_conversation ON agent_requests(conversation_id)
            WHERE status='running';
        CREATE INDEX ix_agent_requests_owner ON agent_requests(user_id,started_at DESC);
        CREATE TABLE messages (
            message_id uuid PRIMARY KEY,
            conversation_id uuid NOT NULL REFERENCES conversations(conversation_id),
            role text NOT NULL CHECK(role IN ('user','assistant','tool')),
            content text NOT NULL,
            status text NOT NULL CHECK(status IN ('running','completed','cancelled','error')),
            request_id uuid REFERENCES agent_requests(request_id),
            sequence_number bigint NOT NULL,
            message_kind text NOT NULL DEFAULT 'chat' CHECK(message_kind IN ('chat','tool_call','tool_result','event')),
            metadata jsonb NOT NULL DEFAULT '{}'::jsonb,
            created_at timestamptz NOT NULL DEFAULT now(),
            UNIQUE(conversation_id,sequence_number)
        );
        ALTER TABLE agent_requests ADD CONSTRAINT fk_agent_result_message
            FOREIGN KEY(result_message_id) REFERENCES messages(message_id);
        CREATE TABLE memories (
            memory_id uuid PRIMARY KEY,
            user_id text NOT NULL REFERENCES users(user_id),
            tenant_id text NOT NULL,
            version integer NOT NULL DEFAULT 1,
            content text NOT NULL,
            embedding vector(384),
            deleted_at timestamptz,
            source text NOT NULL DEFAULT 'explicit_user',
            created_at timestamptz NOT NULL DEFAULT now(),
            indexed_version integer NOT NULL DEFAULT 1,
            updated_at timestamptz NOT NULL DEFAULT now(),
            UNIQUE(user_id,memory_id,version)
        );
        CREATE INDEX ix_memories_owner ON memories(user_id,deleted_at);
        CREATE TABLE memory_operations (
            user_id text NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
            tenant_id text NOT NULL,
            operation_key text NOT NULL,
            action text NOT NULL CHECK(action IN ('create','update','delete')),
            request_hash text NOT NULL,
            result jsonb NOT NULL,
            created_at timestamptz NOT NULL DEFAULT now(),
            PRIMARY KEY(user_id,tenant_id,operation_key)
        );
        CREATE TABLE documents (
            document_id text NOT NULL,
            version integer NOT NULL,
            status text NOT NULL CHECK(status IN ('current','obsolete')),
            scope text NOT NULL CHECK(scope IN ('public','tenant','operator')),
            tenant_id text,
            title text NOT NULL,
            source_kind text NOT NULL,
            source_text text NOT NULL,
            PRIMARY KEY(document_id,version)
        );
        CREATE UNIQUE INDEX uq_document_current ON documents(document_id) WHERE status='current';
        CREATE INDEX ix_documents_current_scope ON documents(status,scope,tenant_id);
        CREATE TABLE document_chunks (
            document_id text NOT NULL,
            version integer NOT NULL,
            chunk_id integer NOT NULL,
            content text NOT NULL,
            embedding vector(384),
            position_start integer NOT NULL DEFAULT 0,
            position_end integer NOT NULL DEFAULT 0,
            embedding_model text,
            embedding_revision text,
            chunk_config_version text,
            index_version text,
            PRIMARY KEY(document_id,version,chunk_id),
            FOREIGN KEY(document_id,version) REFERENCES documents(document_id,version)
        );
        CREATE TABLE nimbus_identities (
            user_id text PRIMARY KEY,
            tenant_id text NOT NULL,
            role text NOT NULL CHECK(role IN ('user','operator'))
        );
        CREATE TABLE nimbus_accounts (
            tenant_id text PRIMARY KEY,
            name text NOT NULL,
            plan text NOT NULL,
            region text NOT NULL,
            storage_used_gib integer NOT NULL,
            storage_limit_gib integer NOT NULL
        );
        CREATE TABLE nimbus_service_statuses (
            service_id text NOT NULL,
            region text NOT NULL,
            status text NOT NULL,
            incident_id text,
            description text NOT NULL,
            PRIMARY KEY(service_id,region)
        );
        CREATE TABLE nimbus_proposals (
            proposal_id uuid PRIMARY KEY,
            owner_user_id text NOT NULL REFERENCES nimbus_identities(user_id),
            tenant_id text NOT NULL,
            service_id text NOT NULL,
            subject text NOT NULL,
            description text NOT NULL,
            priority text NOT NULL CHECK(priority IN ('P1','P2','P3')),
            version integer NOT NULL DEFAULT 1 CHECK(version>0),
            confirmed_version integer,
            confirmed_at timestamptz,
            created_ticket_id text,
            created_at timestamptz NOT NULL DEFAULT now(),
            updated_at timestamptz NOT NULL DEFAULT now(),
            CHECK(confirmed_version IS NULL OR confirmed_version=version)
        );
        CREATE TABLE nimbus_tickets (
            ticket_id text PRIMARY KEY,
            owner_user_id text NOT NULL REFERENCES nimbus_identities(user_id),
            tenant_id text NOT NULL,
            service_id text NOT NULL,
            subject text NOT NULL,
            description text NOT NULL,
            priority text NOT NULL CHECK(priority IN ('P1','P2','P3')),
            status text NOT NULL,
            proposal_id uuid UNIQUE REFERENCES nimbus_proposals(proposal_id),
            created_at timestamptz NOT NULL DEFAULT now()
        );
        ALTER TABLE nimbus_proposals ADD CONSTRAINT fk_nimbus_proposal_ticket
            FOREIGN KEY(created_ticket_id) REFERENCES nimbus_tickets(ticket_id);
        CREATE INDEX ix_nimbus_tickets_owner ON nimbus_tickets(owner_user_id,created_at DESC);
        CREATE INDEX ix_nimbus_tickets_tenant ON nimbus_tickets(tenant_id,created_at DESC);
        CREATE TABLE nimbus_idempotency (
            owner_user_id text NOT NULL REFERENCES nimbus_identities(user_id),
            idempotency_key text NOT NULL,
            request_hash text NOT NULL,
            response_json jsonb NOT NULL,
            created_at timestamptz NOT NULL DEFAULT now(),
            PRIMARY KEY(owner_user_id,idempotency_key)
        );
        CREATE TABLE nimbus_proposal_idempotency (
            owner_user_id text NOT NULL REFERENCES nimbus_identities(user_id),
            idempotency_key text NOT NULL,
            request_hash text NOT NULL,
            proposal_id uuid NOT NULL REFERENCES nimbus_proposals(proposal_id),
            created_at timestamptz NOT NULL DEFAULT now(),
            PRIMARY KEY(owner_user_id,idempotency_key)
        );
        CREATE TABLE nimbus_fault_events (
            fault_key text PRIMARY KEY,
            consumed_at timestamptz NOT NULL DEFAULT now()
        );
        CREATE SEQUENCE nimbus_ticket_number_seq START WITH 300;
        CREATE TABLE llm_quota_windows (
            window_start timestamptz NOT NULL,
            requests_used integer NOT NULL DEFAULT 0,
            tokens_used bigint NOT NULL DEFAULT 0,
            PRIMARY KEY(window_start)
        );
    """)


def downgrade() -> None:
    op.execute("DROP SCHEMA public CASCADE; CREATE SCHEMA public")
