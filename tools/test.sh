#!/bin/sh
set -eu

if [ "${HW3_LAUNCH_LOCK_HELD:-}" != true ]; then
    exec uv run python -m tools.experiment_lock "$0" "$@"
fi

uv run python -m tools.experiment_lock --guard-reset

docker compose --profile test up -d test-db
trap 'docker compose --profile test stop test-db >/dev/null 2>&1 || true' EXIT INT TERM

ready=0
for attempt in $(seq 1 30); do
    if docker compose --profile test exec -T test-db pg_isready -U mlops -d mlops_hw3_test >/dev/null 2>&1; then
        ready=1
        break
    fi
    sleep 2
done
if [ "$ready" -ne 1 ]; then
    echo "test-db did not become ready" >&2
    exit 1
fi

# The disposable test database is rebuilt for each suite so the migrations are
# verified from a clean schema; the project database is untouched.
docker compose --profile test exec -T test-db \
    psql -U mlops -d mlops_hw3_test -v ON_ERROR_STOP=1 \
    -c 'DROP SCHEMA public CASCADE; CREATE SCHEMA public;'

unset HW3_RESET_OWNER_RUN_ID
export LLM_PROVIDER=mock
export LLM_ALLOW_LIVE=false
export LLM_API_KEY=
export GROQ_API_KEY=
export OPENAI_API_KEY=
export DATABASE_URL="postgresql+psycopg://mlops:mlops@localhost:${HW3_TEST_DB_PORT:-15433}/mlops_hw3_test"
export TEST_DATABASE_URL="$DATABASE_URL"
export NIMBUSDESK_TOKEN_ALICE="test-token-alice"
export NIMBUSDESK_TOKEN_ANTON="test-token-anton"
export NIMBUSDESK_TOKEN_OLGA="test-token-olga"
export NIMBUSDESK_TOKEN_BORIS="test-token-boris"
export NIMBUSDESK_FAULT_LOST_RESPONSE=true
export FAULT_INJECTION_ENABLED=true
export OTEL_ENABLED=false

uv run alembic upgrade head
uv run python -m tools.download_embeddings
uv run python -m tools.seed
uv run pytest -m "not live"
