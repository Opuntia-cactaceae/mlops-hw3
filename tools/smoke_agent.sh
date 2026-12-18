#!/bin/sh
set -eu

if [ "${HW3_LAUNCH_LOCK_HELD:-}" != true ]; then
    exec uv run python -m tools.experiment_lock "$0" "$@"
fi
project_name=$(docker compose config --format json | uv run python -c 'import json,sys; print(json.load(sys.stdin)["name"])')
export JAEGER_URL="${JAEGER_URL:-http://127.0.0.1:${HW3_JAEGER_PORT:-16686}}"
run_token=$(uv run python -c 'import uuid; print(uuid.uuid4().hex[:12])')
export HW3_TRACE_RUN_ID="${HW3_TRACE_RUN_ID:-trace-$run_token}"
domain_name="hw3-${project_name}-${run_token}-domain"
agent_name="hw3-${project_name}-${run_token}-api"
export EVAL_API_CONTAINER="$agent_name"
llm_provider=${LLM_PROVIDER:-mock}
llm_live=${LLM_ALLOW_LIVE:-false}
if [ "$llm_provider" != mock ] && [ "$llm_provider" != groq ]; then
    echo "Only mock and the configured Groq provider are supported here." >&2
    exit 2
fi
if [ "$llm_provider" = groq ] && [ "$llm_live" != true ]; then
    echo "Set LLM_ALLOW_LIVE=true explicitly before starting Groq." >&2
    exit 2
fi
eval_owner=""
if [ "${RUN_AGENT_EVAL:-0}" = 1 ]; then
    eval_owner=${AGENT_RUN_ID:-}
fi
checkpoint_state=$(uv run python -m tools.experiment_lock --guard-reset "$eval_owner")
cleanup() {
    for resource in "$agent_name" "$domain_name"; do
        owner=$(docker inspect --format '{{index .Config.Labels "io.mlops.hw3.run"}}|{{index .Config.Labels "com.docker.compose.project"}}' "$resource" 2>/dev/null || true)
        if [ "$owner" = "$run_token|$project_name" ]; then
            docker stop -t 5 "$resource" >/dev/null 2>&1 || true
            docker rm "$resource" >/dev/null 2>&1 || true
        fi
    done
}
trap cleanup EXIT INT TERM

# Build the actual sources before starting a disposable application image.
docker compose build api nimbusdesk
docker compose --profile test up -d test-db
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

export DATABASE_URL="postgresql+psycopg://mlops:mlops@localhost:${HW3_TEST_DB_PORT:-15433}/mlops_hw3_test"
export TEST_DATABASE_URL="$DATABASE_URL"
export NIMBUSDESK_TOKEN_ALICE="test-token-alice"
export NIMBUSDESK_TOKEN_ANTON="test-token-anton"
export NIMBUSDESK_TOKEN_OLGA="test-token-olga"
export NIMBUSDESK_TOKEN_BORIS="test-token-boris"
export LLM_PROVIDER="$llm_provider"
export LLM_ALLOW_LIVE="$llm_live"
uv run alembic upgrade head
uv run python -m tools.download_embeddings
if [ "${RUN_RELEASE_STEP:-}" = prepare ]; then
    HW3_RESET_OWNER_RUN_ID= uv run python -m tools.reset_eval_state
elif [ -z "${RUN_RELEASE_STEP:-}" ] && [ "$checkpoint_state" != resume ]; then
    uv run python -m tools.seed
fi

test_database_url=postgresql+psycopg://mlops:mlops@test-db:5432/mlops_hw3_test
mock_delay=${MOCK_DELAY_PER_CHUNK:-0}
export MOCK_SCENARIO="${MOCK_SCENARIO:-sequential_tools}"
TRACE_APPROVED_FRAGMENTS="$(uv run python -c 'import json,pathlib; print(json.dumps(json.loads(pathlib.Path("configs/trace_approved_fragments.json").read_text(encoding="utf-8")), ensure_ascii=False, separators=(",", ":")))')"
export TRACE_APPROVED_FRAGMENTS
export OTEL_ENABLED=true
eval_fault_injection=false
if [ "${RUN_AGENT_EVAL:-0}" = 1 ]; then
    eval_fault_injection=$(uv run python -c 'import os; from tools.eval_runner import required_faults; print(str(bool(required_faults(os.getenv("AGENT_DATASET","eval"), os.getenv("AGENT_CASE_IDS","")))).lower())')
fi
if [ -n "${RUN_RELEASE_STEP:-}" ]; then
    eval_fault_injection=true
fi
if [ "${RUN_CANCEL_SMOKE:-0}" = 1 ] && [ -z "${MOCK_DELAY_PER_CHUNK:-}" ]; then
    mock_delay=0.2
fi
export MOCK_DELAY_PER_CHUNK="$mock_delay"
export FAULT_INJECTION_ENABLED="$eval_fault_injection"
export NIMBUSDESK_FAULT_LOST_RESPONSE="$eval_fault_injection"
docker compose run -d --no-deps --name "$domain_name" --publish 127.0.0.1::8081 \
    --label "io.mlops.hw3.run=$run_token" \
    -e "DATABASE_URL=$test_database_url" \
    -e LLM_PROVIDER=mock -e LLM_ALLOW_LIVE=false -e GROQ_API_KEY= -e LLM_API_KEY= -e OPENAI_API_KEY= \
    -e "NIMBUSDESK_TOKEN_ALICE=$NIMBUSDESK_TOKEN_ALICE" \
    -e "NIMBUSDESK_TOKEN_ANTON=$NIMBUSDESK_TOKEN_ANTON" \
    -e "NIMBUSDESK_TOKEN_OLGA=$NIMBUSDESK_TOKEN_OLGA" \
    -e "NIMBUSDESK_TOKEN_BORIS=$NIMBUSDESK_TOKEN_BORIS" \
    -e "FAULT_INJECTION_ENABLED=$eval_fault_injection" \
    -e "NIMBUSDESK_FAULT_LOST_RESPONSE=$eval_fault_injection" nimbusdesk >/dev/null
ready=0
for attempt in $(seq 1 40); do
    if docker exec "$domain_name" python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8081/health', timeout=2)" >/dev/null 2>&1; then
        ready=1
        break
    fi
    sleep 2
done
if [ "$ready" -ne 1 ]; then
    docker logs "$domain_name" >&2 || true
    exit 1
fi

domain_port=$(docker inspect --format '{{(index (index .NetworkSettings.Ports "8081/tcp") 0).HostPort}}' "$domain_name")
export NIMBUSDESK_BASE_URL="http://127.0.0.1:$domain_port"
set -- --no-deps --name "$agent_name" --publish 127.0.0.1::8000 \
    --label "io.mlops.hw3.run=$run_token" \
    -e "DATABASE_URL=$test_database_url" \
    -e NIMBUSDESK_BASE_URL="http://$domain_name:8081" \
    -e OTEL_SERVICE_NAME=agent-smoke -e OTEL_EXPORTER_OTLP_ENDPOINT=http://jaeger:4317 \
    -e "NIMBUSDESK_TOKEN_ALICE=$NIMBUSDESK_TOKEN_ALICE" \
    -e "NIMBUSDESK_TOKEN_ANTON=$NIMBUSDESK_TOKEN_ANTON" \
    -e "NIMBUSDESK_TOKEN_OLGA=$NIMBUSDESK_TOKEN_OLGA" \
    -e "NIMBUSDESK_TOKEN_BORIS=$NIMBUSDESK_TOKEN_BORIS" \
    -e "FAULT_INJECTION_ENABLED=$eval_fault_injection" \
    -e "TRACE_APPROVED_FRAGMENTS=$TRACE_APPROVED_FRAGMENTS" \
    -e "APP_CONFIG=${APP_CONFIG:-baseline}" \
    -e "NIMBUSDESK_FAULT_LOST_RESPONSE=$eval_fault_injection"
if [ "$llm_provider" = mock ]; then
    set -- "$@" -e LLM_PROVIDER=mock -e LLM_ALLOW_LIVE=false \
        -e "MOCK_SCENARIO=${MOCK_SCENARIO:-sequential_tools}" \
        -e "MOCK_DELAY_PER_CHUNK=$mock_delay" -e GROQ_API_KEY= -e LLM_API_KEY= -e OPENAI_API_KEY=
else
    set -- "$@" -e LLM_PROVIDER=groq -e LLM_ALLOW_LIVE=true \
        -e "MOCK_SCENARIO=$MOCK_SCENARIO" -e "MOCK_DELAY_PER_CHUNK=$mock_delay"
fi
docker compose run -d "$@" api >/dev/null
agent_port=$(docker inspect --format '{{(index (index .NetworkSettings.Ports "8000/tcp") 0).HostPort}}' "$agent_name")
export EVAL_BASE_URL="http://127.0.0.1:$agent_port"
export AGENT_SMOKE_URL="$EVAL_BASE_URL"

ready=0
for attempt in $(seq 1 40); do
    if curl -fsS "$EVAL_BASE_URL/health" >/dev/null 2>&1; then
        ready=1
        break
    fi
    sleep 2
done
if [ "$ready" -ne 1 ]; then
    docker logs "$agent_name" >&2 || true
    exit 1
fi

if [ "$llm_provider" = mock ] && [ "${RUN_AGENT_EVAL:-0}" != 1 ] && [ "${RUN_AGENT_LOAD:-0}" != 1 ] \
    && [ "${RUN_CANCEL_SMOKE:-0}" != 1 ] \
    && [ "${RUN_FAULT_TRACE:-0}" != 1 ] && [ "${RUN_NORMAL_TRACE:-0}" != 1 ] \
    && [ -z "${RUN_RELEASE_STEP:-}" ]; then
    NIMBUSDESK_TOKEN_ALICE="$NIMBUSDESK_TOKEN_ALICE" \
    NIMBUSDESK_TOKEN_ANTON="$NIMBUSDESK_TOKEN_ANTON" \
    NIMBUSDESK_TOKEN_OLGA="$NIMBUSDESK_TOKEN_OLGA" \
    NIMBUSDESK_TOKEN_BORIS="$NIMBUSDESK_TOKEN_BORIS" \
        uv run python -m app.cli --identity alice --base-url "$EVAL_BASE_URL" \
            --message "Проверь мой аккаунт и правила загрузки"

    NIMBUSDESK_TOKEN_ALICE="$NIMBUSDESK_TOKEN_ALICE" \
        AGENT_SMOKE_URL="$EVAL_BASE_URL" uv run python -m tools.smoke_agent_client
    uv run pytest tests/integration/test_agent_store.py -q
fi

if [ "${RUN_CANCEL_SMOKE:-0}" = 1 ]; then
    uv run python -m tools.cancel_smoke
fi

if [ "${RUN_FAULT_TRACE:-0}" = 1 ]; then
    uv run python -m tools.normal_trace_smoke --recovery
fi

if [ "${RUN_NORMAL_TRACE:-0}" = 1 ]; then
    uv run python -m tools.normal_trace_smoke
fi

if [ "${RUN_AGENT_EVAL:-0}" = 1 ]; then
    set -- --config "${AGENT_CONFIG:-baseline}" --dataset "${AGENT_DATASET:-eval}" \
        --repeats "${AGENT_REPEATS:-2}" --limit "${AGENT_LIMIT:-0}"
    if [ -n "${AGENT_REPEAT_START:-}" ]; then
        set -- "$@" --repeat-start "$AGENT_REPEAT_START"
    fi
    if [ -n "${AGENT_CASE_IDS:-}" ]; then set -- "$@" --case-ids "$AGENT_CASE_IDS"; fi
    if [ -n "${AGENT_RUN_ID:-}" ]; then set -- "$@" --run-id "$AGENT_RUN_ID"; fi
    EVAL_BASE_URL="$EVAL_BASE_URL" \
        uv run python -m tools.eval_runner "$@"
fi

if [ "${RUN_AGENT_LOAD:-0}" = 1 ]; then
    set -- --config "${AGENT_CONFIG:-baseline}" \
        --concurrency "${AGENT_LOAD_CONCURRENCY:-4}"
    if [ -n "${AGENT_RUN_ID:-}" ]; then set -- "$@" --run-id "$AGENT_RUN_ID"; fi
    EVAL_BASE_URL="$EVAL_BASE_URL" \
        uv run python -m tools.load_runner "$@"
fi

if [ -n "${RUN_RELEASE_STEP:-}" ]; then
    uv run python -m tools.offline_release_demo --step "$RUN_RELEASE_STEP"
fi
