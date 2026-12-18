#!/bin/sh
# Three existing release-demo phases use the disposable test DB of the selected Compose project.
set -eu
cd "$(dirname "$0")/.."
export LLM_PROVIDER=mock LLM_ALLOW_LIVE=false
export GROQ_API_KEY= LLM_API_KEY= OPENAI_API_KEY=
unset RUN_AGENT_EVAL RUN_AGENT_LOAD RUN_CANCEL_SMOKE RUN_FAULT_TRACE RUN_NORMAL_TRACE
export HW3_RELEASE_DEMO_RUN_ID="${HW3_RELEASE_DEMO_RUN_ID:-demo-$(date -u +%Y%m%dT%H%M%SZ)}"
export HW3_TRACE_RUN_ID="${HW3_TRACE_RUN_ID:-$HW3_RELEASE_DEMO_RUN_ID}"
export MOCK_SCENARIO=tool_sequence
printf 'Offline demo: %s (mock)\n' "$HW3_RELEASE_DEMO_RUN_ID"
RUN_RELEASE_STEP=prepare APP_CONFIG=baseline tools/smoke_agent.sh
RUN_RELEASE_STEP=candidate APP_CONFIG=candidate tools/smoke_agent.sh
RUN_RELEASE_STEP=rollback APP_CONFIG=baseline tools/smoke_agent.sh
printf 'Evidence: results/offline-release-demo-%s/state.json\n' "$HW3_RELEASE_DEMO_RUN_ID"
