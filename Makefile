export TIKTOKEN_CACHE_DIR ?= $(CURDIR)/.cache/tiktoken

.PHONY: up health seed index index-check test eval-retrieval eval load import-semantic down clean lint format logs smoke smoke-retrieval smoke-agent smoke-live cli trace-export fault-trace-smoke normal-trace-smoke compose-check shell-check

up:
	docker compose up --build -d --wait

health:
	python3 tools/health.py

seed:
	uv run python -m tools.download_embeddings
	uv run python -c 'import tiktoken; tiktoken.get_encoding("o200k_base")'
	uv run python -m tools.seed

index: seed

index-check:
	uv run python -m tools.index_check

test:
	tools/test.sh

eval:
	@test -n "$(CONFIG)" || (echo "Usage: make eval CONFIG=baseline|candidate [DATASET=dev|eval|own]"; exit 2)
	RUN_AGENT_EVAL=1 AGENT_CONFIG="$(CONFIG)" AGENT_DATASET="$(or $(DATASET),eval)" AGENT_REPEATS="$(or $(REPEATS),2)" AGENT_REPEAT_START="$(or $(REPEAT_START),1)" AGENT_LIMIT="$(or $(LIMIT),0)" AGENT_CASE_IDS="$(CASE_IDS)" AGENT_RUN_ID="$(RUN_ID)" LLM_PROVIDER="$(or $(LLM_PROVIDER),groq)" LLM_ALLOW_LIVE="$(or $(LLM_ALLOW_LIVE),false)" tools/smoke_agent.sh

eval-retrieval:
	@test -n "$(CONFIG)" || (echo "Usage: make eval-retrieval CONFIG=baseline|candidate"; exit 2)
	uv run python -m tools.eval_retrieval --config "$(CONFIG)"

load:
	@test -n "$(CONFIG)" -a -n "$(CONCURRENCY)" || (echo "Usage: make load CONFIG=baseline|candidate CONCURRENCY=1|4|8"; exit 2)
	RUN_AGENT_LOAD=1 AGENT_CONFIG="$(CONFIG)" AGENT_LOAD_CONCURRENCY="$(CONCURRENCY)" AGENT_RUN_ID="$(RUN_ID)" LLM_PROVIDER="$(or $(LLM_PROVIDER),groq)" LLM_ALLOW_LIVE="$(or $(LLM_ALLOW_LIVE),false)" tools/smoke_agent.sh

import-semantic:
	@test -n "$(INPUT)" -a -n "$(ASSESSMENTS)" -a -n "$(RUN_ID)" || (echo "Usage: make import-semantic INPUT=results/semantic_review_blind_final-<snapshot>.zip ASSESSMENTS=independent_assessments.csv RUN_ID=final-<snapshot>-external"; exit 2)
	uv run python -m tools.run_llm_judge --input "$(INPUT)" --output-dir "results/judge/$(RUN_ID)" --run-id "$(RUN_ID)" --import-external "$(ASSESSMENTS)"

down:
	docker compose --profile test down

clean:
	@echo "This removes only this Compose project's named volumes and local result files."
	docker compose --profile test down --volumes --remove-orphans
	find results -mindepth 1 ! -name .gitkeep -exec rm -rf -- {} +

lint:
	uv run ruff check .

format:
	uv run ruff format .

logs:
	docker compose logs -f --tail=100

smoke:
	python3 tools/smoke.py

smoke-retrieval:
	docker compose exec -T api python -m tools.smoke_retrieval

smoke-agent:
	tools/smoke_agent.sh

cli:
	uv run python -m app.cli

trace-export:
	uv run python -m tools.export_jaeger_traces

fault-trace-smoke:
	RUN_FAULT_TRACE=1 MOCK_SCENARIO=tool_error_recovery tools/smoke_agent.sh

normal-trace-smoke:
	RUN_NORMAL_TRACE=1 MOCK_SCENARIO=tool tools/smoke_agent.sh

compose-check:
	docker compose config -q

shell-check:
	sh -n tools/test.sh
	sh -n tools/smoke_agent.sh
	sh -n tools/demo_offline.sh

smoke-live:
	uv run python -m tools.smoke_live
