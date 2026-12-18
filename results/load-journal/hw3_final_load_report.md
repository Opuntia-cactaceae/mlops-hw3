# HW-3 final load report

## Scope and identity

The c8 series used candidate / Groq `openai/gpt-oss-20b`, `reasoning_effort=low`, client concurrency 8, RUN_ID `hw3-final-e887c4c8-load-candidate-20261215-c8r1`. It completed 30 measured requests plus one standard warmup. The source fingerprint is `ef3531b5f28e017f68d734cadcf94a84bf85b833e5fce67bd0db3127b55e2c1c`; candidate configuration hash is `481d054b9327a81e0090dc1db5da48053d999e7bfc9e83053503f5ce5bb62b89`. The load runner, application, prompts, configuration, budgets, and quotas were not changed. c1 and c4 were not repeated.

Run command:

```bash
env -u GROQ_API_KEY -u LLM_API_KEY DOCKER_CONTEXT=desktop-linux \
  LLM_PROVIDER=groq LLM_ALLOW_LIVE=true \
  make load CONFIG=candidate CONCURRENCY=8 RUN_ID=hw3-final-e887c4c8-load-candidate-20261215-c8r1
```

The API container was recreated from current Compose configuration. Shell overrides for `GROQ_API_KEY` and `LLM_API_KEY` were cleared for the Compose and load commands. The container key matched the Compose-resolved `.env` key; no secret or key digest was printed or saved. The application uses `AsyncOpenAI` against the Groq-compatible API. The standalone Groq Python package is not a project dependency, so SDK comparison used the OpenAI SDK the application actually uses. Direct HTTP and SDK `models.list()` GET checks both returned HTTP 200. They returned JSON with no HTML or Cloudflare challenge signature. No generation was made by the checks.

An earlier GET returned 403 with a Cloudflare-served JSON response. Follow-up GETs through direct HTTP and the application SDK succeeded. The 403 response’s safe shape showed Cloudflare-specific fields, but the journal retained field names only, not their values. The successful GET checks were followed by the sole load warmup, which succeeded.

## Preflight, ledger, and service state

Before the reset, the experiment guard was clear, required services were running, the database was `mlops_hw3_test`, and there were zero `running` requests. Under the experiment lock, the explicitly authorized SQL reset deleted only the current UTC-day row from `llm_quota_windows`. Before reset that row was 93 requests / 135,008 tokens; the previous-day row (34 / 49,379) was preserved. The SQL transcript and before/after states are in `results/load-journal/hw3-final-e887c4c8-load-candidate-20261215-c8r1-ledger-reset-journal.json`.

After c8, the test ledger records 21 reservations / 28,781 tokens for the current UTC day, leaving 879 requests / 151,219 tokens of the local 900 / 180,000 limits. This is local quota accounting, not Groq account usage. The c4r3 completion was over 55 minutes before the series, so the minute window had elapsed naturally. No artificial pacing was added.

The latest safe Groq headers in c8 Jaeger spans were observed at `2026-12-15T15:45:30.948342Z`: request limit 100, remaining 80, reset `4h48m0s`; token limit 8,000, remaining 6,711, reset `9.667s`. There were no provider HTTP 429s. These are the last response headers observed, not a live account-quota reading.

## Results: fixed 30-request series

E2E is measured from dialog creation through terminal message-stream status; diagnostics are excluded. Client TTFT is measured from the message POST. Warmup is separate from the 30 measured requests.

| Concurrency | Run | Success | E2E p50/p95 (ms) | First nonempty TTFT p50/p95 | TTFT samples | Total / successful throughput (req/s) | Max client / LLM concurrency | Outcomes |
|---:|---|---:|---:|---|---:|---:|---:|---|
| 1 | `hw3-final-e887c4c8-load-candidate-20261215-c1` | 30/30 (100%) | 59,132 / 59,763 | 58,958 / 59,558 ms | 30 | 0.02564 / 0.02564 | 1 / 1 | 30 success |
| 4 | `hw3-final-e887c4c8-load-candidate-20261215-c4r3` | 3/30 (10%) | 60,103 / 90,069 | 79,982 / 89,997 ms | 4 | 0.05998 / 0.00600 | 4 / 2 | 24 local minute-quota failures, 3 timeouts, 3 success |
| 8 | `hw3-final-e887c4c8-load-candidate-20261215-c8r1` | 0/30 (0%) | 59,897 / 90,211 | unavailable | 0 | 0.10010 / 0.00000 | 8 / 2 | 26 local minute-quota failures, 4 timeouts |

The c8 warmup succeeded. All 30 measured requests reached a terminal status; `stop_reason` is null. There were no text deltas in the measured requests, so TTFT is unavailable. The runner reported 19 HTTP attempts in measured requests and 21 including warmup. There were no provider 401/403 or 429 responses in model attempts. Local minute-quota failures and timeouts remain failed requests; none were retried to improve the outcome.

For c4r3, committed TTFT was 79,982/89,165 ms based on 3 samples. c8 had no committed text samples. c8’s higher total throughput reflects rapidly terminal failed requests, not successful serving throughput.

![Latency, throughput, and outcomes by concurrency](hw3_final_load_performance_c1_c4_c8.svg)

## Jaeger usage and cost audit

The strict exporter saved 31 exact c8 traces, all PASS, including warmup; c4r3 also has 31/31 PASS. Raw trace IDs match the 31 c8 request records. The c8 Jaeger audit found 50 `llm.attempt` spans: 20 completed and 30 failed; 21 provider-started spans, including one provider-started timeout with unknown usage. There were 26 `QuotaExceeded` and 4 `TimeoutError` spans. All traced generation parameter sets were identical. Observed cost spans use USD and tariff `groq-model-pages-2026-12-13-v2`.

C8 span token totals across warmup and measured requests: prompt 25,133; completion 744; reasoning 122; cached prompt 2,048. Reasoning tokens are already included in completion and are not added twice. The unknown timeout estimated 2,904 tokens and a conservative unknown-cost increment of **$0.00104544**. Runner metrics show 29/30 measured records with complete cost evidence (96.67%), known measured cost **$0.00386133**, one unknown-cost request, and `estimated_cost_usd=null`. Including the conservative unknown estimate gives **$0.00490677** for measured requests; the warmup cost was **$0.00051528**. Total known-plus-conservative estimate for c8 is **$0.00542205**. Cost per successful request is undefined because c8 had zero successes.

The audit also found one attempt-detail mismatch: request metrics report 21 HTTP attempts across measured requests and warmup, while Jaeger `llm.http_attempts` attributes sum to 20. The mismatch is retained and reported; no raw records or official summaries were edited.

For c4r3, Jaeger independently found one provider-started timeout with unknown usage (2,705 estimated tokens, **$0.00097380** conservative estimate) that is absent from the runner aggregate’s unknown-cost count. The runner’s c4r3 known measured cost remains **$0.00571203**; the Jaeger supplement makes measured known-plus-unknown **$0.00668583**, plus **$0.00056801** warmup = **$0.00725384**. This earlier discrepancy is preserved in the diagnostic audit.

## Cost across all actual load sessions

This includes the three complete comparison series, prior partial c4 and c8 runs, the interrupted c4r2 authorization run, and all six warmups. The c4r2 total uses reconciled server records because the client results file was incomplete. Five provider-started HTTP 401 attempts had no provider usage; their cost is unknown, not zero. The conservative estimate is shown separately. GET-only auth checks made no model calls and cost no model tokens.

| Run | Measured/dispatched + warmup | Known cost | Unknown estimate in records | Jaeger supplement | Known + conservative unknown |
|---|---:|---:|---:|---:|---:|
| c1 | 30 + 1 | $0.01370531 | $0 | $0 | $0.01370531 |
| prior partial c4 | 4 + 1 | $0.00102233 | $0 | $0 | $0.00102233 |
| interrupted c4r2 | 10 + 1 | $0 | $0.00456696 | $0 | $0.00456696 |
| c4r3 | 30 + 1 | $0.00628004 | $0 | $0.00097380 | $0.00725384 |
| prior partial c8 | 8 + 1 | $0.00167632 | $0 | $0 | $0.00167632 |
| new c8r1 | 30 + 1 | $0.00437661 | $0.00104544 | $0 | $0.00542205 |
| **All load sessions** | **112 + 6** | **$0.02706061** | **$0.00561240** | **$0.00097380** | **$0.03364681** |

There are 118 load request records across those sessions. The total includes known usage plus conservative estimates for unknown usage; it is not a statement of provider-billed cost. The cost observations carry USD and tariff `groq-model-pages-2026-12-13-v2`. The per-run reconciliation is in `results/load-journal/hw3_final_load_all_runs_costs.json`.

## Conclusion and limits

Concurrency 1 is the **maximum confirmed successful operating point** among the three complete 30-request series: 30/30 succeeded. At concurrency 4, success was 3/30; at concurrency 8, 0/30. Client concurrency 8 did not raise actual concurrent LLM execution beyond the configured limit of 2. The c4/c8 errors were primarily local minute-quota rejections, with request-deadline timeouts; no external Groq 429 occurred. Thus the higher total request throughput at c8 does not establish a sustainable successful-serving mode.

Post-run state records 31 terminal DB request rows and zero running requests. All 31 c8 trace exports passed. Previous c1/c4/c4r2/c4r3/older-c8 results were left intact. This load report does not make a release decision.

## Artifact map

- Raw c8 records, official summary, and manifest: `results/load/hw3-final-e887c4c8-load-candidate-20261215-c8r1/`.
- Jaeger JSON and export manifest: `results/traces/hw3-final-e887c4c8-load-candidate-20261215-c8r1/`.
- Jaeger usage audit and unknown-attempt CSV: same c8 load directory.
- c8 request/trace index: `results/load-journal/hw3_final_load_c8_trace_index.csv`.
- Per-concurrency metrics: `results/load-journal/hw3_final_load_metrics_by_concurrency.csv`.
- All-run cost reconciliation: `results/load-journal/hw3_final_load_all_runs_costs.json`.
- Preflight, auth-client comparison, ledger-reset, and post-run journals are included in the result archive.
