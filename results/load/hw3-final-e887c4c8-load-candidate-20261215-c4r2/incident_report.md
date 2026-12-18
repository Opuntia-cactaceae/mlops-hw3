# Interrupted c4 load run — hw3-final-e887c4c8-load-candidate-20261215-c4r2

Status: **BLOCKED / INCOMPLETE**. The requested 30 measured requests did not finish.

## Run identity and integrity

- Candidate / Groq / `openai/gpt-oss-20b`, `reasoning_effort=low`.
- Configured client concurrency: 4; 30 measured requests plus 1 standard warmup were requested.
- Full source tree fingerprint before the runner-only change: `e887c4c8cd34bba5a580b13342d3570c1ae5c3c558de5e6ed4e739df1ee01b64`.
- Full source tree fingerprint used by this run: `af8f7cc1b38ceac0d29a188993be33990cbaafe2a549b302f0c90fe94b611f4c`. The difference is from the authorized change in `tools/load_runner.py`; application files were not changed in this turn.
- RUN_ID: `hw3-final-e887c4c8-load-candidate-20261215-c4r2`.

## Stop reason

The warmup and first four measured requests returned provider HTTP 401. Compose resolved the current `GROQ_API_KEY` value equal to the value in `.env` (boolean comparison only; no secret was printed or saved), but Groq rejected the credential. Further calls were stopped. Current provider quota cannot be read from the 401 responses. The last pre-run successful response header, at 2026-12-15 00:17 UTC, reported 29 remaining requests; this is stale, not a current quota reading.

## Reconciled attempts

- Server-side records: 11 total, including warmup; 10 measured requests had been dispatched.
- Measured terminal states: {'failed': 6, 'cancelled': 4}.
- Provider HTTP attempts: 5, all HTTP 401; there was no usage payload and no rate-limit header.
- Two additional measured requests failed locally with `QuotaExceeded` before any provider HTTP attempt.
- Four later dispatched requests were cancelled when this operator-stopped run was shut down.
- The runner wrote client SSE records for 2 measured requests. The other dispatched outcomes are preserved from the test DB in `server_attempts.jsonl`; their SSE event sequences are not reconstructed.
- The configured run has no complete latency distribution; p50/p95 are not reported.

## Cost and usage

- Known provider usage: 0 of 5 HTTP attempts; usage coverage 0%.
- Provider prompt/completion/reasoning tokens are unknown. The local diagnostic estimate across failed provider attempts is 12,686 tokens; this is not provider-reported usage.
- Known cost: $0 USD.
- Conservative unknown-usage cost estimate: $0.00456696 USD, using `groq-model-pages-2026-12-13-v2`. It is an estimate, not observed billing.
- Local test quota ledger after interruption: `[{"window_start": "2026-12-15 00:00:00+00", "requests_used": 61, "tokens_used": 91015}, {"window_start": "2026-12-14 00:00:00+00", "requests_used": 34, "tokens_used": 49379}]`. No ledger reset was performed. Before the run the current-day ledger was 56 requests / 78,329 tokens (remaining 844 requests / 101,671 tokens); after it was 61 / 91,015 (remaining 839 / 88,985). The run reserved 5 requests and 12,686 estimated tokens locally.

## Trace evidence

The standard Jaeger exporter found and exported 11 exact traces (warmup plus ten dispatched measured requests). Export statuses and IDs are in `results/traces/hw3-final-e887c4c8-load-candidate-20261215-c4r2/manifest.json`; each trace export passed the exporter's generic trace checks. No trace was substituted.

## Runner change and targeted validation

Only the stop set in `tools/load_runner.py` changed: `local_minute_quota_wait_exhausted` no longer stops dispatch; provider HTTP 429 and local daily quota statuses still stop new dispatch. Targeted unit tests passed: 2 tests (`test_load_quota_stop_waits_for_active_requests_without_refilling` and `test_load_report_separates_local_daily_minute_and_provider_429`). A direct assertion also confirmed that the minute status is excluded while daily quota and provider 429 remain stop statuses.

The DB recovery shows local `QuotaExceeded` results for indices 4 and 5, followed by actual dispatch and server records for indices 6–9. This demonstrates that local quota failures did not stop the load scheduler. The DB did not retain the quota scope for indices 4–5, so this specific run does not independently establish whether each was minute or concurrency scope; the focused mapping check establishes the runner treatment of `local_minute_quota_wait_exhausted`.

No full regression was run for this runner-only one-line change.

## Continue

Do not resume this run ID: the load runner does not resume load sessions. After the user confirms Groq accepts the key, start a fresh c4 run with a new RUN_ID. Keep this incomplete run and its database/trace evidence intact.

Report created: 2026-12-15T01:09:43.137436+00:00.
