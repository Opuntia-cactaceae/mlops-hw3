# Targeted load runner validation

Command:

```bash
LLM_PROVIDER=mock LLM_ALLOW_LIVE=false uv run pytest -q \
  tests/unit/test_experiment_contracts.py::test_load_quota_stop_waits_for_active_requests_without_refilling \
  tests/unit/test_metrics.py::test_load_report_separates_local_daily_minute_and_provider_429
```

Result: 2 passed.

Direct invariant check: `local_minute_quota_wait_exhausted` is not in `QUOTA_STOP_STATUSES`; `local_daily_quota_exhausted` and `provider_429` remain in the stop set.
