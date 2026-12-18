"""Run a bounded fixed-mixture HTTP load against an isolated agent API."""

import argparse
import concurrent.futures
import json
import math
import os
import queue
import re
import statistics
import threading
import time
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from uuid import uuid4

import httpx

from app.config import get_settings
from app.llm.profiles import load_model_profile
from app.metrics import PRICES, money_amount, no_provider_cost, percentile
from app.sse import StreamProtocolError, StreamState
from tools.eval_runner import TOKEN_FIELDS, _versions, _write_json_atomic
from tools.experiment_lock import reset_experimental_state
from tools.stream_metrics import observe_stream, rounded_ms

ROOT = Path(__file__).resolve().parents[1]
MIXTURE = (
    ("alice", "Объясни лимит загрузки файла по документации."),
    ("anton", "Проверь актуальное состояние моего аккаунта."),
    ("olga", "Какие сведения есть о корзине и истории файлов?"),
)


QUOTA_STOP_STATUSES = {
    "provider_429",
    "http_429",
    "local_daily_quota_exhausted",
    "local_quota_exhausted",
}
PROVIDER_AUTH_STOP_STATUS = "provider_auth_401"


def quota_failure_status(code: str | None, scope: str | None = None) -> str:
    if code == "provider_rate_limited":
        return "provider_429"
    if code != "quota_exhausted":
        return "agent_error"
    if scope == "day":
        return "local_daily_quota_exhausted"
    if scope in {"minute", "concurrency"}:
        return "local_minute_quota_wait_exhausted"
    return "local_quota_exhausted"


def _runner_stop_status(record: dict) -> str | None:
    metrics = record.get("request_metrics") or {}
    attempts = metrics.get("provider_attempts") or []
    if any(attempt.get("http_status") == 401 for attempt in attempts):
        return PROVIDER_AUTH_STOP_STATUS
    status = record.get("status")
    return status if status in QUOTA_STOP_STATUSES else None


def _measurements(rows: list[dict], field: str) -> list[float]:
    values = []
    for row in rows:
        value = row.get(field)
        if value is None or isinstance(value, bool):
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number):
            values.append(number)
    return values


def load_latency_metrics(rows: list[dict], elapsed_seconds: float) -> dict:
    measured = [row for row in rows if not row.get("warmup")]
    fields = {
        "request": "duration_ms",
        "ttft": "ttft_content_ms",
        "client_ttft_first_nonempty": "client_ttft_first_nonempty_delta_ms",
        "client_ttft_committed": "client_ttft_committed_ms",
        "message_http_duration": "message_http_duration_ms",
        "dialog_creation_duration": "dialog_creation_duration_ms",
        "quota_wait": "quota_wait_ms",
    }
    result = {}
    for prefix, field in fields.items():
        values = _measurements(measured, field)
        for suffix, quantile in (("p50_ms", 0.50), ("p95_ms", 0.95)):
            result[f"{prefix}_{suffix}"] = percentile(values, quantile)
    result["throughput_rps"] = len(measured) / max(0.001, elapsed_seconds)
    return result


class ConcurrencyTracker:
    def __init__(self):
        self.lock = threading.Lock()
        self.active = 0
        self.maximum = 0

    def enter(self) -> int:
        with self.lock:
            self.active += 1
            self.maximum = max(self.maximum, self.active)
            return self.active

    def leave(self) -> None:
        with self.lock:
            self.active -= 1


def _identity_client(base_url: str, user: str) -> httpx.Client:
    token = getattr(get_settings(), TOKEN_FIELDS[user])
    if token is None:
        raise RuntimeError(f"No configured token for {user}")
    return httpx.Client(
        base_url=base_url,
        headers={"Authorization": f"Bearer {token.get_secret_value()}"},
        timeout=httpx.Timeout(100, connect=5),
    )


def _collect_diagnostics(client, record, dialog_id, key):
    started = time.perf_counter()
    try:
        response = client.get(f"/v1/dialogs/{dialog_id}/requests", params={"key": key})
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, dict):
            raise ValueError("Invalid persisted request object")
        record["persisted_request_status"] = data.get("status")
        record["persisted_request_id"] = data.get("request_id")
        metrics = data.get("metrics")
        if isinstance(metrics, dict) and metrics:
            record["request_metrics"] = metrics
            record["provider_http_attempts"] = metrics.get("http_attempts")
            record["quota_wait_ms"] = metrics.get("quota_wait_ms")
    except (httpx.HTTPError, ValueError) as error:
        record["metrics_retrieval_error"] = type(error).__name__
    finally:
        record["diagnostics_duration_ms"] = round((time.perf_counter() - started) * 1000, 2)


def _one(
    base_url: str,
    run_id: str,
    index: int,
    config: str,
    tracker: ConcurrencyTracker | None = None,
    on_user_e2e_complete=None,
) -> dict:
    user, text = MIXTURE[index % len(MIXTURE)]
    started = time.perf_counter()
    wall_started = datetime.now(UTC)
    client_concurrency = tracker.enter() if tracker else 1
    user_slot_released = False
    key = f"load-{run_id}-{index}"
    record = {
        "index": index,
        "identity": user,
        "started_at": wall_started.isoformat(),
        "client_active_requests_at_start": client_concurrency,
    }
    message_started = None

    def mark_message_complete():
        if message_started is not None and "message_http_duration_ms" not in record:
            record["message_http_duration_ms"] = round(
                (time.perf_counter() - message_started) * 1000, 2
            )

    def mark_user_e2e_complete(quota_status=None):
        nonlocal user_slot_released
        if user_slot_released:
            return
        finished = time.perf_counter()
        record["e2e_duration_ms"] = round((finished - started) * 1000, 2)
        record["e2e_finished_monotonic"] = finished
        if tracker:
            tracker.leave()
        user_slot_released = True
        if on_user_e2e_complete:
            on_user_e2e_complete(index, quota_status)

    try:
        with _identity_client(base_url, user) as client:
            dialog_started = time.perf_counter()
            created = client.post("/v1/dialogs", json={"config": config})
            created.raise_for_status()
            dialog_id = created.json()["conversation_id"]
            record["dialog_creation_duration_ms"] = round(
                (time.perf_counter() - dialog_started) * 1000, 2
            )
            message_started = time.perf_counter()
            with client.stream(
                "POST",
                f"/v1/dialogs/{dialog_id}/messages",
                headers={"Idempotency-Key": key},
                json={"message": text},
            ) as response:
                record["http_status"] = response.status_code
                record["request_id"] = response.headers.get("x-agent-request-id")
                if response.is_error:
                    response.read()
                    response.raise_for_status()
                stream_state = StreamState(request_id=record["request_id"])
                record["sse_events"] = []
                observed = observe_stream(
                    response, message_started, stream_state, record["sse_events"]
                )
                record["offending_event"] = observed["offending_event"]
                record["trace_id"] = observed["trace_id"]
                if stream_state.committed_generation is not None:
                    record["committed_text"] = observed["answer"]
                if observed["protocol_error"]:
                    record["protocol_error"] = observed["protocol_error"]
                    record["terminal_state"] = observed["agent_status"]
                    raise StreamProtocolError(observed["protocol_error"])
                record["completed"] = observed["completed"]
                stream_error = observed["stream_error"]
                error_code = observed["error_code"]
                request_metrics = observed["metrics"]
                record["request_metrics"] = request_metrics
                if error_code:
                    record["quota_scope"] = observed["quota_scope"]
                    record["error_type"] = observed["error_type"]
                mark_message_complete()
                record["event_count"] = observed["event_count"]
                mark_user_e2e_complete(
                    _runner_stop_status(
                        {
                            "status": quota_failure_status(error_code, record.get("quota_scope"))
                            if error_code
                            else None,
                            "request_metrics": request_metrics,
                        }
                    )
                )
                # Retain legacy load timing origin and whitespace behavior. The
                # client_* fields measure nonblank content from POST /messages.
                offset = (message_started - started) * 1000
                record["ttft_content_ms"] = rounded_ms(observed["committed_raw_ms"], offset)
                record["client_ttft_first_nonempty_delta_ms"] = rounded_ms(
                    observed["first_text_ms"]
                )
                record["client_ttft_committed_ms"] = rounded_ms(observed["committed_text_ms"])
                record["response_confirmation_ms"] = rounded_ms(observed["commit_ms"], offset)
                if observed["agent_status"] is not None:
                    record["agent_status"] = observed["agent_status"]
                retry_statuses = request_metrics.get("retry_statuses", [])
                record["provider_http_attempts"] = request_metrics.get("http_attempts")
                record["quota_wait_ms"] = request_metrics.get("quota_wait_ms")
                record["retry_statuses"] = retry_statuses
                if error_code:
                    record["error_code"] = error_code
                    record["status"] = quota_failure_status(error_code, record["quota_scope"])
                else:
                    record["status"] = (
                        "success"
                        if record.get("completed")
                        else (stream_error or "incomplete_stream")
                    )
            _collect_diagnostics(client, record, dialog_id, key)
    except httpx.HTTPStatusError as error:
        mark_message_complete()
        record["http_status"] = error.response.status_code
        try:
            error_body = error.response.json()
        except ValueError:
            error_body = {}
        if not isinstance(error_body, dict):
            error_body = {}
        response_code = error_body.get("error")
        stop_status = (
            quota_failure_status(response_code, error_body.get("quota_scope"))
            if error.response.status_code == 429 and response_code == "quota_exhausted"
            else "provider_429"
            if error.response.status_code == 429
            else None
        )
        mark_user_e2e_complete(stop_status)
        record["status"] = stop_status or "http_error"
    except httpx.TimeoutException:
        mark_message_complete()
        mark_user_e2e_complete()
        record["status"] = "timeout"
    except Exception as error:
        mark_message_complete()
        mark_user_e2e_complete()
        record["status"] = "client_error"
        record["error_type"] = type(error).__name__
        record.setdefault(
            "protocol_error", str(error) if isinstance(error, StreamProtocolError) else None
        )
        record.setdefault(
            "terminal_state",
            stream_state.terminal.get("status")
            if "stream_state" in locals() and stream_state.terminal
            else None,
        )
        if record.get("request_id") and "dialog_id" in locals():
            try:
                with _identity_client(base_url, user) as diagnostic_client:
                    _collect_diagnostics(diagnostic_client, record, dialog_id, key)
            except httpx.HTTPError as metrics_error:
                record["metrics_retrieval_error"] = type(metrics_error).__name__
    finally:
        if tracker and not user_slot_released:
            tracker.leave()
    record["finished_at"] = datetime.now(UTC).isoformat()
    record["duration_ms"] = record.get(
        "e2e_duration_ms", round((time.perf_counter() - started) * 1000, 2)
    )
    return record


def _cost_summary(rows: list[dict], successes: int) -> dict:
    known_costs, complete_costs = [], []
    usage_complete = usage_missing = 0
    for row in rows:
        metrics = row.get("request_metrics") or {}
        cost = metrics.get("cost_estimate") or {}
        usage_complete += metrics.get("usage_complete") is True
        usage_missing += not metrics
        known = money_amount(cost.get("known_cost_usd_estimate"))
        total = money_amount(cost.get("estimated_cost_usd_with_unknown_usage"))
        current_tariff = cost.get("currency") == "USD" and cost.get("price_version") in {
            price.version for price in PRICES.values()
        }
        if current_tariff and known is not None:
            known_costs.append(known)
        # Explicitly observed zero calls is evidence of zero model cost. Missing
        # metrics, e.g. after transport failure, cannot establish that fact.
        if no_provider_cost(metrics):
            complete_costs.append(Decimal(0))
        elif (
            metrics.get("usage_complete") is True
            and cost.get("usage_known") is True
            and current_tariff
            and total is not None
        ):
            complete_costs.append(total)
    count = len(rows)
    unknown = count - len(complete_costs)
    complete_sum = float(sum(complete_costs)) if count and not unknown else None
    return {
        "usage_complete_requests": usage_complete,
        "usage_missing_requests": usage_missing,
        "estimated_cost_usd": complete_sum,
        "known_cost_usd_sum": float(sum(known_costs)) if known_costs else None,
        "cost_observations": len(known_costs),
        "complete_cost_observations": len(complete_costs),
        "unknown_cost_requests": unknown,
        "cost_measurement_coverage": len(complete_costs) / count if count else None,
        "cost_estimate_partial": bool(unknown),
        "estimated_cost_per_request_usd": complete_sum / count
        if complete_sum is not None
        else None,
        "estimated_cost_per_success_usd": complete_sum / successes
        if complete_sum is not None and successes
        else None,
    }


def run(args: argparse.Namespace) -> Path:
    from tools.experiment_lock import experiment_lock, guard_reset

    with experiment_lock(get_settings().database_url):
        if args.concurrency not in {1, 4, 8}:
            raise ValueError("concurrency must be one of 1, 4, 8")
        settings = get_settings()
        database = settings.database_url.rsplit("/", 1)[-1].split("?", 1)[0]
        if not database.endswith("_test"):
            raise RuntimeError("Refusing load against non-isolated database")
        if args.config not in {"baseline", "candidate"}:
            raise ValueError("config must be baseline or candidate")
        run_id = args.run_id or f"load-{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", run_id):
            raise ValueError("Invalid load run id")
        guard_reset(runs=ROOT / "results" / "runs")
        out = ROOT / "results" / "load" / run_id
        out.mkdir(parents=True, exist_ok=True)
        manifest_path = out / "manifest.json"
        manifest = {
            "run_id": run_id,
            "config": args.config,
            "concurrency": args.concurrency,
            "provider": settings.llm_provider,
            "model": load_model_profile(args.config).model_id,
            "state_reset": False,
            "versions": _versions(args.config, ROOT / "data" / "cases_dev.jsonl"),
            "mixture": list(MIXTURE),
            "measured_requests": 30,
            "warmup_requests": 1,
            "request_concurrency_method": "continuous slot refill on user E2E completion",
            "e2e_definition": "dialog creation through terminal message stream; diagnostics excluded",
            "ttft_definition": "request start through first committed text",
            "message_http_duration_definition": "immediately before POST /messages through terminal response stream; excludes dialog creation and diagnostics",
            "client_ttft_first_nonempty_delta_definition": "message POST start through first non-empty text delta, including discarded drafts",
            "client_ttft_committed_definition": "message POST start through first non-empty delta in the committed generation",
            "throughput_definition": "terminal measured requests divided by last E2E completion interval",
            "diagnostics_timing": "persisted request lookup is reported separately",
            "quota_stop_policy": "stop dispatching new requests; wait for active user requests",
            "client_timeout_seconds": 100,
            "connect_timeout_seconds": 5,
            "session_id": str(uuid4()),
        }
        if manifest_path.exists():
            raise RuntimeError(
                "Load sessions cannot be resumed or merged for throughput; use a new run id"
            )
        _write_json_atomic(manifest_path, manifest)
        reset_experimental_state()
        manifest["state_reset"] = True
        _write_json_atomic(manifest_path, manifest)
        results_path = out / "results.jsonl"
        rows = []

        def persist(row: dict) -> None:
            rows.append(row)
            with results_path.open("a", encoding="utf-8") as file:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
                file.flush()
                os.fsync(file.fileno())

        # Warm-up is explicitly separate and excluded from the 30 measured requests.
        stop_reason = None
        warmup_row = {"warmup": True, **_one(args.base_url, run_id, -1, args.config)}
        persist(warmup_row)
        warmup_stop_status = _runner_stop_status(warmup_row)
        if warmup_stop_status:
            stop_reason = (
                "provider_auth_401:warmup"
                if warmup_stop_status == PROVIDER_AUTH_STOP_STATUS
                else "quota_or_provider_rate_limit:warmup"
            )
            manifest["stop_reason"] = stop_reason
            _write_json_atomic(manifest_path, manifest)
        tracker = ConcurrencyTracker()
        active_started = time.perf_counter()
        e2e_events = queue.Queue()
        work = iter(range(30) if stop_reason is None else ())
        pending = {}
        active_user_requests = 0

        def schedule_one(pool):
            nonlocal active_user_requests
            try:
                index = next(work)
            except StopIteration:
                return False
            future = pool.submit(
                _one,
                args.base_url,
                run_id,
                index,
                args.config,
                tracker,
                lambda completed_index, quota: e2e_events.put((completed_index, quota)),
            )
            pending[future] = index
            active_user_requests += 1
            return True

        with concurrent.futures.ThreadPoolExecutor(
            # A diagnostic lookup may continue after E2E frees a request slot.
            # One bounded worker per measured attempt prevents diagnostics from
            # occupying every slot and delaying later user requests.
            max_workers=30
        ) as pool:
            for _ in range(args.concurrency):
                if not schedule_one(pool):
                    break
            while active_user_requests:
                completed_index, stop_status = e2e_events.get()
                active_user_requests -= 1
                if stop_status and stop_reason is None:
                    stop_reason = (
                        f"provider_auth_401:request_{completed_index}"
                        if stop_status == PROVIDER_AUTH_STOP_STATUS
                        else "quota_or_provider_rate_limit:" + stop_status
                    )
                    manifest["stop_reason"] = stop_reason
                    _write_json_atomic(manifest_path, manifest)
                if stop_reason is None:
                    schedule_one(pool)
                for future in list(pending):
                    if future.done():
                        row = future.result()
                        persist(row)
                        del pending[future]
            for future in concurrent.futures.as_completed(list(pending)):
                persist(future.result())
                del pending[future]
        measured = [row for row in rows if not row.get("warmup")]
        success = sum(row.get("status") == "success" for row in measured)
        e2e_finishes = [
            row.get("e2e_finished_monotonic")
            for row in measured
            if row.get("e2e_finished_monotonic") is not None
        ]
        elapsed = max(0.001, max(e2e_finishes, default=active_started) - active_started)
        waits = _measurements(measured, "quota_wait_ms")
        summary = {
            "run_id": run_id,
            "stop_reason": stop_reason,
            "config": args.config,
            "provider": settings.llm_provider,
            "model": load_model_profile(args.config).model_id,
            "client_concurrency": args.concurrency,
            "measured_requests": len(measured),
            "warmup_requests": 1,
            "successes": success,
            "success_rate": success / len(measured) if measured else None,
            "errors": sum(
                row.get("status") not in {"success", "limit_reached"} for row in measured
            ),
            "limits": sum(row.get("status") == "limit_reached" for row in measured),
            "active_seconds": elapsed,
            "quota_wait_observations": len(waits),
            **_cost_summary(measured, success),
            **load_latency_metrics(measured, elapsed),
            "mean_quota_wait_ms": statistics.mean(waits) if waits else None,
            "max_client_active_requests_observed": max(
                (row.get("client_active_requests_at_start", 0) for row in measured), default=0
            ),
            "max_active_requests_observed": tracker.maximum,
            "e2e_timing_excludes_diagnostics": True,
            "diagnostics_duration_ms_total": sum(
                row.get("diagnostics_duration_ms", 0) or 0 for row in measured
            ),
            "max_provider_concurrency_observed": max(
                (
                    row.get("request_metrics", {}).get("provider_concurrency_observed_max", 0)
                    for row in measured
                ),
                default=0,
            ),
            "total_tokens_known_plus_unknown_estimate": sum(
                row.get("request_metrics", {}).get("total_tokens_known_plus_unknown_estimate", 0)
                or 0
                for row in measured
            ),
            "http_attempts": sum(row.get("provider_http_attempts", 0) or 0 for row in measured),
            "provider_429_count": sum(
                sum(status == "429" for status in row.get("retry_statuses", []))
                + (row.get("status") in {"provider_429", "http_429"})
                for row in measured
            ),
            "local_quota_rejections": sum(
                row.get("status", "").startswith("local_") for row in measured
            ),
            "mean_ttft_content_ms": statistics.mean(
                [
                    row["ttft_content_ms"]
                    for row in measured
                    if row.get("ttft_content_ms") is not None
                ]
            )
            if any(row.get("ttft_content_ms") is not None for row in measured)
            else None,
            "rows": rows,
        }
        _write_json_atomic(out / "summary.json", summary)
        print(json.dumps({key: value for key, value in summary.items() if key != "rows"}))
        return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=["baseline", "candidate"], required=True)
    parser.add_argument("--concurrency", type=int, required=True)
    parser.add_argument("--base-url", default=os.getenv("EVAL_BASE_URL", "http://127.0.0.1:8000"))
    parser.add_argument("--run-id")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
