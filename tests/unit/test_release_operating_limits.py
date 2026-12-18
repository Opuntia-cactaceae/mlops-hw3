import pytest

from tools.export_blind_review import scenario_duration_ms
from tools.release_evaluation import PRICE_VERSION, _attempt_usage, _operating_summary


def _metrics(cost=0.001):
    return {
        "llm_calls": 1,
        "http_attempts": 1,
        "usage_complete": True,
        "total_tokens_known_plus_unknown_estimate": 100,
        "cost_estimate": {
            "price_version": PRICE_VERSION,
            "currency": "USD",
            "usage_known": True,
            "known_cost_usd_estimate": cost,
            "estimated_cost_usd_with_unknown_usage": cost,
        },
    }


def _attempt(*steps, **extra):
    return {
        "scenario": {"steps": [{"operation": step["operation"]} for step in steps]},
        "steps": list(steps),
        **extra,
    }


def test_operating_summary_counts_failed_cost_and_only_successful_denominator():
    rows = [
        {"blind_id": "a", "technical_status": "completed"},
        {"blind_id": "b", "technical_status": "failed"},
    ]
    evidence = {
        row["blind_id"]: _attempt({"operation": "message", "metrics": _metrics()}) for row in rows
    }
    results = {"a": {"scenario_success": "pass"}, "b": {"scenario_success": "fail"}}
    summary = _operating_summary(rows, evidence, results)
    assert summary["estimated_cost_per_attempt_usd"] == pytest.approx(0.001)
    assert summary["estimated_cost_per_success_usd"] == pytest.approx(0.002)
    assert summary["cost_measurement_coverage"] == 1


@pytest.mark.parametrize(
    "step",
    [
        {"operation": "message"},
        {"operation": "message", "metrics": {"llm_calls": 1, "http_attempts": 0}},
        {"operation": "unexpected_operation"},
    ],
)
def test_missing_usage_or_unknown_operation_is_not_free(step):
    result = _attempt_usage(_attempt(step))
    assert result["estimated_cost_usd"] is None
    assert result["tokens"] is None


def test_explicit_zero_replay_and_non_model_step_are_free():
    result = _attempt_usage(
        _attempt(
            {"operation": "save_memory"},
            {"operation": "repeat_message", "metrics": {"llm_calls": 0, "http_attempts": 0}},
        )
    )
    assert result["tokens"] == result["estimated_cost_usd"] == 0


@pytest.mark.parametrize(
    "extra", [{"pending_step": {"index": 0}}, {"api_recoveries": [{}]}, {"error_type": "Timeout"}]
)
def test_incomplete_attempt_is_not_a_complete_cost(extra):
    result = _attempt_usage(_attempt({"operation": "message", "metrics": _metrics()}, **extra))
    assert result["estimated_cost_usd"] is None
    assert result["known_cost_usd_sum"] == pytest.approx(0.001)


def test_old_tariff_and_partial_usage_are_not_accepted():
    for mutation in ({"price_version": "old"}, {"usage_known": False}):
        metrics = _metrics()
        metrics["cost_estimate"].update(mutation)
        assert (
            _attempt_usage(_attempt({"operation": "message", "metrics": metrics}))[
                "estimated_cost_usd"
            ]
            is None
        )


def test_scenario_duration_counts_non_model_operations_and_excludes_skipped_steps():
    attempt = _attempt(
        {"operation": "message", "scenario_step_duration_ms": 100, "duration_ms": 80},
        {"operation": "confirm_proposal", "scenario_step_duration_ms": 20},
        {"operation": "message", "technical_status": "not_run"},
    )
    assert scenario_duration_ms(attempt) == 120
    del attempt["steps"][1]["scenario_step_duration_ms"]
    assert scenario_duration_ms(attempt) is None


@pytest.mark.parametrize("cost", ["0.0004266", 0.0004266])
def test_persisted_decimal_cost_is_accepted(cost):
    result = _attempt_usage(_attempt({"operation": "message", "metrics": _metrics(cost)}))
    assert result["estimated_cost_usd"] == pytest.approx(0.0004266)
    assert result["known_cost_usd_sum"] == pytest.approx(0.0004266)


@pytest.mark.parametrize("cost", ["NaN", "Infinity", "-1", "", True, None])
def test_invalid_cost_remains_unknown(cost):
    result = _attempt_usage(_attempt({"operation": "message", "metrics": _metrics(cost)}))
    assert result["estimated_cost_usd"] is None


def test_quota_denial_before_http_is_zero_cost_with_explicit_counters():
    metrics = {
        "llm_calls": 1,
        "http_attempts": 0,
        "usage_complete": True,
        "known_usage_calls": 0,
        "unknown_usage_calls": 0,
    }
    result = _attempt_usage(_attempt({"operation": "message", "metrics": metrics}))
    assert result["estimated_cost_usd"] == 0
    assert result["tokens"] == 0
    metrics["http_attempts"] = 1
    result = _attempt_usage(_attempt({"operation": "message", "metrics": metrics}))
    assert result["estimated_cost_usd"] is None
