import asyncio
from datetime import UTC, datetime

import pytest

from app.agent.engine import PROMPT_PATH, _model_tool_definitions
from app.config import Settings
from app.llm.client import BudgetedLLMClient, RequestBudgetExceeded
from app.llm.groq import ProviderError
from app.llm.models import LLMResponse, StreamEvent
from app.llm.quota import QuotaExceeded


class Ledger:
    def __init__(self):
        self.admitted = 0
        self.settled = []

    async def admit(self, estimated):
        from app.llm.quota import QuotaCharge

        self.admitted += 1
        now = datetime.now(UTC)
        return QuotaCharge(
            now.replace(hour=0, minute=0, second=0, microsecond=0),
            now.replace(second=0, microsecond=0),
            estimated,
        )

    async def settle(self, charge, actual_tokens):
        self.settled.append((charge, actual_tokens))


class Provider:
    def __init__(self, sequence):
        self.sequence = iter(sequence)

    async def generate(self, messages, tools=None):
        result = next(self.sequence)
        if isinstance(result, Exception):
            raise result
        return result

    async def stream(self, messages, tools=None):
        yield


@pytest.mark.asyncio
async def test_retry_after_and_usage_reconciliation():
    settings = Settings(llm_retry_backoff_seconds=0.01, llm_max_retries=1)
    ledger = Ledger()
    provider = Provider(
        [
            ProviderError("429", 429, {"retry-after": "0"}),
            LLMResponse("ok", prompt_tokens=17, completion_tokens=3, reasoning_tokens=1),
        ]
    )
    client = BudgetedLLMClient(provider, settings, ledger)
    answer = await client.generate([{"role": "user", "content": "запрос"}], request_id="r-1")
    assert answer.text == "ok"
    assert ledger.admitted == 2
    assert ledger.settled[-1][1] == 20
    assert ledger.settled[0][1] is None


def test_token_reservation_counts_current_prompt_tools_and_one_completion_ceiling():
    messages = [
        {"role": "system", "content": PROMPT_PATH.read_text(encoding="utf-8")},
        {"role": "user", "content": "Проверь текущий статус аккаунта"},
    ]
    estimate = BudgetedLLMClient.estimate_tokens(
        messages, completion_limit=1024, tools=_model_tool_definitions()
    )
    assert estimate > 1024
    assert estimate < 3000


@pytest.mark.asyncio
async def test_retry_count_and_per_request_call_budget():
    settings = Settings(llm_max_retries=1)
    ledger = Ledger()
    provider = Provider([ProviderError("500", 500), ProviderError("500", 500)])
    client = BudgetedLLMClient(provider, settings, ledger)
    with pytest.raises(ProviderError):
        await client.generate([{"role": "user", "content": "x"}])
    assert ledger.admitted == 2
    with pytest.raises(RequestBudgetExceeded):
        await client.generate([{"role": "user", "content": "x"}], call_number=7)


@pytest.mark.asyncio
async def test_retry_cannot_exceed_deadline():
    settings = Settings(llm_max_retries=2)
    ledger = Ledger()
    client = BudgetedLLMClient(
        Provider([ProviderError("429", 429, {"retry-after": "2"})]), settings, ledger
    )
    with pytest.raises(TimeoutError, match="retry would exceed"):
        await client.generate(
            [{"role": "user", "content": "x"}], deadline_at=asyncio.get_running_loop().time() + 0.05
        )
    assert ledger.admitted == 1


@pytest.mark.asyncio
async def test_minute_quota_wait_is_bounded_and_retries_admission(monkeypatch):
    class MinuteLedger(Ledger):
        async def admit(self, estimated):
            self.admitted += 1
            if self.admitted == 1:
                raise QuotaExceeded(0.02, "minute")
            from app.llm.quota import QuotaCharge

            now = datetime.now(UTC)
            return QuotaCharge(
                now.replace(hour=0, minute=0, second=0, microsecond=0),
                now.replace(second=0, microsecond=0),
                estimated,
            )

    sleeps = []

    async def fake_sleep(seconds):
        sleeps.append(seconds)

    monkeypatch.setattr("app.llm.client.asyncio.sleep", fake_sleep)
    ledger = MinuteLedger()
    settings = Settings(llm_quota_wait_seconds=0.2)
    client = BudgetedLLMClient(Provider([]), settings, ledger)
    reservation, waited = await client._admit(10, asyncio.get_running_loop().time() + 1)
    assert ledger.admitted == 2
    assert sleeps == [0.02]
    assert reservation.estimated_tokens == 10 and waited >= 0


@pytest.mark.asyncio
async def test_daily_quota_fails_without_waiting(monkeypatch):
    class DailyLedger(Ledger):
        async def admit(self, estimated):
            raise QuotaExceeded(3600, "day")

    async def unexpected_sleep(_seconds):
        raise AssertionError("daily quota must not wait")

    monkeypatch.setattr("app.llm.client.asyncio.sleep", unexpected_sleep)
    client = BudgetedLLMClient(Provider([]), Settings(llm_quota_wait_seconds=15), DailyLedger())
    with pytest.raises(QuotaExceeded) as error:
        await client._admit(10, asyncio.get_running_loop().time() + 30)
    assert error.value.scope == "day"


@pytest.mark.asyncio
async def test_tool_validation_error_retries_with_tools_and_remains_failed_without_evidence():
    class ToolValidationProvider:
        def __init__(self):
            self.inputs = []

        async def stream(self, messages, tools=None):
            self.inputs.append((messages, tools))
            if False:
                yield StreamEvent()
            raise ProviderError(
                "tool schema validation failed", 400, retryable=True, tool_validation_error=True
            )

    provider, ledger = ToolValidationProvider(), Ledger()
    client = BudgetedLLMClient(
        provider, Settings(llm_max_retries=1, llm_retry_backoff_seconds=0.001), ledger
    )
    tools = [{"type": "function"}]
    with pytest.raises(ProviderError) as error:
        _ = [
            event async for event in client.stream([{"role": "user", "content": "question"}], tools)
        ]
    assert len(provider.inputs) == 2
    assert all(actual_tools == tools for _, actual_tools in provider.inputs)
    assert ledger.admitted == 2
    assert len(ledger.settled) == 2
    assert error.value.provider_http_attempts == 2


@pytest.mark.asyncio
async def test_retry_usage_includes_unknown_attempt_and_success():
    ledger = Ledger()
    client = BudgetedLLMClient(
        Provider(
            [ProviderError("503", 503), LLMResponse("ok", prompt_tokens=10, completion_tokens=2)]
        ),
        Settings(llm_retry_backoff_seconds=0.001),
        ledger,
    )
    answer = await client.generate([{"role": "user", "content": "x"}])
    assert answer.http_attempts == len(answer.attempts) == 2
    assert answer.attempts[0]["prompt_tokens"] is None
    assert answer.attempts[0]["estimated_tokens"] > 0
    assert answer.attempts[1]["prompt_tokens"] == 10
    assert answer.estimated_tokens == answer.attempts[0]["estimated_tokens"]


@pytest.mark.asyncio
async def test_deadline_is_recalculated_after_admission():
    import time

    class SlowLedger(Ledger):
        async def admit(self, estimated):
            await asyncio.sleep(0.04)
            return await super().admit(estimated)

    class SlowProvider(Provider):
        async def generate(self, *args, **kwargs):
            await asyncio.sleep(0.04)
            return LLMResponse("late")

    ledger = SlowLedger()
    client = BudgetedLLMClient(SlowProvider([]), Settings(llm_max_retries=0), ledger)
    with pytest.raises(TimeoutError):
        await client.generate([], deadline_at=time.monotonic() + 0.06)
    assert ledger.settled[0][1] is None


@pytest.mark.asyncio
async def test_cancellation_during_async_admission_is_propagated():
    entered = asyncio.Event()

    class SlowLedger(Ledger):
        async def admit(self, estimated):
            self.admitted += 1
            entered.set()
            await asyncio.Event().wait()

    ledger = SlowLedger()
    client = BudgetedLLMClient(Provider([]), Settings(), ledger)
    task = asyncio.create_task(client.generate([]))
    await asyncio.wait_for(entered.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert ledger.admitted == 1


@pytest.mark.asyncio
async def test_previous_http_attempt_metrics_survive_next_reservation_failure():
    class QuotaAfterFirst(Ledger):
        async def admit(self, estimated):
            if self.admitted:
                raise QuotaExceeded(3600, "day")
            return await super().admit(estimated)

    ledger = QuotaAfterFirst()
    client = BudgetedLLMClient(
        Provider([ProviderError("503", 503)]), Settings(llm_retry_backoff_seconds=0.001), ledger
    )
    with pytest.raises(QuotaExceeded) as error:
        await client.generate([{"role": "user", "content": "test"}])
    assert error.value.provider_http_attempts == 1 and len(error.value.attempts) == 1
    assert len(ledger.settled) == 1 and ledger.settled[0][1] is None


@pytest.mark.asyncio
async def test_rejected_completion_retains_known_usage_for_ledger_and_request():
    error = ProviderError("Incomplete model completion: length")
    error.usage = {
        "prompt_tokens": 20,
        "completion_tokens": 10,
        "cached_prompt_tokens": 5,
        "reasoning_tokens": 2,
    }
    ledger = Ledger()
    client = BudgetedLLMClient(Provider([error]), Settings(llm_max_retries=0), ledger)
    with pytest.raises(ProviderError) as caught:
        await client.generate([])
    assert ledger.settled[0][1] == 30
    assert caught.value.attempts[0]["completion_tokens"] == 10


@pytest.mark.asyncio
async def test_attempt_diagnostics_keep_only_safe_rate_headers():
    settings = Settings(llm_max_retries=1)
    ledger = Ledger()
    provider = Provider(
        [
            ProviderError(
                "429",
                429,
                {"retry-after": "0", "authorization": "secret"},
                diagnostic_kind="http_error",
                diagnostic_code="rate_limit_exceeded",
            ),
            LLMResponse(
                "ok",
                prompt_tokens=10,
                completion_tokens=4,
                finish_reason="stop",
                rate_limit_headers={
                    "x-ratelimit-remaining-tokens": "5123",
                    "x-ratelimit-reset-tokens": "2m3.4s",
                    "x-ratelimit-secret": "not-for-export",
                },
            ),
        ]
    )
    result = await BudgetedLLMClient(provider, settings, ledger).generate(
        [{"role": "user", "content": "x"}]
    )
    failure, success = result.attempts
    assert failure["error_type"] == "ProviderError" and failure["http_status"] == 429
    assert failure["rate_limit_headers"] == {"retry-after": "0"}
    assert failure["provider_error_kind"] == "http_error"
    assert failure["provider_error_code"] == "rate_limit_exceeded"
    assert success["finish_reason"] == "stop" and success["error_type"] is None
    assert success["rate_limit_headers"] == {
        "x-ratelimit-remaining-tokens": "5123",
        "x-ratelimit-reset-tokens": "2m3.4s",
    }
