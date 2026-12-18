import httpx
import pytest
from pydantic import SecretStr

from app.config import Settings
from app.llm.groq import GroqProvider, ProviderError
from tests.fixtures.mock_groq import app as mock_groq_app


@pytest.mark.asyncio
async def test_controlled_http_endpoint_usage_headers_and_retry_after() -> None:
    settings = Settings(
        llm_provider="groq",
        llm_allow_live=True,
        llm_api_key=SecretStr("test-only-key"),
        llm_base_url="http://mock/v1",
    )
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=mock_groq_app))
    provider = GroqProvider(settings, http_client=client)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=mock_groq_app), base_url="http://test"
    ) as control:
        before = (await control.get("/control/state")).json()["now"]
        await control.post("/control/advance", json={"seconds": 30})
        after = (await control.get("/control/state")).json()["now"]
        assert before != after
        await control.post(
            "/control/scenarios",
            json={
                "responses": [{"status": 429, "retry_after": 0.2}, {"status": 200, "text": "ok"}]
            },
        )
        with pytest.raises(ProviderError) as error:
            await provider.generate([{"role": "user", "content": "test"}])
        assert error.value.status_code == 429
        assert error.value.headers["retry-after"] == "0.2"
        await control.post(
            "/control/scenarios",
            json={
                "responses": [
                    {
                        "status": 200,
                        "text": "ответ",
                        "rpd_remaining": 17,
                        "tpm_remaining": 6123,
                        "reasoning_tokens": 2,
                    }
                ]
            },
        )
    result = await provider.generate([{"role": "user", "content": "test"}])
    assert result.text == "ответ"
    assert result.prompt_tokens == 12
    assert result.cached_prompt_tokens == 0
    assert result.reasoning_tokens == 2
    assert result.rate_limit_headers["x-ratelimit-remaining-requests"] == "17"
    assert result.rate_limit_headers["x-ratelimit-remaining-tokens"] == "6123"
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=mock_groq_app), base_url="http://test"
    ) as control:
        request_body = (await control.get("/control/state")).json()["last_request"]
    assert request_body["reasoning_effort"] == "low"
    assert request_body["include_reasoning"] is False
    assert "reasoning_format" not in request_body
    await provider.client.close()


@pytest.mark.asyncio
async def test_qwen_profile_uses_supported_reasoning_parameters() -> None:
    settings = Settings(
        llm_provider="groq",
        llm_allow_live=True,
        llm_api_key=SecretStr("test-only-key"),
        llm_model="qwen/qwen3.8-27b",
        llm_reasoning_effort="none",
        llm_include_reasoning=None,
        llm_reasoning_format="hidden",
        llm_base_url="http://mock/v1",
    )
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=mock_groq_app))
    provider = GroqProvider(settings, http_client=client)
    await provider.generate([{"role": "user", "content": "test"}], tools=[])
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=mock_groq_app), base_url="http://test"
    ) as control:
        body = (await control.get("/control/state")).json()["last_request"]
    assert body["reasoning_effort"] == "none"
    assert body["reasoning_format"] == "hidden"
    await provider.client.close()
