import socket

import httpx
import psycopg
import pytest

from app.config import get_settings
from app.llm.groq import GroqProvider


def test_environment_is_offline_and_primary_database_is_rejected():
    settings = get_settings()
    assert settings.llm_provider == "mock"
    assert not settings.llm_allow_live
    assert not settings.api_key
    assert settings.database_url.endswith("_test")
    with pytest.raises(RuntimeError, match="test database"):
        psycopg.connect("postgresql://localhost/mlops_hw3")
    with socket.socket() as connection:
        with pytest.raises(RuntimeError, match="External network"):
            connection.connect(("8.8.8.8", 443))


@pytest.mark.asyncio
async def test_explicit_live_provider_cannot_reach_network(monkeypatch):
    # Even an explicit Settings override and direct provider bypass cannot open a socket.
    from app.config import Settings

    settings = Settings(
        _env_file=None,
        llm_provider="groq",
        llm_allow_live=True,
        llm_api_key="fake-key",
        llm_base_url="https://127.0.0.2:443/v1",
    )

    def reject(*args, **kwargs):
        raise RuntimeError("External network is forbidden in automatic tests")

    monkeypatch.setattr(socket.socket, "connect", reject)
    provider = GroqProvider(settings)
    try:
        from app.llm.groq import ProviderError

        with pytest.raises(ProviderError):
            await provider.generate([{"role": "user", "content": "test"}])
    finally:
        await provider.client.close()
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json={}))
    ) as client:
        assert (await client.get("https://api.groq.com")).status_code == 200


def test_hostile_environment_subprocess():
    import os
    import subprocess
    import sys

    env = dict(
        os.environ,
        LLM_PROVIDER="groq",
        LLM_ALLOW_LIVE="true",
        GROQ_API_KEY="fake-key",
        LLM_API_KEY="fake-key",
        DATABASE_URL="postgresql://localhost/primary",
        OTEL_ENABLED="true",
    )
    result = subprocess.run(
        [sys.executable, "-m", "pytest", __file__, "-q", "-k", "not subprocess"],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_factories_including_cached_budgeted_provider_are_offline(monkeypatch):
    import asyncio

    import app.main as main
    from app.llm.mock import MockProvider

    assert isinstance(main.create_provider(), MockProvider)
    monkeypatch.setattr(main, "_quota_ledger", object())
    monkeypatch.setattr(main, "_llm_semaphore", asyncio.Semaphore(2))
    main.create_budgeted_provider.cache_clear()
    assert isinstance(main.create_budgeted_provider().provider, MockProvider)
    assert main.create_budgeted_provider() is main.create_budgeted_provider()
    main.create_budgeted_provider.cache_clear()
