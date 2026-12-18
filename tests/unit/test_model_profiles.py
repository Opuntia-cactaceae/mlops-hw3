from pydantic import SecretStr

from app.config import Settings
from app.llm.groq import GroqProvider
from app.llm.profiles import load_model_profile, profile_settings


def test_profiles_differ_only_in_reasoning_effort():
    from pathlib import Path

    import yaml

    root = Path(__file__).resolve().parents[2] / "configs"
    baseline = yaml.safe_load((root / "baseline.yaml").read_text(encoding="utf-8"))
    candidate = yaml.safe_load((root / "candidate.yaml").read_text(encoding="utf-8"))
    assert baseline.pop("name") == "baseline"
    assert candidate.pop("name") == "candidate"
    assert baseline["model"].pop("reasoning_effort") == "medium"
    assert candidate["model"].pop("reasoning_effort") == "low"
    assert baseline == candidate
    assert baseline["model"]["id"] == "openai/gpt-oss-20b"
    assert baseline["model"]["multiple_tool_calls"] is False
    assert load_model_profile("baseline").reasoning_effort == "medium"
    assert load_model_profile("candidate").reasoning_effort == "low"
    base = Settings()
    left = profile_settings(base, "baseline")[0].model_dump()
    right = profile_settings(base, "candidate")[0].model_dump()
    assert left.pop("llm_reasoning_effort") == "medium"
    assert right.pop("llm_reasoning_effort") == "low"
    assert left == right


def test_groq_profile_parameters_match_supported_model_modes():
    import asyncio

    tools = [{"type": "function", "function": {"name": "read", "parameters": {}}}]
    base = Settings(
        llm_provider="groq",
        llm_allow_live=True,
        llm_api_key=SecretStr("unit-test-only"),
        llm_base_url="http://127.0.0.1:9/v1",
    )
    for name, effort in (("baseline", "medium"), ("candidate", "low")):
        settings, _ = profile_settings(base, name)
        provider = GroqProvider(settings)
        try:
            params = provider._params([], tools)
            assert params["model"] == "openai/gpt-oss-20b"
            assert params["parallel_tool_calls"] is False
            assert params["extra_body"] == {
                "reasoning_effort": effort,
                "include_reasoning": False,
            }
        finally:
            asyncio.run(provider.client.close())


def test_trace_model_uses_selected_provider_profile():
    from types import SimpleNamespace

    from app.agent.engine import _active_model_id

    settings = Settings(llm_provider="groq", llm_allow_live=True)
    provider = SimpleNamespace(settings=Settings(llm_model="qwen/qwen3.8-27b"))
    assert _active_model_id(settings, provider) == "qwen/qwen3.8-27b"
