import pytest

from app.config import Settings
from app.llm.groq import GroqProvider


def test_mock_settings_need_no_api_key() -> None:
    settings = Settings(_env_file=None, llm_provider="mock", groq_api_key=None, llm_api_key=None)
    assert settings.api_key is None


def test_default_minute_quota_wait_covers_window_boundary():
    assert Settings(_env_file=None).llm_quota_wait_seconds == 61


def test_trace_approved_fragments_load_from_shared_configuration():
    from json import loads
    from pathlib import Path

    expected = loads(
        (
            Path(__file__).resolve().parents[2] / "configs" / "trace_approved_fragments.json"
        ).read_text(encoding="utf-8")
    )
    assert Settings(_env_file=None).trace_approved_fragments == expected


def test_live_provider_requires_explicit_opt_in() -> None:
    with pytest.raises(ValueError, match="LLM_ALLOW_LIVE"):
        Settings(_env_file=None, llm_provider="groq", llm_allow_live=False)


def test_universal_key_takes_precedence() -> None:
    settings = Settings(
        _env_file=None,
        llm_api_key="generic",
        groq_api_key="groq-specific",
    )
    assert settings.api_key == "generic"


def test_live_provider_reports_missing_key() -> None:
    settings = Settings(
        _env_file=None,
        llm_provider="groq",
        llm_allow_live=True,
        groq_api_key=None,
        llm_api_key=None,
    )
    with pytest.raises(ValueError, match="No LLM key configured"):
        GroqProvider(settings)
