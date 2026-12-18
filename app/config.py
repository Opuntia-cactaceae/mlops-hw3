import json
from functools import lru_cache
from pathlib import Path
from typing import Annotated

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


def _trace_approved_fragments() -> list[str]:
    path = Path(__file__).resolve().parents[1] / "configs" / "trace_approved_fragments.json"
    return json.loads(path.read_text(encoding="utf-8"))


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    llm_provider: str = "mock"
    llm_base_url: str = "https://api.groq.com/openai/v1"
    llm_model: str = "openai/gpt-oss-20b"
    groq_api_key: SecretStr | None = None
    llm_api_key: SecretStr | None = None
    llm_allow_live: bool = False
    llm_reasoning_effort: str = "low"
    llm_parallel_tool_calls: bool = False
    llm_include_reasoning: bool | None = False
    llm_reasoning_format: str | None = None
    llm_requests_per_minute: int = 25
    llm_requests_per_day: int = 900
    llm_tokens_per_minute: int = 6500
    llm_tokens_per_day: int = 180000
    llm_max_completion_tokens: int = 1024
    llm_max_concurrency: int = 2
    llm_timeout_seconds: float = 45
    llm_max_retries: int = 2
    llm_quota_wait_seconds: float = Field(default=61, ge=0)
    llm_max_calls_per_user_request: int = 6
    request_deadline_seconds: float = 90

    database_url: str = "postgresql+psycopg://mlops:mlops@localhost:15432/mlops_hw3"
    embedding_model: str = "intfloat/multilingual-e5-small"
    embedding_revision: str = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
    embedding_dimensions: int = 384
    embedding_cache_dir: str = ".cache/embeddings"
    rag_top_k: int = 2
    rag_chunk_size: int = Field(default=400, gt=0, le=508)
    rag_context_token_budget: int = 1200
    rag_max_chunks_per_document: int = 2
    rag_min_score: float = 0.82
    memory_top_k: int = 2
    memory_min_score: float = 0.74
    agent_max_steps: int = 6
    agent_max_tool_calls: int = 5
    agent_tool_repeat_limit: int = 2
    agent_history_messages: int = 12
    agent_input_token_budget: int = 7000
    agent_request_token_budget: int = 12000
    nimbusdesk_base_url: str = "http://nimbusdesk:8081"
    nimbusdesk_timeout_seconds: float = 5
    log_level: str = "INFO"
    otel_service_name: str = "mlops-hw-3-api"
    otel_exporter_otlp_endpoint: str = "http://jaeger:4317"
    otel_exporter_otlp_insecure: bool = True
    otel_enabled: bool = False
    trace_approved_fragments: Annotated[list[str], NoDecode] = Field(
        default_factory=_trace_approved_fragments
    )
    fault_injection_enabled: bool = False
    nimbusdesk_token_alice: SecretStr | None = None
    nimbusdesk_token_anton: SecretStr | None = None
    nimbusdesk_token_olga: SecretStr | None = None
    nimbusdesk_token_boris: SecretStr | None = None
    nimbusdesk_fault_lost_response: bool = False
    app_config: str = "baseline"
    llm_retry_backoff_seconds: float = Field(default=0.5, gt=0)

    @field_validator("trace_approved_fragments", mode="before")
    @classmethod
    def parse_trace_approved_fragments(cls, value):
        if value is None or value == "":
            return _trace_approved_fragments()
        if isinstance(value, str):
            value = json.loads(value)
        if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
            raise ValueError("TRACE_APPROVED_FRAGMENTS must be a JSON array of strings")
        return value

    @model_validator(mode="after")
    def check_provider_permissions(self) -> "Settings":
        if self.llm_provider not in {"mock", "groq"}:
            raise ValueError("LLM_PROVIDER must be mock or groq")
        if self.llm_provider != "mock" and not self.llm_allow_live:
            raise ValueError("Live LLM requests require LLM_ALLOW_LIVE=true")
        return self

    @property
    def api_key(self) -> str | None:
        # Explicit generic key takes precedence, then the Groq-specific key.
        key = self.llm_api_key or self.groq_api_key
        return key.get_secret_value() if key else None


@lru_cache
def get_settings() -> Settings:
    return Settings()
