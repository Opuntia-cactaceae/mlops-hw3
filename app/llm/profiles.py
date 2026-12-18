from dataclasses import dataclass
from pathlib import Path

import yaml

from app.config import Settings


@dataclass(frozen=True)
class ModelProfile:
    name: str
    model_id: str
    reasoning_effort: str
    include_reasoning: bool | None
    reasoning_format: str | None
    parallel_tool_calls: bool


CONFIG_ROOT = Path(__file__).resolve().parents[2] / "configs"


def load_model_profile(config: str) -> ModelProfile:
    if config not in {"baseline", "candidate"}:
        raise ValueError(f"Unknown model profile: {config}")
    with (CONFIG_ROOT / f"{config}.yaml").open(encoding="utf-8") as file:
        values = yaml.safe_load(file)["model"]
    return ModelProfile(
        name=config,
        model_id=values["id"],
        reasoning_effort=values["reasoning_effort"],
        include_reasoning=values["include_reasoning"],
        reasoning_format=values["reasoning_format"],
        parallel_tool_calls=values["multiple_tool_calls"],
    )


def profile_settings(settings: Settings, config: str) -> tuple[Settings, ModelProfile]:
    try:
        profile = load_model_profile(config)
    except (KeyError, FileNotFoundError) as exc:
        raise ValueError(f"Unknown model profile: {config}") from exc
    return (
        settings.model_copy(
            update={
                "llm_model": profile.model_id,
                "llm_reasoning_effort": profile.reasoning_effort,
                "llm_parallel_tool_calls": profile.parallel_tool_calls,
                "llm_include_reasoning": profile.include_reasoning,
                "llm_reasoning_format": profile.reasoning_format,
            }
        ),
        profile,
    )
