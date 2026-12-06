"""Configuration loading and validation for FabricLLM AI."""

from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"


class ConfigurationError(ValueError):
    """Raised when an experiment configuration is invalid."""


def load_config(
    path: str | Path = DEFAULT_CONFIG,
) -> dict[str, Any]:
    """Load and validate a YAML experiment configuration."""

    config_path = Path(path)

    if not config_path.is_file():
        raise FileNotFoundError(
            f"Configuration file not found: {config_path}"
        )

    try:
        with config_path.open("r", encoding="utf-8") as file:
            config = yaml.safe_load(file)
    except yaml.YAMLError as exc:
        raise ConfigurationError(
            f"Invalid YAML: {config_path}"
        ) from exc

    if not isinstance(config, dict):
        raise ConfigurationError(
            "Configuration must contain a mapping."
        )

    validate_config(config)
    return config


def require_positive_int(value: Any, name: str) -> None:
    """Reject noninteger, Boolean, and nonpositive values."""

    if type(value) is not int or value <= 0:
        raise ConfigurationError(
            f"{name} must be a positive integer."
        )


def validate_config(config: dict[str, Any]) -> None:
    """Validate the initial inference experiment settings."""

    required_sections = (
        "project",
        "runtime",
        "model",
        "generation",
        "profiling",
        "kv_cache",
        "logging",
    )

    for section in required_sections:
        if not isinstance(config.get(section), dict):
            raise ConfigurationError(
                f"Missing or invalid section: {section}"
            )

    runtime = config["runtime"]
    model = config["model"]
    generation = config["generation"]
    profiling = config["profiling"]
    kv_cache = config["kv_cache"]

    if runtime.get("device") != "cpu":
        raise ConfigurationError(
            "The initial implementation supports CPU only."
        )

    if runtime.get("dtype") != "float32":
        raise ConfigurationError(
            "The initial implementation requires float32."
        )

    require_positive_int(
        runtime.get("cpu_threads"),
        "runtime.cpu_threads",
    )

    require_positive_int(
        runtime.get("interop_threads"),
        "runtime.interop_threads",
    )

    for key in ("name", "revision"):
        value = model.get(key)

        if not isinstance(value, str) or not value.strip():
            raise ConfigurationError(
                f"model.{key} must be a nonempty string."
            )

    if model.get("trust_remote_code") is not False:
        raise ConfigurationError(
            "Remote model code must remain disabled."
        )

    require_positive_int(
        model.get("max_input_tokens"),
        "model.max_input_tokens",
    )

    require_positive_int(
        generation.get("max_new_tokens"),
        "generation.max_new_tokens",
    )

    if generation.get("do_sample") is not False:
        raise ConfigurationError(
            "Initial experiments require greedy generation."
        )

    if generation.get("use_cache") is not True:
        raise ConfigurationError(
            "KV caching must be enabled."
        )

    for section_name, section, keys in (
        (
            "profiling",
            profiling,
            ("prompt_lengths", "output_lengths"),
        ),
        (
            "kv_cache",
            kv_cache,
            ("sequence_lengths", "batch_sizes"),
        ),
    ):
        for key in keys:
            values = section.get(key)

            if not isinstance(values, list) or not values:
                raise ConfigurationError(
                    f"{section_name}.{key} must be a nonempty list."
                )

            for value in values:
                require_positive_int(
                    value,
                    f"{section_name}.{key}",
                )

        require_positive_int(
            section.get("repetitions"),
            f"{section_name}.repetitions",
        )

    require_positive_int(
        profiling.get("warmup_runs"),
        "profiling.warmup_runs",
    )

    require_positive_int(
        profiling.get("memory_sampling_interval_ms"),
        "profiling.memory_sampling_interval_ms",
    )

    if max(profiling["prompt_lengths"]) > model["max_input_tokens"]:
        raise ConfigurationError(
            "Profiling prompt length exceeds the input limit."
        )

    if max(kv_cache["sequence_lengths"]) > model["max_input_tokens"]:
        raise ConfigurationError(
            "KV-cache sequence length exceeds the input limit."
        )

    if max(profiling["output_lengths"]) > generation["max_new_tokens"]:
        raise ConfigurationError(
            "Profiling output length exceeds the generation limit."
        )
