"""Tests for experiment configuration validation."""

from copy import deepcopy

import pytest

from utils.config import (
    ConfigurationError,
    load_config,
    validate_config,
)


def test_default_configuration_loads():
    config = load_config()

    assert config["project"]["name"] == "FabricLLM AI"
    assert config["runtime"]["device"] == "cpu"
    assert config["generation"]["use_cache"] is True


def test_default_model_configuration():
    config = load_config()

    assert config["model"]["name"] == (
        "Qwen/Qwen2.5-Coder-0.5B-Instruct"
    )

    assert config["model"]["trust_remote_code"] is False
    assert len(config["model"]["revision"]) == 40


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "missing.yaml")


def test_invalid_yaml(tmp_path):
    path = tmp_path / "invalid.yaml"
    path.write_text("model: [", encoding="utf-8")

    with pytest.raises(ConfigurationError):
        load_config(path)


def test_empty_configuration(tmp_path):
    path = tmp_path / "empty.yaml"
    path.write_text("", encoding="utf-8")

    with pytest.raises(ConfigurationError):
        load_config(path)


def test_missing_required_section():
    config = deepcopy(load_config())
    del config["model"]

    with pytest.raises(ConfigurationError):
        validate_config(config)


@pytest.mark.parametrize("threads", [0, -1, True, 1.5, "2"])
def test_invalid_cpu_threads(threads):
    config = deepcopy(load_config())
    config["runtime"]["cpu_threads"] = threads

    with pytest.raises(ConfigurationError):
        validate_config(config)


def test_unsupported_device():
    config = deepcopy(load_config())
    config["runtime"]["device"] = "cuda"

    with pytest.raises(ConfigurationError):
        validate_config(config)


def test_remote_code_disabled():
    config = deepcopy(load_config())
    config["model"]["trust_remote_code"] = True

    with pytest.raises(ConfigurationError):
        validate_config(config)


def test_sampling_disabled():
    config = deepcopy(load_config())
    config["generation"]["do_sample"] = True

    with pytest.raises(ConfigurationError):
        validate_config(config)


def test_invalid_prompt_lengths():
    config = deepcopy(load_config())
    config["profiling"]["prompt_lengths"] = [0, 32]

    with pytest.raises(ConfigurationError):
        validate_config(config)


def test_prompt_exceeds_input_limit():
    config = deepcopy(load_config())
    config["profiling"]["prompt_lengths"] = [2048]

    with pytest.raises(ConfigurationError):
        validate_config(config)


def test_invalid_repetitions():
    config = deepcopy(load_config())
    config["profiling"]["repetitions"] = 0

    with pytest.raises(ConfigurationError):
        validate_config(config)


def test_output_exceeds_generation_limit():
    config = deepcopy(load_config())
    config["profiling"]["output_lengths"] = [128]

    with pytest.raises(ConfigurationError):
        validate_config(config)


def test_invalid_batch_size():
    config = deepcopy(load_config())
    config["kv_cache"]["batch_sizes"] = [0]

    with pytest.raises(ConfigurationError):
        validate_config(config)


def test_initial_profiling_matrix():
    config = load_config()
    profiling = config["profiling"]

    planned_runs = (
        len(profiling["prompt_lengths"])
        * len(profiling["output_lengths"])
        * profiling["repetitions"]
    )

    assert planned_runs == 45


def test_initial_kv_cache_matrix():
    config = load_config()
    cache = config["kv_cache"]

    planned_runs = (
        len(cache["sequence_lengths"])
        * len(cache["batch_sizes"])
        * cache["repetitions"]
    )

    assert planned_runs == 30
