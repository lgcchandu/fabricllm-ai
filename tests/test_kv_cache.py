"""Unit tests for KV-cache inspection and memory calculations."""

from types import SimpleNamespace

import pytest
import torch

from memory.kv_cache import (
    cache_layers,
    estimate_model_cache_bytes,
    inspect_cache,
    theoretical_cache_bytes,
)


def make_cache(
    layers=2,
    batch_size=1,
    heads=2,
    sequence_length=8,
    head_dim=4,
    dtype=torch.float32,
):
    return tuple(
        (
            torch.zeros(
                batch_size,
                heads,
                sequence_length,
                head_dim,
                dtype=dtype,
            ),
            torch.zeros(
                batch_size,
                heads,
                sequence_length,
                head_dim,
                dtype=dtype,
            ),
        )
        for _ in range(layers)
    )


def test_theoretical_cache_bytes():
    assert theoretical_cache_bytes(
        num_layers=2,
        batch_size=1,
        sequence_length=8,
        num_kv_heads=2,
        head_dim=4,
        bytes_per_element=4,
    ) == 1024


def test_cache_inspection():
    result = inspect_cache(make_cache())

    assert result["num_layers"] == 2
    assert result["sequence_length"] == 8
    assert result["batch_size"] == 1
    assert result["logical_bytes"] == 1024
    assert result["unique_storage_bytes"] == 1024
    assert result["bytes_per_cached_token"] == 128


@pytest.mark.parametrize("sequence_length", [8, 16, 32, 64])
def test_cache_growth(sequence_length):
    result = inspect_cache(
        make_cache(sequence_length=sequence_length)
    )

    assert result["logical_bytes"] == (
        128 * sequence_length
    )


@pytest.mark.parametrize("batch_size", [1, 2, 4])
def test_batch_scaling(batch_size):
    result = inspect_cache(
        make_cache(batch_size=batch_size)
    )

    assert result["logical_bytes"] == 1024 * batch_size


@pytest.mark.parametrize(
    "dtype,expected",
    [
        (torch.float32, 1024),
        (torch.float16, 512),
        (torch.bfloat16, 512),
    ],
)
def test_dtype_scaling(dtype, expected):
    result = inspect_cache(make_cache(dtype=dtype))

    assert result["logical_bytes"] == expected


def test_shared_storage_not_double_counted():
    tensor = torch.zeros(1, 2, 8, 4)

    result = inspect_cache(((tensor, tensor),))

    assert result["logical_bytes"] == 512
    assert result["unique_storage_bytes"] == 256


def test_model_config_estimation():
    config = SimpleNamespace(
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        hidden_size=16,
    )

    assert estimate_model_cache_bytes(
        config,
        batch_size=1,
        sequence_length=8,
    ) == 1024


def test_legacy_cache_conversion():
    class FakeDynamicCache:
        def to_legacy_cache(self):
            return make_cache()

    assert len(cache_layers(FakeDynamicCache())) == 2


def test_missing_cache():
    with pytest.raises(ValueError):
        inspect_cache(None)


def test_empty_cache():
    with pytest.raises(ValueError):
        inspect_cache(())


def test_invalid_cache_type():
    with pytest.raises(TypeError):
        inspect_cache("invalid")


def test_mismatched_tensor_shapes():
    key = torch.zeros(1, 2, 8, 4)
    value = torch.zeros(1, 2, 16, 4)

    with pytest.raises(ValueError):
        inspect_cache(((key, value),))


def test_mismatched_tensor_dtype():
    key = torch.zeros(1, 2, 8, 4)
    value = torch.zeros(
        1, 2, 8, 4, dtype=torch.float16
    )

    with pytest.raises(ValueError):
        inspect_cache(((key, value),))


@pytest.mark.parametrize("invalid", [0, -1, True, 1.5])
def test_invalid_analytical_dimensions(invalid):
    with pytest.raises(ValueError):
        theoretical_cache_bytes(
            num_layers=invalid,
            batch_size=1,
            sequence_length=8,
            num_kv_heads=2,
            head_dim=4,
            bytes_per_element=4,
        )
