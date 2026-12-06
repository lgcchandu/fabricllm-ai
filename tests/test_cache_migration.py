"""Validation tests for KV-cache migration."""

from dataclasses import replace

import pytest
import torch

from memory.cache_migration import (
    serialize_cache,
    restore_cache,
    compare_caches,
)
from memory.kv_cache import inspect_cache


def make_cache(
    sequence_length=32,
    batch_size=1,
):
    generator = torch.Generator()
    generator.manual_seed(42)

    return tuple(
        (
            torch.randn(
                batch_size,
                2,
                sequence_length,
                8,
                generator=generator,
            ),
            torch.randn(
                batch_size,
                2,
                sequence_length,
                8,
                generator=generator,
            ),
        )
        for _ in range(2)
    )


@pytest.mark.parametrize(
    "sequence_length",
    [32, 64, 128, 256, 512],
)
def test_fp32_roundtrip(sequence_length):
    original = make_cache(
        sequence_length=sequence_length
    )

    packet = serialize_cache(
        original,
        precision="float32",
    )

    restored, metadata = restore_cache(packet)

    comparison = compare_caches(
        original,
        restored,
    )

    assert metadata["checksum_verified"]
    assert comparison["exact_match"]
    assert comparison["maximum_absolute_error"] == 0

    assert (
        packet.metadata[
            "logical_storage_reduction_percent"
        ] == 0
    )


@pytest.mark.parametrize(
    "batch_size",
    [1, 2, 4],
)
def test_fp16_storage_reduction(batch_size):
    original = make_cache(
        batch_size=batch_size
    )

    packet = serialize_cache(
        original,
        precision="float16",
    )

    assert (
        packet.metadata["converted_logical_bytes"]
        * 2
        == packet.metadata["original_logical_bytes"]
    )

    assert (
        packet.metadata[
            "logical_storage_reduction_percent"
        ] == 50
    )


def test_fp16_restoration():
    original = make_cache()

    packet = serialize_cache(
        original,
        precision="float16",
    )

    restored, metadata = restore_cache(packet)

    comparison = compare_caches(
        original,
        restored,
    )

    assert metadata["checksum_verified"]

    assert comparison["element_count"] > 0

    assert (
        comparison["maximum_absolute_error"]
        < 0.01
    )

    assert (
        inspect_cache(restored)["logical_bytes"]
        == inspect_cache(original)["logical_bytes"]
    )


def test_fp16_restoration_matches_conversion():
    original = make_cache()

    packet = serialize_cache(
        original,
        precision="float16",
    )

    restored, _ = restore_cache(packet)

    expected = tuple(
        (
            key.half().float(),
            value.half().float(),
        )
        for key, value in original
    )

    assert compare_caches(
        expected,
        restored,
    )["exact_match"]


def test_corrupted_payload_rejected():
    packet = serialize_cache(make_cache())

    corrupted = replace(
        packet,
        payload=packet.payload + b"corrupted",
    )

    with pytest.raises(
        ValueError,
        match="checksum mismatch",
    ):
        restore_cache(corrupted)


def test_invalid_checksum_rejected():
    packet = serialize_cache(make_cache())

    invalid = replace(
        packet,
        sha256="0" * 64,
    )

    with pytest.raises(ValueError):
        restore_cache(invalid)


def test_invalid_precision():
    with pytest.raises(ValueError):
        serialize_cache(
            make_cache(),
            precision="int4",
        )


def test_invalid_restore_dtype():
    packet = serialize_cache(make_cache())

    with pytest.raises(ValueError):
        restore_cache(
            packet,
            restore_dtype=torch.int8,
        )


def test_mismatched_cache_shapes():
    first = make_cache(sequence_length=32)
    second = make_cache(sequence_length=64)

    with pytest.raises(ValueError):
        compare_caches(first, second)


def test_serialization_does_not_mutate_original():
    original = make_cache()

    before = tuple(
        (
            key.clone(),
            value.clone(),
        )
        for key, value in original
    )

    serialize_cache(
        original,
        precision="float16",
    )

    assert compare_caches(
        before,
        original,
    )["exact_match"]


def test_metadata_shape_validation():
    packet = serialize_cache(make_cache())

    invalid = replace(
        packet,
        metadata={
            **packet.metadata,
            "sequence_length": 999,
        },
    )

    with pytest.raises(
        ValueError,
        match="Sequence length mismatch",
    ):
        restore_cache(invalid)


def test_metadata_storage_validation():
    packet = serialize_cache(make_cache())

    invalid = replace(
        packet,
        metadata={
            **packet.metadata,
            "converted_logical_bytes": 1,
        },
    )

    with pytest.raises(
        ValueError,
        match="Logical storage mismatch",
    ):
        restore_cache(invalid)


def test_payload_metadata():
    packet = serialize_cache(make_cache())

    assert (
        packet.metadata["payload_bytes"]
        == len(packet.payload)
    )

    assert len(packet.sha256) == 64

    assert packet.metadata["serialization_ms"] >= 0
    assert packet.metadata["conversion_ms"] >= 0
