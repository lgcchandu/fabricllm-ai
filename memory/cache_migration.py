"""KV-cache serialization and reduced-precision migration."""

import hashlib
import io
from dataclasses import dataclass
from time import perf_counter_ns
from typing import Any

import torch

from memory.kv_cache import cache_layers, inspect_cache


SUPPORTED_DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
}


def elapsed_ms(start_ns: int) -> float:
    return (perf_counter_ns() - start_ns) / 1_000_000


@dataclass(frozen=True)
class CachePacket:
    payload: bytes
    sha256: str
    metadata: dict[str, Any]


def serialize_cache(
    cache,
    precision: str = "float32",
) -> CachePacket:
    """Convert and serialize a CPU KV cache."""

    if precision not in SUPPORTED_DTYPES:
        raise ValueError(
            f"Unsupported cache precision: {precision}"
        )

    original_info = inspect_cache(cache)
    layers = cache_layers(cache)

    target_dtype = SUPPORTED_DTYPES[precision]

    start = perf_counter_ns()

    converted = []

    for key, value in layers:
        if (
            key.device.type != "cpu"
            or value.device.type != "cpu"
        ):
            raise ValueError(
                "Initial migration supports CPU caches only."
            )

        converted.append(
            (
                key.detach()
                .to(dtype=target_dtype)
                .contiguous()
                .clone(),

                value.detach()
                .to(dtype=target_dtype)
                .contiguous()
                .clone(),
            )
        )

    converted = tuple(converted)

    conversion_ms = elapsed_ms(start)

    converted_info = inspect_cache(converted)

    buffer = io.BytesIO()

    start = perf_counter_ns()

    torch.save(converted, buffer)

    payload = buffer.getvalue()

    serialization_ms = elapsed_ms(start)

    start = perf_counter_ns()

    checksum = hashlib.sha256(payload).hexdigest()

    checksum_ms = elapsed_ms(start)

    original_bytes = original_info["logical_bytes"]
    converted_bytes = converted_info["logical_bytes"]

    metadata = {
        "precision": precision,
        "num_layers": original_info["num_layers"],
        "batch_size": original_info["batch_size"],
        "sequence_length": original_info[
            "sequence_length"
        ],
        "original_logical_bytes": original_bytes,
        "converted_logical_bytes": converted_bytes,
        "payload_bytes": len(payload),
        "logical_storage_reduction_percent": (
            100 * (original_bytes - converted_bytes)
            / original_bytes
            if original_bytes > 0
            else None
        ),
        "conversion_ms": conversion_ms,
        "serialization_ms": serialization_ms,
        "checksum_ms": checksum_ms,
    }

    return CachePacket(
        payload=payload,
        sha256=checksum,
        metadata=metadata,
    )


def restore_cache(
    packet: CachePacket,
    restore_dtype: torch.dtype = torch.float32,
):
    """Verify and restore serialized cache tensors."""

    if not isinstance(packet, CachePacket):
        raise TypeError("Expected a CachePacket.")

    if restore_dtype not in (
        torch.float32,
        torch.float16,
    ):
        raise ValueError(
            "Unsupported restoration dtype."
        )

    start = perf_counter_ns()

    actual_checksum = hashlib.sha256(
        packet.payload
    ).hexdigest()

    if actual_checksum != packet.sha256:
        raise ValueError(
            "Cache payload checksum mismatch."
        )

    verification_ms = elapsed_ms(start)

    start = perf_counter_ns()

    loaded = torch.load(
        io.BytesIO(packet.payload),
        map_location="cpu",
        weights_only=True,
    )

    deserialization_ms = elapsed_ms(start)

    layers = cache_layers(loaded)
    loaded_info = inspect_cache(layers)

    if (
        loaded_info["num_layers"]
        != packet.metadata["num_layers"]
    ):
        raise ValueError("Layer count mismatch.")

    if (
        loaded_info["batch_size"]
        != packet.metadata["batch_size"]
    ):
        raise ValueError("Batch size mismatch.")

    if (
        loaded_info["sequence_length"]
        != packet.metadata["sequence_length"]
    ):
        raise ValueError("Sequence length mismatch.")

    if (
        loaded_info["logical_bytes"]
        != packet.metadata["converted_logical_bytes"]
    ):
        raise ValueError("Logical storage mismatch.")

    expected_dtype = SUPPORTED_DTYPES[
        packet.metadata["precision"]
    ]

    for key, value in layers:
        if (
            key.dtype != expected_dtype
            or value.dtype != expected_dtype
        ):
            raise ValueError("Payload dtype mismatch.")

    start = perf_counter_ns()

    restored = tuple(
        (
            key.to(dtype=restore_dtype),
            value.to(dtype=restore_dtype),
        )
        for key, value in layers
    )

    restoration_ms = elapsed_ms(start)

    return restored, {
        "checksum_verified": True,
        "verification_ms": verification_ms,
        "deserialization_ms": deserialization_ms,
        "restoration_ms": restoration_ms,
        "restored_cache": inspect_cache(restored),
    }


def compare_caches(reference, candidate):
    """Measure numerical differences between caches."""

    reference_layers = cache_layers(reference)
    candidate_layers = cache_layers(candidate)

    if len(reference_layers) != len(candidate_layers):
        raise ValueError("Layer count mismatch.")

    maximum_error = 0.0
    total_absolute_error = 0.0
    total_squared_error = 0.0
    element_count = 0
    exact_match = True

    for original_layer, restored_layer in zip(
        reference_layers,
        candidate_layers,
    ):
        for original, restored in zip(
            original_layer,
            restored_layer,
        ):
            if original.shape != restored.shape:
                raise ValueError("Tensor shape mismatch.")

            original = original.detach().cpu().double()
            restored = restored.detach().cpu().double()

            if not torch.isfinite(original).all():
                raise ValueError(
                    "Reference contains nonfinite values."
                )

            if not torch.isfinite(restored).all():
                raise ValueError(
                    "Candidate contains nonfinite values."
                )

            difference = (original - restored).abs()

            if difference.numel() == 0:
                continue

            maximum_error = max(
                maximum_error,
                difference.max().item(),
            )

            total_absolute_error += (
                difference.sum().item()
            )

            total_squared_error += (
                difference.square().sum().item()
            )

            element_count += difference.numel()

            exact_match = (
                exact_match
                and torch.equal(original, restored)
            )

    if element_count == 0:
        raise ValueError("No cache elements to compare.")

    return {
        "exact_match": exact_match,
        "element_count": element_count,
        "maximum_absolute_error": maximum_error,
        "mean_absolute_error": (
            total_absolute_error / element_count
        ),
        "root_mean_squared_error": (
            total_squared_error / element_count
        ) ** 0.5,
    }
