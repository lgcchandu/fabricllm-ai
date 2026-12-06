"""KV-cache inspection and analytical memory estimation."""

from typing import Any

import torch


def cache_layers(cache: Any) -> tuple:
    """Normalize supported cache objects into layer pairs."""

    if cache is None:
        raise ValueError("KV cache is missing.")

    if hasattr(cache, "to_legacy_cache"):
        cache = cache.to_legacy_cache()

    if not isinstance(cache, (tuple, list)):
        raise TypeError(
            f"Unsupported cache type: {type(cache).__name__}"
        )

    if not cache:
        raise ValueError("KV cache contains no layers.")

    layers = []

    for index, layer in enumerate(cache):
        if not isinstance(layer, (tuple, list)):
            raise TypeError(f"Invalid cache layer {index}.")

        if len(layer) != 2:
            raise ValueError(
                f"Layer {index} must contain key and value tensors."
            )

        key, value = layer

        if not isinstance(key, torch.Tensor):
            raise TypeError("Cache key must be a tensor.")

        if not isinstance(value, torch.Tensor):
            raise TypeError("Cache value must be a tensor.")

        if key.ndim != 4 or value.ndim != 4:
            raise ValueError(
                "Expected four-dimensional cache tensors."
            )

        if key.shape != value.shape:
            raise ValueError("Key/value shapes differ.")

        if key.dtype != value.dtype:
            raise ValueError("Key/value data types differ.")

        layers.append((key, value))

    return tuple(layers)


def inspect_cache(cache: Any) -> dict[str, Any]:
    """Measure logical tensor bytes and unique storage bytes."""

    layers = cache_layers(cache)

    logical_bytes = 0
    unique_storage_bytes = 0
    seen_storages = set()
    layer_details = []

    for index, (key, value) in enumerate(layers):
        layer_bytes = 0

        for tensor in (key, value):
            tensor_bytes = (
                tensor.numel() * tensor.element_size()
            )

            logical_bytes += tensor_bytes
            layer_bytes += tensor_bytes

            storage = tensor.untyped_storage()

            storage_id = (
                str(tensor.device),
                storage.data_ptr(),
            )

            if storage_id not in seen_storages:
                seen_storages.add(storage_id)
                unique_storage_bytes += storage.nbytes()

        layer_details.append(
            {
                "layer": index,
                "key_shape": list(key.shape),
                "value_shape": list(value.shape),
                "dtype": str(key.dtype),
                "logical_bytes": layer_bytes,
            }
        )

    sequence_lengths = {
        int(key.shape[-2])
        for key, _ in layers
    }

    batch_sizes = {
        int(key.shape[0])
        for key, _ in layers
    }

    if len(sequence_lengths) != 1:
        raise ValueError(
            "Initial implementation requires equal cache lengths."
        )

    if len(batch_sizes) != 1:
        raise ValueError(
            "Initial implementation requires equal batch sizes."
        )

    sequence_length = sequence_lengths.pop()
    batch_size = batch_sizes.pop()

    cached_token_slots = sequence_length * batch_size

    return {
        "num_layers": len(layers),
        "sequence_length": sequence_length,
        "batch_size": batch_size,
        "logical_bytes": logical_bytes,
        "logical_mib": logical_bytes / (1024 ** 2),
        "unique_storage_bytes": unique_storage_bytes,
        "bytes_per_cached_token": (
            logical_bytes / cached_token_slots
            if cached_token_slots > 0
            else None
        ),
        "layers": layer_details,
    }


def theoretical_cache_bytes(
    num_layers: int,
    batch_size: int,
    sequence_length: int,
    num_kv_heads: int,
    head_dim: int,
    bytes_per_element: int,
) -> int:
    """Estimate conventional uncompressed decoder KV storage."""

    dimensions = (
        num_layers,
        batch_size,
        sequence_length,
        num_kv_heads,
        head_dim,
        bytes_per_element,
    )

    if any(
        type(value) is not int or value <= 0
        for value in dimensions
    ):
        raise ValueError(
            "Cache dimensions must be positive integers."
        )

    return (
        2
        * num_layers
        * batch_size
        * sequence_length
        * num_kv_heads
        * head_dim
        * bytes_per_element
    )


def estimate_model_cache_bytes(
    model_config,
    batch_size: int,
    sequence_length: int,
    dtype: torch.dtype = torch.float32,
) -> int:
    """Calculate expected cache bytes from model configuration."""

    num_attention_heads = model_config.num_attention_heads

    num_kv_heads = getattr(
        model_config,
        "num_key_value_heads",
        num_attention_heads,
    )

    if num_kv_heads is None:
        num_kv_heads = num_attention_heads

    head_dim = getattr(model_config, "head_dim", None)

    if head_dim is None:
        if model_config.hidden_size % num_attention_heads:
            raise ValueError(
                "Hidden size is not divisible by attention heads."
            )

        head_dim = (
            model_config.hidden_size // num_attention_heads
        )

    bytes_per_element = torch.empty(
        (),
        dtype=dtype,
    ).element_size()

    return theoretical_cache_bytes(
        num_layers=model_config.num_hidden_layers,
        batch_size=batch_size,
        sequence_length=sequence_length,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        bytes_per_element=bytes_per_element,
    )
