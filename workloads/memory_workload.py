"""Reproducible synthetic KV-cache access traces."""

from dataclasses import dataclass
import hashlib
import json
import random

from memory.tier_model import kv_cache_bytes


@dataclass(frozen=True)
class BlockSpec:
    block_id: str
    request_id: str
    sequence_length: int
    batch_size: int
    precision: str
    size_bytes: int


@dataclass(frozen=True)
class MemoryWorkload:
    workload_id: str
    distribution: str
    seed: int
    blocks: tuple
    accesses: tuple
    precision: str
    pressure: float
    reference_capacity_bytes: int

    @property
    def total_logical_bytes(self):
        return sum(
            block.size_bytes
            for block in self.blocks
        )

    @property
    def actual_pressure(self):
        return (
            self.total_logical_bytes
            / self.reference_capacity_bytes
        )

    def trace_sha256(self):
        """Hash the precision-independent access trace."""

        payload = {
            "distribution": self.distribution,
            "seed": self.seed,
            "blocks": [
                {
                    "block_id": block.block_id,
                    "sequence_length": (
                        block.sequence_length
                    ),
                    "batch_size": block.batch_size,
                }
                for block in self.blocks
            ],
            "accesses": self.accesses,
        }

        encoded = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")

        return hashlib.sha256(
            encoded
        ).hexdigest()


def generate_memory_workload(
    reference_capacity_bytes,
    pressure=1.0,
    precision="float32",
    distribution="zipf",
    access_count=2000,
    seed=42,
    zipf_alpha=1.1,
    burst_length=100,
):
    """Generate deterministic synthetic cache workloads.

    Pressure is defined using FP32 reference bytes.
    FP16 uses the same logical requests and access trace,
    but requires half the logical storage.
    """

    if (
        type(reference_capacity_bytes) is not int
        or reference_capacity_bytes <= 0
    ):
        raise ValueError("Invalid reference capacity.")

    if pressure not in (0.5, 1.0, 1.5, 2.0):
        raise ValueError("Unsupported pressure level.")

    if precision not in ("float32", "float16"):
        raise ValueError("Unsupported precision.")

    if distribution not in (
        "uniform",
        "zipf",
        "bursty",
    ):
        raise ValueError("Unsupported distribution.")

    if (
        type(access_count) is not int
        or access_count <= 0
    ):
        raise ValueError("Invalid access count.")

    if type(seed) is not int or seed < 0:
        raise ValueError("Invalid random seed.")

    if not 0 < zipf_alpha <= 5:
        raise ValueError("Invalid Zipf alpha.")

    if (
        type(burst_length) is not int
        or burst_length <= 0
    ):
        raise ValueError("Invalid burst length.")

    rng = random.Random(seed)

    target_bytes = int(
        reference_capacity_bytes * pressure
    )

    reference_bytes = 0
    blocks = []

    # Fixed model geometry matching E01 and E02.
    sequence_lengths = (
        32,
        64,
        128,
        256,
        512,
    )

    batch_sizes = (1, 2, 4)

    while reference_bytes < target_bytes:
        index = len(blocks)

        sequence_length = rng.choice(
            sequence_lengths
        )

        batch_size = rng.choice(
            batch_sizes
        )

        fp32_bytes = kv_cache_bytes(
            sequence_length=sequence_length,
            batch_size=batch_size,
            precision="float32",
        )

        actual_bytes = kv_cache_bytes(
            sequence_length=sequence_length,
            batch_size=batch_size,
            precision=precision,
        )

        blocks.append(
            BlockSpec(
                block_id=f"block_{index:05d}",
                request_id=f"request_{index:05d}",
                sequence_length=sequence_length,
                batch_size=batch_size,
                precision=precision,
                size_bytes=actual_bytes,
            )
        )

        reference_bytes += fp32_bytes

    block_ids = [
        block.block_id
        for block in blocks
    ]

    # Shuffle popularity rankings so allocation order
    # does not directly determine access popularity.
    popularity = block_ids.copy()
    rng.shuffle(popularity)

    if distribution == "uniform":
        accesses = [
            rng.choice(block_ids)
            for _ in range(access_count)
        ]

    elif distribution == "zipf":
        weights = [
            1.0 / ((rank + 1) ** zipf_alpha)
            for rank in range(len(popularity))
        ]

        accesses = rng.choices(
            popularity,
            weights=weights,
            k=access_count,
        )

    else:
        accesses = []

        hot_count = max(
            1,
            len(block_ids) // 10,
        )

        hot_blocks = []

        for index in range(access_count):
            if index % burst_length == 0:
                hot_blocks = rng.sample(
                    block_ids,
                    hot_count,
                )

            if rng.random() < 0.8:
                block_id = rng.choice(hot_blocks)

            else:
                block_id = rng.choice(block_ids)

            accesses.append(block_id)

    return MemoryWorkload(
        workload_id=(
            f"{distribution}_"
            f"pressure{pressure}_"
            f"{precision}_seed{seed}"
        ),
        distribution=distribution,
        seed=seed,
        blocks=tuple(blocks),
        accesses=tuple(accesses),
        precision=precision,
        pressure=pressure,
        reference_capacity_bytes=(
            reference_capacity_bytes
        ),
    )
