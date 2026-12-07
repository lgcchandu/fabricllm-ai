"""E04: Configurable heterogeneous memory tier model."""

from dataclasses import dataclass, field
import math


KiB = 1024
MiB = 1024 ** 2
GiB = 1024 ** 3


@dataclass(frozen=True)
class TierSpec:
    """Immutable specification of a simulated memory tier."""

    name: str
    capacity_bytes: int
    bandwidth_gib_per_second: float
    latency_ns: float

    def __post_init__(self):
        if not self.name:
            raise ValueError("Tier name is required.")

        if (
            type(self.capacity_bytes) is not int
            or self.capacity_bytes <= 0
        ):
            raise ValueError("Invalid tier capacity.")

        if (
            not math.isfinite(
                self.bandwidth_gib_per_second
            )
            or self.bandwidth_gib_per_second <= 0
        ):
            raise ValueError("Invalid tier bandwidth.")

        if (
            not math.isfinite(self.latency_ns)
            or self.latency_ns < 0
        ):
            raise ValueError("Invalid tier latency.")

    def access_time_ns(self, size_bytes):
        """Modeled base latency plus payload service time."""

        if (
            type(size_bytes) is not int
            or size_bytes <= 0
        ):
            raise ValueError("Invalid access size.")

        transfer_ns = (
            size_bytes
            / (self.bandwidth_gib_per_second * GiB)
            * 1e9
        )

        return self.latency_ns + transfer_ns


@dataclass
class CacheBlock:
    """Metadata for a simulated KV-cache block."""

    block_id: str
    request_id: str
    size_bytes: int
    precision: str
    created_at: int
    last_access: int
    access_count: int = 0

    def __post_init__(self):
        if not self.block_id or not self.request_id:
            raise ValueError("Block identifiers required.")

        if (
            type(self.size_bytes) is not int
            or self.size_bytes <= 0
        ):
            raise ValueError("Invalid block size.")

        if self.precision not in ("float32", "float16"):
            raise ValueError("Unsupported precision.")

        if (
            self.created_at < 0
            or self.last_access < self.created_at
            or self.access_count < 0
        ):
            raise ValueError("Invalid access metadata.")

    def touch(self, timestamp):
        if timestamp < self.last_access:
            raise ValueError("Timestamp moved backward.")

        self.last_access = timestamp
        self.access_count += 1


@dataclass
class MemoryTier:
    """Capacity-accounted simulated memory storage."""

    spec: TierSpec

    blocks: dict[str, CacheBlock] = field(
        default_factory=dict
    )

    _used_bytes: int = field(
        default=0,
        init=False,
        repr=False,
    )

    def __post_init__(self):
        self._used_bytes = sum(
            block.size_bytes
            for block in self.blocks.values()
        )

        self.validate()

    @property
    def used_bytes(self):
        return self._used_bytes

    @property
    def free_bytes(self):
        return (
            self.spec.capacity_bytes
            - self._used_bytes
        )

    @property
    def utilization_percent(self):
        return (
            100.0
            * self._used_bytes
            / self.spec.capacity_bytes
        )

    def can_fit(self, size_bytes):
        return (
            type(size_bytes) is int
            and size_bytes > 0
            and size_bytes <= self.free_bytes
        )

    def contains(self, block_id):
        return block_id in self.blocks

    def insert(self, block):
        if block.block_id in self.blocks:
            raise ValueError("Duplicate cache block.")

        if not self.can_fit(block.size_bytes):
            raise MemoryError(
                f"Insufficient capacity in "
                f"{self.spec.name}."
            )

        self.blocks[block.block_id] = block
        self._used_bytes += block.size_bytes

    def remove(self, block_id):
        if block_id not in self.blocks:
            raise KeyError(block_id)

        block = self.blocks.pop(block_id)
        self._used_bytes -= block.size_bytes

        return block

    def get(self, block_id):
        return self.blocks[block_id]

    def choose_victim(self, policy="lru"):
        if not self.blocks:
            raise MemoryError("No eviction candidate.")

        if policy == "lru":
            key = lambda block: (
                block.last_access,
                block.created_at,
                block.block_id,
            )

        elif policy == "lfu":
            key = lambda block: (
                block.access_count,
                block.last_access,
                block.block_id,
            )

        elif policy == "fifo":
            key = lambda block: (
                block.created_at,
                block.block_id,
            )

        else:
            raise ValueError(
                f"Unknown eviction policy: {policy}"
            )

        return min(
            self.blocks.values(),
            key=key,
        )

    def validate(self):
        calculated = sum(
            block.size_bytes
            for block in self.blocks.values()
        )

        if calculated != self._used_bytes:
            raise RuntimeError(
                "Memory accounting mismatch."
            )

        if not (
            0 <= self._used_bytes
            <= self.spec.capacity_bytes
        ):
            raise RuntimeError(
                "Tier capacity invariant violated."
            )

        for block_id, block in self.blocks.items():
            if block_id != block.block_id:
                raise RuntimeError(
                    "Block identifier mismatch."
                )

        return True

    def snapshot(self):
        return {
            "name": self.spec.name,
            "capacity_bytes": (
                self.spec.capacity_bytes
            ),
            "used_bytes": self.used_bytes,
            "free_bytes": self.free_bytes,
            "utilization_percent": (
                self.utilization_percent
            ),
            "block_count": len(self.blocks),
            "bandwidth_gib_per_second": (
                self.spec.bandwidth_gib_per_second
            ),
            "latency_ns": self.spec.latency_ns,
        }


def default_tier_specs():
    """Illustrative simulation parameters, not hardware specs."""

    return [
        TierSpec(
            name="sram",
            capacity_bytes=8 * MiB,
            bandwidth_gib_per_second=1000.0,
            latency_ns=5.0,
        ),
        TierSpec(
            name="hbm",
            capacity_bytes=128 * MiB,
            bandwidth_gib_per_second=500.0,
            latency_ns=100.0,
        ),
        TierSpec(
            name="host_dram",
            capacity_bytes=512 * MiB,
            bandwidth_gib_per_second=40.0,
            latency_ns=130.0,
        ),
        TierSpec(
            name="cxl",
            capacity_bytes=2 * GiB,
            bandwidth_gib_per_second=25.0,
            latency_ns=300.0,
        ),
    ]


def kv_cache_bytes(
    sequence_length,
    batch_size=1,
    num_layers=24,
    num_kv_heads=2,
    head_dim=64,
    precision="float32",
):
    """Calculate logical KV-cache tensor storage."""

    dimensions = (
        sequence_length,
        batch_size,
        num_layers,
        num_kv_heads,
        head_dim,
    )

    if any(
        type(value) is not int or value <= 0
        for value in dimensions
    ):
        raise ValueError("Invalid cache dimensions.")

    precision_bytes = {
        "float32": 4,
        "float16": 2,
    }

    if precision not in precision_bytes:
        raise ValueError("Unsupported precision.")

    return (
        2
        * num_layers
        * batch_size
        * sequence_length
        * num_kv_heads
        * head_dim
        * precision_bytes[precision]
    )
