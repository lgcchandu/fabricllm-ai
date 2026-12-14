"""Analytical distributed communication cost models."""

from dataclasses import dataclass, asdict
import math
from numbers import Real


ALGORITHMS = {
    "point_to_point": ("direct",),
    "allreduce": ("ring", "tree"),
    "allgather": ("ring",),
    "reduce_scatter": ("ring",),
}


def validate_positive(name, value):

    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(
            f"{name} must be positive and finite"
        )

    return float(value)


@dataclass(frozen=True)
class NetworkSpec:

    bandwidth_gbps: float = 100.0
    startup_latency_us: float = 2.0
    efficiency: float = 0.85

    def __post_init__(self):

        validate_positive(
            "bandwidth_gbps",
            self.bandwidth_gbps,
        )

        validate_positive(
            "startup_latency_us",
            self.startup_latency_us,
        )

        validate_positive(
            "efficiency",
            self.efficiency,
        )

        if self.efficiency > 1:
            raise ValueError(
                "Efficiency cannot exceed one"
            )

    @property
    def effective_bandwidth_bytes_per_second(self):

        return (
            self.bandwidth_gbps
            * 1_000_000_000
            / 8
            * self.efficiency
        )

    @property
    def startup_latency_seconds(self):

        return self.startup_latency_us / 1_000_000

    def snapshot(self):

        return asdict(self)


@dataclass(frozen=True)
class CollectiveResult:

    operation: str
    algorithm: str
    workers: int
    message_bytes: int
    communication_steps: int
    critical_path_bytes: float
    startup_seconds: float
    serialization_seconds: float
    total_seconds: float

    @property
    def total_ms(self):

        return self.total_seconds * 1000

    @property
    def effective_payload_gbps(self):

        if self.total_seconds == 0:
            return None

        return (
            self.message_bytes
            * 8
            / self.total_seconds
            / 1_000_000_000
        )

    def snapshot(self):

        return {
            **asdict(self),
            "total_ms": self.total_ms,
            "effective_payload_gbps": (
                self.effective_payload_gbps
            ),
        }


def model_collective(
    operation,
    algorithm,
    workers,
    message_bytes,
    network,
):
    """Model idealized critical-path communication cost.

    For AllGather, message_bytes denotes the final
    gathered payload.

    For ReduceScatter and AllReduce, message_bytes
    denotes the initial full input payload.

    Tree AllReduce uses a full-message reduction
    followed by a full-message broadcast.

    The model excludes network contention, reduction
    compute cost, packet overhead and retransmissions.
    """

    if operation not in ALGORITHMS:
        raise ValueError("Unsupported operation")

    if algorithm not in ALGORITHMS[operation]:
        raise ValueError("Unsupported algorithm")

    if (
        isinstance(workers, bool)
        or not isinstance(workers, int)
        or workers < 1
    ):
        raise ValueError("Invalid worker count")

    if (
        isinstance(message_bytes, bool)
        or not isinstance(message_bytes, int)
        or message_bytes < 1
    ):
        raise ValueError("Invalid message size")

    if not isinstance(network, NetworkSpec):
        raise TypeError("Expected NetworkSpec")

    if operation == "point_to_point":

        if workers != 2:
            raise ValueError(
                "Point-to-point requires two workers"
            )

        steps = 1
        path_bytes = float(message_bytes)

    elif workers == 1:

        steps = 0
        path_bytes = 0.0

    elif algorithm == "ring":

        phases = (
            2 if operation == "allreduce"
            else 1
        )

        steps = phases * (workers - 1)

        path_bytes = (
            phases
            * (workers - 1)
            / workers
            * message_bytes
        )

    elif algorithm == "tree":

        depth = math.ceil(math.log2(workers))

        steps = 2 * depth

        path_bytes = (
            steps * message_bytes
        )

    else:
        raise ValueError("Unsupported configuration")

    startup = (
        steps * network.startup_latency_seconds
    )

    serialization = (
        path_bytes
        / network.effective_bandwidth_bytes_per_second
    )

    return CollectiveResult(
        operation=operation,
        algorithm=algorithm,
        workers=workers,
        message_bytes=message_bytes,
        communication_steps=steps,
        critical_path_bytes=path_bytes,
        startup_seconds=startup,
        serialization_seconds=serialization,
        total_seconds=startup + serialization,
    )


def compare_collective_algorithms(
    workers,
    message_bytes,
    network,
):

    ring = model_collective(
        "allreduce",
        "ring",
        workers,
        message_bytes,
        network,
    )

    tree = model_collective(
        "allreduce",
        "tree",
        workers,
        message_bytes,
        network,
    )

    difference = (
        tree.total_seconds
        - ring.total_seconds
    )

    if math.isclose(
        ring.total_seconds,
        tree.total_seconds,
        rel_tol=1e-12,
        abs_tol=1e-15,
    ):
        winner = "tie"

    elif difference > 0:
        winner = "ring"

    else:
        winner = "tree"

    return {
        "ring": ring.snapshot(),
        "tree": tree.snapshot(),
        "lower_latency_algorithm": winner,
        "tree_minus_ring_ms": difference * 1000,
    }
