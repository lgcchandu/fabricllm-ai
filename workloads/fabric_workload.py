"""Reproducible concurrent KV-cache transfer workloads."""

from dataclasses import dataclass
import hashlib
import json
import math
import random

from interconnect.fabric_scheduler import (
    TransferRequest,
)
from interconnect.pcie_model import PCIeLinkSpec
from memory.tier_model import kv_cache_bytes


@dataclass(frozen=True)
class FabricWorkload:
    """Precision-aware open-loop transfer trace."""

    workload_id: str
    worker_count: int
    offered_load: float
    precision: str
    seed: int
    requests: tuple
    logical_dimensions: tuple
    reference_bandwidth_bytes_s: float
    reference_fixed_latency_ns: float

    @property
    def total_payload_bytes(self):
        return sum(
            request.payload_bytes
            for request in self.requests
        )

    @property
    def request_count(self):
        return len(self.requests)

    def trace_sha256(self):
        """Hash precision-independent request properties."""

        payload = {
            "worker_count": self.worker_count,
            "offered_load": self.offered_load,
            "seed": self.seed,
            "reference_bandwidth_bytes_s": (
                self.reference_bandwidth_bytes_s
            ),
            "reference_fixed_latency_ns": (
                self.reference_fixed_latency_ns
            ),
            "requests": [
                {
                    "request_id": request.request_id,
                    "worker_id": request.worker_id,
                    "arrival_ns": request.arrival_ns,
                    "sequence_length": dimensions[0],
                    "batch_size": dimensions[1],
                }
                for request, dimensions in zip(
                    self.requests,
                    self.logical_dimensions,
                )
            ],
        }

        encoded = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")

        return hashlib.sha256(encoded).hexdigest()


def generate_fabric_workload(
    worker_count=4,
    offered_load=0.9,
    precision="float32",
    request_count=200,
    seed=42,
    reference_link=None,
    reference_bandwidth_bytes_s=None,
):
    """Generate a matched open-loop workload.

    Aggregate arrivals follow a Poisson process.
    Worker identities are sampled uniformly.

    Offered load is defined relative to expected
    FP32 serialization and per-request setup cost.

    FP16 uses the same arrival times and logical
    dimensions, with half the tensor payload bytes.
    """

    if (
        type(worker_count) is not int
        or worker_count <= 0
    ):
        raise ValueError("Invalid worker count.")

    if (
        not math.isfinite(offered_load)
        or offered_load <= 0
    ):
        raise ValueError("Invalid offered load.")

    if precision not in ("float32", "float16"):
        raise ValueError("Unsupported precision.")

    if (
        type(request_count) is not int
        or request_count <= 0
    ):
        raise ValueError("Invalid request count.")

    if type(seed) is not int or seed < 0:
        raise ValueError("Invalid random seed.")

    link = (
        PCIeLinkSpec()
        if reference_link is None
        else reference_link
    )

    bandwidth = (
        link.effective_bandwidth_bytes_s
        if reference_bandwidth_bytes_s is None
        else reference_bandwidth_bytes_s
    )

    if not math.isfinite(bandwidth) or bandwidth <= 0:
        raise ValueError(
            "Invalid reference bandwidth."
        )

    sequence_lengths = (
        32,
        64,
        128,
        256,
        512,
    )

    batch_sizes = (1, 2, 4)

    possible_sizes = [
        kv_cache_bytes(
            sequence_length=length,
            batch_size=batch,
            precision="float32",
        )
        for length in sequence_lengths
        for batch in batch_sizes
    ]

    expected_fp32_bytes = (
        sum(possible_sizes)
        / len(possible_sizes)
    )

    expected_service_ns = (
        expected_fp32_bytes
        / bandwidth
        * 1e9
        + link.fixed_latency_ns
    )

    arrival_rate_per_ns = (
        offered_load / expected_service_ns
    )

    rng = random.Random(seed)

    requests = []
    dimensions = []

    arrival_ns = 0.0

    for index in range(request_count):
        if index > 0:
            arrival_ns += rng.expovariate(
                arrival_rate_per_ns
            )

        worker_id = rng.randrange(worker_count)

        sequence_length = rng.choice(
            sequence_lengths
        )

        batch_size = rng.choice(batch_sizes)

        payload_bytes = kv_cache_bytes(
            sequence_length=sequence_length,
            batch_size=batch_size,
            precision=precision,
        )

        requests.append(
            TransferRequest(
                request_id=f"transfer_{index:06d}",
                worker_id=worker_id,
                arrival_ns=arrival_ns,
                payload_bytes=payload_bytes,
            )
        )

        dimensions.append((
            sequence_length,
            batch_size,
        ))

    return FabricWorkload(
        workload_id=(
            f"workers{worker_count}_"
            f"load{offered_load}_"
            f"{precision}_seed{seed}"
        ),
        worker_count=worker_count,
        offered_load=offered_load,
        precision=precision,
        seed=seed,
        requests=tuple(requests),
        logical_dimensions=tuple(dimensions),
        reference_bandwidth_bytes_s=bandwidth,
        reference_fixed_latency_ns=(
            link.fixed_latency_ns
        ),
    )
