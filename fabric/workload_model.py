"""Reproducible adaptive fabric scheduling workloads."""

from dataclasses import dataclass, asdict
import hashlib
import json
import math
import random

from offload.host_model import (
    HostSpec,
    model_host_execution,
)


PAYLOADS = (
    4096,
    65536,
    1048576,
    16777216,
    67108864,
)

DISTRIBUTIONS = (
    "uniform",
    "mixed",
    "bursty",
    "phase_changing",
)


@dataclass(frozen=True)
class FabricRequest:

    request_id: str

    arrival_us: float

    payload_bytes: int

    precision: str

    priority: int

    deadline_us: float

    tenant_id: str

    def __post_init__(self):

        if not self.request_id:
            raise ValueError(
                "Request ID cannot be empty"
            )

        if (
            not math.isfinite(self.arrival_us)
            or self.arrival_us < 0
        ):
            raise ValueError(
                "Invalid arrival time"
            )

        if (
            isinstance(self.payload_bytes, bool)
            or not isinstance(
                self.payload_bytes,
                int,
            )
            or self.payload_bytes <= 0
        ):
            raise ValueError(
                "Invalid payload size"
            )

        if self.precision not in (
            "float32",
            "float16",
        ):
            raise ValueError(
                "Unsupported precision"
            )

        if self.priority not in (
            1,
            2,
            3,
        ):
            raise ValueError(
                "Invalid priority"
            )

        if (
            not math.isfinite(self.deadline_us)
            or self.deadline_us <= 0
        ):
            raise ValueError(
                "Invalid deadline"
            )

        if not self.tenant_id:
            raise ValueError(
                "Tenant ID cannot be empty"
            )

    @property
    def absolute_deadline_us(self):

        return (
            self.arrival_us
            + self.deadline_us
        )

    def snapshot(self):

        return asdict(self)


def trace_sha256(requests):

    content = json.dumps(
        [
            request.snapshot()
            for request in requests
        ],
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )

    return hashlib.sha256(
        content.encode("utf-8")
    ).hexdigest()


def reference_service_us():

    """Fixed FP32 host reference service demand."""

    spec = HostSpec(
        cores=1
    )

    return sum(
        model_host_execution(
            payload,
            spec,
        ).cpu_service_us
        for payload in PAYLOADS
    ) / len(PAYLOADS)


def select_payload(
    rng,
    distribution,
    index,
    request_count,
):

    if distribution in (
        "uniform",
        "bursty",
    ):

        return rng.choice(
            PAYLOADS
        )

    if distribution == "mixed":

        return rng.choices(
            PAYLOADS,
            weights=[
                35,
                25,
                20,
                15,
                5,
            ],
            k=1,
        )[0]

    if index < request_count // 3:

        return rng.choice(
            PAYLOADS[:2]
        )

    if index < (
        2 * request_count // 3
    ):

        return rng.choice(
            PAYLOADS[2:]
        )

    return rng.choice(
        PAYLOADS
    )


def generate_workload(
    request_count: int = 200,
    offered_load: float = 0.9,
    distribution: str = "uniform",
    precision: str = "float32",
    seed: int = 42,
    reference_cores: int = 4,
    burst_size: int = 25,
):

    if (
        isinstance(request_count, bool)
        or not isinstance(request_count, int)
        or request_count < 1
    ):
        raise ValueError(
            "Invalid request count"
        )

    if (
        not math.isfinite(offered_load)
        or offered_load <= 0
    ):
        raise ValueError(
            "Invalid offered load"
        )

    if distribution not in DISTRIBUTIONS:
        raise ValueError(
            "Unknown workload distribution"
        )

    if precision not in (
        "float32",
        "float16",
    ):
        raise ValueError(
            "Unsupported precision"
        )

    for value in (
        reference_cores,
        burst_size,
    ):

        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value < 1
        ):
            raise ValueError(
                "Invalid workload parameter"
            )

    payload_rng = random.Random(
        seed
    )

    arrival_rng = random.Random(
        seed + 1_000_003
    )

    priority_rng = random.Random(
        seed + 2_000_003
    )

    reference_rate = (
        reference_cores
        / reference_service_us()
    )

    target_rate = (
        reference_rate
        * offered_load
    )

    requests = []

    arrival_us = 0.0

    for index in range(
        request_count
    ):

        rate = target_rate

        if distribution == "bursty":

            phase = (
                index // burst_size
            ) % 2

            if phase == 0:

                rate *= 2.0

            else:

                rate *= 2.0 / 3.0

        if index > 0:

            arrival_us += (
                arrival_rng.expovariate(
                    rate
                )
            )

        payload = select_payload(
            payload_rng,
            distribution,
            index,
            request_count,
        )

        if precision == "float16":

            payload //= 2

        priority = priority_rng.choices(
            [1, 2, 3],
            weights=[50, 35, 15],
            k=1,
        )[0]

        deadlines = {
            1: 50_000.0,
            2: 20_000.0,
            3: 5_000.0,
        }

        request = FabricRequest(
            request_id=f"R{index:06d}",
            arrival_us=arrival_us,
            payload_bytes=payload,
            precision=precision,
            priority=priority,
            deadline_us=deadlines[priority],
            tenant_id=f"T{index % 4}",
        )

        requests.append(request)

    return tuple(requests)
