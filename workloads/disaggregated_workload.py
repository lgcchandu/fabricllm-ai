"""Deterministic workloads for E06 inference simulation."""

from dataclasses import dataclass
import hashlib
import json
import math
import random

from disaggregated.request import (
    InferenceRequest,
    validate_positive_integer,
)


NS_PER_SECOND = 1_000_000_000

PROMPT_LENGTHS = (32, 64, 128, 256, 512)
OUTPUT_LENGTHS = (16, 32, 64, 128)

SUPPORTED_DISTRIBUTIONS = (
    "uniform",
    "mixed",
    "bursty",
)


def _validate_positive_number(name, value):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(
            f"{name} must be finite and positive"
        )


@dataclass(frozen=True)
class DisaggregatedWorkload:
    """Immutable logical inference workload."""

    workload_id: str
    worker_count: int
    offered_load: float
    distribution: str
    seed: int
    reference_service_ms: float
    requests: tuple

    @property
    def request_count(self):
        return len(self.requests)

    @property
    def total_prompt_tokens(self):
        return sum(
            request.prompt_tokens
            for request in self.requests
        )

    @property
    def total_output_tokens(self):
        return sum(
            request.output_tokens
            for request in self.requests
        )

    @property
    def reference_capacity_rps(self):
        return (
            self.worker_count
            * 1000.0
            / self.reference_service_ms
        )

    @property
    def target_arrival_rate_rps(self):
        return (
            self.reference_capacity_rps
            * self.offered_load
        )

    @property
    def trace_sha256(self):
        """Fingerprint the logical request trace only."""

        records = [
            request.snapshot()
            for request in self.requests
        ]

        payload = json.dumps(
            records,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")

        return hashlib.sha256(payload).hexdigest()

    def snapshot(self):

        return {
            "experiment_id": "E06",
            "workload_id": self.workload_id,
            "worker_count": self.worker_count,
            "offered_load": self.offered_load,
            "distribution": self.distribution,
            "seed": self.seed,
            "reference_service_ms":
                self.reference_service_ms,
            "reference_capacity_rps":
                self.reference_capacity_rps,
            "target_arrival_rate_rps":
                self.target_arrival_rate_rps,
            "request_count": self.request_count,
            "total_prompt_tokens":
                self.total_prompt_tokens,
            "total_output_tokens":
                self.total_output_tokens,
            "trace_sha256": self.trace_sha256,
            "requests": [
                request.snapshot()
                for request in self.requests
            ],
        }


def _sample_lengths(rng, distribution):
    """Sample logical prompt and generation lengths."""

    if distribution in ("uniform", "bursty"):
        return (
            rng.choice(PROMPT_LENGTHS),
            rng.choice(OUTPUT_LENGTHS),
        )

    # Mixed workload:
    # 40% short requests
    # 40% prefill-heavy requests
    # 20% decode-heavy requests

    selector = rng.random()

    if selector < 0.4:
        return (
            rng.choice((32, 64)),
            rng.choice((16, 32)),
        )

    if selector < 0.8:
        return (
            rng.choice((256, 512)),
            rng.choice((16, 32)),
        )

    return (
        rng.choice((32, 64, 128)),
        rng.choice((64, 128)),
    )


def _sample_interarrival_ns(
    rng,
    target_rate_rps,
    distribution,
    interval_index,
    burst_length,
):
    """Generate an exponential interarrival interval."""

    rate = target_rate_rps

    if distribution == "bursty":

        # Alternate equal numbers of intervals
        # between high-rate and low-rate phases.
        #
        # High phase: 2 * target rate
        # Low phase: (2 / 3) * target rate
        #
        # Equal interval counts produce the target
        # expected mean interarrival duration.

        phase = (
            interval_index // burst_length
        ) % 2

        if phase == 0:
            rate *= 2.0
        else:
            rate *= 2.0 / 3.0

    return (
        rng.expovariate(rate)
        * NS_PER_SECOND
    )


def validate_workload(workload):
    """Validate request conservation and trace ordering."""

    if not workload.requests:
        raise ValueError(
            "Workload must contain at least one request"
        )

    if not isinstance(workload.requests, tuple):
        raise ValueError(
            "Workload requests must be immutable"
        )

    seen = set()
    previous_arrival = -1.0

    for request in workload.requests:

        if not isinstance(request, InferenceRequest):
            raise ValueError(
                "Invalid request object"
            )

        if request.request_id in seen:
            raise ValueError(
                "Duplicate request identifier"
            )

        if request.arrival_ns < previous_arrival:
            raise ValueError(
                "Request arrivals are not ordered"
            )

        seen.add(request.request_id)
        previous_arrival = request.arrival_ns

    return True


def generate_disaggregated_workload(
    worker_count=4,
    offered_load=0.9,
    distribution="uniform",
    request_count=200,
    seed=42,
    reference_service_ms=100.0,
    burst_length=25,
):
    """Generate an architecture-independent request trace.

    Offered load is defined relative to a common
    reference worker service time.

    The default service time is an illustrative
    assumption, not a calibrated hardware measurement.
    """

    validate_positive_integer(
        "worker_count", worker_count
    )
    validate_positive_integer(
        "request_count", request_count
    )
    validate_positive_integer(
        "burst_length", burst_length
    )

    _validate_positive_number(
        "offered_load", offered_load
    )
    _validate_positive_number(
        "reference_service_ms",
        reference_service_ms,
    )

    if distribution not in SUPPORTED_DISTRIBUTIONS:
        raise ValueError(
            f"Unsupported distribution: {distribution}"
        )

    if (
        isinstance(seed, bool)
        or not isinstance(seed, int)
    ):
        raise ValueError(
            "seed must be an integer"
        )

    # Independent random streams prevent changes
    # in length sampling from altering arrival draws.

    length_rng = random.Random(seed)
    arrival_rng = random.Random(seed + 1_000_003)

    reference_capacity_rps = (
        worker_count
        * 1000.0
        / reference_service_ms
    )

    target_rate_rps = (
        reference_capacity_rps
        * offered_load
    )

    _validate_positive_number(
        "target_arrival_rate_rps",
        target_rate_rps,
    )

    requests = []
    arrival_ns = 0.0

    for index in range(request_count):

        if index > 0:
            arrival_ns += _sample_interarrival_ns(
                rng=arrival_rng,
                target_rate_rps=target_rate_rps,
                distribution=distribution,
                interval_index=index - 1,
                burst_length=burst_length,
            )

        prompt_tokens, output_tokens = (
            _sample_lengths(
                length_rng,
                distribution,
            )
        )

        request = InferenceRequest(
            request_id=f"inference_{index:06d}",
            arrival_ns=arrival_ns,
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
        )

        requests.append(request)

    workload_id = (
        f"e06_w{worker_count}"
        f"_load{offered_load}"
        f"_{distribution}"
        f"_seed{seed}"
        f"_n{request_count}"
        f"_ref{reference_service_ms}"
        f"_burst{burst_length}"
    )

    workload = DisaggregatedWorkload(
        workload_id=workload_id,
        worker_count=worker_count,
        offered_load=offered_load,
        distribution=distribution,
        seed=seed,
        reference_service_ms=reference_service_ms,
        requests=tuple(requests),
    )

    validate_workload(workload)

    return workload
