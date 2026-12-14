"""Discrete-event network contention simulation.

Experiment: E08
Project: FabricLLM AI

The simulator represents a shared serialized network
resource with FIFO scheduling.

It does not implement physical TCP congestion control,
RoCEv2 flow control, PFC, ECN or packet-level routing.
"""

from dataclasses import dataclass, asdict
import math
import random
import statistics

from interconnect.rdma_model import (
    SUPPORTED_PROTOCOLS,
    REGISTRATION_MODES,
    RDMANetworkSpec,
    validate_integer,
    validate_number,
)

from interconnect.roce_model import (
    PacketizationSpec,
    evaluate_packetized_transfer,
)


US_PER_SECOND = 1_000_000


@dataclass(frozen=True)
class NetworkTransferRequest:
    """Immutable network transfer request."""

    request_id: str

    arrival_us: float

    payload_bytes: int

    worker_id: int = 0

    def __post_init__(self):

        if (
            not isinstance(self.request_id, str)
            or not self.request_id.strip()
        ):

            raise ValueError(
                "Request ID must be nonempty"
            )

        validate_number(
            "arrival_us",
            self.arrival_us,
            allow_zero=True,
        )

        validate_integer(
            "payload_bytes",
            self.payload_bytes,
        )

        validate_integer(
            "worker_id",
            self.worker_id,
            minimum=0,
        )

    def snapshot(self):

        return asdict(self)


@dataclass(frozen=True)
class ScheduledNetworkTransfer:
    """Timing and resource accounting for one transfer."""

    request: NetworkTransferRequest

    protocol: str

    registration_mode: str

    wire_bytes: int

    ready_us: float

    network_start_us: float

    network_end_us: float

    completion_us: float

    preparation_us: float

    queueing_us: float

    serialization_us: float

    completion_overhead_us: float

    cpu_service_us: float

    memory_copy_us: float

    registration_us: float

    host_copy_bytes: int

    @property
    def response_latency_us(self):

        return (
            self.completion_us
            - self.request.arrival_us
        )

    @property
    def response_latency_ms(self):

        return (
            self.response_latency_us
            / 1000
        )

    def snapshot(self):

        return {
            **asdict(self),
            "response_latency_us": (
                self.response_latency_us
            ),
            "response_latency_ms": (
                self.response_latency_ms
            ),
        }


def percentile(values, quantile):
    """Linear interpolation percentile."""

    validate_number(
        "quantile",
        quantile,
        allow_zero=True,
    )

    if quantile > 100:

        raise ValueError(
            "Percentile cannot exceed 100"
        )

    if not values:

        return None

    ordered = sorted(values)

    position = (
        (len(ordered) - 1)
        * quantile
        / 100
    )

    lower = math.floor(position)

    upper = math.ceil(position)

    if lower == upper:

        return ordered[lower]

    fraction = position - lower

    return (
        ordered[lower]
        + fraction
        * (
            ordered[upper]
            - ordered[lower]
        )
    )


def distribution_statistics(values):
    """Return descriptive distribution statistics."""

    values = list(values)

    if not values:

        return {
            "count": 0,
            "minimum": None,
            "maximum": None,
            "mean": None,
            "std": None,
            "p50": None,
            "p90": None,
            "p95": None,
            "p99": None,
        }

    for value in values:

        validate_number(
            "distribution_value",
            value,
            allow_zero=True,
        )

    return {
        "count": len(values),
        "minimum": min(values),
        "maximum": max(values),
        "mean": statistics.mean(values),
        "std": statistics.pstdev(values),
        "p50": percentile(values, 50),
        "p90": percentile(values, 90),
        "p95": percentile(values, 95),
        "p99": percentile(values, 99),
    }


class FIFONetworkScheduler:
    """Single shared network resource.

    Host preparation may overlap across requests.

    Network serialization is exclusive: only one
    transfer occupies the modeled resource at a time.

    Transfers are scheduled in order of network
    readiness, not necessarily application arrival.

    Host CPU demand is recorded but CPU cores are
    not independently scheduled.
    """

    def __init__(
        self,
        protocol="tcp",
        network=None,
        packetization=None,
        registration_mode="cached",
    ):

        if protocol not in SUPPORTED_PROTOCOLS:

            raise ValueError(
                "Unsupported protocol"
            )

        if registration_mode not in REGISTRATION_MODES:

            raise ValueError(
                "Unsupported registration mode"
            )

        if network is None:

            network = RDMANetworkSpec()

        if packetization is None:

            packetization = PacketizationSpec()

        if not isinstance(
            network,
            RDMANetworkSpec,
        ):

            raise TypeError(
                "Expected RDMANetworkSpec"
            )

        if not isinstance(
            packetization,
            PacketizationSpec,
        ):

            raise TypeError(
                "Expected PacketizationSpec"
            )

        self.protocol = protocol

        self.network = network

        self.packetization = packetization

        self.registration_mode = (
            registration_mode
        )

        self._results = []

        self._processed = False

        self._network_available_us = 0.0

        self._cost_cache = {}

    @property
    def results(self):

        return tuple(self._results)

    def _transfer_cost(
        self,
        payload_bytes,
    ):

        if payload_bytes not in self._cost_cache:

            report = evaluate_packetized_transfer(
                protocol=self.protocol,
                payload_bytes=payload_bytes,
                network=self.network,
                packetization=self.packetization,
                registration_mode=(
                    self.registration_mode
                ),
            )

            self._cost_cache[payload_bytes] = (
                report["transfer"]
            )

        return self._cost_cache[payload_bytes]

    def _prepare_request(
        self,
        request,
    ):

        cost = self._transfer_cost(
            request.payload_bytes
        )

        preparation_us = (
            cost["registration_us"]
            + cost["memory_copy_us"]
            + cost["initiator_cpu_us"]
        )

        completion_overhead_us = (
            cost["propagation_us"]
            + cost["responder_cpu_us"]
        )

        ready_us = (
            request.arrival_us
            + preparation_us
        )

        return {
            "request": request,
            "cost": cost,
            "preparation_us": preparation_us,
            "completion_overhead_us": (
                completion_overhead_us
            ),
            "ready_us": ready_us,
        }

    def process_all(
        self,
        requests,
    ):
        """Execute one immutable workload."""

        if self._processed:

            raise RuntimeError(
                "Scheduler has already processed "
                "a workload"
            )

        requests = list(requests)

        if not requests:

            raise ValueError(
                "Workload cannot be empty"
            )

        request_ids = set()

        for request in requests:

            if not isinstance(
                request,
                NetworkTransferRequest,
            ):

                raise TypeError(
                    "Invalid network transfer request"
                )

            if request.request_id in request_ids:

                raise ValueError(
                    "Duplicate request ID"
                )

            request_ids.add(
                request.request_id
            )

        prepared = [
            self._prepare_request(request)
            for request in requests
        ]

        prepared.sort(
            key=lambda item: (
                item["ready_us"],
                item["request"].arrival_us,
                item["request"].request_id,
            )
        )

        for item in prepared:

            request = item["request"]

            cost = item["cost"]

            ready_us = item["ready_us"]

            start_us = max(
                ready_us,
                self._network_available_us,
            )

            queueing_us = (
                start_us - ready_us
            )

            serialization_us = (
                cost["serialization_us"]
            )

            end_us = (
                start_us + serialization_us
            )

            completion_us = (
                end_us
                + item["completion_overhead_us"]
            )

            result = ScheduledNetworkTransfer(
                request=request,
                protocol=self.protocol,
                registration_mode=(
                    self.registration_mode
                ),
                wire_bytes=cost["wire_bytes"],
                ready_us=ready_us,
                network_start_us=start_us,
                network_end_us=end_us,
                completion_us=completion_us,
                preparation_us=(
                    item["preparation_us"]
                ),
                queueing_us=queueing_us,
                serialization_us=serialization_us,
                completion_overhead_us=(
                    item["completion_overhead_us"]
                ),
                cpu_service_us=(
                    cost["total_cpu_service_us"]
                ),
                memory_copy_us=(
                    cost["memory_copy_us"]
                ),
                registration_us=(
                    cost["registration_us"]
                ),
                host_copy_bytes=(
                    cost["host_copy_bytes"]
                ),
            )

            self._results.append(result)

            self._network_available_us = end_us

        self._processed = True

        self.validate_results()

        return self.results

    def validate_results(self):
        """Validate timing and resource conservation."""

        previous_end = 0.0

        for result in self._results:

            request = result.request

            if not (
                request.arrival_us
                <= result.ready_us
                <= result.network_start_us
                <= result.network_end_us
                <= result.completion_us
            ):

                raise ValueError(
                    "Invalid transfer timing order"
                )

            if (
                result.network_start_us
                < previous_end - 1e-8
            ):

                raise ValueError(
                    "Network resource overlap"
                )

            expected_latency = (
                result.preparation_us
                + result.queueing_us
                + result.serialization_us
                + result.completion_overhead_us
            )

            if not math.isclose(
                result.response_latency_us,
                expected_latency,
                rel_tol=1e-10,
                abs_tol=1e-8,
            ):

                raise ValueError(
                    "Latency decomposition mismatch"
                )

            if result.wire_bytes < request.payload_bytes:

                raise ValueError(
                    "Invalid wire-byte accounting"
                )

            previous_end = result.network_end_us

        return True

    def summary(
        self,
        observation_end_us=None,
    ):
        """Summarize completed network transfers.

        Observation starts at simulation time zero.

        An explicit observation end can be supplied
        to compare protocols over a common window.
        """

        if not self._processed:

            raise RuntimeError(
                "No workload has been processed"
            )

        self.validate_results()

        latest_completion_us = max(
            result.completion_us
            for result in self._results
        )

        if observation_end_us is None:

            observation_end_us = (
                latest_completion_us
            )

        validate_number(
            "observation_end_us",
            observation_end_us,
        )

        if (
            observation_end_us
            < latest_completion_us
        ):

            raise ValueError(
                "Observation ends before completion"
            )

        duration_seconds = (
            observation_end_us
            / US_PER_SECOND
        )

        payload_bytes = sum(
            result.request.payload_bytes
            for result in self._results
        )

        wire_bytes = sum(
            result.wire_bytes
            for result in self._results
        )

        host_copy_bytes = sum(
            result.host_copy_bytes
            for result in self._results
        )

        busy_us = sum(
            result.serialization_us
            for result in self._results
        )

        cpu_service_us = sum(
            result.cpu_service_us
            for result in self._results
        )

        utilization_percent = (
            busy_us
            / observation_end_us
            * 100
        )

        if utilization_percent > 100 + 1e-8:

            raise ValueError(
                "Network utilization exceeds capacity"
            )

        return {
            "experiment_id": "E08",
            "measurement_type": "simulated",
            "scheduler": "fifo_network_readiness",
            "protocol": self.protocol,
            "registration_mode": (
                self.registration_mode
            ),
            "network": self.network.snapshot(),
            "packetization": (
                self.packetization.snapshot()
            ),
            "completed_transfers": len(
                self._results
            ),
            "distinct_worker_count": len({
                result.request.worker_id
                for result in self._results
            }),
            "observation_start_us": 0.0,
            "observation_end_us": (
                observation_end_us
            ),
            "latest_completion_us": (
                latest_completion_us
            ),
            "duration_seconds": duration_seconds,
            "total_payload_bytes": payload_bytes,
            "total_wire_bytes": wire_bytes,
            "total_host_copy_bytes": host_copy_bytes,
            "network_busy_us": busy_us,
            "network_utilization_percent": (
                utilization_percent
            ),
            "total_cpu_service_us": cpu_service_us,
            "cpu_service_equivalent_cores": (
                cpu_service_us
                / observation_end_us
            ),
            "total_memory_copy_us": sum(
                result.memory_copy_us
                for result in self._results
            ),
            "total_registration_us": sum(
                result.registration_us
                for result in self._results
            ),
            "transfer_throughput_rps": (
                len(self._results)
                / duration_seconds
            ),
            "payload_throughput_gbps": (
                payload_bytes
                * 8
                / duration_seconds
                / 1e9
            ),
            "wire_throughput_gbps": (
                wire_bytes
                * 8
                / duration_seconds
                / 1e9
            ),
            "wire_efficiency_percent": (
                payload_bytes
                / wire_bytes
                * 100
            ),
            "response_latency_us": (
                distribution_statistics(
                    result.response_latency_us
                    for result in self._results
                )
            ),
            "queueing_latency_us": (
                distribution_statistics(
                    result.queueing_us
                    for result in self._results
                )
            ),
            "serialization_latency_us": (
                distribution_statistics(
                    result.serialization_us
                    for result in self._results
                )
            ),
            "preparation_latency_us": (
                distribution_statistics(
                    result.preparation_us
                    for result in self._results
                )
            ),
            "limitations": [
                "Single shared serialized network",
                "Open-loop request arrivals",
                "FIFO scheduling by network readiness",
                "No independent CPU scheduling",
                "No per-worker outstanding-request limit",
                "No packet-level interleaving",
                "No physical network execution",
                "No PFC, ECN or retransmissions",
                "No full-duplex directional separation",
            ],
        }


def generate_network_workload(
    worker_count=4,
    request_count=200,
    offered_load=0.9,
    payload_sizes=(65536, 1048576, 16777216),
    reference_service_us=100.0,
    seed=42,
    distribution="uniform",
    burst_length=25,
):
    """Generate a reproducible open-loop workload.

    Offered load is relative to a common reference
    network service time.

    It is not necessarily the actual utilization
    of every candidate protocol.

    Worker IDs identify logical traffic sources.
    The aggregate arrival rate remains fixed when
    only worker_count changes.
    """

    validate_integer(
        "worker_count",
        worker_count,
    )

    validate_integer(
        "request_count",
        request_count,
    )

    validate_integer(
        "seed",
        seed,
        minimum=0,
    )

    validate_integer(
        "burst_length",
        burst_length,
    )

    validate_number(
        "offered_load",
        offered_load,
    )

    validate_number(
        "reference_service_us",
        reference_service_us,
    )

    if distribution not in (
        "uniform",
        "bursty",
    ):

        raise ValueError(
            "Unsupported arrival distribution"
        )

    payload_sizes = tuple(payload_sizes)

    if not payload_sizes:

        raise ValueError(
            "Payload sizes cannot be empty"
        )

    for payload in payload_sizes:

        validate_integer(
            "payload_size",
            payload,
        )

    payload_rng = random.Random(seed)

    arrival_rng = random.Random(
        seed + 1_000_003
    )

    target_rate_per_us = (
        offered_load
        / reference_service_us
    )

    arrival_us = 0.0

    requests = []

    for index in range(request_count):

        if index > 0:

            rate = target_rate_per_us

            if distribution == "bursty":

                phase = (
                    (index - 1)
                    // burst_length
                ) % 2

                if phase == 0:

                    rate *= 2.0

                else:

                    rate *= 2.0 / 3.0

            arrival_us += (
                arrival_rng.expovariate(rate)
            )

        request = NetworkTransferRequest(
            request_id=(
                f"network_{index:06d}"
            ),
            arrival_us=arrival_us,
            payload_bytes=(
                payload_rng.choice(
                    payload_sizes
                )
            ),
            worker_id=(
                index % worker_count
            ),
        )

        requests.append(request)

    return tuple(requests)


def reference_network_service_us(
    payload_sizes,
    network,
    packetization,
    protocol="tcp",
):
    """Compute expected reference serialization cost.

    Payload sizes are assumed equally probable.

    The same reference must be used to generate
    matched workloads for every candidate protocol.
    """

    payload_sizes = tuple(payload_sizes)

    if not payload_sizes:

        raise ValueError(
            "Payload sizes cannot be empty"
        )

    costs = []

    for payload_bytes in payload_sizes:

        report = evaluate_packetized_transfer(
            protocol=protocol,
            payload_bytes=payload_bytes,
            network=network,
            packetization=packetization,
            registration_mode="cached",
        )

        costs.append(
            report["transfer"][
                "serialization_us"
            ]
        )

    return statistics.mean(costs)


def compare_network_schedulers(
    baseline,
    candidate,
):
    """Compare protocols using matched request traces."""

    if not isinstance(
        baseline,
        FIFONetworkScheduler,
    ):

        raise TypeError(
            "Invalid baseline scheduler"
        )

    if not isinstance(
        candidate,
        FIFONetworkScheduler,
    ):

        raise TypeError(
            "Invalid candidate scheduler"
        )

    if baseline.network != candidate.network:

        raise ValueError(
            "Network specifications must match"
        )

    if (
        baseline.packetization
        != candidate.packetization
    ):

        raise ValueError(
            "Packetization specifications must match"
        )

    baseline_results = {
        result.request.request_id: result
        for result in baseline.results
    }

    candidate_results = {
        result.request.request_id: result
        for result in candidate.results
    }

    if (
        not baseline_results
        or set(baseline_results)
        != set(candidate_results)
    ):

        raise ValueError(
            "Request inventories must match"
        )

    paired_requests = []

    for request_id in sorted(baseline_results):

        first = baseline_results[request_id]

        second = candidate_results[request_id]

        if first.request != second.request:

            raise ValueError(
                "Request traces must match"
            )

        paired_requests.append({
            "request_id": request_id,
            "request": first.request.snapshot(),
            "baseline_latency_us": (
                first.response_latency_us
            ),
            "candidate_latency_us": (
                second.response_latency_us
            ),
            "baseline_queueing_us": (
                first.queueing_us
            ),
            "candidate_queueing_us": (
                second.queueing_us
            ),
            "latency_reduction_percent": (
                (
                    first.response_latency_us
                    - second.response_latency_us
                )
                / first.response_latency_us
                * 100
            ),
        })

    baseline_native = baseline.summary()

    candidate_native = candidate.summary()

    common_end = max(
        baseline_native["latest_completion_us"],
        candidate_native["latest_completion_us"],
    )

    baseline_common = baseline.summary(
        common_end
    )

    candidate_common = candidate.summary(
        common_end
    )

    def reduction(first, second):

        if first == 0:

            return None

        return (
            (first - second)
            / first
            * 100
        )

    def improvement(first, second):

        if first == 0:

            return None

        return (
            (second - first)
            / first
            * 100
        )

    latency_metrics = {}

    for metric in (
        "mean",
        "p50",
        "p95",
        "p99",
    ):

        latency_metrics[
            f"{metric}_latency_reduction_percent"
        ] = reduction(
            baseline_native[
                "response_latency_us"
            ][metric],
            candidate_native[
                "response_latency_us"
            ][metric],
        )

    return {
        "experiment_id": "E08",
        "measurement_type": "simulated",
        "baseline_protocol": baseline.protocol,
        "candidate_protocol": candidate.protocol,
        "matched_request_count": len(
            paired_requests
        ),
        "baseline_native": baseline_native,
        "candidate_native": candidate_native,
        "common_observation_window": {
            "end_us": common_end,
            "baseline": baseline_common,
            "candidate": candidate_common,
        },
        "metrics": {
            **latency_metrics,
            "mean_queueing_reduction_percent": (
                reduction(
                    baseline_native[
                        "queueing_latency_us"
                    ]["mean"],
                    candidate_native[
                        "queueing_latency_us"
                    ]["mean"],
                )
            ),
            "cpu_service_reduction_percent": (
                reduction(
                    baseline_native[
                        "total_cpu_service_us"
                    ],
                    candidate_native[
                        "total_cpu_service_us"
                    ],
                )
            ),
            "host_copy_reduction_percent": (
                reduction(
                    baseline_native[
                        "total_host_copy_bytes"
                    ],
                    candidate_native[
                        "total_host_copy_bytes"
                    ],
                )
            ),
            "payload_throughput_improvement_percent": (
                improvement(
                    baseline_native[
                        "payload_throughput_gbps"
                    ],
                    candidate_native[
                        "payload_throughput_gbps"
                    ],
                )
            ),
            "completion_time_reduction_percent": (
                reduction(
                    baseline_native[
                        "latest_completion_us"
                    ],
                    candidate_native[
                        "latest_completion_us"
                    ],
                )
            ),
        },
        "paired_requests": paired_requests,
        "comparison_direction": (
            "Positive improvement favors candidate"
        ),
    }
