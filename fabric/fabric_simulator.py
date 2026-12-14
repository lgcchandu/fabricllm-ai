"""Adaptive fabric reservation-based simulator."""

from dataclasses import dataclass, asdict
from time import perf_counter_ns
import math
import statistics

from fabric.resource_model import (
    FabricSpec,
    path_operations,
)

from fabric.workload_model import (
    trace_sha256,
)

from fabric.scheduling_policy import (
    PATHS,
    SchedulingPolicy,
    PathEstimate,
    BaselineScheduler,
)

from fabric.adaptive_scheduler import (
    AdaptiveScheduler,
)


@dataclass(frozen=True)
class FabricResult:

    request_id: str

    tenant_id: str

    path: str

    arrival_us: float

    completion_us: float

    payload_bytes: int

    deadline_us: float

    priority: int

    host_service_us: float

    queueing_us: float

    scheduler_overhead_ns: int

    operations: tuple

    @property
    def response_us(self):

        return (
            self.completion_us
            - self.arrival_us
        )

    @property
    def deadline_met(self):

        return (
            self.response_us
            <= self.deadline_us
        )

    def snapshot(self):

        result = asdict(self)

        result["response_us"] = (
            self.response_us
        )

        result["deadline_met"] = (
            self.deadline_met
        )

        return result


def percentile(
    values,
    probability,
):

    if not values:

        return None

    ordered = sorted(
        values
    )

    position = (
        len(ordered) - 1
    ) * probability

    lower = math.floor(
        position
    )

    upper = math.ceil(
        position
    )

    if lower == upper:

        return ordered[lower]

    fraction = position - lower

    return (
        ordered[lower]
        * (1.0 - fraction)

        + ordered[upper]
        * fraction
    )


class FabricSimulator:

    def __init__(
        self,
        spec=None,
        policy="adaptive",
        weights=None,
    ):

        self.spec = (
            spec
            or FabricSpec()
        )

        self.policy = SchedulingPolicy(
            policy
        )

        self.resources = (
            self.spec.create_resources()
        )

        if self.policy == (
            SchedulingPolicy.ADAPTIVE
        ):

            self.scheduler = (
                AdaptiveScheduler(
                    weights
                )
            )

        else:

            self.scheduler = (
                BaselineScheduler(
                    self.policy
                )
            )

        self.results = []

        self.executed = False

    def estimate_path(
        self,
        request,
        path,
    ):

        """Predict using current reservations only."""

        operations = path_operations(
            path,
            request.payload_bytes,
            self.spec,
            request.arrival_us,
        )

        resources = {
            name: resource.clone()
            for name, resource
            in self.resources.items()
        }

        ready_us = request.arrival_us

        host_service_us = 0.0

        resource_names = {
            name
            for name, _ in operations
        }

        backlog_us = sum(
            self.resources[name].backlog_us(
                request.arrival_us
            )
            for name in resource_names
        )

        pressure = max(
            self.resources[name].pressure(
                request.arrival_us
            )
            for name in resource_names
        )

        for name, service_us in operations:

            reservation = resources[
                name
            ].reserve(
                ready_us,
                service_us,
            )

            ready_us = reservation.end_us

            if name == "host":

                host_service_us += (
                    service_us
                )

        response_us = (
            ready_us
            - request.arrival_us
        )

        deadline_penalty = max(
            0.0,

            response_us
            / request.deadline_us
            - 1.0,
        )

        return PathEstimate(
            path=path,
            response_us=response_us,
            backlog_us=backlog_us,
            pressure=pressure,
            host_service_us=host_service_us,
            deadline_penalty=deadline_penalty,
        )

    def process_request(
        self,
        request,
    ):

        start_ns = perf_counter_ns()

        estimates = [
            self.estimate_path(
                request,
                path,
            )
            for path in PATHS
        ]

        selected = self.scheduler.select(
            request,
            estimates,
        )

        overhead_ns = (
            perf_counter_ns()
            - start_ns
        )

        operations = path_operations(
            selected,
            request.payload_bytes,
            self.spec,
            request.arrival_us,
        )

        ready_us = request.arrival_us

        host_service_us = 0.0

        queueing_us = 0.0

        history = []

        for name, service_us in operations:

            reservation = self.resources[
                name
            ].reserve(
                ready_us,
                service_us,
            )

            history.append(
                asdict(reservation)
            )

            queueing_us += (
                reservation.waiting_us
            )

            ready_us = (
                reservation.end_us
            )

            if name == "host":

                host_service_us += (
                    service_us
                )

        return FabricResult(
            request_id=request.request_id,
            tenant_id=request.tenant_id,
            path=selected,
            arrival_us=request.arrival_us,
            completion_us=ready_us,
            payload_bytes=request.payload_bytes,
            deadline_us=request.deadline_us,
            priority=request.priority,
            host_service_us=host_service_us,
            queueing_us=queueing_us,
            scheduler_overhead_ns=overhead_ns,
            operations=tuple(history),
        )

    def run(
        self,
        requests,
    ):

        if self.executed:

            raise RuntimeError(
                "Simulator instances are single-use"
            )

        requests = tuple(
            requests
        )

        if not requests:

            raise ValueError(
                "Empty workload"
            )

        identifiers = [
            request.request_id
            for request in requests
        ]

        if len(identifiers) != len(
            set(identifiers)
        ):

            raise ValueError(
                "Duplicate request identifiers"
            )

        ordered = sorted(
            requests,
            key=lambda request: (
                request.arrival_us,
                request.request_id,
            ),
        )

        self.executed = True

        for request in ordered:

            result = self.process_request(
                request
            )

            self.results.append(
                result
            )

        return {
            "policy": self.policy.value,

            "trace_sha256": trace_sha256(
                ordered
            ),

            "summary": self.summarize(),

            "results": [
                result.snapshot()
                for result in self.results
            ],
        }

    def summarize(self):

        if not self.results:

            raise RuntimeError(
                "No completed requests"
            )

        results = self.results

        responses = [
            result.response_us
            for result in results
        ]

        count = len(results)

        first_arrival = min(
            result.arrival_us
            for result in results
        )

        last_completion = max(
            result.completion_us
            for result in results
        )

        duration_us = (
            last_completion
            - first_arrival
        )

        path_counts = {
            path: sum(
                result.path == path
                for result in results
            )
            for path in PATHS
        }

        deadline_count = sum(
            result.deadline_met
            for result in results
        )

        tenant_statistics = {}

        tenants = sorted({
            result.tenant_id
            for result in results
        })

        for tenant in tenants:

            subset = [
                result
                for result in results
                if result.tenant_id == tenant
            ]

            tenant_statistics[tenant] = {

                "requests": len(subset),

                "mean_response_us": (
                    statistics.mean(
                        result.response_us
                        for result in subset
                    )
                ),

                "deadline_attainment": (
                    sum(
                        result.deadline_met
                        for result in subset
                    )
                    / len(subset)
                ),
            }

        priority_statistics = {}

        for priority in (1, 2, 3):

            subset = [
                result
                for result in results
                if result.priority == priority
            ]

            if subset:

                priority_statistics[
                    str(priority)
                ] = {

                    "requests": len(subset),

                    "deadline_attainment": (
                        sum(
                            result.deadline_met
                            for result in subset
                        )
                        / len(subset)
                    ),

                    "mean_response_us": (
                        statistics.mean(
                            result.response_us
                            for result in subset
                        )
                    ),
                }

        return {

            "request_count": count,

            "mean_response_us": (
                statistics.mean(
                    responses
                )
            ),

            "p50_response_us": percentile(
                responses,
                0.50,
            ),

            "p95_response_us": percentile(
                responses,
                0.95,
            ),

            "p99_response_us": percentile(
                responses,
                0.99,
            ),

            "max_response_us": max(
                responses
            ),

            "host_service_us": sum(
                result.host_service_us
                for result in results
            ),

            "mean_queueing_us": (
                statistics.mean(
                    result.queueing_us
                    for result in results
                )
            ),

            "duration_us": duration_us,

            "throughput_rps": (
                count * 1_000_000.0
                / duration_us
                if duration_us > 0
                else 0.0
            ),

            "deadline_met_count": (
                deadline_count
            ),

            "deadline_attainment": (
                deadline_count / count
            ),

            "deadline_goodput_rps": (
                deadline_count
                * 1_000_000.0
                / duration_us
                if duration_us > 0
                else 0.0
            ),

            "offload_fraction": (
                path_counts["offload_a"]
                + path_counts["offload_b"]
            ) / count,

            "path_counts": path_counts,

            "mean_scheduler_overhead_ns": (
                statistics.mean(
                    result.scheduler_overhead_ns
                    for result in results
                )
            ),

            "resource_utilization": {

                name: resource.utilization(
                    last_completion
                )

                for name, resource
                in self.resources.items()
            },

            "resource_busy_us": {

                name: resource.busy_us

                for name, resource
                in self.resources.items()
            },

            "tenant_statistics": (
                tenant_statistics
            ),

            "priority_statistics": (
                priority_statistics
            ),
        }
