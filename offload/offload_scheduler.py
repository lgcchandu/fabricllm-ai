"""Discrete-event infrastructure offloading simulator."""

from collections import deque
from dataclasses import dataclass, field
import heapq
import itertools
import math

from offload.host_model import (
    HostSpec,
    model_host_execution,
    model_submission,
    model_completion,
    validate_integer,
    validate_positive,
    validate_nonnegative,
)

from offload.dma_model import (
    DMASpec,
    model_dma_transfer,
)

from offload.ipu_model import (
    IPUSpec,
    model_ipu_execution,
    model_network_transfer_us,
)

from offload.offload_policy import (
    OffloadPolicy,
    PolicySpec,
    choose_execution,
)


@dataclass(frozen=True)
class OffloadRequest:
    """One synthetic infrastructure operation."""

    request_id: str

    arrival_us: float

    payload_bytes: int

    worker_id: int = 0

    def __post_init__(self) -> None:

        if not isinstance(self.request_id, str):
            raise ValueError(
                "request_id must be a string"
            )

        if not self.request_id.strip():
            raise ValueError(
                "request_id cannot be empty"
            )

        validate_nonnegative(
            "arrival_us",
            self.arrival_us,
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

    def snapshot(self) -> dict:

        return {
            "request_id": self.request_id,
            "arrival_us": self.arrival_us,
            "payload_bytes": self.payload_bytes,
            "worker_id": self.worker_id,
        }


@dataclass(frozen=True)
class ResourceOperation:
    """One completed or scheduled resource operation."""

    resource: str

    server_id: int

    ready_us: float

    start_us: float

    end_us: float

    service_us: float

    @property
    def queueing_us(self) -> float:

        return self.start_us - self.ready_us

    def snapshot(self) -> dict:

        return {
            "resource": self.resource,
            "server_id": self.server_id,
            "ready_us": self.ready_us,
            "start_us": self.start_us,
            "end_us": self.end_us,
            "service_us": self.service_us,
            "queueing_us": self.queueing_us,
        }


@dataclass
class RequestResult:
    """Per-request simulation accounting."""

    request: OffloadRequest

    execution_path: str

    decision_reason: str

    batch_id: str | None = None

    batch_size: int = 1

    batch_wait_us: float = 0.0

    completion_us: float | None = None

    host_service_us: float = 0.0

    dma_service_us: float = 0.0

    ipu_service_us: float = 0.0

    network_service_us: float = 0.0

    host_copied_bytes: int = 0

    dma_transferred_bytes: int = 0

    operations: list = field(
        default_factory=list
    )

    @property
    def response_us(self) -> float:

        if self.completion_us is None:
            raise RuntimeError(
                "Request has not completed"
            )

        return (
            self.completion_us
            - self.request.arrival_us
        )

    @property
    def queueing_us(self) -> float:

        return sum(
            operation["queueing_us"]
            for operation in self.operations
        )

    def snapshot(self) -> dict:

        return {
            "request": self.request.snapshot(),
            "execution_path": self.execution_path,
            "decision_reason": self.decision_reason,
            "batch_id": self.batch_id,
            "batch_size": self.batch_size,
            "batch_wait_us": self.batch_wait_us,
            "completion_us": self.completion_us,
            "response_us": self.response_us,
            "queueing_us": self.queueing_us,
            "host_service_us": self.host_service_us,
            "dma_service_us": self.dma_service_us,
            "ipu_service_us": self.ipu_service_us,
            "network_service_us": (
                self.network_service_us
            ),
            "host_copied_bytes": (
                self.host_copied_bytes
            ),
            "dma_transferred_bytes": (
                self.dma_transferred_bytes
            ),
            "operations": self.operations,
        }


class ResourcePool:
    """FIFO resource pool with multiple service engines."""

    def __init__(
        self,
        name: str,
        capacity: int,
        schedule_event,
    ) -> None:

        validate_integer(
            "capacity",
            capacity,
        )

        self.name = name

        self.capacity = capacity

        self.schedule_event = schedule_event

        self.available = [
            0.0
            for _ in range(capacity)
        ]

        self.idle = list(
            range(capacity)
        )

        heapq.heapify(self.idle)

        self.pending = deque()

        self.busy_us = 0.0

        self.operation_count = 0

        self.history = []

    def estimate_end(
        self,
        ready_us: float,
        service_us: float,
    ) -> float:
        """Estimate completion using current queued work.

        The estimate excludes future arrivals and
        downstream operations not yet submitted.
        """

        validate_nonnegative(
            "ready_us",
            ready_us,
        )

        validate_nonnegative(
            "service_us",
            service_us,
        )

        availability = [
            max(ready_us, value)
            for value in self.available
        ]

        heapq.heapify(availability)

        for _, duration, _ in self.pending:

            earliest = heapq.heappop(
                availability
            )

            heapq.heappush(
                availability,
                earliest + duration,
            )

        earliest = heapq.heappop(
            availability
        )

        return earliest + service_us

    def submit(
        self,
        now_us: float,
        service_us: float,
        callback,
    ) -> None:

        validate_nonnegative(
            "now_us",
            now_us,
        )

        validate_nonnegative(
            "service_us",
            service_us,
        )

        self.pending.append(
            (
                now_us,
                service_us,
                callback,
            )
        )

        self._dispatch(now_us)

    def _dispatch(
        self,
        now_us: float,
    ) -> None:

        while self.idle and self.pending:

            server_id = heapq.heappop(
                self.idle
            )

            ready_us, duration, callback = (
                self.pending.popleft()
            )

            end_us = now_us + duration

            operation = ResourceOperation(
                resource=self.name,
                server_id=server_id,
                ready_us=ready_us,
                start_us=now_us,
                end_us=end_us,
                service_us=duration,
            )

            self.available[server_id] = end_us

            self.busy_us += duration

            self.operation_count += 1

            self.history.append(
                operation.snapshot()
            )

            def finish(
                timestamp,
                server=server_id,
                completed=operation,
                handler=callback,
            ):

                self.available[server] = timestamp

                heapq.heappush(
                    self.idle,
                    server,
                )

                self._dispatch(timestamp)

                handler(
                    timestamp,
                    completed,
                )

            self.schedule_event(
                end_us,
                finish,
                priority=0,
            )

    def snapshot(
        self,
        observation_us: float,
    ) -> dict:

        utilization = (
            self.busy_us
            / (
                self.capacity
                * observation_us
            )
            if observation_us > 0
            else 0.0
        )

        return {
            "resource": self.name,
            "capacity": self.capacity,
            "busy_us": self.busy_us,
            "operation_count": (
                self.operation_count
            ),
            "utilization": utilization,
        }


def percentile(
    values: list[float],
    probability: float,
) -> float:

    if not values:
        raise ValueError(
            "Cannot calculate empty percentile"
        )

    ordered = sorted(values)

    position = (
        len(ordered) - 1
    ) * probability

    lower = math.floor(position)

    upper = math.ceil(position)

    fraction = position - lower

    return (
        ordered[lower]
        + fraction
        * (
            ordered[upper]
            - ordered[lower]
        )
    )


class OffloadSimulator:
    """Chronological discrete-event infrastructure simulator."""

    def __init__(
        self,
        host_spec: HostSpec | None = None,
        dma_spec: DMASpec | None = None,
        ipu_spec: IPUSpec | None = None,
        policy_spec: PolicySpec | None = None,
        network_bandwidth_gbps: float = 100.0,
        network_efficiency: float = 0.85,
        propagation_us: float = 1.0,
    ) -> None:

        self.host_spec = host_spec or HostSpec()

        self.dma_spec = dma_spec or DMASpec()

        self.ipu_spec = ipu_spec or IPUSpec()

        self.policy_spec = (
            policy_spec or PolicySpec()
        )

        validate_positive(
            "network_bandwidth_gbps",
            network_bandwidth_gbps,
        )

        validate_positive(
            "network_efficiency",
            network_efficiency,
        )

        if network_efficiency > 1:
            raise ValueError(
                "network_efficiency cannot exceed 1"
            )

        validate_nonnegative(
            "propagation_us",
            propagation_us,
        )

        self.network_bandwidth_gbps = (
            network_bandwidth_gbps
        )

        self.network_efficiency = (
            network_efficiency
        )

        self.propagation_us = propagation_us

        self.events = []

        self.event_counter = itertools.count()

        self.batch_counter = itertools.count(1)

        self.results = {}

        self.pending_batch = []

        self.batch_generation = 0

        self.has_run = False

        self.host = ResourcePool(
            "host",
            self.host_spec.cores,
            self._schedule_event,
        )

        self.dma = ResourcePool(
            "dma",
            self.dma_spec.engines,
            self._schedule_event,
        )

        self.ipu = ResourcePool(
            "ipu",
            self.ipu_spec.engines,
            self._schedule_event,
        )

        self.network = ResourcePool(
            "network",
            1,
            self._schedule_event,
        )

    def _schedule_event(
        self,
        timestamp_us,
        callback,
        priority=1,
    ):

        heapq.heappush(
            self.events,
            (
                timestamp_us,
                priority,
                next(self.event_counter),
                callback,
            ),
        )

    def _network_service(
        self,
        payload_bytes,
    ):

        return model_network_transfer_us(
            payload_bytes,
            self.network_bandwidth_gbps,
            self.network_efficiency,
            propagation_us=0.0,
        )

    def _record(
        self,
        result,
        operation,
        stage,
        accounting_share=1.0,
    ):

        snapshot = operation.snapshot()

        snapshot["stage"] = stage

        snapshot["accounting_share"] = (
            accounting_share
        )

        result.operations.append(
            snapshot
        )

        attributed_service = (
            operation.service_us
            * accounting_share
        )

        field_name = {
            "host": "host_service_us",
            "dma": "dma_service_us",
            "ipu": "ipu_service_us",
            "network": "network_service_us",
        }[operation.resource]

        setattr(
            result,
            field_name,
            getattr(result, field_name)
            + attributed_service,
        )

    def _estimate_paths(
        self,
        request,
        now_us,
    ):

        payload = request.payload_bytes

        host_cost = model_host_execution(
            payload,
            self.host_spec,
        )

        dma_cost = model_dma_transfer(
            payload,
            self.dma_spec,
        )

        ipu_cost = model_ipu_execution(
            payload,
            self.ipu_spec,
        )

        network_cost = (
            self._network_service(payload)
        )

        host_end = self.host.estimate_end(
            now_us,
            host_cost.cpu_service_us,
        )

        host_end = (
            self.network.estimate_end(
                host_end,
                network_cost,
            )
            + self.propagation_us
        )

        offload_end = self.host.estimate_end(
            now_us,
            model_submission(
                1,
                self.host_spec,
            ),
        )

        offload_end = self.dma.estimate_end(
            offload_end,
            dma_cost.total_us,
        )

        offload_end = self.ipu.estimate_end(
            offload_end,
            ipu_cost.total_us
            + self.ipu_spec.batch_setup_us,
        )

        offload_end = (
            self.network.estimate_end(
                offload_end,
                network_cost,
            )
            + self.propagation_us
        )

        offload_end = self.host.estimate_end(
            offload_end,
            model_completion(
                1,
                self.host_spec,
            ),
        )

        return host_end, offload_end

    def _arrival(
        self,
        request,
        now_us,
    ):

        host_end, offload_end = (
            self._estimate_paths(
                request,
                now_us,
            )
        )

        decision = choose_execution(
            self.policy_spec,
            host_end,
            offload_end,
        )

        result = RequestResult(
            request=request,
            execution_path=(
                "offload"
                if decision.offload
                else "host"
            ),
            decision_reason=decision.reason,
        )

        self.results[
            request.request_id
        ] = result

        if not decision.offload:

            self._execute_host(
                result,
                now_us,
            )

            return

        if (
            self.policy_spec.policy
            != OffloadPolicy.BATCHED_OFFLOAD
        ):

            self._submit_batch(
                [result],
                now_us,
            )

            return

        self.pending_batch.append(result)

        if len(self.pending_batch) == 1:

            self.batch_generation += 1

            generation = self.batch_generation

            def timeout(timestamp):

                if (
                    generation
                    == self.batch_generation
                    and self.pending_batch
                ):

                    self._flush_batch(timestamp)

            self._schedule_event(
                now_us
                + self.policy_spec.batch_timeout_us,
                timeout,
                priority=2,
            )

        if (
            len(self.pending_batch)
            >= self.policy_spec.effective_batch_size
        ):

            self._flush_batch(now_us)

    def _flush_batch(
        self,
        now_us,
    ):

        batch = self.pending_batch

        self.pending_batch = []

        self.batch_generation += 1

        if batch:

            self._submit_batch(
                batch,
                now_us,
            )

    def _execute_host(
        self,
        result,
        now_us,
    ):

        cost = model_host_execution(
            result.request.payload_bytes,
            self.host_spec,
        )

        result.host_copied_bytes = (
            cost.copied_bytes
        )

        def host_done(timestamp, operation):

            self._record(
                result,
                operation,
                "host_processing",
            )

            def network_done(
                network_timestamp,
                network_operation,
            ):

                self._record(
                    result,
                    network_operation,
                    "network_transfer",
                )

                result.completion_us = (
                    network_timestamp
                    + self.propagation_us
                )

            self.network.submit(
                timestamp,
                self._network_service(
                    result.request.payload_bytes
                ),
                network_done,
            )

        self.host.submit(
            now_us,
            cost.cpu_service_us,
            host_done,
        )

    def _submit_batch(
        self,
        batch,
        now_us,
    ):

        size = len(batch)

        batch_id = (
            f"B{next(self.batch_counter):06d}"
        )

        for result in batch:

            result.batch_id = batch_id

            result.batch_size = size

            result.batch_wait_us = (
                now_us
                - result.request.arrival_us
            )

        def submission_done(
            timestamp,
            operation,
        ):

            for result in batch:

                self._record(
                    result,
                    operation,
                    "host_submission",
                    accounting_share=1.0 / size,
                )

            def setup_done(
                setup_timestamp,
                setup_operation,
            ):

                for result in batch:

                    self._record(
                        result,
                        setup_operation,
                        "ipu_batch_setup",
                        accounting_share=1.0 / size,
                    )

                    self._execute_offloaded_request(
                        result,
                        setup_timestamp,
                        batch,
                        completed,
                    )

            completed = []

            self.ipu.submit(
                timestamp,
                self.ipu_spec.batch_setup_us,
                setup_done,
            )

        self.host.submit(
            now_us,
            model_submission(
                size,
                self.host_spec,
            ),
            submission_done,
        )

    def _execute_offloaded_request(
        self,
        result,
        now_us,
        batch,
        completed,
    ):

        payload = result.request.payload_bytes

        dma_cost = model_dma_transfer(
            payload,
            self.dma_spec,
        )

        ipu_cost = model_ipu_execution(
            payload,
            self.ipu_spec,
        )

        result.dma_transferred_bytes = (
            dma_cost.transferred_bytes
        )

        def dma_done(
            timestamp,
            operation,
        ):

            self._record(
                result,
                operation,
                "dma_transfer",
            )

            def ipu_done(
                ipu_timestamp,
                ipu_operation,
            ):

                self._record(
                    result,
                    ipu_operation,
                    "ipu_processing",
                )

                def network_done(
                    network_timestamp,
                    network_operation,
                ):

                    self._record(
                        result,
                        network_operation,
                        "network_transfer",
                    )

                    def propagated(
                        propagated_timestamp,
                    ):

                        completed.append(
                            result
                        )

                        if (
                            len(completed)
                            == len(batch)
                        ):

                            self._complete_batch(
                                batch,
                                propagated_timestamp,
                            )

                    self._schedule_event(
                        network_timestamp
                        + self.propagation_us,
                        propagated,
                        priority=0,
                    )

                self.network.submit(
                    ipu_timestamp,
                    self._network_service(payload),
                    network_done,
                )

            self.ipu.submit(
                timestamp,
                ipu_cost.total_us,
                ipu_done,
            )

        self.dma.submit(
            now_us,
            dma_cost.total_us,
            dma_done,
        )

    def _complete_batch(
        self,
        batch,
        now_us,
    ):

        size = len(batch)

        def completion_done(
            timestamp,
            operation,
        ):

            for result in batch:

                self._record(
                    result,
                    operation,
                    "host_completion",
                    accounting_share=1.0 / size,
                )

                result.completion_us = timestamp

        self.host.submit(
            now_us,
            model_completion(
                size,
                self.host_spec,
            ),
            completion_done,
        )

    def run(
        self,
        requests,
    ) -> dict:

        if self.has_run:
            raise RuntimeError(
                "Simulator instances are single-use"
            )

        requests = list(requests)

        if not requests:
            raise ValueError(
                "At least one request is required"
            )

        if not all(
            isinstance(request, OffloadRequest)
            for request in requests
        ):
            raise TypeError(
                "Expected OffloadRequest objects"
            )

        identifiers = [
            request.request_id
            for request in requests
        ]

        if len(set(identifiers)) != len(identifiers):
            raise ValueError(
                "Duplicate request identifiers"
            )

        self.has_run = True

        requests.sort(
            key=lambda request: (
                request.arrival_us,
                request.request_id,
            )
        )

        for request in requests:

            def arrival(
                timestamp,
                item=request,
            ):

                self._arrival(
                    item,
                    timestamp,
                )

            self._schedule_event(
                request.arrival_us,
                arrival,
                priority=1,
            )

        while self.events:

            timestamp, _, _, callback = (
                heapq.heappop(self.events)
            )

            callback(timestamp)

        if self.pending_batch:
            raise RuntimeError(
                "Unflushed batch"
            )

        ordered_results = [
            self.results[request.request_id]
            for request in requests
        ]

        if any(
            result.completion_us is None
            for result in ordered_results
        ):
            raise RuntimeError(
                "Incomplete requests"
            )

        first_arrival = (
            requests[0].arrival_us
        )

        last_completion = max(
            result.completion_us
            for result in ordered_results
        )

        observation_us = (
            last_completion - first_arrival
        )

        responses = [
            result.response_us
            for result in ordered_results
        ]

        queueing = [
            result.queueing_us
            for result in ordered_results
        ]

        total_payload = sum(
            request.payload_bytes
            for request in requests
        )

        count = len(requests)

        offloaded_count = sum(
            result.execution_path == "offload"
            for result in ordered_results
        )

        resources = {
            pool.name: pool.snapshot(
                observation_us
            )
            for pool in (
                self.host,
                self.dma,
                self.ipu,
                self.network,
            )
        }

        summary = {
            "request_count": count,
            "offloaded_count": offloaded_count,
            "host_count": (
                count - offloaded_count
            ),
            "offload_fraction": (
                offloaded_count / count
            ),
            "first_arrival_us": first_arrival,
            "last_completion_us": last_completion,
            "observation_us": observation_us,
            "payload_bytes": total_payload,
            "mean_response_us": (
                sum(responses) / count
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
            "mean_queueing_us": (
                sum(queueing) / count
            ),
            "mean_batch_wait_us": (
                sum(
                    result.batch_wait_us
                    for result in ordered_results
                )
                / count
            ),
            "host_service_us": sum(
                result.host_service_us
                for result in ordered_results
            ),
            "dma_service_us": sum(
                result.dma_service_us
                for result in ordered_results
            ),
            "ipu_service_us": sum(
                result.ipu_service_us
                for result in ordered_results
            ),
            "network_service_us": sum(
                result.network_service_us
                for result in ordered_results
            ),
            "host_copied_bytes": sum(
                result.host_copied_bytes
                for result in ordered_results
            ),
            "dma_transferred_bytes": sum(
                result.dma_transferred_bytes
                for result in ordered_results
            ),
            "throughput_rps": (
                count * 1_000_000.0
                / observation_us
            ),
            "payload_throughput_gbps": (
                total_payload * 8.0
                / (observation_us * 1000.0)
            ),
            "resources": resources,
        }

        return {
            "policy": (
                self.policy_spec.snapshot()
            ),
            "summary": summary,
            "requests": [
                result.snapshot()
                for result in ordered_results
            ],
            "resource_history": {
                pool.name: pool.history
                for pool in (
                    self.host,
                    self.dma,
                    self.ipu,
                    self.network,
                )
            },
        }
