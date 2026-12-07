"""Deterministic non-preemptive compute worker pools."""

from dataclasses import dataclass, asdict
import heapq
import math

from .request import validate_positive_integer

from .compute_model import (
    validate_nonnegative_number,
)


@dataclass(frozen=True)
class WorkerAssignment:
    """Immutable worker execution record."""

    request_id: str
    worker_id: int
    ready_ns: float
    start_ns: float
    finish_ns: float
    service_ns: float

    @property
    def queueing_ns(self):
        return self.start_ns - self.ready_ns

    @property
    def response_ns(self):
        return self.finish_ns - self.ready_ns

    def snapshot(self):

        return {
            **asdict(self),
            "queueing_ns": self.queueing_ns,
            "response_ns": self.response_ns,
        }


class WorkerPool:
    """FIFO-ready scheduling on identical workers.

    Assignments must be submitted in nondecreasing
    ready-time order.

    Equal availability times are resolved using
    the lowest worker identifier.
    """

    def __init__(
        self,
        worker_count,
        name="compute",
    ):

        validate_positive_integer(
            "worker_count",
            worker_count,
        )

        if (
            not isinstance(name, str)
            or not name.strip()
        ):
            raise ValueError(
                "Pool name must be nonempty"
            )

        self.worker_count = worker_count
        self.name = name

        self._available = [
            (0.0, worker_id)
            for worker_id in range(worker_count)
        ]

        heapq.heapify(self._available)

        self._assignments = []
        self._request_ids = set()
        self._last_ready_ns = -1.0

    @property
    def assignments(self):
        return tuple(self._assignments)

    def assign(
        self,
        request_id,
        ready_ns,
        service_ns,
    ):
        """Reserve the earliest available worker."""

        if (
            not isinstance(request_id, str)
            or not request_id.strip()
        ):
            raise ValueError(
                "Invalid request identifier"
            )

        if request_id in self._request_ids:
            raise ValueError(
                "Duplicate request assignment"
            )

        validate_nonnegative_number(
            "ready_ns",
            ready_ns,
        )

        validate_nonnegative_number(
            "service_ns",
            service_ns,
        )

        if ready_ns < self._last_ready_ns:
            raise ValueError(
                "Assignments must be submitted "
                "in ready-time order"
            )

        available_ns, worker_id = (
            self._available[0]
        )

        start_ns = max(
            available_ns,
            ready_ns,
        )

        finish_ns = start_ns + service_ns

        if not math.isfinite(finish_ns):
            raise ValueError(
                "Worker finish time is not finite"
            )

        assignment = WorkerAssignment(
            request_id=request_id,
            worker_id=worker_id,
            ready_ns=ready_ns,
            start_ns=start_ns,
            finish_ns=finish_ns,
            service_ns=service_ns,
        )

        heapq.heapreplace(
            self._available,
            (finish_ns, worker_id),
        )

        self._assignments.append(assignment)
        self._request_ids.add(request_id)
        self._last_ready_ns = ready_ns

        return assignment

    def validate(self):
        """Check timing and worker non-overlap."""

        last_finish = {
            worker_id: 0.0
            for worker_id in range(
                self.worker_count
            )
        }

        seen = set()

        for record in self._assignments:

            if record.request_id in seen:
                raise ValueError(
                    "Duplicate request identifier"
                )

            seen.add(record.request_id)

            if record.worker_id not in last_finish:
                raise ValueError(
                    "Invalid worker identifier"
                )

            if record.start_ns < record.ready_ns:
                raise ValueError(
                    "Worker started before request ready"
                )

            if (
                record.start_ns
                < last_finish[record.worker_id]
            ):
                raise ValueError(
                    "Overlapping worker assignments"
                )

            if record.finish_ns < record.start_ns:
                raise ValueError(
                    "Invalid worker finish time"
                )

            if not math.isclose(
                record.finish_ns - record.start_ns,
                record.service_ns,
                rel_tol=1e-9,
                abs_tol=1e-3,
            ):
                raise ValueError(
                    "Service time mismatch"
                )

            last_finish[record.worker_id] = (
                record.finish_ns
            )

        return True

    def summary(
        self,
        observation_start_ns=0.0,
        observation_end_ns=None,
    ):
        """Summarize utilization over a common window."""

        self.validate()

        validate_nonnegative_number(
            "observation_start_ns",
            observation_start_ns,
        )

        latest_finish = max(
            (
                record.finish_ns
                for record in self._assignments
            ),
            default=observation_start_ns,
        )

        if observation_end_ns is None:
            observation_end_ns = latest_finish

        validate_nonnegative_number(
            "observation_end_ns",
            observation_end_ns,
        )

        if (
            observation_end_ns
            < observation_start_ns
        ):
            raise ValueError(
                "Invalid observation window"
            )

        duration_ns = (
            observation_end_ns
            - observation_start_ns
        )

        worker_busy = {
            worker_id: 0.0
            for worker_id in range(
                self.worker_count
            )
        }

        for record in self._assignments:

            if (
                record.start_ns
                < observation_start_ns
                or record.finish_ns
                > observation_end_ns
            ):
                raise ValueError(
                    "Observation window excludes "
                    "worker execution"
                )

            worker_busy[record.worker_id] += (
                record.service_ns
            )

        total_busy_ns = math.fsum(
            worker_busy.values()
        )

        total_capacity_ns = (
            duration_ns * self.worker_count
        )

        utilization = (
            100.0
            * total_busy_ns
            / total_capacity_ns
            if total_capacity_ns > 0
            else 0.0
        )

        if utilization > 100.0 + 1e-7:
            raise ValueError(
                "Worker utilization exceeds capacity"
            )

        worker_records = []

        for worker_id, busy_ns in (
            worker_busy.items()
        ):

            worker_records.append({
                "worker_id": worker_id,
                "busy_ns": busy_ns,
                "utilization_percent": (
                    100.0 * busy_ns / duration_ns
                    if duration_ns > 0
                    else 0.0
                ),
            })

        return {
            "pool_name": self.name,
            "worker_count": self.worker_count,
            "assignment_count": len(
                self._assignments
            ),
            "observation_start_ns":
                observation_start_ns,
            "observation_end_ns":
                observation_end_ns,
            "observation_duration_ns":
                duration_ns,
            "total_busy_ns": total_busy_ns,
            "total_capacity_ns": total_capacity_ns,
            "utilization_percent": utilization,
            "workers": worker_records,
        }
