"""E05: Discrete-event shared fabric transfer scheduler."""

from collections import deque
from dataclasses import dataclass
import heapq
import math

from interconnect.pcie_model import (
    PCIeLinkSpec,
    MiB,
    GiB,
)


@dataclass(frozen=True)
class TransferRequest:
    """One logical KV-cache transfer."""

    request_id: str
    worker_id: int
    arrival_ns: float
    payload_bytes: int

    def __post_init__(self):
        if not self.request_id:
            raise ValueError("Request identifier required.")

        if (
            type(self.worker_id) is not int
            or self.worker_id < 0
        ):
            raise ValueError("Invalid worker identifier.")

        if (
            not math.isfinite(self.arrival_ns)
            or self.arrival_ns < 0
        ):
            raise ValueError("Invalid arrival time.")

        if (
            type(self.payload_bytes) is not int
            or self.payload_bytes <= 0
        ):
            raise ValueError("Invalid transfer payload.")


class FabricScheduler:
    """Simulate one shared unidirectional fabric resource.

    FIFO and SJF are nonpreemptive.
    Round Robin permits chunk-level interleaving.

    No physical data movement is performed.
    """

    def __init__(
        self,
        link=None,
        policy="fifo",
        quantum_bytes=MiB,
        chunk_overhead_ns=100.0,
        source_bandwidth_gib_s=None,
        destination_bandwidth_gib_s=None,
    ):
        if policy not in ("fifo", "sjf", "rr"):
            raise ValueError("Unsupported policy.")

        if (
            type(quantum_bytes) is not int
            or quantum_bytes <= 0
        ):
            raise ValueError("Invalid quantum size.")

        if (
            not math.isfinite(chunk_overhead_ns)
            or chunk_overhead_ns < 0
        ):
            raise ValueError("Invalid chunk overhead.")

        self.link = (
            PCIeLinkSpec()
            if link is None
            else link
        )

        self.policy = policy
        self.quantum_bytes = quantum_bytes
        self.chunk_overhead_ns = chunk_overhead_ns

        bandwidths = [
            self.link.effective_bandwidth_bytes_s
        ]

        for value in (
            source_bandwidth_gib_s,
            destination_bandwidth_gib_s,
        ):
            if value is not None:
                if (
                    not math.isfinite(value)
                    or value <= 0
                ):
                    raise ValueError(
                        "Invalid endpoint bandwidth."
                    )

                bandwidths.append(value * GiB)

        self.bandwidth_bytes_s = min(bandwidths)

    def simulate(self, requests):
        requests = sorted(
            list(requests),
            key=lambda item: (
                item.arrival_ns,
                item.request_id,
            ),
        )

        if not requests:
            raise ValueError("Empty request trace.")

        identifiers = [
            item.request_id
            for item in requests
        ]

        if len(identifiers) != len(set(identifiers)):
            raise ValueError("Duplicate request identifier.")

        pending = deque()
        shortest = []

        states = {
            request.request_id: {
                "request": request,
                "remaining_bytes": request.payload_bytes,
                "first_start_ns": None,
                "completion_ns": None,
                "service_ns": 0.0,
                "chunks": 0,
            }
            for request in requests
        }

        current_ns = requests[0].arrival_ns
        start_ns = current_ns

        next_arrival = 0
        completed = 0
        busy_ns = 0.0
        total_chunks = 0
        peak_queue_depth = 0

        def enqueue(request):
            if self.policy == "sjf":
                heapq.heappush(
                    shortest,
                    (
                        request.payload_bytes,
                        request.arrival_ns,
                        request.request_id,
                    ),
                )
            else:
                pending.append(request.request_id)

        def queue_depth():
            if self.policy == "sjf":
                return len(shortest)

            return len(pending)

        def admit_arrivals():
            nonlocal next_arrival
            nonlocal peak_queue_depth

            while (
                next_arrival < len(requests)
                and requests[next_arrival].arrival_ns
                <= current_ns
            ):
                enqueue(requests[next_arrival])
                next_arrival += 1

            peak_queue_depth = max(
                peak_queue_depth,
                queue_depth(),
            )

        def dequeue():
            if self.policy == "sjf":
                return heapq.heappop(shortest)[2]

            return pending.popleft()

        while completed < len(requests):
            admit_arrivals()

            if queue_depth() == 0:
                if next_arrival >= len(requests):
                    raise RuntimeError(
                        "Scheduler lost pending requests."
                    )

                current_ns = max(
                    current_ns,
                    requests[next_arrival].arrival_ns,
                )

                admit_arrivals()

            request_id = dequeue()
            state = states[request_id]

            if state["first_start_ns"] is None:
                state["first_start_ns"] = current_ns

            if self.policy == "rr":
                chunk_bytes = min(
                    state["remaining_bytes"],
                    self.quantum_bytes,
                )
            else:
                chunk_bytes = state["remaining_bytes"]

            serialization_ns = (
                chunk_bytes
                / self.bandwidth_bytes_s
                * 1e9
            )

            # Fixed setup cost is charged once per
            # logical request. Dispatch overhead is
            # charged for every scheduled chunk.
            setup_ns = (
                self.link.fixed_latency_ns
                if state["chunks"] == 0
                else 0.0
            )

            duration_ns = (
                serialization_ns
                + setup_ns
                + self.chunk_overhead_ns
            )

            current_ns += duration_ns
            busy_ns += duration_ns

            state["remaining_bytes"] -= chunk_bytes
            state["service_ns"] += duration_ns
            state["chunks"] += 1

            total_chunks += 1

            # Requests arriving during service enter
            # the queue before an unfinished RR request.
            admit_arrivals()

            if state["remaining_bytes"] == 0:
                state["completion_ns"] = current_ns
                completed += 1

            else:
                pending.append(request_id)

                peak_queue_depth = max(
                    peak_queue_depth,
                    queue_depth(),
                )

        records = []

        for request in requests:
            state = states[request.request_id]

            completion_ns = state["completion_ns"]

            response_ns = (
                completion_ns - request.arrival_ns
            )

            queueing_ns = max(
                0.0,
                response_ns - state["service_ns"],
            )

            initial_wait_ns = (
                state["first_start_ns"]
                - request.arrival_ns
            )

            records.append({
                "request_id": request.request_id,
                "worker_id": request.worker_id,
                "payload_bytes": request.payload_bytes,
                "arrival_ns": request.arrival_ns,
                "first_start_ns": (
                    state["first_start_ns"]
                ),
                "completion_ns": completion_ns,
                "response_ns": response_ns,
                "service_ns": state["service_ns"],
                "queueing_ns": queueing_ns,
                "initial_wait_ns": initial_wait_ns,
                "chunks": state["chunks"],
            })

        makespan_ns = current_ns - start_ns

        total_bytes = sum(
            request.payload_bytes
            for request in requests
        )

        result = {
            "experiment_id": "E05",
            "measurement_type": "simulated",
            "policy": self.policy,
            "link": self.link.snapshot(),
            "quantum_bytes": self.quantum_bytes,
            "chunk_overhead_ns": (
                self.chunk_overhead_ns
            ),
            "effective_bandwidth_bytes_s": (
                self.bandwidth_bytes_s
            ),
            "request_count": len(requests),
            "completed_requests": completed,
            "total_payload_bytes": total_bytes,
            "total_chunks": total_chunks,
            "peak_queue_depth": peak_queue_depth,
            "start_ns": start_ns,
            "finish_ns": current_ns,
            "makespan_ns": makespan_ns,
            "busy_ns": busy_ns,
            "idle_ns": max(
                0.0,
                makespan_ns - busy_ns,
            ),
            "link_utilization_percent": (
                100.0 * busy_ns / makespan_ns
            ),
            "payload_throughput_gib_s": (
                total_bytes / GiB
                / (makespan_ns / 1e9)
            ),
            "records": records,
        }

        validate_schedule(result)

        return result


def validate_schedule(result):
    """Check conservation and simulated timing invariants."""

    records = result["records"]

    if len(records) != result["request_count"]:
        raise RuntimeError("Request count mismatch.")

    if result["completed_requests"] != len(records):
        raise RuntimeError("Incomplete transfers.")

    identifiers = {
        record["request_id"]
        for record in records
    }

    if len(identifiers) != len(records):
        raise RuntimeError("Duplicate completion.")

    if sum(
        record["payload_bytes"]
        for record in records
    ) != result["total_payload_bytes"]:
        raise RuntimeError("Payload accounting mismatch.")

    if sum(
        record["chunks"]
        for record in records
    ) != result["total_chunks"]:
        raise RuntimeError("Chunk accounting mismatch.")

    for record in records:
        if not (
            record["arrival_ns"]
            <= record["first_start_ns"]
            <= record["completion_ns"]
        ):
            raise RuntimeError("Invalid event ordering.")

        if record["service_ns"] <= 0:
            raise RuntimeError("Invalid service time.")

        if not math.isclose(
            record["response_ns"],
            record["service_ns"]
            + record["queueing_ns"],
            rel_tol=1e-8,
            abs_tol=1e-5,
        ):
            raise RuntimeError(
                "Response time accounting mismatch."
            )

        if record["queueing_ns"] < 0:
            raise RuntimeError("Negative queueing delay.")

    if not math.isclose(
        sum(
            record["service_ns"]
            for record in records
        ),
        result["busy_ns"],
        rel_tol=1e-8,
        abs_tol=1e-5,
    ):
        raise RuntimeError("Busy time mismatch.")

    if not math.isclose(
        result["busy_ns"] + result["idle_ns"],
        result["makespan_ns"],
        rel_tol=1e-8,
        abs_tol=1e-5,
    ):
        raise RuntimeError("Makespan mismatch.")

    if not (
        0 <= result["link_utilization_percent"]
        <= 100.000001
    ):
        raise RuntimeError("Invalid link utilization.")

    maximum_gib_s = (
        result["effective_bandwidth_bytes_s"] / GiB
    )

    if (
        result["payload_throughput_gib_s"]
        > maximum_gib_s * 1.000001
    ):
        raise RuntimeError(
            "Throughput exceeds modeled capacity."
        )

    return True
