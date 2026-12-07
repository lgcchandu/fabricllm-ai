"""KV-cache transport integration for E06.

Reuse the E05 PCIe analytical model and fabric
scheduler to simulate communication between
prefill and decode worker pools.

No physical network transfers are performed.
"""

from dataclasses import dataclass
import math

from interconnect.pcie_model import PCIeLinkSpec

from interconnect.fabric_scheduler import (
    FabricScheduler,
    TransferRequest,
    validate_schedule,
)

from .request import validate_positive_integer

from .compute_model import (
    validate_nonnegative_number,
)

from .prefill_worker import PrefillResult
from .decode_worker import DecodeInput


MIB = 1024 ** 2
GIB = 1024 ** 3

SUPPORTED_POLICIES = (
    "fifo",
    "sjf",
    "rr",
)


@dataclass(frozen=True)
class CacheTransferResult:
    """Logical KV-cache handoff record."""

    prefill: PrefillResult

    transfer_start_ns: float
    transfer_finish_ns: float

    payload_bytes: int
    service_ns: float
    queueing_ns: float

    chunks: int

    @property
    def request_id(self):
        return self.prefill.request.request_id

    @property
    def source_worker_id(self):
        return self.prefill.assignment.worker_id

    @property
    def precision(self):
        return self.prefill.precision

    @property
    def ready_ns(self):
        return self.prefill.first_token_ns

    @property
    def handoff_latency_ns(self):

        return (
            self.transfer_finish_ns
            - self.ready_ns
        )

    @property
    def initial_wait_ns(self):

        return (
            self.transfer_start_ns
            - self.ready_ns
        )

    @property
    def bypassed(self):

        return not self.prefill.transfer_required

    def to_decode_input(self):

        return DecodeInput(
            prefill=self.prefill,
            cache_ready_ns=self.transfer_finish_ns,
        )

    def snapshot(self):

        return {
            "experiment_id": "E06",
            "measurement_type": "simulated",
            "request_id": self.request_id,
            "source_worker_id":
                self.source_worker_id,
            "precision": self.precision,
            "ready_ns": self.ready_ns,
            "transfer_start_ns":
                self.transfer_start_ns,
            "transfer_finish_ns":
                self.transfer_finish_ns,
            "payload_bytes": self.payload_bytes,
            "service_ns": self.service_ns,
            "queueing_ns": self.queueing_ns,
            "initial_wait_ns": self.initial_wait_ns,
            "handoff_latency_ns":
                self.handoff_latency_ns,
            "chunks": self.chunks,
            "bypassed": self.bypassed,
        }


class CacheTransport:
    """Batch scheduling of logical cache handoffs.

    Prefill completions are converted into E05
    TransferRequest objects.

    The shared fabric schedules all transfers.

    Completion timestamps determine when requests
    become eligible for decode.
    """

    def __init__(
        self,
        link=None,
        policy="fifo",
        quantum_bytes=MIB,
        chunk_overhead_ns=100.0,
        source_bandwidth_gib_s=None,
        destination_bandwidth_gib_s=None,
    ):

        self.link = (
            PCIeLinkSpec(
                generation=5,
                lanes=16,
                payload_efficiency=0.85,
                fixed_latency_ns=250.0,
            )
            if link is None
            else link
        )

        if not isinstance(
            self.link,
            PCIeLinkSpec,
        ):
            raise ValueError(
                "Expected a PCIeLinkSpec"
            )

        if policy not in SUPPORTED_POLICIES:
            raise ValueError(
                f"Unsupported policy: {policy}"
            )

        validate_positive_integer(
            "quantum_bytes",
            quantum_bytes,
        )

        validate_nonnegative_number(
            "chunk_overhead_ns",
            chunk_overhead_ns,
        )

        self.policy = policy
        self.quantum_bytes = quantum_bytes
        self.chunk_overhead_ns = chunk_overhead_ns

        self.source_bandwidth_gib_s = (
            source_bandwidth_gib_s
        )

        self.destination_bandwidth_gib_s = (
            destination_bandwidth_gib_s
        )

        self.scheduler = FabricScheduler(
            link=self.link,
            policy=self.policy,
            quantum_bytes=self.quantum_bytes,
            chunk_overhead_ns=self.chunk_overhead_ns,
            source_bandwidth_gib_s=(
                self.source_bandwidth_gib_s
            ),
            destination_bandwidth_gib_s=(
                self.destination_bandwidth_gib_s
            ),
        )

        self._results = ()
        self._schedule = None
        self._executed = False

    @property
    def results(self):

        return self._results

    @property
    def schedule(self):

        return self._schedule

    def transfer_all(self, prefill_results):
        """Execute one complete transport simulation."""

        if self._executed:
            raise RuntimeError(
                "Create a new CacheTransport instance "
                "for each simulation"
            )

        prefill_results = tuple(prefill_results)

        by_id = {}

        for result in prefill_results:

            if not isinstance(
                result,
                PrefillResult,
            ):
                raise ValueError(
                    "Expected PrefillResult objects"
                )

            request_id = result.request.request_id

            if request_id in by_id:
                raise ValueError(
                    "Duplicate prefill request"
                )

            by_id[request_id] = result

        ordered = sorted(
            prefill_results,
            key=lambda result: (
                result.first_token_ns,
                result.request.request_id,
            ),
        )

        transfers = []

        for result in ordered:

            if not result.transfer_required:
                continue

            transfers.append(
                TransferRequest(
                    request_id=(
                        result.request.request_id
                    ),
                    worker_id=(
                        result.assignment.worker_id
                    ),
                    arrival_ns=result.first_token_ns,
                    payload_bytes=(
                        result.transfer_payload_bytes
                    ),
                )
            )

        schedule = None
        transfer_records = {}

        if transfers:

            schedule = self.scheduler.simulate(
                transfers
            )

            validate_schedule(schedule)

            for record in schedule["records"]:

                request_id = record["request_id"]

                if request_id in transfer_records:
                    raise ValueError(
                        "Duplicate transfer record"
                    )

                transfer_records[request_id] = (
                    record
                )

            expected_ids = {
                request.request_id
                for request in transfers
            }

            if (
                set(transfer_records)
                != expected_ids
            ):
                raise ValueError(
                    "Transfer conservation failure"
                )

        results = []

        for prefill in ordered:

            request_id = (
                prefill.request.request_id
            )

            if not prefill.transfer_required:

                result = CacheTransferResult(
                    prefill=prefill,
                    transfer_start_ns=(
                        prefill.first_token_ns
                    ),
                    transfer_finish_ns=(
                        prefill.first_token_ns
                    ),
                    payload_bytes=0,
                    service_ns=0.0,
                    queueing_ns=0.0,
                    chunks=0,
                )

            else:

                record = transfer_records[
                    request_id
                ]

                if (
                    record["worker_id"]
                    != prefill.assignment.worker_id
                ):
                    raise ValueError(
                        "Source worker mismatch"
                    )

                if not math.isclose(
                    record["arrival_ns"],
                    prefill.first_token_ns,
                    rel_tol=0.0,
                    abs_tol=1e-3,
                ):
                    raise ValueError(
                        "Transfer arrival mismatch"
                    )

                result = CacheTransferResult(
                    prefill=prefill,
                    transfer_start_ns=(
                        record["first_start_ns"]
                    ),
                    transfer_finish_ns=(
                        record["completion_ns"]
                    ),
                    payload_bytes=(
                        record["payload_bytes"]
                    ),
                    service_ns=record["service_ns"],
                    queueing_ns=(
                        record["queueing_ns"]
                    ),
                    chunks=record["chunks"],
                )

            self.validate_result(result)

            results.append(result)

        # Decode eligibility depends on transfer
        # completion, not original request arrival.

        results.sort(
            key=lambda result: (
                result.transfer_finish_ns,
                result.request_id,
            ),
        )

        self._results = tuple(results)
        self._schedule = schedule
        self._executed = True

        self.validate()

        return self._results

    def validate_result(self, result):
        """Validate one logical cache handoff."""

        if not isinstance(
            result,
            CacheTransferResult,
        ):
            raise ValueError(
                "Invalid transfer result"
            )

        for name in (
            "transfer_start_ns",
            "transfer_finish_ns",
            "service_ns",
            "queueing_ns",
        ):

            validate_nonnegative_number(
                name,
                getattr(result, name),
            )

        if (
            result.transfer_start_ns
            < result.ready_ns
        ):
            raise ValueError(
                "Transfer started before prefill"
            )

        if (
            result.transfer_finish_ns
            < result.transfer_start_ns
        ):
            raise ValueError(
                "Invalid transfer completion"
            )

        expected_bytes = (
            result.prefill.transfer_payload_bytes
        )

        if result.payload_bytes != expected_bytes:
            raise ValueError(
                "KV-cache payload mismatch"
            )

        if result.bypassed:

            if (
                result.payload_bytes != 0
                or result.service_ns != 0
                or result.queueing_ns != 0
                or result.chunks != 0
                or result.handoff_latency_ns != 0
            ):
                raise ValueError(
                    "Invalid bypassed transfer"
                )

        else:

            validate_positive_integer(
                "payload_bytes",
                result.payload_bytes,
            )

            validate_positive_integer(
                "chunks",
                result.chunks,
            )

            if result.service_ns <= 0:
                raise ValueError(
                    "Transfer service must be positive"
                )

        expected_latency = (
            result.service_ns
            + result.queueing_ns
        )

        if not math.isclose(
            result.handoff_latency_ns,
            expected_latency,
            rel_tol=1e-9,
            abs_tol=1e-3,
        ):
            raise ValueError(
                "Handoff latency decomposition "
                "failure"
            )

        if (
            result.initial_wait_ns
            > result.queueing_ns + 1e-3
        ):
            raise ValueError(
                "Initial wait exceeds total queueing"
            )

        return True

    def validate(self):
        """Validate all transfers and conservation."""

        if not self._executed:
            raise RuntimeError(
                "Transport has not been executed"
            )

        request_ids = [
            result.request_id
            for result in self._results
        ]

        if len(request_ids) != len(set(request_ids)):
            raise ValueError(
                "Duplicate transport result"
            )

        for result in self._results:
            self.validate_result(result)

        active = [
            result
            for result in self._results
            if not result.bypassed
        ]

        if active:

            if self._schedule is None:
                raise ValueError(
                    "Missing fabric schedule"
                )

            validate_schedule(self._schedule)

            if (
                len(active)
                != self._schedule[
                    "completed_requests"
                ]
            ):
                raise ValueError(
                    "Completed transfer count mismatch"
                )

            total_bytes = sum(
                result.payload_bytes
                for result in active
            )

            if (
                total_bytes
                != self._schedule[
                    "total_payload_bytes"
                ]
            ):
                raise ValueError(
                    "Total payload conservation failure"
                )

            total_service_ns = math.fsum(
                result.service_ns
                for result in active
            )

            if not math.isclose(
                total_service_ns,
                self._schedule["busy_ns"],
                rel_tol=1e-9,
                abs_tol=1e-3,
            ):
                raise ValueError(
                    "Fabric busy-time mismatch"
                )

            total_chunks = sum(
                result.chunks
                for result in active
            )

            if (
                total_chunks
                != self._schedule["total_chunks"]
            ):
                raise ValueError(
                    "Transfer chunk conservation failure"
                )

        elif self._schedule is not None:

            raise ValueError(
                "Unexpected fabric schedule"
            )

        return True

    def decode_inputs(self):
        """Return cache-ready requests for decode."""

        self.validate()

        return tuple(
            result.to_decode_input()
            for result in self._results
        )

    def summary(
        self,
        observation_end_ns=None,
    ):
        """Summarize communication over a common window."""

        self.validate()

        latest_finish_ns = max(
            (
                result.transfer_finish_ns
                for result in self._results
            ),
            default=0.0,
        )

        if observation_end_ns is None:

            observation_end_ns = (
                latest_finish_ns
            )

        validate_nonnegative_number(
            "observation_end_ns",
            observation_end_ns,
        )

        if observation_end_ns < latest_finish_ns:
            raise ValueError(
                "Observation window excludes transfers"
            )

        active = [
            result
            for result in self._results
            if not result.bypassed
        ]

        total_bytes = sum(
            result.payload_bytes
            for result in active
        )

        busy_ns = math.fsum(
            result.service_ns
            for result in active
        )

        utilization = (
            100.0 * busy_ns / observation_end_ns
            if observation_end_ns > 0
            else 0.0
        )

        if utilization > 100.0 + 1e-7:
            raise ValueError(
                "Fabric utilization exceeds capacity"
            )

        throughput_gib_s = (
            total_bytes / GIB
            / (observation_end_ns / 1e9)
            if observation_end_ns > 0
            else 0.0
        )

        count = len(active)

        mean_handoff_ns = (
            math.fsum(
                result.handoff_latency_ns
                for result in active
            ) / count
            if count
            else 0.0
        )

        mean_queueing_ns = (
            math.fsum(
                result.queueing_ns
                for result in active
            ) / count
            if count
            else 0.0
        )

        return {
            "experiment_id": "E06",
            "measurement_type": "simulated",
            "policy": self.policy,
            "link": self.link.snapshot(),
            "quantum_bytes": self.quantum_bytes,
            "chunk_overhead_ns":
                self.chunk_overhead_ns,
            "completed_requests": len(
                self._results
            ),
            "completed_transfers": count,
            "bypassed_requests": (
                len(self._results) - count
            ),
            "total_payload_bytes": total_bytes,
            "total_payload_gib": total_bytes / GIB,
            "total_chunks": sum(
                result.chunks
                for result in active
            ),
            "fabric_busy_ns": busy_ns,
            "observation_start_ns": 0.0,
            "observation_end_ns":
                observation_end_ns,
            "fabric_utilization_percent":
                utilization,
            "payload_throughput_gib_s":
                throughput_gib_s,
            "mean_handoff_ns": mean_handoff_ns,
            "mean_queueing_ns": mean_queueing_ns,
            "fabric_active_window_utilization_percent": (
                self._schedule[
                    "link_utilization_percent"
                ]
                if self._schedule is not None
                else 0.0
            ),
        }
