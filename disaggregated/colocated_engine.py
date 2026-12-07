"""Colocated inference baseline for E06.

Prefill and decode execute sequentially on the
same compute worker.

This is a discrete-event timing model, not
actual transformer inference.
"""

from dataclasses import dataclass
import math

from .request import (
    InferenceRequest,
    ModelSpec,
    PRECISION_BYTES,
)

from .compute_model import ComputeTimingModel

from .worker_pool import (
    WorkerPool,
    WorkerAssignment,
)


@dataclass(frozen=True)
class ColocatedResult:
    """Completed colocated inference request."""

    request: InferenceRequest
    assignment: WorkerAssignment

    precision: str

    prefill_service_ns: float
    decode_service_ns: float

    token_completion_ns: tuple

    initial_kv_bytes: int
    final_kv_bytes: int

    @property
    def first_token_ns(self):

        return self.token_completion_ns[0]

    @property
    def completion_ns(self):

        return self.assignment.finish_ns

    @property
    def generated_tokens(self):

        return len(self.token_completion_ns)

    @property
    def decode_tokens(self):

        return self.generated_tokens - 1

    @property
    def prefill_queueing_ns(self):

        return self.assignment.queueing_ns

    @property
    def decode_queueing_ns(self):

        return 0.0

    @property
    def handoff_latency_ns(self):

        return 0.0

    @property
    def transfer_payload_bytes(self):

        return 0

    @property
    def ttft_ns(self):

        return (
            self.first_token_ns
            - self.request.arrival_ns
        )

    @property
    def tpot_ns(self):

        if self.generated_tokens <= 1:
            return None

        return (
            self.completion_ns
            - self.first_token_ns
        ) / (self.generated_tokens - 1)

    @property
    def e2e_latency_ns(self):

        return (
            self.completion_ns
            - self.request.arrival_ns
        )

    @property
    def inter_token_latencies_ns(self):

        return tuple(
            current - previous
            for previous, current in zip(
                self.token_completion_ns,
                self.token_completion_ns[1:],
            )
        )

    @property
    def cache_growth_bytes(self):

        return (
            self.final_kv_bytes
            - self.initial_kv_bytes
        )

    def snapshot(self):

        return {
            "experiment_id": "E06",
            "measurement_type": "simulated",
            "architecture": "colocated",
            "request": self.request.snapshot(),
            "assignment":
                self.assignment.snapshot(),
            "precision": self.precision,
            "first_token_ns":
                self.first_token_ns,
            "completion_ns":
                self.completion_ns,
            "generated_tokens":
                self.generated_tokens,
            "decode_tokens":
                self.decode_tokens,
            "prefill_queueing_ns":
                self.prefill_queueing_ns,
            "prefill_service_ns":
                self.prefill_service_ns,
            "decode_queueing_ns":
                self.decode_queueing_ns,
            "decode_service_ns":
                self.decode_service_ns,
            "handoff_latency_ns":
                self.handoff_latency_ns,
            "transfer_payload_bytes":
                self.transfer_payload_bytes,
            "ttft_ns": self.ttft_ns,
            "tpot_ns": self.tpot_ns,
            "e2e_latency_ns":
                self.e2e_latency_ns,
            "initial_kv_bytes":
                self.initial_kv_bytes,
            "final_kv_bytes":
                self.final_kv_bytes,
            "cache_growth_bytes":
                self.cache_growth_bytes,
            "token_completion_ns":
                list(self.token_completion_ns),
            "inter_token_latencies_ns":
                list(self.inter_token_latencies_ns),
        }


class ColocatedEngine:
    """Non-preemptive colocated inference baseline."""

    def __init__(
        self,
        worker_count,
        timing_model=None,
        model_spec=None,
        precision="float32",
    ):

        if precision not in PRECISION_BYTES:
            raise ValueError(
                f"Unsupported precision: {precision}"
            )

        self.timing_model = (
            ComputeTimingModel()
            if timing_model is None
            else timing_model
        )

        self.model_spec = (
            ModelSpec()
            if model_spec is None
            else model_spec
        )

        if not isinstance(
            self.timing_model,
            ComputeTimingModel,
        ):
            raise ValueError(
                "Invalid compute timing model"
            )

        if not isinstance(
            self.model_spec,
            ModelSpec,
        ):
            raise ValueError(
                "Invalid model specification"
            )

        self.precision = precision

        self.pool = WorkerPool(
            worker_count=worker_count,
            name="colocated",
        )

        self._results = []

    @property
    def results(self):

        return tuple(self._results)

    @property
    def worker_count(self):

        return self.pool.worker_count

    def process(self, request):
        """Execute prefill and decode on one worker."""

        if not isinstance(
            request,
            InferenceRequest,
        ):
            raise ValueError(
                "Expected an InferenceRequest"
            )

        prefill_ns = (
            self.timing_model.prefill_time_ns(
                request.prompt_tokens
            )
        )

        decode_ns = (
            self.timing_model.decode_time_ns(
                request.prompt_tokens,
                request.output_tokens,
            )
        )

        initial_kv_bytes = (
            request.kv_payload_bytes(
                precision=self.precision,
                model=self.model_spec,
            )
        )

        final_kv_bytes = self.model_spec.kv_bytes(
            sequence_length=(
                request.prompt_tokens
                + request.remaining_decode_tokens
            ),
            precision=self.precision,
        )

        assignment = self.pool.assign(
            request_id=request.request_id,
            ready_ns=request.arrival_ns,
            service_ns=prefill_ns + decode_ns,
        )

        first_token_ns = (
            assignment.start_ns + prefill_ns
        )

        timestamps = [first_token_ns]

        current_ns = first_token_ns

        for step in range(
            1,
            request.output_tokens,
        ):

            context_tokens = (
                request.prompt_tokens + step
            )

            current_ns += (
                self.timing_model
                .decode_token_time_ns(
                    context_tokens
                )
            )

            timestamps.append(current_ns)

        if not math.isclose(
            timestamps[-1],
            assignment.finish_ns,
            rel_tol=1e-12,
            abs_tol=1e-3,
        ):
            raise ValueError(
                "Token timing does not match "
                "scheduled completion"
            )

        timestamps[-1] = (
            assignment.finish_ns
        )

        result = ColocatedResult(
            request=request,
            assignment=assignment,
            precision=self.precision,
            prefill_service_ns=prefill_ns,
            decode_service_ns=decode_ns,
            token_completion_ns=tuple(
                timestamps
            ),
            initial_kv_bytes=initial_kv_bytes,
            final_kv_bytes=final_kv_bytes,
        )

        self.validate_result(result)

        self._results.append(result)

        return result

    def process_all(self, requests):
        """Schedule requests in deterministic FIFO order."""

        requests = tuple(requests)

        for request in requests:

            if not isinstance(
                request,
                InferenceRequest,
            ):
                raise ValueError(
                    "Invalid inference request"
                )

        ordered = sorted(
            requests,
            key=lambda request: (
                request.arrival_ns,
                request.request_id,
            ),
        )

        results = tuple(
            self.process(request)
            for request in ordered
        )

        self.validate()

        return results

    def validate_result(self, result):
        """Validate token, timing and cache conservation."""

        if not isinstance(
            result,
            ColocatedResult,
        ):
            raise ValueError(
                "Invalid colocated result"
            )

        request = result.request
        assignment = result.assignment

        if (
            assignment.request_id
            != request.request_id
        ):
            raise ValueError(
                "Request identifier mismatch"
            )

        if assignment.ready_ns != request.arrival_ns:
            raise ValueError(
                "Request arrival mismatch"
            )

        if assignment.start_ns < request.arrival_ns:
            raise ValueError(
                "Execution started before arrival"
            )

        if result.precision != self.precision:
            raise ValueError(
                "Precision mismatch"
            )

        if (
            result.generated_tokens
            != request.output_tokens
        ):
            raise ValueError(
                "Output token conservation failure"
            )

        timestamps = result.token_completion_ns

        if any(
            not math.isfinite(timestamp)
            for timestamp in timestamps
        ):
            raise ValueError(
                "Nonfinite token timestamp"
            )

        if any(
            current < previous
            for previous, current in zip(
                timestamps,
                timestamps[1:],
            )
        ):
            raise ValueError(
                "Unordered token timestamps"
            )

        expected_prefill_ns = (
            self.timing_model.prefill_time_ns(
                request.prompt_tokens
            )
        )

        expected_decode_ns = (
            self.timing_model.decode_time_ns(
                request.prompt_tokens,
                request.output_tokens,
            )
        )

        expected_first_token = (
            assignment.start_ns
            + expected_prefill_ns
        )

        checks = (
            (
                result.prefill_service_ns,
                expected_prefill_ns,
                "Prefill service mismatch",
            ),
            (
                result.decode_service_ns,
                expected_decode_ns,
                "Decode service mismatch",
            ),
            (
                assignment.service_ns,
                expected_prefill_ns
                + expected_decode_ns,
                "Total service mismatch",
            ),
            (
                assignment.finish_ns
                - assignment.start_ns,
                assignment.service_ns,
                "Assignment duration mismatch",
            ),
            (
                result.first_token_ns,
                expected_first_token,
                "First-token timing mismatch",
            ),
            (
                timestamps[-1],
                assignment.finish_ns,
                "Completion timing mismatch",
            ),
            (
                result.e2e_latency_ns,
                result.prefill_queueing_ns
                + result.prefill_service_ns
                + result.decode_service_ns,
                "End-to-end latency mismatch",
            ),
        )

        for actual, expected, message in checks:

            if not math.isclose(
                actual,
                expected,
                rel_tol=1e-9,
                abs_tol=1e-3,
            ):
                raise ValueError(message)

        for step, interval_ns in enumerate(
            result.inter_token_latencies_ns,
            start=1,
        ):

            expected_ns = (
                self.timing_model
                .decode_token_time_ns(
                    request.prompt_tokens + step
                )
            )

            if not math.isclose(
                interval_ns,
                expected_ns,
                rel_tol=1e-9,
                abs_tol=1e-3,
            ):
                raise ValueError(
                    "Decode token timing mismatch"
                )

        expected_initial = (
            request.kv_payload_bytes(
                precision=self.precision,
                model=self.model_spec,
            )
        )

        expected_final = self.model_spec.kv_bytes(
            sequence_length=(
                request.prompt_tokens
                + request.remaining_decode_tokens
            ),
            precision=self.precision,
        )

        if (
            result.initial_kv_bytes
            != expected_initial
            or result.final_kv_bytes
            != expected_final
        ):
            raise ValueError(
                "KV-cache accounting mismatch"
            )

        return True

    def validate(self):
        """Validate the complete baseline execution."""

        self.pool.validate()

        if (
            len(self._results)
            != len(self.pool.assignments)
        ):
            raise ValueError(
                "Request conservation failure"
            )

        for result, assignment in zip(
            self._results,
            self.pool.assignments,
        ):

            if result.assignment != assignment:
                raise ValueError(
                    "Worker assignment mismatch"
                )

            self.validate_result(result)

        return True

    def summary(
        self,
        observation_end_ns=None,
    ):
        """Summarize baseline execution."""

        self.validate()

        summary = self.pool.summary(
            observation_end_ns=observation_end_ns,
        )

        total_prefill_ns = math.fsum(
            result.prefill_service_ns
            for result in self._results
        )

        total_decode_ns = math.fsum(
            result.decode_service_ns
            for result in self._results
        )

        total_output_tokens = sum(
            result.generated_tokens
            for result in self._results
        )

        duration_ns = summary[
            "observation_duration_ns"
        ]

        request_throughput = (
            len(self._results) * 1e9 / duration_ns
            if duration_ns > 0
            else 0.0
        )

        token_throughput = (
            total_output_tokens * 1e9 / duration_ns
            if duration_ns > 0
            else 0.0
        )

        summary.update({
            "experiment_id": "E06",
            "measurement_type": "simulated",
            "architecture": "colocated",
            "precision": self.precision,
            "total_compute_workers":
                self.worker_count,
            "completed_requests":
                len(self._results),
            "total_prompt_tokens": sum(
                result.request.prompt_tokens
                for result in self._results
            ),
            "total_output_tokens":
                total_output_tokens,
            "total_decode_tokens": sum(
                result.decode_tokens
                for result in self._results
            ),
            "total_prefill_service_ns":
                total_prefill_ns,
            "total_decode_service_ns":
                total_decode_ns,
            "total_transfer_payload_bytes": 0,
            "total_handoff_latency_ns": 0.0,
            "fabric_utilization_percent": 0.0,
            "request_throughput_rps":
                request_throughput,
            "output_token_throughput_tps":
                token_throughput,
            "total_initial_kv_bytes": sum(
                result.initial_kv_bytes
                for result in self._results
            ),
            "total_final_kv_bytes": sum(
                result.final_kv_bytes
                for result in self._results
            ),
            "total_cache_growth_bytes": sum(
                result.cache_growth_bytes
                for result in self._results
            ),
            "timing_model":
                self.timing_model.snapshot(),
            "model_spec":
                self.model_spec.snapshot(),
        })

        return summary
