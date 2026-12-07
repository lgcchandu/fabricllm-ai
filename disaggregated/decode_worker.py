"""Autoregressive decode worker simulation for E06.

This module models token generation timestamps.
It does not execute actual transformer inference.
"""

from dataclasses import dataclass
import math

from .request import (
    InferenceRequest,
    ModelSpec,
    PRECISION_BYTES,
)

from .compute_model import (
    ComputeTimingModel,
    validate_nonnegative_number,
)

from .worker_pool import (
    WorkerPool,
    WorkerAssignment,
)

from .prefill_worker import PrefillResult


@dataclass(frozen=True)
class DecodeInput:
    """A prefill result with cache availability time."""

    prefill: PrefillResult
    cache_ready_ns: float

    def __post_init__(self):

        if not isinstance(
            self.prefill,
            PrefillResult,
        ):
            raise ValueError(
                "Expected a PrefillResult"
            )

        validate_nonnegative_number(
            "cache_ready_ns",
            self.cache_ready_ns,
        )

        if (
            self.cache_ready_ns
            < self.prefill.first_token_ns
        ):
            raise ValueError(
                "Cache cannot arrive before "
                "prefill completion"
            )

        if not self.prefill.transfer_required:

            if (
                self.cache_ready_ns
                != self.prefill.first_token_ns
            ):
                raise ValueError(
                    "Single-token requests must "
                    "bypass cache transfer"
                )

    @property
    def request(self):
        return self.prefill.request

    @property
    def handoff_latency_ns(self):

        return (
            self.cache_ready_ns
            - self.prefill.first_token_ns
        )


@dataclass(frozen=True)
class DecodeResult:
    """Completed simulated inference request."""

    decode_input: DecodeInput
    assignment: WorkerAssignment | None
    token_completion_ns: tuple
    initial_kv_bytes: int
    final_kv_bytes: int

    @property
    def request(self):
        return self.decode_input.request

    @property
    def first_token_ns(self):

        return (
            self.decode_input.prefill.first_token_ns
        )

    @property
    def completion_ns(self):

        if self.assignment is None:
            return self.first_token_ns

        return self.assignment.finish_ns

    @property
    def generated_tokens(self):

        return len(self.token_completion_ns)

    @property
    def decode_tokens(self):

        return self.generated_tokens - 1

    @property
    def ttft_ns(self):

        return (
            self.first_token_ns
            - self.request.arrival_ns
        )

    @property
    def tpot_ns(self):
        """Mean elapsed time between output tokens.

        Includes cache handoff and decode queueing.
        Undefined for single-token requests.
        """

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
    def decode_queueing_ns(self):

        if self.assignment is None:
            return 0.0

        return self.assignment.queueing_ns

    @property
    def decode_service_ns(self):

        if self.assignment is None:
            return 0.0

        return self.assignment.service_ns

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
            "request": self.request.snapshot(),
            "precision":
                self.decode_input.prefill.precision,
            "assignment": (
                self.assignment.snapshot()
                if self.assignment is not None
                else None
            ),
            "cache_ready_ns":
                self.decode_input.cache_ready_ns,
            "handoff_latency_ns":
                self.decode_input.handoff_latency_ns,
            "first_token_ns": self.first_token_ns,
            "completion_ns": self.completion_ns,
            "generated_tokens": self.generated_tokens,
            "decode_tokens": self.decode_tokens,
            "ttft_ns": self.ttft_ns,
            "tpot_ns": self.tpot_ns,
            "e2e_latency_ns": self.e2e_latency_ns,
            "decode_queueing_ns":
                self.decode_queueing_ns,
            "decode_service_ns":
                self.decode_service_ns,
            "initial_kv_bytes": self.initial_kv_bytes,
            "final_kv_bytes": self.final_kv_bytes,
            "cache_growth_bytes":
                self.cache_growth_bytes,
            "token_completion_ns":
                list(self.token_completion_ns),
            "inter_token_latencies_ns":
                list(self.inter_token_latencies_ns),
        }


class DecodeWorkerPool:
    """Non-preemptive request-level decode scheduling."""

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
            name="decode",
        )

        self._results = []
        self._request_ids = set()
        self._last_ready_ns = -1.0

    @property
    def results(self):

        return tuple(self._results)

    def process(self, decode_input):
        """Schedule a request after cache arrival."""

        if not isinstance(
            decode_input,
            DecodeInput,
        ):
            raise ValueError(
                "Expected a DecodeInput"
            )

        request = decode_input.request

        if request.request_id in self._request_ids:
            raise ValueError(
                "Duplicate decode request"
            )

        if (
            decode_input.cache_ready_ns
            < self._last_ready_ns
        ):
            raise ValueError(
                "Decode inputs must be submitted "
                "in cache-ready order"
            )

        prefill = decode_input.prefill

        if prefill.precision != self.precision:
            raise ValueError(
                "Prefill and decode precision mismatch"
            )

        initial_kv_bytes = (
            request.kv_payload_bytes(
                precision=self.precision,
                model=self.model_spec,
            )
        )

        if (
            initial_kv_bytes
            != prefill.kv_payload_bytes
        ):
            raise ValueError(
                "Prefill KV-cache size mismatch"
            )

        remaining = (
            request.remaining_decode_tokens
        )

        timestamps = [
            prefill.first_token_ns
        ]

        assignment = None

        if remaining > 0:

            service_ns = (
                self.timing_model.decode_time_ns(
                    request.prompt_tokens,
                    request.output_tokens,
                )
            )

            assignment = self.pool.assign(
                request_id=request.request_id,
                ready_ns=decode_input.cache_ready_ns,
                service_ns=service_ns,
            )

            current_ns = assignment.start_ns

            for step in range(1, remaining + 1):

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

            # Verify that iterative token timing
            # matches the closed-form service model.

            if not math.isclose(
                timestamps[-1],
                assignment.finish_ns,
                rel_tol=1e-12,
                abs_tol=1e-3,
            ):
                raise ValueError(
                    "Token timing does not match "
                    "decode service duration"
                )

            # Normalize floating-point accumulation
            # to the scheduled completion timestamp.

            timestamps[-1] = (
                assignment.finish_ns
            )

        # The last sampled output token has not
        # yet been processed as a model input.
        # Therefore only output_tokens - 1 new
        # KV entries are created during decode.

        final_kv_bytes = self.model_spec.kv_bytes(
            sequence_length=(
                request.prompt_tokens + remaining
            ),
            precision=self.precision,
        )

        result = DecodeResult(
            decode_input=decode_input,
            assignment=assignment,
            token_completion_ns=tuple(timestamps),
            initial_kv_bytes=initial_kv_bytes,
            final_kv_bytes=final_kv_bytes,
        )

        self.validate_result(result)

        self._results.append(result)

        self._request_ids.add(
            request.request_id
        )

        self._last_ready_ns = (
            decode_input.cache_ready_ns
        )

        return result

    def process_all(self, decode_inputs):
        """Schedule requests by cache availability."""

        decode_inputs = tuple(decode_inputs)

        for item in decode_inputs:

            if not isinstance(item, DecodeInput):
                raise ValueError(
                    "Invalid decode input"
                )

        ordered = sorted(
            decode_inputs,
            key=lambda item: (
                item.cache_ready_ns,
                item.request.request_id,
            ),
        )

        results = tuple(
            self.process(item)
            for item in ordered
        )

        self.validate()

        return results

    def validate_result(self, result):
        """Validate token and latency conservation."""

        if not isinstance(result, DecodeResult):
            raise ValueError(
                "Invalid decode result"
            )

        request = result.request
        prefill = result.decode_input.prefill

        if (
            result.generated_tokens
            != request.output_tokens
        ):
            raise ValueError(
                "Output token conservation failure"
            )

        if (
            result.decode_tokens
            != request.remaining_decode_tokens
        ):
            raise ValueError(
                "Decode token conservation failure"
            )

        timestamps = result.token_completion_ns

        if timestamps[0] != prefill.first_token_ns:
            raise ValueError(
                "First-token timestamp mismatch"
            )

        if timestamps[-1] != result.completion_ns:
            raise ValueError(
                "Completion timestamp mismatch"
            )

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
                "Token timestamps are unordered"
            )

        if request.remaining_decode_tokens == 0:

            if result.assignment is not None:
                raise ValueError(
                    "Single-token request used "
                    "a decode worker"
                )

        else:

            if result.assignment is None:
                raise ValueError(
                    "Missing decode assignment"
                )

            if (
                result.assignment.ready_ns
                != result.decode_input.cache_ready_ns
            ):
                raise ValueError(
                    "Decode ready timestamp mismatch"
                )

            if (
                result.assignment.start_ns
                < result.decode_input.cache_ready_ns
            ):
                raise ValueError(
                    "Decode started before cache arrival"
                )

            if (
                timestamps[1]
                < result.assignment.start_ns
            ):
                raise ValueError(
                    "Decode token generated before "
                    "worker execution"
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

        expected_latency = (
            result.ttft_ns
            + result.decode_input.handoff_latency_ns
            + result.decode_queueing_ns
            + result.decode_service_ns
        )

        if not math.isclose(
            result.e2e_latency_ns,
            expected_latency,
            rel_tol=1e-9,
            abs_tol=1e-3,
        ):
            raise ValueError(
                "End-to-end latency decomposition "
                "failure"
            )

        return True

    def validate(self):
        """Validate the complete decode worker pool."""

        self.pool.validate()

        if len(self._request_ids) != len(self._results):
            raise ValueError(
                "Request conservation failure"
            )

        expected_assignments = sum(
            result.decode_tokens > 0
            for result in self._results
        )

        if (
            len(self.pool.assignments)
            != expected_assignments
        ):
            raise ValueError(
                "Decode assignment conservation failure"
            )

        for result in self._results:
            self.validate_result(result)

        return True

    def summary(
        self,
        observation_end_ns=None,
    ):
        """Summarize decode execution and token counts."""

        self.validate()

        if observation_end_ns is None:

            observation_end_ns = max(
                (
                    result.completion_ns
                    for result in self._results
                ),
                default=0.0,
            )

        if any(
            result.completion_ns > observation_end_ns
            for result in self._results
        ):
            raise ValueError(
                "Observation window excludes "
                "completed requests"
            )

        summary = self.pool.summary(
            observation_end_ns=observation_end_ns,
        )

        summary.update({
            "experiment_id": "E06",
            "measurement_type": "simulated",
            "precision": self.precision,
            "completed_requests": len(
                self._results
            ),
            "decode_executed_requests": sum(
                result.decode_tokens > 0
                for result in self._results
            ),
            "single_token_requests": sum(
                result.decode_tokens == 0
                for result in self._results
            ),
            "total_output_tokens": sum(
                result.generated_tokens
                for result in self._results
            ),
            "total_decode_tokens": sum(
                result.decode_tokens
                for result in self._results
            ),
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
