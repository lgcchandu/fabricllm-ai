"""Prefill worker execution for E06 simulation."""

from dataclasses import dataclass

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
class PrefillResult:
    """Output of a simulated prefill execution."""

    request: InferenceRequest
    assignment: WorkerAssignment
    precision: str
    kv_payload_bytes: int

    @property
    def first_token_ns(self):
        """First token is produced at prefill completion."""

        return self.assignment.finish_ns

    @property
    def ttft_ns(self):
        return (
            self.first_token_ns
            - self.request.arrival_ns
        )

    @property
    def transfer_required(self):
        """Single-output-token requests need no decode."""

        return (
            self.request.remaining_decode_tokens > 0
        )

    @property
    def transfer_payload_bytes(self):

        if not self.transfer_required:
            return 0

        return self.kv_payload_bytes

    def snapshot(self):

        return {
            "experiment_id": "E06",
            "measurement_type": "simulated",
            "request": self.request.snapshot(),
            "assignment": self.assignment.snapshot(),
            "precision": self.precision,
            "kv_payload_bytes":
                self.kv_payload_bytes,
            "first_token_ns": self.first_token_ns,
            "ttft_ns": self.ttft_ns,
            "transfer_required":
                self.transfer_required,
            "transfer_payload_bytes":
                self.transfer_payload_bytes,
        }


class PrefillWorkerPool:
    """Request-level prefill scheduling."""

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
            name="prefill",
        )

        self._results = []

    @property
    def results(self):
        return tuple(self._results)

    def process(self, request):
        """Schedule prefill for one logical request."""

        if not isinstance(
            request,
            InferenceRequest,
        ):
            raise ValueError(
                "Expected an InferenceRequest"
            )

        service_ns = (
            self.timing_model.prefill_time_ns(
                request.prompt_tokens
            )
        )

        payload_bytes = request.kv_payload_bytes(
            precision=self.precision,
            model=self.model_spec,
        )

        assignment = self.pool.assign(
            request_id=request.request_id,
            ready_ns=request.arrival_ns,
            service_ns=service_ns,
        )

        result = PrefillResult(
            request=request,
            assignment=assignment,
            precision=self.precision,
            kv_payload_bytes=payload_bytes,
        )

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

        results = [
            self.process(request)
            for request in ordered
        ]

        self.pool.validate()

        return tuple(results)

    def summary(
        self,
        observation_end_ns=None,
    ):

        summary = self.pool.summary(
            observation_end_ns=observation_end_ns,
        )

        summary.update({
            "experiment_id": "E06",
            "measurement_type": "simulated",
            "precision": self.precision,
            "completed_prefill_requests": len(
                self._results
            ),
            "total_prompt_tokens": sum(
                result.request.prompt_tokens
                for result in self._results
            ),
            "first_tokens_generated": len(
                self._results
            ),
            "total_kv_payload_bytes": sum(
                result.kv_payload_bytes
                for result in self._results
            ),
            "total_transfer_payload_bytes": sum(
                result.transfer_payload_bytes
                for result in self._results
            ),
            "timing_model":
                self.timing_model.snapshot(),
            "model_spec":
                self.model_spec.snapshot(),
        })

        return summary
