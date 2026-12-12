"""E06 batch discrete-event orchestration; no actual model inference."""

from dataclasses import dataclass
import math

from .request import InferenceRequest
from .prefill_worker import PrefillWorkerPool
from .cache_transport import CacheTransport, CacheTransferResult
from .decode_worker import DecodeWorkerPool, DecodeResult


@dataclass(frozen=True)
class DisaggregatedResult:
    """Join transport and decode records without duplicating timing logic."""

    transfer: CacheTransferResult
    decode: DecodeResult

    @property
    def request(self):
        return self.decode.request

    @property
    def precision(self):
        return self.transfer.precision

    @property
    def prefill_queueing_ns(self):
        return self.transfer.prefill.assignment.queueing_ns

    @property
    def prefill_service_ns(self):
        return self.transfer.prefill.assignment.service_ns

    @property
    def handoff_latency_ns(self):
        return self.transfer.handoff_latency_ns

    @property
    def transfer_payload_bytes(self):
        return self.transfer.payload_bytes

    @property
    def first_token_ns(self):
        return self.decode.first_token_ns

    @property
    def completion_ns(self):
        return self.decode.completion_ns

    @property
    def generated_tokens(self):
        return self.decode.generated_tokens

    @property
    def decode_tokens(self):
        return self.decode.decode_tokens

    @property
    def decode_queueing_ns(self):
        return self.decode.decode_queueing_ns

    @property
    def decode_service_ns(self):
        return self.decode.decode_service_ns

    @property
    def ttft_ns(self):
        return self.decode.ttft_ns

    @property
    def tpot_ns(self):
        return self.decode.tpot_ns

    @property
    def e2e_latency_ns(self):
        return self.decode.e2e_latency_ns

    @property
    def token_completion_ns(self):
        return self.decode.token_completion_ns

    @property
    def inter_token_latencies_ns(self):
        return self.decode.inter_token_latencies_ns

    @property
    def initial_kv_bytes(self):
        return self.decode.initial_kv_bytes

    @property
    def final_kv_bytes(self):
        return self.decode.final_kv_bytes

    @property
    def cache_growth_bytes(self):
        return self.decode.cache_growth_bytes

    def snapshot(self):
        return {
            **self.decode.snapshot(),
            "architecture": "disaggregated",
            "prefill_assignment": self.transfer.prefill.assignment.snapshot(),
            "prefill_queueing_ns": self.prefill_queueing_ns,
            "prefill_service_ns": self.prefill_service_ns,
            "transfer_payload_bytes": self.transfer_payload_bytes,
            "transport": self.transfer.snapshot(),
        }


class DisaggregatedEngine:
    """One workload per engine; independent compute pools and shared fabric."""

    def __init__(
        self,
        prefill_worker_count,
        decode_worker_count,
        timing_model=None,
        model_spec=None,
        precision="float32",
        transport_options=None,
    ):
        self.prefill = PrefillWorkerPool(
            prefill_worker_count,
            timing_model,
            model_spec,
            precision,
        )

        self.decode = DecodeWorkerPool(
            decode_worker_count,
            self.prefill.timing_model,
            self.prefill.model_spec,
            precision,
        )

        self.transport = CacheTransport(
            **(transport_options or {})
        )

        self.precision = precision
        self._results = ()
        self._started = False
        self._completed = False

    @property
    def worker_count(self):
        return (
            self.prefill.pool.worker_count
            + self.decode.pool.worker_count
        )

    @property
    def results(self):
        return self._results

    def process_all(self, requests):

        if self._started:
            raise RuntimeError(
                "Create a new engine for each workload"
            )

        requests = tuple(requests)

        if any(
            not isinstance(r, InferenceRequest)
            for r in requests
        ):
            raise ValueError(
                "Expected InferenceRequest objects"
            )

        if len({
            r.request_id for r in requests
        }) != len(requests):
            raise ValueError(
                "Duplicate request identifier"
            )

        self._started = True

        prefilled = self.prefill.process_all(requests)

        transfers = self.transport.transfer_all(prefilled)

        decoded = self.decode.process_all(
            self.transport.decode_inputs()
        )

        by_id = {
            r.request.request_id: r
            for r in decoded
        }

        expected = {
            r.request_id for r in requests
        }

        if (
            len(transfers) != len(requests)
            or len(decoded) != len(requests)
            or set(by_id) != expected
            or {
                t.request_id for t in transfers
            } != expected
        ):
            raise ValueError(
                "Request conservation failure"
            )

        self._results = tuple(
            sorted(
                (
                    DisaggregatedResult(
                        t,
                        by_id[t.request_id],
                    )
                    for t in transfers
                ),
                key=lambda r: (
                    r.request.arrival_ns,
                    r.request.request_id,
                ),
            )
        )

        self._completed = True

        try:
            self.validate()
        except Exception:
            self._completed = False
            raise

        return self.results

    def validate(self):

        if not self._completed:
            raise RuntimeError(
                "No completed workload"
            )

        self.prefill.pool.validate()
        self.transport.validate()
        self.decode.validate()

        for r in self.results:

            if (
                r.decode.decode_input
                != r.transfer.to_decode_input()
            ):
                raise ValueError(
                    "Cache handoff mismatch"
                )

            if (
                r.generated_tokens
                != r.request.output_tokens
            ):
                raise ValueError(
                    "Token conservation failure"
                )

            if (
                r.transfer_payload_bytes
                != r.transfer.prefill.transfer_payload_bytes
            ):
                raise ValueError(
                    "Payload conservation failure"
                )

            expected = math.fsum(
                (
                    r.prefill_queueing_ns,
                    r.prefill_service_ns,
                    r.handoff_latency_ns,
                    r.decode_queueing_ns,
                    r.decode_service_ns,
                )
            )

            if not math.isclose(
                r.e2e_latency_ns,
                expected,
                rel_tol=1e-12,
                abs_tol=1e-3,
            ):
                raise ValueError(
                    "Latency conservation failure"
                )

        return True

    def summary(self, observation_end_ns=None):

        self.validate()

        latest = max(
            (
                r.completion_ns
                for r in self.results
            ),
            default=0.0,
        )

        end = (
            latest
            if observation_end_ns is None
            else observation_end_ns
        )

        if not math.isfinite(end) or end < latest:
            raise ValueError(
                "Invalid observation window"
            )

        p = self.prefill.summary(
            observation_end_ns=end
        )

        d = self.decode.summary(
            observation_end_ns=end
        )

        t = self.transport.summary(
            observation_end_ns=end
        )

        output = sum(
            r.generated_tokens
            for r in self.results
        )

        busy = (
            p["total_busy_ns"]
            + d["total_busy_ns"]
        )

        capacity = end * self.worker_count

        return {
            "experiment_id": "E06",
            "measurement_type": "simulated",
            "architecture": "disaggregated",
            "precision": self.precision,

            "total_compute_workers": self.worker_count,

            "observation_start_ns": 0.0,
            "observation_end_ns": end,
            "observation_duration_ns": end,

            "completed_requests": len(self.results),

            "total_prompt_tokens": sum(
                r.request.prompt_tokens
                for r in self.results
            ),

            "total_output_tokens": output,

            "total_decode_tokens": sum(
                r.decode_tokens
                for r in self.results
            ),

            "total_prefill_service_ns": math.fsum(
                r.prefill_service_ns
                for r in self.results
            ),

            "total_decode_service_ns": math.fsum(
                r.decode_service_ns
                for r in self.results
            ),

            "total_transfer_payload_bytes": (
                t["total_payload_bytes"]
            ),

            "total_handoff_latency_ns": math.fsum(
                r.handoff_latency_ns
                for r in self.results
            ),

            "total_initial_kv_bytes": sum(
                r.initial_kv_bytes
                for r in self.results
            ),

            "total_final_kv_bytes": sum(
                r.final_kv_bytes
                for r in self.results
            ),

            "total_cache_growth_bytes": sum(
                r.cache_growth_bytes
                for r in self.results
            ),

            "request_throughput_rps": (
                len(self.results) * 1e9 / end
                if end
                else 0.0
            ),

            "output_token_throughput_tps": (
                output * 1e9 / end
                if end
                else 0.0
            ),

            "total_busy_ns": busy,

            "total_capacity_ns": capacity,

            "utilization_percent": (
                100 * busy / capacity
                if capacity
                else 0.0
            ),

            "prefill_utilization_percent": (
                p["utilization_percent"]
            ),

            "decode_utilization_percent": (
                d["utilization_percent"]
            ),

            "fabric_utilization_percent": (
                t["fabric_utilization_percent"]
            ),

            "timing_model": (
                self.prefill.timing_model.snapshot()
            ),

            "model_spec": (
                self.prefill.model_spec.snapshot()
            ),

            "prefill": p,
            "decode": d,
            "transport": t,
        }
