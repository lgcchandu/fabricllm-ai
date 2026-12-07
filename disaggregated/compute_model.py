"""Configurable compute service-time models for E06.

Default coefficients are illustrative assumptions.
They are not calibrated hardware measurements.
"""

from dataclasses import dataclass, asdict
import math

from .request import (
    InferenceRequest,
    validate_positive_integer,
)


NS_PER_MS = 1_000_000


def validate_nonnegative_number(name, value):
    """Validate a finite, nonnegative numeric value."""

    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError(
            f"{name} must be finite and nonnegative"
        )


@dataclass(frozen=True)
class ComputeTimingModel:
    """Simplified transformer compute timing model.

    Prefill includes first-token production.

    Decode accounts for the remaining output tokens.
    """

    prefill_fixed_ms: float = 193.0
    prefill_linear_ms: float = 5.5
    prefill_quadratic_ms: float = 0.002

    decode_fixed_ms: float = 105.0
    decode_context_ms: float = 0.025

    calibration_status: str = "illustrative"

    def __post_init__(self):

        coefficients = (
            "prefill_fixed_ms",
            "prefill_linear_ms",
            "prefill_quadratic_ms",
            "decode_fixed_ms",
            "decode_context_ms",
        )

        for name in coefficients:
            validate_nonnegative_number(
                name,
                getattr(self, name),
            )

        if (
            self.prefill_fixed_ms
            + self.prefill_linear_ms
            + self.prefill_quadratic_ms
            <= 0
        ):
            raise ValueError(
                "Prefill service time must be positive"
            )

        if (
            self.decode_fixed_ms
            + self.decode_context_ms
            <= 0
        ):
            raise ValueError(
                "Decode service time must be positive"
            )

        if self.calibration_status not in (
            "illustrative",
            "calibrated",
        ):
            raise ValueError(
                "Invalid calibration status"
            )

    def prefill_time_ns(self, prompt_tokens):
        """Estimate prefill and first-token latency."""

        validate_positive_integer(
            "prompt_tokens",
            prompt_tokens,
        )

        duration_ms = (
            self.prefill_fixed_ms
            + self.prefill_linear_ms * prompt_tokens
            + self.prefill_quadratic_ms
            * prompt_tokens ** 2
        )

        duration_ns = duration_ms * NS_PER_MS

        if not math.isfinite(duration_ns):
            raise ValueError(
                "Prefill duration is not finite"
            )

        return duration_ns

    def decode_token_time_ns(self, context_tokens):
        """Estimate one autoregressive decode step."""

        validate_positive_integer(
            "context_tokens",
            context_tokens,
        )

        duration_ms = (
            self.decode_fixed_ms
            + self.decode_context_ms * context_tokens
        )

        duration_ns = duration_ms * NS_PER_MS

        if not math.isfinite(duration_ns):
            raise ValueError(
                "Decode duration is not finite"
            )

        return duration_ns

    def decode_time_ns(
        self,
        prompt_tokens,
        output_tokens,
    ):
        """Estimate remaining decode service time.

        The first output token is produced during
        prefill. Only output_tokens - 1 additional
        tokens require decode steps.
        """

        validate_positive_integer(
            "prompt_tokens",
            prompt_tokens,
        )

        validate_positive_integer(
            "output_tokens",
            output_tokens,
        )

        remaining = output_tokens - 1

        if remaining == 0:
            return 0.0

        # Context lengths for decode:
        # prompt_tokens + 1 through
        # prompt_tokens + remaining.

        context_sum = (
            remaining * prompt_tokens
            + remaining * (remaining + 1) / 2
        )

        duration_ms = (
            remaining * self.decode_fixed_ms
            + self.decode_context_ms * context_sum
        )

        duration_ns = duration_ms * NS_PER_MS

        if not math.isfinite(duration_ns):
            raise ValueError(
                "Decode duration is not finite"
            )

        return duration_ns

    def request_service_time_ns(self, request):
        """Compute total service time without queueing."""

        if not isinstance(request, InferenceRequest):
            raise ValueError(
                "Expected an InferenceRequest"
            )

        return (
            self.prefill_time_ns(
                request.prompt_tokens
            )
            + self.decode_time_ns(
                request.prompt_tokens,
                request.output_tokens,
            )
        )

    def snapshot(self):

        return {
            **asdict(self),
            "measurement_type": "modeled",
            "time_unit": "nanoseconds",
            "first_token_phase": "prefill",
        }


def mean_reference_service_ms(requests, timing_model):
    """Calculate mean colocated service demand.

    Use a fixed reference request population before
    generating the final experimental arrival traces.
    """

    requests = tuple(requests)

    if not requests:
        raise ValueError(
            "Reference requests cannot be empty"
        )

    if not isinstance(
        timing_model,
        ComputeTimingModel,
    ):
        raise ValueError(
            "Invalid timing model"
        )

    total_ns = math.fsum(
        timing_model.request_service_time_ns(request)
        for request in requests
    )

    return (
        total_ns
        / len(requests)
        / NS_PER_MS
    )
