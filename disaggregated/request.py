"""Immutable inference requests and logical KV-cache accounting."""

from dataclasses import dataclass, asdict
import math


PRECISION_BYTES = {
    "float32": 4,
    "float16": 2,
}


def validate_positive_integer(name, value):
    """Reject invalid integer configuration values."""
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value <= 0
    ):
        raise ValueError(
            f"{name} must be a positive integer"
        )


@dataclass(frozen=True)
class ModelSpec:
    """Logical transformer KV-cache configuration."""

    num_layers: int = 24
    num_kv_heads: int = 2
    head_dim: int = 64

    def __post_init__(self):
        validate_positive_integer(
            "num_layers", self.num_layers
        )
        validate_positive_integer(
            "num_kv_heads", self.num_kv_heads
        )
        validate_positive_integer(
            "head_dim", self.head_dim
        )

    def kv_bytes(
        self,
        sequence_length,
        precision="float32",
        batch_size=1,
    ):
        """Calculate logical KV-cache storage in bytes."""

        validate_positive_integer(
            "sequence_length", sequence_length
        )
        validate_positive_integer(
            "batch_size", batch_size
        )

        if precision not in PRECISION_BYTES:
            raise ValueError(
                f"Unsupported precision: {precision}"
            )

        return (
            2
            * self.num_layers
            * self.num_kv_heads
            * self.head_dim
            * sequence_length
            * batch_size
            * PRECISION_BYTES[precision]
        )

    def snapshot(self):
        return asdict(self)


@dataclass(frozen=True)
class InferenceRequest:
    """An architecture-independent inference request."""

    request_id: str
    arrival_ns: float
    prompt_tokens: int
    output_tokens: int

    def __post_init__(self):

        if (
            not isinstance(self.request_id, str)
            or not self.request_id.strip()
        ):
            raise ValueError(
                "request_id must be a nonempty string"
            )

        if (
            isinstance(self.arrival_ns, bool)
            or not isinstance(
                self.arrival_ns, (int, float)
            )
            or not math.isfinite(self.arrival_ns)
            or self.arrival_ns < 0
        ):
            raise ValueError(
                "arrival_ns must be finite and nonnegative"
            )

        validate_positive_integer(
            "prompt_tokens", self.prompt_tokens
        )
        validate_positive_integer(
            "output_tokens", self.output_tokens
        )

    @property
    def total_tokens(self):
        return (
            self.prompt_tokens + self.output_tokens
        )

    @property
    def remaining_decode_tokens(self):
        """Tokens remaining after first-token production."""

        return self.output_tokens - 1

    def kv_payload_bytes(
        self,
        precision="float32",
        model=None,
    ):
        """Logical cache payload after prompt prefill."""

        if model is None:
            model = ModelSpec()

        return model.kv_bytes(
            sequence_length=self.prompt_tokens,
            precision=precision,
            batch_size=1,
        )

    def snapshot(self):
        return asdict(self)
