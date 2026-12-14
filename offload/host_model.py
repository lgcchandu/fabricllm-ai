"""Analytical host CPU service demand model."""

from dataclasses import dataclass
import math


def validate_positive(name: str, value: float) -> None:
    """Validate a finite positive numerical parameter."""

    if isinstance(value, bool):
        raise ValueError(f"{name} must be numerical")

    if not math.isfinite(value) or value <= 0:
        raise ValueError(
            f"{name} must be finite and positive"
        )


def validate_nonnegative(name: str, value: float) -> None:
    """Validate a finite nonnegative numerical parameter."""

    if isinstance(value, bool):
        raise ValueError(f"{name} must be numerical")

    if not math.isfinite(value) or value < 0:
        raise ValueError(
            f"{name} must be finite and nonnegative"
        )


def validate_integer(
    name: str,
    value: int,
    minimum: int = 1,
) -> None:
    """Validate an integer parameter."""

    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < minimum
    ):
        raise ValueError(
            f"{name} must be an integer >= {minimum}"
        )


@dataclass(frozen=True)
class HostSpec:
    """Illustrative host infrastructure processing parameters."""

    cores: int = 4

    setup_us: float = 5.0

    processing_us_per_kib: float = 0.10

    memory_bandwidth_gbps: float = 400.0

    intermediate_copies: int = 2

    submission_us: float = 3.0

    completion_us: float = 2.0

    descriptor_us: float = 0.25

    def __post_init__(self) -> None:

        validate_integer("cores", self.cores)

        validate_positive(
            "memory_bandwidth_gbps",
            self.memory_bandwidth_gbps,
        )

        validate_integer(
            "intermediate_copies",
            self.intermediate_copies,
            minimum=0,
        )

        for name in (
            "setup_us",
            "processing_us_per_kib",
            "submission_us",
            "completion_us",
            "descriptor_us",
        ):
            validate_nonnegative(
                name,
                getattr(self, name),
            )


@dataclass(frozen=True)
class HostCost:
    """Host processing and memory movement costs."""

    payload_bytes: int

    setup_us: float

    processing_us: float

    memory_copy_us: float

    copied_bytes: int

    @property
    def cpu_service_us(self) -> float:
        return (
            self.setup_us
            + self.processing_us
            + self.memory_copy_us
        )

    def snapshot(self) -> dict:

        return {
            "payload_bytes": self.payload_bytes,
            "setup_us": self.setup_us,
            "processing_us": self.processing_us,
            "memory_copy_us": self.memory_copy_us,
            "copied_bytes": self.copied_bytes,
            "cpu_service_us": self.cpu_service_us,
        }


def model_host_execution(
    payload_bytes: int,
    spec: HostSpec | None = None,
) -> HostCost:
    """Calculate host service demand for one operation.

    Memory-copy time is treated as blocking host service
    under the simplified baseline assumptions.
    """

    validate_integer(
        "payload_bytes",
        payload_bytes,
    )

    spec = spec or HostSpec()

    payload_kib = payload_bytes / 1024.0

    processing_us = (
        payload_kib
        * spec.processing_us_per_kib
    )

    copied_bytes = (
        payload_bytes
        * spec.intermediate_copies
    )

    memory_copy_us = (
        copied_bytes * 8.0
        / (
            spec.memory_bandwidth_gbps
            * 1000.0
        )
    )

    return HostCost(
        payload_bytes=payload_bytes,
        setup_us=spec.setup_us,
        processing_us=processing_us,
        memory_copy_us=memory_copy_us,
        copied_bytes=copied_bytes,
    )


def model_submission(
    batch_size: int,
    spec: HostSpec | None = None,
) -> float:
    """Calculate total host submission demand for a batch."""

    validate_integer("batch_size", batch_size)

    spec = spec or HostSpec()

    return (
        spec.submission_us
        + batch_size * spec.descriptor_us
    )


def model_completion(
    batch_size: int,
    spec: HostSpec | None = None,
) -> float:
    """Calculate total host completion demand for a batch."""

    validate_integer("batch_size", batch_size)

    spec = spec or HostSpec()

    return (
        spec.completion_us
        + batch_size * spec.descriptor_us
    )


def model_offloaded_host_service(
    batch_size: int,
    spec: HostSpec | None = None,
) -> float:
    """Return total host service retained by offloading."""

    spec = spec or HostSpec()

    return (
        model_submission(batch_size, spec)
        + model_completion(batch_size, spec)
    )


def estimate_host_capacity_rps(
    payload_bytes: int,
    spec: HostSpec | None = None,
) -> float:
    """Estimate ideal host service capacity.

    This excludes network bottlenecks and external
    application CPU demand.
    """

    spec = spec or HostSpec()

    cost = model_host_execution(
        payload_bytes,
        spec,
    )

    if cost.cpu_service_us <= 0:
        raise ValueError(
            "Host service demand must be positive"
        )

    return (
        spec.cores * 1_000_000.0
        / cost.cpu_service_us
    )
