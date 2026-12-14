"""Analytical infrastructure processor execution model."""

from dataclasses import dataclass

from offload.host_model import (
    HostSpec,
    model_host_execution,
    model_submission,
    model_completion,
    validate_integer,
    validate_positive,
    validate_nonnegative,
)

from offload.dma_model import (
    DMASpec,
    model_dma_transfer,
)


@dataclass(frozen=True)
class IPUSpec:
    """Illustrative infrastructure processor parameters."""

    engines: int = 2

    setup_us: float = 2.0

    processing_us_per_kib: float = 0.015

    batch_setup_us: float = 1.0

    def __post_init__(self) -> None:

        validate_integer(
            "engines",
            self.engines,
        )

        for name in (
            "setup_us",
            "processing_us_per_kib",
            "batch_setup_us",
        ):
            validate_nonnegative(
                name,
                getattr(self, name),
            )


@dataclass(frozen=True)
class IPUCost:
    """Infrastructure processor service demand."""

    payload_bytes: int

    setup_us: float

    processing_us: float

    @property
    def total_us(self) -> float:

        return (
            self.setup_us
            + self.processing_us
        )

    def snapshot(self) -> dict:

        return {
            "payload_bytes": self.payload_bytes,
            "setup_us": self.setup_us,
            "processing_us": self.processing_us,
            "total_us": self.total_us,
        }


def model_ipu_execution(
    payload_bytes: int,
    spec: IPUSpec | None = None,
) -> IPUCost:
    """Calculate device processing cost for one request."""

    validate_integer(
        "payload_bytes",
        payload_bytes,
    )

    spec = spec or IPUSpec()

    return IPUCost(
        payload_bytes=payload_bytes,
        setup_us=spec.setup_us,
        processing_us=(
            payload_bytes / 1024.0
            * spec.processing_us_per_kib
        ),
    )


@dataclass(frozen=True)
class OffloadCost:
    """Combined analytical offload cost."""

    payload_bytes: int

    batch_size: int

    host_submission_us: float

    host_completion_us: float

    dma_us: float

    ipu_us: float

    host_baseline_us: float

    @property
    def host_service_us(self) -> float:

        return (
            self.host_submission_us
            + self.host_completion_us
        )

    @property
    def amortized_service_us(self) -> float:

        return (
            self.host_service_us
            + self.dma_us
            + self.ipu_us
        )

    @property
    def host_service_reduction_pct(self) -> float | None:

        if self.host_baseline_us == 0:
            return None

        return 100.0 * (
            1.0
            - self.host_service_us
            / self.host_baseline_us
        )

    @property
    def amortized_cost_reduction_pct(self) -> float | None:

        if self.host_baseline_us == 0:
            return None

        return 100.0 * (
            1.0
            - self.amortized_service_us
            / self.host_baseline_us
        )

    def snapshot(self) -> dict:

        return {
            "payload_bytes": self.payload_bytes,
            "batch_size": self.batch_size,
            "host_submission_us": (
                self.host_submission_us
            ),
            "host_completion_us": (
                self.host_completion_us
            ),
            "dma_us": self.dma_us,
            "ipu_us": self.ipu_us,
            "host_baseline_us": (
                self.host_baseline_us
            ),
            "host_service_us": (
                self.host_service_us
            ),
            "amortized_service_us": (
                self.amortized_service_us
            ),
            "host_service_reduction_pct": (
                self.host_service_reduction_pct
            ),
            "amortized_cost_reduction_pct": (
                self.amortized_cost_reduction_pct
            ),
        }


def model_offload_execution(
    payload_bytes: int,
    batch_size: int = 1,
    host_spec: HostSpec | None = None,
    dma_spec: DMASpec | None = None,
    ipu_spec: IPUSpec | None = None,
) -> OffloadCost:
    """Calculate amortized offload costs per request.

    For batches larger than one, these are amortized
    service costs, not individual response latencies.

    Batch formation delay and resource queueing are
    evaluated separately by the simulation.
    """

    validate_integer(
        "payload_bytes",
        payload_bytes,
    )

    validate_integer(
        "batch_size",
        batch_size,
    )

    host_spec = host_spec or HostSpec()

    dma_spec = dma_spec or DMASpec()

    ipu_spec = ipu_spec or IPUSpec()

    baseline = model_host_execution(
        payload_bytes,
        host_spec,
    )

    dma = model_dma_transfer(
        payload_bytes,
        dma_spec,
    )

    ipu = model_ipu_execution(
        payload_bytes,
        ipu_spec,
    )

    submission_us = (
        model_submission(
            batch_size,
            host_spec,
        )
        / batch_size
    )

    completion_us = (
        model_completion(
            batch_size,
            host_spec,
        )
        / batch_size
    )

    return OffloadCost(
        payload_bytes=payload_bytes,
        batch_size=batch_size,
        host_submission_us=submission_us,
        host_completion_us=completion_us,
        dma_us=dma.total_us,
        ipu_us=(
            ipu.total_us
            + ipu_spec.batch_setup_us / batch_size
        ),
        host_baseline_us=baseline.cpu_service_us,
    )


def model_network_transfer_us(
    payload_bytes: int,
    bandwidth_gbps: float,
    efficiency: float = 0.85,
    propagation_us: float = 1.0,
) -> float:
    """Calculate simplified shared-network transfer time."""

    validate_integer(
        "payload_bytes",
        payload_bytes,
    )

    validate_positive(
        "bandwidth_gbps",
        bandwidth_gbps,
    )

    validate_positive(
        "efficiency",
        efficiency,
    )

    validate_nonnegative(
        "propagation_us",
        propagation_us,
    )

    if efficiency > 1:
        raise ValueError(
            "efficiency cannot exceed 1"
        )

    serialization_us = (
        payload_bytes * 8.0
        / (
            bandwidth_gbps
            * efficiency
            * 1000.0
        )
    )

    return (
        serialization_us
        + propagation_us
    )
