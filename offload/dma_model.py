"""Analytical direct memory access transfer model."""

from dataclasses import dataclass
import math

from offload.host_model import (
    validate_integer,
    validate_positive,
    validate_nonnegative,
)


@dataclass(frozen=True)
class DMASpec:
    """Illustrative DMA resource configuration."""

    bandwidth_gbps: float = 200.0

    efficiency: float = 0.85

    engines: int = 1

    setup_us: float = 2.0

    descriptor_bytes: int = 1_048_576

    descriptor_overhead_us: float = 0.10

    traversals: int = 1

    def __post_init__(self) -> None:

        validate_positive(
            "bandwidth_gbps",
            self.bandwidth_gbps,
        )

        validate_positive(
            "efficiency",
            self.efficiency,
        )

        if self.efficiency > 1:
            raise ValueError(
                "efficiency cannot exceed 1"
            )

        validate_integer(
            "engines",
            self.engines,
        )

        validate_integer(
            "descriptor_bytes",
            self.descriptor_bytes,
        )

        validate_integer(
            "traversals",
            self.traversals,
        )

        validate_nonnegative(
            "setup_us",
            self.setup_us,
        )

        validate_nonnegative(
            "descriptor_overhead_us",
            self.descriptor_overhead_us,
        )

    @property
    def effective_bandwidth_gbps(self) -> float:

        return (
            self.bandwidth_gbps
            * self.efficiency
        )


@dataclass(frozen=True)
class DMACost:
    """Calculated DMA transfer cost."""

    payload_bytes: int

    transferred_bytes: int

    descriptors: int

    setup_us: float

    serialization_us: float

    descriptor_overhead_us: float

    @property
    def total_us(self) -> float:

        return (
            self.setup_us
            + self.serialization_us
            + self.descriptor_overhead_us
        )

    @property
    def payload_goodput_gbps(self) -> float:

        return (
            self.payload_bytes * 8.0
            / (self.total_us * 1000.0)
        )

    def snapshot(self) -> dict:

        return {
            "payload_bytes": self.payload_bytes,
            "transferred_bytes": self.transferred_bytes,
            "descriptors": self.descriptors,
            "setup_us": self.setup_us,
            "serialization_us": self.serialization_us,
            "descriptor_overhead_us": (
                self.descriptor_overhead_us
            ),
            "total_us": self.total_us,
            "payload_goodput_gbps": (
                self.payload_goodput_gbps
            ),
        }


def model_dma_transfer(
    payload_bytes: int,
    spec: DMASpec | None = None,
) -> DMACost:
    """Calculate the cost of one DMA transfer.

    Multiple engines increase simulated concurrency,
    not the bandwidth of an individual transfer.
    """

    validate_integer(
        "payload_bytes",
        payload_bytes,
    )

    spec = spec or DMASpec()

    transferred_bytes = (
        payload_bytes * spec.traversals
    )

    descriptors_per_traversal = (
        payload_bytes
        + spec.descriptor_bytes
        - 1
    ) // spec.descriptor_bytes

    descriptors = (
        descriptors_per_traversal
        * spec.traversals
    )

    serialization_us = (
        transferred_bytes * 8.0
        / (
            spec.effective_bandwidth_gbps
            * 1000.0
        )
    )

    descriptor_overhead_us = (
        descriptors
        * spec.descriptor_overhead_us
    )

    return DMACost(
        payload_bytes=payload_bytes,
        transferred_bytes=transferred_bytes,
        descriptors=descriptors,
        setup_us=(
            spec.setup_us * spec.traversals
        ),
        serialization_us=serialization_us,
        descriptor_overhead_us=(
            descriptor_overhead_us
        ),
    )


def estimate_dma_capacity_rps(
    payload_bytes: int,
    spec: DMASpec | None = None,
) -> float:
    """Estimate aggregate ideal DMA engine capacity."""

    spec = spec or DMASpec()

    cost = model_dma_transfer(
        payload_bytes,
        spec,
    )

    return (
        spec.engines * 1_000_000.0
        / cost.total_us
    )
