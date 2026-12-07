"""E05: Analytical PCIe bandwidth and transfer model."""

from dataclasses import dataclass
import math


GB = 10 ** 9
GiB = 1024 ** 3
MiB = 1024 ** 2

SIGNALING_RATES_GT_S = {
    3: 8.0,
    4: 16.0,
    5: 32.0,
}

ENCODING_EFFICIENCY = 128.0 / 130.0

SUPPORTED_LANES = (
    1,
    2,
    4,
    8,
    16,
)


@dataclass(frozen=True)
class PCIeLinkSpec:
    """Configurable unidirectional PCIe link.

    Nominal signaling rates follow PCIe generations
    3 through 5. Payload efficiency and fixed latency
    are modeling assumptions, not measured values.
    """

    generation: int = 5
    lanes: int = 16
    payload_efficiency: float = 0.85
    fixed_latency_ns: float = 250.0

    def __post_init__(self):
        if (
            type(self.generation) is not int
            or self.generation
            not in SIGNALING_RATES_GT_S
        ):
            raise ValueError(
                "Supported PCIe generations: 3, 4, 5."
            )

        if (
            type(self.lanes) is not int
            or self.lanes not in SUPPORTED_LANES
        ):
            raise ValueError(
                "Unsupported PCIe lane width."
            )

        if (
            not math.isfinite(
                self.payload_efficiency
            )
            or not 0 < self.payload_efficiency <= 1
        ):
            raise ValueError(
                "Payload efficiency must be in (0, 1]."
            )

        if (
            not math.isfinite(
                self.fixed_latency_ns
            )
            or self.fixed_latency_ns < 0
        ):
            raise ValueError(
                "Invalid fixed link latency."
            )

    @property
    def name(self):
        return (
            f"pcie_gen{self.generation}"
            f"_x{self.lanes}"
        )

    @property
    def signaling_rate_gt_s(self):
        return SIGNALING_RATES_GT_S[
            self.generation
        ]

    @property
    def theoretical_bandwidth_bytes_s(self):
        return (
            self.signaling_rate_gt_s
            * GB
            * self.lanes
            * ENCODING_EFFICIENCY
            / 8.0
        )

    @property
    def theoretical_bandwidth_gb_s(self):
        return (
            self.theoretical_bandwidth_bytes_s
            / GB
        )

    @property
    def theoretical_bandwidth_gib_s(self):
        return (
            self.theoretical_bandwidth_bytes_s
            / GiB
        )

    @property
    def effective_bandwidth_bytes_s(self):
        return (
            self.theoretical_bandwidth_bytes_s
            * self.payload_efficiency
        )

    @property
    def effective_bandwidth_gb_s(self):
        return (
            self.effective_bandwidth_bytes_s
            / GB
        )

    @property
    def effective_bandwidth_gib_s(self):
        return (
            self.effective_bandwidth_bytes_s
            / GiB
        )

    def snapshot(self):
        return {
            "name": self.name,
            "generation": self.generation,
            "lanes": self.lanes,
            "signaling_rate_gt_s": (
                self.signaling_rate_gt_s
            ),
            "encoding_efficiency": (
                ENCODING_EFFICIENCY
            ),
            "payload_efficiency": (
                self.payload_efficiency
            ),
            "fixed_latency_ns": (
                self.fixed_latency_ns
            ),
            "theoretical_bandwidth_gb_s": (
                self.theoretical_bandwidth_gb_s
            ),
            "effective_bandwidth_gb_s": (
                self.effective_bandwidth_gb_s
            ),
            "effective_bandwidth_gib_s": (
                self.effective_bandwidth_gib_s
            ),
            "measurement_type": "modeled",
        }


def validate_bandwidth(value, name):
    if value is None:
        return

    if (
        not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(
            f"Invalid {name} bandwidth."
        )


def estimate_transfer(
    link: PCIeLinkSpec,
    payload_bytes: int,
    source_bandwidth_gib_s=None,
    destination_bandwidth_gib_s=None,
    source_latency_ns=0.0,
    destination_latency_ns=0.0,
):
    """Estimate isolated transfer cost.

    Assumes ideal pipelining through the slowest
    link or memory endpoint. No queueing is modeled
    in this function.
    """

    if (
        type(payload_bytes) is not int
        or payload_bytes <= 0
    ):
        raise ValueError("Invalid transfer payload.")

    validate_bandwidth(
        source_bandwidth_gib_s,
        "source",
    )

    validate_bandwidth(
        destination_bandwidth_gib_s,
        "destination",
    )

    for value in (
        source_latency_ns,
        destination_latency_ns,
    ):
        if not math.isfinite(value) or value < 0:
            raise ValueError(
                "Invalid endpoint latency."
            )

    bandwidths = {
        "pcie_link": (
            link.effective_bandwidth_bytes_s
        )
    }

    if source_bandwidth_gib_s is not None:
        bandwidths["source_memory"] = (
            source_bandwidth_gib_s * GiB
        )

    if destination_bandwidth_gib_s is not None:
        bandwidths["destination_memory"] = (
            destination_bandwidth_gib_s * GiB
        )

    effective_bytes_s = min(
        bandwidths.values()
    )

    bottlenecks = [
        name
        for name, bandwidth in bandwidths.items()
        if math.isclose(
            bandwidth,
            effective_bytes_s,
            rel_tol=1e-12,
        )
    ]

    serialization_ns = (
        payload_bytes
        / effective_bytes_s
        * 1e9
    )

    fixed_latency_ns = (
        link.fixed_latency_ns
        + source_latency_ns
        + destination_latency_ns
    )

    total_ns = (
        serialization_ns
        + fixed_latency_ns
    )

    return {
        "experiment_id": "E05",
        "measurement_type": "modeled",
        "link": link.snapshot(),
        "payload_bytes": payload_bytes,
        "payload_mib": payload_bytes / MiB,
        "bottlenecks": bottlenecks,
        "effective_bandwidth_bytes_s": (
            effective_bytes_s
        ),
        "effective_bandwidth_gb_s": (
            effective_bytes_s / GB
        ),
        "effective_bandwidth_gib_s": (
            effective_bytes_s / GiB
        ),
        "serialization_ns": serialization_ns,
        "fixed_latency_ns": fixed_latency_ns,
        "total_latency_ns": total_ns,
        "total_latency_ms": total_ns / 1e6,
        "modeled_payload_throughput_gib_s": (
            payload_bytes / GiB
            / (total_ns / 1e9)
        ),
    }
