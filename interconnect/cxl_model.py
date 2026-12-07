"""E05: Simplified CXL Type 3 memory access model."""

from dataclasses import dataclass, field
import math

from interconnect.pcie_model import (
    PCIeLinkSpec,
    GiB,
    MiB,
)


@dataclass(frozen=True)
class CXLMemorySpec:
    """Conceptual CXL 2.0 memory expansion device.

    Uses a PCIe 5.0 physical-link bandwidth model
    with configurable CXL protocol efficiency.

    This is not a protocol-accurate CXL simulator.
    """

    name: str = "cxl_type3"

    capacity_bytes: int = 2 * GiB

    link: PCIeLinkSpec = field(
        default_factory=lambda: PCIeLinkSpec(
            generation=5,
            lanes=8,
            payload_efficiency=0.85,
            fixed_latency_ns=250.0,
        )
    )

    device_bandwidth_gib_s: float = 25.0

    device_latency_ns: float = 130.0

    controller_latency_ns: float = 70.0

    protocol_efficiency: float = 0.90

    def __post_init__(self):
        if not self.name:
            raise ValueError(
                "CXL device name required."
            )

        if (
            type(self.capacity_bytes) is not int
            or self.capacity_bytes <= 0
        ):
            raise ValueError(
                "Invalid CXL memory capacity."
            )

        if not isinstance(
            self.link,
            PCIeLinkSpec,
        ):
            raise ValueError(
                "Invalid physical link specification."
            )

        if self.link.generation != 5:
            raise ValueError(
                "This CXL 2.0 model requires "
                "a PCIe Gen 5 link."
            )

        if (
            not math.isfinite(
                self.device_bandwidth_gib_s
            )
            or self.device_bandwidth_gib_s <= 0
        ):
            raise ValueError(
                "Invalid device bandwidth."
            )

        for value in (
            self.device_latency_ns,
            self.controller_latency_ns,
        ):
            if (
                not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(
                    "Invalid CXL latency."
                )

        if (
            not math.isfinite(
                self.protocol_efficiency
            )
            or not 0 < self.protocol_efficiency <= 1
        ):
            raise ValueError(
                "Invalid protocol efficiency."
            )

    @property
    def fabric_bandwidth_bytes_s(self):
        return (
            self.link.effective_bandwidth_bytes_s
            * self.protocol_efficiency
        )

    @property
    def device_bandwidth_bytes_s(self):
        return (
            self.device_bandwidth_gib_s
            * GiB
        )

    @property
    def effective_bandwidth_bytes_s(self):
        return min(
            self.fabric_bandwidth_bytes_s,
            self.device_bandwidth_bytes_s,
        )

    @property
    def effective_bandwidth_gib_s(self):
        return (
            self.effective_bandwidth_bytes_s
            / GiB
        )

    @property
    def fixed_access_latency_ns(self):
        return (
            self.link.fixed_latency_ns
            + self.device_latency_ns
            + self.controller_latency_ns
        )

    def snapshot(self):
        return {
            "name": self.name,
            "cxl_version": "2.0",
            "device_type": 3,
            "capacity_bytes": (
                self.capacity_bytes
            ),
            "capacity_mib": (
                self.capacity_bytes / MiB
            ),
            "link": self.link.snapshot(),
            "device_bandwidth_gib_s": (
                self.device_bandwidth_gib_s
            ),
            "device_latency_ns": (
                self.device_latency_ns
            ),
            "controller_latency_ns": (
                self.controller_latency_ns
            ),
            "protocol_efficiency": (
                self.protocol_efficiency
            ),
            "effective_bandwidth_gib_s": (
                self.effective_bandwidth_gib_s
            ),
            "fixed_access_latency_ns": (
                self.fixed_access_latency_ns
            ),
            "measurement_type": "modeled",
        }


def estimate_cxl_access(
    device: CXLMemorySpec,
    payload_bytes: int,
    operation="read",
):
    """Estimate an isolated bulk CXL memory access.

    Read and write operations use symmetric assumed
    service parameters. No coherence, ordering,
    request-credit or packet-level behavior is modeled.
    """

    if operation not in ("read", "write"):
        raise ValueError(
            "Unsupported memory operation."
        )

    if (
        type(payload_bytes) is not int
        or payload_bytes <= 0
    ):
        raise ValueError(
            "Invalid CXL access payload."
        )

    if payload_bytes > device.capacity_bytes:
        raise MemoryError(
            "Payload exceeds CXL memory capacity."
        )

    bandwidth = (
        device.effective_bandwidth_bytes_s
    )

    serialization_ns = (
        payload_bytes
        / bandwidth
        * 1e9
    )

    fixed_latency_ns = (
        device.fixed_access_latency_ns
    )

    total_ns = (
        fixed_latency_ns
        + serialization_ns
    )

    bottlenecks = []

    if math.isclose(
        bandwidth,
        device.fabric_bandwidth_bytes_s,
        rel_tol=1e-12,
    ):
        bottlenecks.append("cxl_fabric")

    if math.isclose(
        bandwidth,
        device.device_bandwidth_bytes_s,
        rel_tol=1e-12,
    ):
        bottlenecks.append("device_memory")

    return {
        "experiment_id": "E05",
        "measurement_type": "modeled",
        "operation": operation,
        "device": device.snapshot(),
        "payload_bytes": payload_bytes,
        "bottlenecks": bottlenecks,
        "effective_bandwidth_gib_s": (
            bandwidth / GiB
        ),
        "serialization_ns": serialization_ns,
        "fixed_latency_ns": fixed_latency_ns,
        "total_latency_ns": total_ns,
        "total_latency_ms": total_ns / 1e6,
    }


def compare_local_and_cxl(
    device: CXLMemorySpec,
    payload_bytes: int,
    local_bandwidth_gib_s=40.0,
    local_latency_ns=130.0,
):
    """Compare isolated local and CXL bulk access."""

    if (
        not math.isfinite(
            local_bandwidth_gib_s
        )
        or local_bandwidth_gib_s <= 0
    ):
        raise ValueError(
            "Invalid local memory bandwidth."
        )

    if (
        not math.isfinite(local_latency_ns)
        or local_latency_ns < 0
    ):
        raise ValueError(
            "Invalid local memory latency."
        )

    cxl = estimate_cxl_access(
        device,
        payload_bytes,
    )

    local_ns = (
        local_latency_ns
        + payload_bytes
        / (local_bandwidth_gib_s * GiB)
        * 1e9
    )

    cxl_ns = cxl["total_latency_ns"]

    return {
        "experiment_id": "E05",
        "measurement_type": "modeled",
        "payload_bytes": payload_bytes,
        "local_latency_ns": local_ns,
        "cxl_latency_ns": cxl_ns,
        "additional_latency_ns": (
            cxl_ns - local_ns
        ),
        "latency_ratio": (
            cxl_ns / local_ns
        ),
        "latency_overhead_percent": (
            100.0
            * (cxl_ns - local_ns)
            / local_ns
        ),
        "cxl_access": cxl,
    }
