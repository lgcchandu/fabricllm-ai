"""Analytical memory migration cost model."""

from dataclasses import dataclass
import math

from memory.tier_model import GiB, TierSpec


@dataclass(frozen=True)
class LinkSpec:
    """Assumed interconnect service parameters."""

    name: str
    bandwidth_gib_per_second: float
    latency_ns: float

    def __post_init__(self):
        if not self.name:
            raise ValueError("Link name required.")

        if (
            not math.isfinite(
                self.bandwidth_gib_per_second
            )
            or self.bandwidth_gib_per_second <= 0
        ):
            raise ValueError("Invalid link bandwidth.")

        if (
            not math.isfinite(self.latency_ns)
            or self.latency_ns < 0
        ):
            raise ValueError("Invalid link latency.")


class MigrationCostModel:
    """Estimate transfer costs without real data movement."""

    def __init__(self, links=None):
        self.links = (
            default_links()
            if links is None
            else dict(links)
        )

    def get_link(self, source, destination):
        key = (source, destination)

        if key in self.links:
            return self.links[key]

        reverse = (destination, source)

        if reverse in self.links:
            return self.links[reverse]

        raise KeyError(
            f"No modeled link between "
            f"{source} and {destination}."
        )

    def estimate(
        self,
        source: TierSpec,
        destination: TierSpec,
        size_bytes: int,
    ):
        if (
            type(size_bytes) is not int
            or size_bytes <= 0
        ):
            raise ValueError("Invalid migration size.")

        if source.name == destination.name:
            raise ValueError(
                "Source and destination must differ."
            )

        link = self.get_link(
            source.name,
            destination.name,
        )

        effective_bandwidth = min(
            source.bandwidth_gib_per_second,
            destination.bandwidth_gib_per_second,
            link.bandwidth_gib_per_second,
        )

        fixed_latency_ns = (
            source.latency_ns
            + destination.latency_ns
            + link.latency_ns
        )

        transfer_ns = (
            size_bytes
            / (effective_bandwidth * GiB)
            * 1e9
        )

        total_ns = fixed_latency_ns + transfer_ns

        return {
            "measurement_type": "modeled",
            "source": source.name,
            "destination": destination.name,
            "link": link.name,
            "payload_bytes": size_bytes,
            "effective_bandwidth_gib_per_second": (
                effective_bandwidth
            ),
            "fixed_latency_ns": fixed_latency_ns,
            "transfer_ns": transfer_ns,
            "total_latency_ns": total_ns,
            "total_latency_ms": total_ns / 1e6,
        }


def default_links():
    """Illustrative links for a conceptual memory system.

    These are abstract end-to-end paths, not measured
    PCIe, CXL or accelerator interconnect specifications.
    """

    return {
        ("sram", "hbm"): LinkSpec(
            name="on_device_path",
            bandwidth_gib_per_second=500.0,
            latency_ns=50.0,
        ),
        ("sram", "host_dram"): LinkSpec(
            name="device_host_path",
            bandwidth_gib_per_second=32.0,
            latency_ns=250.0,
        ),
        ("sram", "cxl"): LinkSpec(
            name="device_expansion_path",
            bandwidth_gib_per_second=25.0,
            latency_ns=500.0,
        ),
        ("hbm", "host_dram"): LinkSpec(
            name="device_host_path",
            bandwidth_gib_per_second=32.0,
            latency_ns=250.0,
        ),
        ("hbm", "cxl"): LinkSpec(
            name="device_expansion_path",
            bandwidth_gib_per_second=25.0,
            latency_ns=500.0,
        ),
        ("host_dram", "cxl"): LinkSpec(
            name="host_expansion_path",
            bandwidth_gib_per_second=25.0,
            latency_ns=200.0,
        ),
    }
