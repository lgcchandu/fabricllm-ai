"""Resource models for adaptive fabric scheduling."""

from dataclasses import dataclass, field
import math

from offload.host_model import (
    HostSpec,
    model_host_execution,
    model_submission,
    model_completion,
)

from offload.dma_model import (
    DMASpec,
    model_dma_transfer,
)

from offload.ipu_model import (
    IPUSpec,
    model_ipu_execution,
    model_network_transfer_us,
)


@dataclass(frozen=True)
class Reservation:
    """One resource service reservation."""

    resource: str
    server: int
    ready_us: float
    start_us: float
    end_us: float

    @property
    def service_us(self) -> float:
        return self.end_us - self.start_us

    @property
    def waiting_us(self) -> float:
        return self.start_us - self.ready_us


@dataclass
class ResourcePool:
    """Non-preemptive parallel resource reservation pool."""

    name: str
    capacity: int

    available_us: list[float] = field(
        init=False
    )

    busy_us: float = field(
        default=0.0,
        init=False,
    )

    reservations: list[Reservation] = field(
        default_factory=list,
        init=False,
    )

    def __post_init__(self):

        if (
            isinstance(self.capacity, bool)
            or not isinstance(self.capacity, int)
            or self.capacity < 1
        ):
            raise ValueError(
                "capacity must be a positive integer"
            )

        self.available_us = [
            0.0
        ] * self.capacity

    def reserve(
        self,
        ready_us: float,
        service_us: float,
    ) -> Reservation:

        if (
            not math.isfinite(ready_us)
            or ready_us < 0
        ):
            raise ValueError("Invalid ready time")

        if (
            not math.isfinite(service_us)
            or service_us < 0
        ):
            raise ValueError("Invalid service time")

        server = min(
            range(self.capacity),
            key=lambda index: (
                self.available_us[index],
                index,
            ),
        )

        start_us = max(
            ready_us,
            self.available_us[server],
        )

        end_us = start_us + service_us

        reservation = Reservation(
            resource=self.name,
            server=server,
            ready_us=ready_us,
            start_us=start_us,
            end_us=end_us,
        )

        self.available_us[server] = end_us

        self.busy_us += service_us

        self.reservations.append(reservation)

        return reservation

    def backlog_us(
        self,
        now_us: float,
    ) -> float:

        return sum(
            max(0.0, available - now_us)
            for available in self.available_us
        ) / self.capacity

    def pressure(
        self,
        now_us: float,
    ) -> float:

        return sum(
            available > now_us
            for available in self.available_us
        ) / self.capacity

    def utilization(
        self,
        observation_us: float,
    ) -> float:

        if observation_us <= 0:
            return 0.0

        busy = sum(
            max(
                0.0,
                min(
                    item.end_us,
                    observation_us,
                ) - item.start_us,
            )
            for item in self.reservations
        )

        return busy / (
            self.capacity * observation_us
        )

    def clone(self):

        result = ResourcePool(
            self.name,
            self.capacity,
        )

        result.available_us = (
            self.available_us.copy()
        )

        result.busy_us = self.busy_us

        return result


@dataclass(frozen=True)
class FabricSpec:
    """Illustrative heterogeneous fabric configuration."""

    host_cores: int = 4

    dma_a_engines: int = 1
    dma_b_engines: int = 1

    ipu_a_engines: int = 2
    ipu_b_engines: int = 2

    dma_a_gbps: float = 200.0
    dma_b_gbps: float = 100.0

    network_gbps: float = 100.0

    ipu_a_processing_us_per_kib: float = 0.015
    ipu_b_processing_us_per_kib: float = 0.025

    condition: str = "stable"

    degradation_start_us: float = 20_000.0
    recovery_start_us: float = 40_000.0

    degradation_factor: float = 0.25

    def __post_init__(self):

        capacities = (
            self.host_cores,
            self.dma_a_engines,
            self.dma_b_engines,
            self.ipu_a_engines,
            self.ipu_b_engines,
        )

        for value in capacities:

            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < 1
            ):
                raise ValueError(
                    "Invalid resource capacity"
                )

        for value in (
            self.dma_a_gbps,
            self.dma_b_gbps,
            self.network_gbps,
        ):

            if (
                not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(
                    "Invalid bandwidth"
                )

        for value in (
            self.ipu_a_processing_us_per_kib,
            self.ipu_b_processing_us_per_kib,
        ):

            if (
                not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(
                    "Invalid IPU processing cost"
                )

        if self.condition not in (
            "stable",
            "degraded",
            "recovering",
        ):
            raise ValueError(
                "Unknown resource condition"
            )

        if not (
            math.isfinite(
                self.degradation_start_us
            )
            and math.isfinite(
                self.recovery_start_us
            )
            and 0 <= self.degradation_start_us
            < self.recovery_start_us
        ):
            raise ValueError(
                "Invalid degradation interval"
            )

        if not (
            0 < self.degradation_factor <= 1
        ):
            raise ValueError(
                "Invalid degradation factor"
            )

    def dma_a_bandwidth(
        self,
        now_us: float,
    ) -> float:

        if self.condition == "stable":
            return self.dma_a_gbps

        if self.condition == "degraded":

            return (
                self.dma_a_gbps
                * self.degradation_factor
            )

        if (
            self.degradation_start_us
            <= now_us
            < self.recovery_start_us
        ):

            return (
                self.dma_a_gbps
                * self.degradation_factor
            )

        return self.dma_a_gbps

    def create_resources(self):

        return {
            "host": ResourcePool(
                "host",
                self.host_cores,
            ),
            "dma_a": ResourcePool(
                "dma_a",
                self.dma_a_engines,
            ),
            "dma_b": ResourcePool(
                "dma_b",
                self.dma_b_engines,
            ),
            "ipu_a": ResourcePool(
                "ipu_a",
                self.ipu_a_engines,
            ),
            "ipu_b": ResourcePool(
                "ipu_b",
                self.ipu_b_engines,
            ),
            "network": ResourcePool(
                "network",
                1,
            ),
        }


def path_operations(
    path: str,
    payload_bytes: int,
    spec: FabricSpec,
    now_us: float,
) -> list[tuple[str, float]]:

    """Calculate modeled service demand for a path."""

    host_spec = HostSpec(
        cores=spec.host_cores
    )

    network_us = model_network_transfer_us(
        payload_bytes,
        spec.network_gbps,
    )

    if path == "host":

        host_us = model_host_execution(
            payload_bytes,
            host_spec,
        ).cpu_service_us

        return [
            ("host", host_us),
            ("network", network_us),
        ]

    if path not in (
        "offload_a",
        "offload_b",
    ):
        raise ValueError("Unknown execution path")

    suffix = path[-1]

    if suffix == "a":

        dma_spec = DMASpec(
            bandwidth_gbps=(
                spec.dma_a_bandwidth(now_us)
            ),
            engines=spec.dma_a_engines,
        )

        ipu_spec = IPUSpec(
            engines=spec.ipu_a_engines,
            processing_us_per_kib=(
                spec.ipu_a_processing_us_per_kib
            ),
        )

    else:

        dma_spec = DMASpec(
            bandwidth_gbps=spec.dma_b_gbps,
            engines=spec.dma_b_engines,
        )

        ipu_spec = IPUSpec(
            engines=spec.ipu_b_engines,
            processing_us_per_kib=(
                spec.ipu_b_processing_us_per_kib
            ),
        )

    dma_cost = model_dma_transfer(
        payload_bytes,
        dma_spec,
    )

    ipu_cost = model_ipu_execution(
        payload_bytes,
        ipu_spec,
    )

    # Use the existing E09 cost components.

    dma_us = (
        dma_cost.setup_us
        + dma_cost.serialization_us
        + dma_cost.descriptor_overhead_us
    )

    ipu_us = (
        ipu_cost.setup_us
        + ipu_cost.processing_us
    )

    return [
        (
            "host",
            model_submission(
                1,
                host_spec,
            ),
        ),
        (
            f"dma_{suffix}",
            dma_us,
        ),
        (
            f"ipu_{suffix}",
            ipu_us,
        ),
        (
            "network",
            network_us,
        ),
        (
            "host",
            model_completion(
                1,
                host_spec,
            ),
        ),
    ]
