"""Analytical TCP and RDMA communication cost models.

Experiment: E08
Project: FabricLLM AI

All timing coefficients are illustrative research
assumptions, not physical hardware measurements.
"""

from dataclasses import dataclass, asdict
import math
from numbers import Real


SUPPORTED_PROTOCOLS = (
    "tcp",
    "rdma_read",
    "rdma_write",
    "rdma_send",
)

REGISTRATION_MODES = (
    "cached",
    "per_transfer",
)


def validate_number(
    name,
    value,
    allow_zero=False,
):
    """Validate finite numerical parameters."""

    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
    ):
        raise ValueError(
            f"{name} must be finite and numerical"
        )

    if allow_zero:

        if value < 0:
            raise ValueError(
                f"{name} cannot be negative"
            )

    elif value <= 0:

        raise ValueError(
            f"{name} must be positive"
        )

    return float(value)


def validate_integer(
    name,
    value,
    minimum=1,
):
    """Validate integer configuration parameters."""

    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < minimum
    ):
        raise ValueError(
            f"{name} must be an integer "
            f"greater than or equal to {minimum}"
        )

    return value


@dataclass(frozen=True)
class RDMANetworkSpec:
    """Illustrative network and host configuration."""

    bandwidth_gbps: float = 100.0

    link_efficiency: float = 0.85

    propagation_latency_us: float = 1.0

    memory_bandwidth_gbps: float = 400.0

    tcp_cpu_setup_us: float = 5.0

    tcp_cpu_per_kib_us: float = 0.015

    rdma_cpu_setup_us: float = 1.0

    rdma_cpu_per_kib_us: float = 0.001

    registration_fixed_us: float = 8.0

    registration_per_page_us: float = 0.02

    page_size_bytes: int = 4096

    def __post_init__(self):

        for name in (
            "bandwidth_gbps",
            "link_efficiency",
            "memory_bandwidth_gbps",
        ):

            validate_number(
                name,
                getattr(self, name),
            )

        for name in (
            "propagation_latency_us",
            "tcp_cpu_setup_us",
            "tcp_cpu_per_kib_us",
            "rdma_cpu_setup_us",
            "rdma_cpu_per_kib_us",
            "registration_fixed_us",
            "registration_per_page_us",
        ):

            validate_number(
                name,
                getattr(self, name),
                allow_zero=True,
            )

        validate_integer(
            "page_size_bytes",
            self.page_size_bytes,
        )

        if self.link_efficiency > 1:

            raise ValueError(
                "Link efficiency cannot exceed one"
            )

    @property
    def effective_bandwidth_bytes_per_second(self):

        return (
            self.bandwidth_gbps
            * 1_000_000_000
            / 8
            * self.link_efficiency
        )

    @property
    def memory_bandwidth_bytes_per_second(self):

        return (
            self.memory_bandwidth_gbps
            * 1_000_000_000
            / 8
        )

    def snapshot(self):

        return asdict(self)


@dataclass(frozen=True)
class ProtocolSpec:
    """Protocol-specific analytical assumptions."""

    name: str

    host_copy_count: int

    propagation_traversals: int

    initiator_cpu_multiplier: float

    responder_cpu_multiplier: float

    requires_registered_memory: bool

    def __post_init__(self):

        if self.name not in SUPPORTED_PROTOCOLS:

            raise ValueError(
                "Unsupported protocol"
            )

        validate_integer(
            "host_copy_count",
            self.host_copy_count,
            minimum=0,
        )

        validate_integer(
            "propagation_traversals",
            self.propagation_traversals,
        )

        validate_number(
            "initiator_cpu_multiplier",
            self.initiator_cpu_multiplier,
            allow_zero=True,
        )

        validate_number(
            "responder_cpu_multiplier",
            self.responder_cpu_multiplier,
            allow_zero=True,
        )

        if not isinstance(
            self.requires_registered_memory,
            bool,
        ):

            raise ValueError(
                "Registration flag must be boolean"
            )

    def snapshot(self):

        return asdict(self)


PROTOCOL_SPECIFICATIONS = {

    "tcp": ProtocolSpec(
        name="tcp",
        host_copy_count=2,
        propagation_traversals=1,
        initiator_cpu_multiplier=1.0,
        responder_cpu_multiplier=1.0,
        requires_registered_memory=False,
    ),

    "rdma_read": ProtocolSpec(
        name="rdma_read",
        host_copy_count=0,
        propagation_traversals=2,
        initiator_cpu_multiplier=1.0,
        responder_cpu_multiplier=0.0,
        requires_registered_memory=True,
    ),

    "rdma_write": ProtocolSpec(
        name="rdma_write",
        host_copy_count=0,
        propagation_traversals=1,
        initiator_cpu_multiplier=1.0,
        responder_cpu_multiplier=0.0,
        requires_registered_memory=True,
    ),

    "rdma_send": ProtocolSpec(
        name="rdma_send",
        host_copy_count=0,
        propagation_traversals=1,
        initiator_cpu_multiplier=1.0,
        responder_cpu_multiplier=1.0,
        requires_registered_memory=True,
    ),
}


@dataclass(frozen=True)
class RDMATransferResult:
    """Decomposed analytical communication result."""

    protocol: str

    payload_bytes: int

    wire_bytes: int

    registration_mode: str

    registered_pages: int

    host_copy_count: int

    host_copy_bytes: int

    propagation_us: float

    serialization_us: float

    memory_copy_us: float

    registration_us: float

    initiator_cpu_us: float

    responder_cpu_us: float

    total_cpu_service_us: float

    total_latency_us: float

    @property
    def total_latency_ms(self):

        return (
            self.total_latency_us / 1000
        )

    @property
    def network_service_us(self):

        return (
            self.serialization_us
        )

    @property
    def payload_goodput_gbps(self):

        return (
            self.payload_bytes
            * 8
            / self.total_latency_us
            / 1000
        )

    @property
    def wire_efficiency_percent(self):

        return (
            self.payload_bytes
            / self.wire_bytes
            * 100
        )

    @property
    def cpu_service_share_percent(self):

        return (
            self.total_cpu_service_us
            / self.total_latency_us
            * 100
        )

    def snapshot(self):

        return {
            **asdict(self),
            "measurement_type": "analytical",
            "total_latency_ms": (
                self.total_latency_ms
            ),
            "network_service_us": (
                self.network_service_us
            ),
            "payload_goodput_gbps": (
                self.payload_goodput_gbps
            ),
            "wire_efficiency_percent": (
                self.wire_efficiency_percent
            ),
            "cpu_service_share_percent": (
                self.cpu_service_share_percent
            ),
        }


def calculate_registration_cost(
    payload_bytes,
    network,
    registration_mode,
    requires_registered_memory=True,
):
    """Calculate modeled registration overhead.

    Cached registration assumes that required memory
    regions have already been registered.

    Per-transfer registration assumes two memory
    regions, one at each endpoint, are registered
    for every transfer.

    Page calculations assume aligned memory regions.
    """

    validate_integer(
        "payload_bytes",
        payload_bytes,
    )

    if not isinstance(
        network,
        RDMANetworkSpec,
    ):

        raise TypeError(
            "Expected RDMANetworkSpec"
        )

    if registration_mode not in REGISTRATION_MODES:

        raise ValueError(
            "Unsupported registration mode"
        )

    if not requires_registered_memory:

        return {
            "registered_pages": 0,
            "registration_us": 0.0,
        }

    pages_per_region = (
        payload_bytes
        + network.page_size_bytes
        - 1
    ) // network.page_size_bytes

    registered_pages = (
        2 * pages_per_region
    )

    if registration_mode == "cached":

        registration_us = 0.0

    else:

        registration_us = (
            2 * network.registration_fixed_us
            + registered_pages
            * network.registration_per_page_us
        )

    return {
        "registered_pages": registered_pages,
        "registration_us": registration_us,
    }


def calculate_cpu_service(
    protocol,
    payload_bytes,
    network,
):
    """Estimate combined endpoint CPU service demand.

    The CPU coefficients exclude memory copying
    and memory registration, which are accounted
    for separately.

    Zero responder CPU demand for one-sided RDMA
    represents the modeled steady-state data path,
    not complete elimination of remote host work.
    """

    if protocol not in SUPPORTED_PROTOCOLS:

        raise ValueError(
            "Unsupported protocol"
        )

    validate_integer(
        "payload_bytes",
        payload_bytes,
    )

    if not isinstance(
        network,
        RDMANetworkSpec,
    ):

        raise TypeError(
            "Expected RDMANetworkSpec"
        )

    specification = (
        PROTOCOL_SPECIFICATIONS[protocol]
    )

    payload_kib = (
        payload_bytes / 1024
    )

    if protocol == "tcp":

        endpoint_service_us = (
            network.tcp_cpu_setup_us
            + payload_kib
            * network.tcp_cpu_per_kib_us
        )

    else:

        endpoint_service_us = (
            network.rdma_cpu_setup_us
            + payload_kib
            * network.rdma_cpu_per_kib_us
        )

    initiator_us = (
        endpoint_service_us
        * specification.initiator_cpu_multiplier
    )

    responder_us = (
        endpoint_service_us
        * specification.responder_cpu_multiplier
    )

    return {
        "initiator_cpu_us": initiator_us,
        "responder_cpu_us": responder_us,
        "total_cpu_service_us": (
            initiator_us + responder_us
        ),
    }


def model_transfer(
    protocol,
    payload_bytes,
    network=None,
    registration_mode="cached",
    wire_bytes=None,
):
    """Evaluate one analytical communication transfer.

    Latency components are combined serially.
    No CPU/network overlap is assumed.

    The network serialization cost is the service
    time of the modeled shared network resource.

    Protocol packetization may be supplied through
    wire_bytes by the separate RoCEv2 model.
    """

    if network is None:

        network = RDMANetworkSpec()

    if not isinstance(
        network,
        RDMANetworkSpec,
    ):

        raise TypeError(
            "Expected RDMANetworkSpec"
        )

    if protocol not in SUPPORTED_PROTOCOLS:

        raise ValueError(
            "Unsupported protocol"
        )

    validate_integer(
        "payload_bytes",
        payload_bytes,
    )

    if registration_mode not in REGISTRATION_MODES:

        raise ValueError(
            "Unsupported registration mode"
        )

    if wire_bytes is None:

        wire_bytes = payload_bytes

    validate_integer(
        "wire_bytes",
        wire_bytes,
    )

    if wire_bytes < payload_bytes:

        raise ValueError(
            "Wire bytes cannot be smaller "
            "than payload bytes"
        )

    specification = (
        PROTOCOL_SPECIFICATIONS[protocol]
    )

    registration = (
        calculate_registration_cost(
            payload_bytes=payload_bytes,
            network=network,
            registration_mode=registration_mode,
            requires_registered_memory=(
                specification
                .requires_registered_memory
            ),
        )
    )

    cpu = calculate_cpu_service(
        protocol=protocol,
        payload_bytes=payload_bytes,
        network=network,
    )

    propagation_us = (
        specification.propagation_traversals
        * network.propagation_latency_us
    )

    serialization_us = (
        wire_bytes
        / network.effective_bandwidth_bytes_per_second
        * 1_000_000
    )

    host_copy_bytes = (
        payload_bytes
        * specification.host_copy_count
    )

    memory_copy_us = (
        host_copy_bytes
        / network.memory_bandwidth_bytes_per_second
        * 1_000_000
    )

    registration_us = (
        registration["registration_us"]
    )

    total_latency_us = (
        propagation_us
        + serialization_us
        + memory_copy_us
        + registration_us
        + cpu["total_cpu_service_us"]
    )

    return RDMATransferResult(
        protocol=protocol,
        payload_bytes=payload_bytes,
        wire_bytes=wire_bytes,
        registration_mode=registration_mode,
        registered_pages=(
            registration["registered_pages"]
        ),
        host_copy_count=(
            specification.host_copy_count
        ),
        host_copy_bytes=host_copy_bytes,
        propagation_us=propagation_us,
        serialization_us=serialization_us,
        memory_copy_us=memory_copy_us,
        registration_us=registration_us,
        initiator_cpu_us=(
            cpu["initiator_cpu_us"]
        ),
        responder_cpu_us=(
            cpu["responder_cpu_us"]
        ),
        total_cpu_service_us=(
            cpu["total_cpu_service_us"]
        ),
        total_latency_us=total_latency_us,
    )


def percentage_reduction(
    baseline,
    candidate,
):
    """Positive values indicate a reduction."""

    validate_number(
        "baseline",
        baseline,
        allow_zero=True,
    )

    validate_number(
        "candidate",
        candidate,
        allow_zero=True,
    )

    if baseline == 0:

        return None

    return (
        (baseline - candidate)
        / baseline
        * 100
    )


def compare_transfers(
    baseline,
    candidate,
):
    """Compare matched analytical transfer results."""

    if not isinstance(
        baseline,
        RDMATransferResult,
    ):

        raise TypeError(
            "Invalid baseline result"
        )

    if not isinstance(
        candidate,
        RDMATransferResult,
    ):

        raise TypeError(
            "Invalid candidate result"
        )

    if (
        baseline.payload_bytes
        != candidate.payload_bytes
    ):

        raise ValueError(
            "Transfer payloads must match"
        )

    return {
        "measurement_type": "analytical",
        "baseline_protocol": baseline.protocol,
        "candidate_protocol": candidate.protocol,
        "payload_bytes": baseline.payload_bytes,
        "baseline": baseline.snapshot(),
        "candidate": candidate.snapshot(),
        "latency_reduction_percent": (
            percentage_reduction(
                baseline.total_latency_us,
                candidate.total_latency_us,
            )
        ),
        "cpu_service_reduction_percent": (
            percentage_reduction(
                baseline.total_cpu_service_us,
                candidate.total_cpu_service_us,
            )
        ),
        "host_copy_reduction_percent": (
            percentage_reduction(
                baseline.host_copy_bytes,
                candidate.host_copy_bytes,
            )
        ),
        "goodput_improvement_percent": (
            (
                candidate.payload_goodput_gbps
                - baseline.payload_goodput_gbps
            )
            / baseline.payload_goodput_gbps
            * 100
        ),
        "latency_difference_us": (
            candidate.total_latency_us
            - baseline.total_latency_us
        ),
        "limitations": [
            "Illustrative protocol coefficients",
            "Serial latency decomposition",
            "No physical RDMA execution",
            "No packet loss or retransmission",
            "No CPU and network overlap",
            "No endpoint CPU queueing",
            "No memory registration cache eviction",
            "No connection establishment overhead",
            "No explicit completion acknowledgement",
        ],
    }
