"""Analytical TCP and RoCEv2 packetization models.

Experiment: E08
Project: FabricLLM AI

This module models simplified Ethernet wire costs.
It does not implement an actual RoCEv2 protocol stack.
"""

from dataclasses import dataclass, asdict

from interconnect.rdma_model import (
    SUPPORTED_PROTOCOLS,
    RDMANetworkSpec,
    validate_integer,
    model_transfer,
)


@dataclass(frozen=True)
class PacketizationSpec:
    """Illustrative Ethernet and transport configuration.

    MTU represents the maximum IP packet size,
    excluding Ethernet framing.
    """

    mtu_bytes: int = 1500

    ethernet_header_bytes: int = 14

    ethernet_fcs_bytes: int = 4

    preamble_bytes: int = 8

    interframe_gap_bytes: int = 12

    minimum_ethernet_frame_bytes: int = 64

    ipv4_header_bytes: int = 20

    tcp_header_bytes: int = 20

    udp_header_bytes: int = 8

    roce_bth_bytes: int = 12

    roce_icrc_bytes: int = 4

    roce_reth_bytes: int = 16

    roce_aeth_bytes: int = 4

    def __post_init__(self):

        validate_integer(
            "mtu_bytes",
            self.mtu_bytes,
        )

        for name in (
            "ethernet_header_bytes",
            "ethernet_fcs_bytes",
            "preamble_bytes",
            "interframe_gap_bytes",
            "minimum_ethernet_frame_bytes",
            "ipv4_header_bytes",
            "tcp_header_bytes",
            "udp_header_bytes",
            "roce_bth_bytes",
            "roce_icrc_bytes",
            "roce_reth_bytes",
            "roce_aeth_bytes",
        ):

            validate_integer(
                name,
                getattr(self, name),
                minimum=0,
            )

        maximum_header = (
            self.ipv4_header_bytes
            + self.udp_header_bytes
            + self.roce_bth_bytes
            + self.roce_icrc_bytes
            + max(
                self.roce_reth_bytes,
                self.roce_aeth_bytes,
            )
        )

        maximum_header = max(
            maximum_header,
            self.ipv4_header_bytes
            + self.tcp_header_bytes,
        )

        if self.mtu_bytes <= maximum_header:

            raise ValueError(
                "MTU must exceed protocol headers"
            )

    @property
    def ethernet_overhead_bytes(self):

        return (
            self.ethernet_header_bytes
            + self.ethernet_fcs_bytes
            + self.preamble_bytes
            + self.interframe_gap_bytes
        )

    def snapshot(self):

        return asdict(self)


@dataclass(frozen=True)
class PacketizationResult:
    """Decomposed analytical wire accounting."""

    protocol: str

    payload_bytes: int

    mtu_bytes: int

    data_packet_count: int

    control_packet_count: int

    transport_header_bytes: int

    ethernet_overhead_bytes: int

    padding_bytes: int

    control_wire_bytes: int

    total_wire_bytes: int

    @property
    def total_packet_count(self):

        return (
            self.data_packet_count
            + self.control_packet_count
        )

    @property
    def overhead_bytes(self):

        return (
            self.total_wire_bytes
            - self.payload_bytes
        )

    @property
    def wire_efficiency_percent(self):

        return (
            self.payload_bytes
            / self.total_wire_bytes
            * 100
        )

    @property
    def overhead_percent(self):

        return (
            self.overhead_bytes
            / self.total_wire_bytes
            * 100
        )

    def snapshot(self):

        return {
            **asdict(self),
            "measurement_type": "analytical",
            "total_packet_count": (
                self.total_packet_count
            ),
            "overhead_bytes": (
                self.overhead_bytes
            ),
            "wire_efficiency_percent": (
                self.wire_efficiency_percent
            ),
            "overhead_percent": (
                self.overhead_percent
            ),
        }


def calculate_frame_padding(
    ip_packet_bytes,
    specification,
):
    """Calculate minimum Ethernet frame padding."""

    validate_integer(
        "ip_packet_bytes",
        ip_packet_bytes,
    )

    if not isinstance(
        specification,
        PacketizationSpec,
    ):

        raise TypeError(
            "Expected PacketizationSpec"
        )

    frame_bytes = (
        specification.ethernet_header_bytes
        + ip_packet_bytes
        + specification.ethernet_fcs_bytes
    )

    return max(
        0,
        specification.minimum_ethernet_frame_bytes
        - frame_bytes,
    )


def calculate_wire_frame_bytes(
    ip_packet_bytes,
    specification,
):
    """Calculate wire-equivalent frame size."""

    padding = calculate_frame_padding(
        ip_packet_bytes,
        specification,
    )

    return (
        ip_packet_bytes
        + specification.ethernet_overhead_bytes
        + padding
    )


def calculate_transport_headers(
    protocol,
    specification,
):
    """Return simplified data and control headers.

    The model deliberately abstracts operation-
    specific first, middle and last packet formats.

    RDMA Write uses a conservative RETH allowance
    on every data packet.

    RDMA Read includes one modeled request packet
    and an AETH allowance on every response packet.

    TCP ACK traffic and RDMA completion ACK traffic
    are excluded.
    """

    if protocol not in SUPPORTED_PROTOCOLS:

        raise ValueError(
            "Unsupported protocol"
        )

    if not isinstance(
        specification,
        PacketizationSpec,
    ):

        raise TypeError(
            "Expected PacketizationSpec"
        )

    if protocol == "tcp":

        return {
            "data_header_bytes": (
                specification.ipv4_header_bytes
                + specification.tcp_header_bytes
            ),
            "control_header_bytes": 0,
            "control_packet_count": 0,
        }

    base_header = (
        specification.ipv4_header_bytes
        + specification.udp_header_bytes
        + specification.roce_bth_bytes
        + specification.roce_icrc_bytes
    )

    if protocol == "rdma_write":

        return {
            "data_header_bytes": (
                base_header
                + specification.roce_reth_bytes
            ),
            "control_header_bytes": 0,
            "control_packet_count": 0,
        }

    if protocol == "rdma_read":

        return {
            "data_header_bytes": (
                base_header
                + specification.roce_aeth_bytes
            ),
            "control_header_bytes": (
                base_header
                + specification.roce_reth_bytes
            ),
            "control_packet_count": 1,
        }

    return {
        "data_header_bytes": base_header,
        "control_header_bytes": 0,
        "control_packet_count": 0,
    }


def packetize_transfer(
    protocol,
    payload_bytes,
    specification=None,
):
    """Calculate analytical packet and wire costs.

    Ethernet preamble and interframe gap are counted
    as wire-equivalent bytes.

    RoCE payload alignment is conservatively handled
    using four-byte alignment.

    Packet counts are computed without constructing
    individual packet objects.
    """

    validate_integer(
        "payload_bytes",
        payload_bytes,
    )

    if specification is None:

        specification = PacketizationSpec()

    if not isinstance(
        specification,
        PacketizationSpec,
    ):

        raise TypeError(
            "Expected PacketizationSpec"
        )

    headers = calculate_transport_headers(
        protocol,
        specification,
    )

    data_header = headers[
        "data_header_bytes"
    ]

    maximum_payload = (
        specification.mtu_bytes
        - data_header
    )

    alignment = (
        1 if protocol == "tcp"
        else 4
    )

    maximum_payload = (
        maximum_payload
        // alignment
        * alignment
    )

    if maximum_payload <= 0:

        raise ValueError(
            "MTU leaves no usable payload"
        )

    full_packets, remainder = divmod(
        payload_bytes,
        maximum_payload,
    )

    data_packet_count = (
        full_packets
        + int(remainder > 0)
    )

    full_ip_bytes = (
        data_header
        + maximum_payload
    )

    full_frame_padding = (
        calculate_frame_padding(
            full_ip_bytes,
            specification,
        )
    )

    padding_bytes = (
        full_packets
        * full_frame_padding
    )

    if remainder:

        alignment_padding = (
            -remainder
        ) % alignment

        last_ip_bytes = (
            data_header
            + remainder
            + alignment_padding
        )

        last_frame_padding = (
            calculate_frame_padding(
                last_ip_bytes,
                specification,
            )
        )

        padding_bytes += (
            alignment_padding
            + last_frame_padding
        )

    transport_header_bytes = (
        data_packet_count
        * data_header
    )

    ethernet_overhead_bytes = (
        data_packet_count
        * specification.ethernet_overhead_bytes
    )

    control_packet_count = headers[
        "control_packet_count"
    ]

    control_wire_bytes = 0

    if control_packet_count:

        control_wire_bytes = (
            control_packet_count
            * calculate_wire_frame_bytes(
                headers["control_header_bytes"],
                specification,
            )
        )

    total_wire_bytes = (
        payload_bytes
        + transport_header_bytes
        + ethernet_overhead_bytes
        + padding_bytes
        + control_wire_bytes
    )

    return PacketizationResult(
        protocol=protocol,
        payload_bytes=payload_bytes,
        mtu_bytes=specification.mtu_bytes,
        data_packet_count=data_packet_count,
        control_packet_count=control_packet_count,
        transport_header_bytes=(
            transport_header_bytes
        ),
        ethernet_overhead_bytes=(
            ethernet_overhead_bytes
        ),
        padding_bytes=padding_bytes,
        control_wire_bytes=control_wire_bytes,
        total_wire_bytes=total_wire_bytes,
    )


def evaluate_packetized_transfer(
    protocol,
    payload_bytes,
    network=None,
    packetization=None,
    registration_mode="cached",
):
    """Combine packetization and RDMA latency models."""

    if network is None:

        network = RDMANetworkSpec()

    if packetization is None:

        packetization = PacketizationSpec()

    packets = packetize_transfer(
        protocol=protocol,
        payload_bytes=payload_bytes,
        specification=packetization,
    )

    transfer = model_transfer(
        protocol=protocol,
        payload_bytes=payload_bytes,
        network=network,
        registration_mode=registration_mode,
        wire_bytes=packets.total_wire_bytes,
    )

    effective_payload_bandwidth_gbps = (
        network.bandwidth_gbps
        * network.link_efficiency
        * packets.payload_bytes
        / packets.total_wire_bytes
    )

    return {
        "experiment_id": "E08",
        "measurement_type": "analytical",
        "protocol": protocol,
        "network": network.snapshot(),
        "packetization_specification": (
            packetization.snapshot()
        ),
        "packetization": packets.snapshot(),
        "transfer": transfer.snapshot(),
        "effective_payload_bandwidth_gbps": (
            effective_payload_bandwidth_gbps
        ),
        "limitations": [
            "Simplified IPv4 Ethernet packetization",
            "Conservative fixed RDMA header allowances",
            "No TCP ACK traffic",
            "No RDMA completion ACK traffic",
            "No packet loss or retransmission",
            "No VLAN or IPv6 overhead",
            "No congestion notification packets",
            "No physical RoCEv2 implementation",
            "Link efficiency represents additional "
            "capacity derating beyond framing overhead",
        ],
    }


def compare_mtu_configurations(
    protocol,
    payload_bytes,
    network=None,
    standard_mtu=1500,
    jumbo_mtu=9000,
    registration_mode="cached",
):
    """Compare standard and jumbo MTU configurations."""

    standard = evaluate_packetized_transfer(
        protocol=protocol,
        payload_bytes=payload_bytes,
        network=network,
        packetization=PacketizationSpec(
            mtu_bytes=standard_mtu,
        ),
        registration_mode=registration_mode,
    )

    jumbo = evaluate_packetized_transfer(
        protocol=protocol,
        payload_bytes=payload_bytes,
        network=network,
        packetization=PacketizationSpec(
            mtu_bytes=jumbo_mtu,
        ),
        registration_mode=registration_mode,
    )

    standard_packets = standard[
        "packetization"
    ]

    jumbo_packets = jumbo[
        "packetization"
    ]

    standard_latency = standard[
        "transfer"
    ]["total_latency_us"]

    jumbo_latency = jumbo[
        "transfer"
    ]["total_latency_us"]

    return {
        "experiment_id": "E08",
        "measurement_type": "analytical",
        "protocol": protocol,
        "payload_bytes": payload_bytes,
        "standard": standard,
        "jumbo": jumbo,
        "packet_count_reduction_percent": (
            (
                standard_packets["total_packet_count"]
                - jumbo_packets["total_packet_count"]
            )
            / standard_packets["total_packet_count"]
            * 100
        ),
        "wire_byte_reduction_percent": (
            (
                standard_packets["total_wire_bytes"]
                - jumbo_packets["total_wire_bytes"]
            )
            / standard_packets["total_wire_bytes"]
            * 100
        ),
        "latency_reduction_percent": (
            (
                standard_latency
                - jumbo_latency
            )
            / standard_latency
            * 100
        ),
        "wire_efficiency_difference_pp": (
            jumbo_packets["wire_efficiency_percent"]
            - standard_packets["wire_efficiency_percent"]
        ),
    }
