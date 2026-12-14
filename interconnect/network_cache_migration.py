"""Precision-aware KV-cache network migration.

Experiment E08: analytical and simulated communication.
"""

from dataclasses import dataclass, asdict

from interconnect.rdma_model import (
    RDMANetworkSpec,
    validate_integer,
)

from interconnect.roce_model import (
    PacketizationSpec,
    evaluate_packetized_transfer,
)

from interconnect.network_scheduler import (
    NetworkTransferRequest,
    FIFONetworkScheduler,
    compare_network_schedulers,
)


PRECISION_BYTES = {
    "float32": 4,
    "float16": 2,
}


@dataclass(frozen=True)
class KVCacheNetworkSpec:
    layers: int = 24
    kv_heads: int = 2
    head_dimension: int = 64

    def __post_init__(self):
        for name in (
            "layers",
            "kv_heads",
            "head_dimension",
        ):
            validate_integer(
                name,
                getattr(self, name),
            )

    def bytes_per_token(
        self,
        precision="float32",
    ):
        if precision not in PRECISION_BYTES:
            raise ValueError(
                "Unsupported precision"
            )

        return (
            2
            * self.layers
            * self.kv_heads
            * self.head_dimension
            * PRECISION_BYTES[precision]
        )

    def payload_bytes(
        self,
        sequence_length,
        precision="float32",
        batch_size=1,
    ):
        validate_integer(
            "sequence_length",
            sequence_length,
        )

        validate_integer(
            "batch_size",
            batch_size,
        )

        return (
            sequence_length
            * batch_size
            * self.bytes_per_token(precision)
        )

    def snapshot(self):
        return asdict(self)


def evaluate_cache_migration(
    sequence_length,
    precision="float32",
    protocol="rdma_write",
    network=None,
    packetization=None,
    registration_mode="cached",
    model=None,
    batch_size=1,
):
    if model is None:
        model = KVCacheNetworkSpec()

    if not isinstance(
        model,
        KVCacheNetworkSpec,
    ):
        raise TypeError(
            "Expected KVCacheNetworkSpec"
        )

    payload = model.payload_bytes(
        sequence_length,
        precision,
        batch_size,
    )

    report = evaluate_packetized_transfer(
        protocol=protocol,
        payload_bytes=payload,
        network=network,
        packetization=packetization,
        registration_mode=registration_mode,
    )

    return {
        **report,
        "model": model.snapshot(),
        "sequence_length": sequence_length,
        "batch_size": batch_size,
        "precision": precision,
        "bytes_per_token": (
            model.bytes_per_token(precision)
        ),
        "cache_payload_bytes": payload,
        "cache_payload_mib": (
            payload / 1024**2
        ),
    }


def compare_cache_precisions(
    sequence_length,
    protocol="rdma_write",
    network=None,
    packetization=None,
    registration_mode="cached",
    model=None,
    batch_size=1,
):
    reports = {}

    for precision in PRECISION_BYTES:
        reports[precision] = (
            evaluate_cache_migration(
                sequence_length=sequence_length,
                precision=precision,
                protocol=protocol,
                network=network,
                packetization=packetization,
                registration_mode=registration_mode,
                model=model,
                batch_size=batch_size,
            )
        )

    first = reports["float32"]
    second = reports["float16"]

    first_latency = first[
        "transfer"
    ]["total_latency_us"]

    second_latency = second[
        "transfer"
    ]["total_latency_us"]

    return {
        "experiment_id": "E08",
        "measurement_type": "analytical",
        "float32": first,
        "float16": second,
        "payload_reduction_percent": (
            100
            * (
                1
                - second["cache_payload_bytes"]
                / first["cache_payload_bytes"]
            )
        ),
        "latency_reduction_percent": (
            100
            * (
                1
                - second_latency
                / first_latency
            )
        ),
        "limitations": [
            "No precision conversion overhead",
            "No numerical accuracy evaluation",
            "No physical KV-cache transfer",
        ],
    }


def build_cache_requests(
    sequence_lengths,
    arrival_times_us,
    precision="float32",
    worker_count=4,
    model=None,
):
    validate_integer(
        "worker_count",
        worker_count,
    )

    if model is None:
        model = KVCacheNetworkSpec()

    lengths = tuple(sequence_lengths)
    arrivals = tuple(arrival_times_us)

    if not lengths:
        raise ValueError(
            "Empty migration workload"
        )

    if len(lengths) != len(arrivals):
        raise ValueError(
            "Sequence and arrival counts differ"
        )

    return tuple(
        NetworkTransferRequest(
            request_id=f"cache_{index:06d}",
            arrival_us=arrival,
            payload_bytes=model.payload_bytes(
                length,
                precision,
            ),
            worker_id=index % worker_count,
        )
        for index, (length, arrival)
        in enumerate(zip(lengths, arrivals))
    )


def compare_cache_protocols(
    requests,
    candidate_protocol="rdma_write",
    network=None,
    packetization=None,
    registration_mode="cached",
):
    requests = tuple(requests)

    if network is None:
        network = RDMANetworkSpec()

    if packetization is None:
        packetization = PacketizationSpec()

    baseline = FIFONetworkScheduler(
        protocol="tcp",
        network=network,
        packetization=packetization,
        registration_mode="cached",
    )

    candidate = FIFONetworkScheduler(
        protocol=candidate_protocol,
        network=network,
        packetization=packetization,
        registration_mode=registration_mode,
    )

    baseline.process_all(requests)
    candidate.process_all(requests)

    return compare_network_schedulers(
        baseline,
        candidate,
    )
