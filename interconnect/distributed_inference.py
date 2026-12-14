"""Analytical tensor-parallel inference performance model."""

from dataclasses import dataclass, asdict
import math

from interconnect.collective_model import (
    NetworkSpec,
    model_collective,
    validate_positive,
)


PRECISION_BYTES = {
    "float32": 4,
    "float16": 2,
}


@dataclass(frozen=True)
class DistributedInferenceSpec:

    layers: int = 24
    hidden_size: int = 896
    batch_size: int = 1
    collectives_per_layer: int = 2
    single_worker_compute_ms: float = 105.0

    def __post_init__(self):

        for name in (
            "layers",
            "hidden_size",
            "batch_size",
            "collectives_per_layer",
        ):

            value = getattr(self, name)

            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < 1
            ):
                raise ValueError(
                    f"Invalid {name}"
                )

        validate_positive(
            "single_worker_compute_ms",
            self.single_worker_compute_ms,
        )

    def snapshot(self):

        return asdict(self)


def activation_payload_bytes(
    specification,
    precision,
):

    if precision not in PRECISION_BYTES:
        raise ValueError("Unsupported precision")

    return (
        specification.batch_size
        * specification.hidden_size
        * PRECISION_BYTES[precision]
    )


def model_overlap(
    compute_ms,
    communication_ms,
    overlap_fraction,
):

    for value in (
        compute_ms,
        communication_ms,
        overlap_fraction,
    ):

        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
        ):
            raise ValueError("Invalid timing value")

    if overlap_fraction > 1:
        raise ValueError("Invalid overlap fraction")

    hidden_ms = (
        overlap_fraction
        * min(compute_ms, communication_ms)
    )

    return {
        "compute_ms": compute_ms,
        "communication_ms": communication_ms,
        "hidden_communication_ms": hidden_ms,
        "exposed_communication_ms": (
            communication_ms - hidden_ms
        ),
        "total_ms": (
            compute_ms
            + communication_ms
            - hidden_ms
        ),
    }


def evaluate_distributed_inference(
    workers,
    precision,
    algorithm,
    network,
    overlap_fraction,
    specification=None,
):

    if specification is None:
        specification = DistributedInferenceSpec()

    if not isinstance(network, NetworkSpec):
        raise TypeError("Expected NetworkSpec")

    payload = activation_payload_bytes(
        specification,
        precision,
    )

    collective = model_collective(
        operation="allreduce",
        algorithm=algorithm,
        workers=workers,
        message_bytes=payload,
        network=network,
    )

    collective_count = (
        specification.layers
        * specification.collectives_per_layer
    )

    communication_ms = (
        collective.total_ms
        * collective_count
    )

    baseline_ms = (
        specification.single_worker_compute_ms
    )

    compute_ms = baseline_ms / workers

    timing = model_overlap(
        compute_ms,
        communication_ms,
        overlap_fraction,
    )

    total_ms = timing["total_ms"]

    speedup = baseline_ms / total_ms

    return {
        "measurement_type": "analytical",
        "workers": workers,
        "precision": precision,
        "algorithm": algorithm,
        "network": network.snapshot(),
        "specification": specification.snapshot(),
        "overlap_fraction": overlap_fraction,
        "activation_payload_bytes": payload,
        "collectives_per_decode_step": (
            collective_count
        ),
        "collective": collective.snapshot(),
        "timing": timing,
        "single_worker_baseline_ms": baseline_ms,
        "modeled_speedup": speedup,
        "parallel_efficiency_percent": (
            speedup / workers * 100
        ),
        "modeled_decode_steps_per_second": (
            1000 / total_ms
        ),
        "modeled_output_tokens_per_second": (
            specification.batch_size
            * 1000
            / total_ms
        ),
        "exposed_communication_share_percent": (
            timing["exposed_communication_ms"]
            / total_ms
            * 100
        ),
        "limitations": [
            "Ideal linear compute scaling",
            "Aggregate communication overlap model",
            "No physical distributed execution",
            "No memory capacity constraints",
            "No reduction computation overhead",
            "No network contention",
        ],
    }
