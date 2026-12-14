"""Analytical and integration validation for E07."""

import pytest

from interconnect.collective_model import (
    NetworkSpec,
    model_collective,
    compare_collective_algorithms,
)

from interconnect.distributed_inference import (
    DistributedInferenceSpec,
    activation_payload_bytes,
    model_overlap,
    evaluate_distributed_inference,
)

from experiments.run_e07 import execute
from experiments.analyze_e07 import analyze
from experiments.verify_e07 import (
    verify,
    verify_collective,
)


@pytest.fixture
def network():

    return NetworkSpec(
        bandwidth_gbps=8,
        startup_latency_us=10,
        efficiency=1,
    )


def test_bandwidth_conversion(network):

    assert (
        network.effective_bandwidth_bytes_per_second
        == 1_000_000_000
    )


def test_startup_conversion(network):

    assert network.startup_latency_seconds == (
        pytest.approx(0.00001)
    )


@pytest.mark.parametrize(
    "bandwidth",
    [0, -1, float("inf"), float("nan"), True],
)
def test_invalid_bandwidth(bandwidth):

    with pytest.raises(ValueError):

        NetworkSpec(
            bandwidth_gbps=bandwidth
        )


@pytest.mark.parametrize(
    "efficiency",
    [0, -1, 1.1],
)
def test_invalid_efficiency(efficiency):

    with pytest.raises(ValueError):

        NetworkSpec(
            efficiency=efficiency
        )


def test_exact_point_to_point(network):

    result = model_collective(
        "point_to_point",
        "direct",
        2,
        1_000_000,
        network,
    )

    assert result.communication_steps == 1

    assert result.total_ms == pytest.approx(1.01)


def test_exact_ring_allreduce(network):

    result = model_collective(
        "allreduce",
        "ring",
        4,
        1_000_000,
        network,
    )

    assert result.communication_steps == 6

    assert result.critical_path_bytes == 1_500_000

    assert result.total_ms == pytest.approx(1.56)


def test_exact_tree_allreduce(network):

    result = model_collective(
        "allreduce",
        "tree",
        4,
        1_000_000,
        network,
    )

    assert result.communication_steps == 4

    assert result.critical_path_bytes == 4_000_000

    assert result.total_ms == pytest.approx(4.04)


@pytest.mark.parametrize(
    "operation",
    ["allgather", "reduce_scatter"],
)
def test_exact_ring_single_phase(
    operation,
    network,
):

    result = model_collective(
        operation,
        "ring",
        4,
        1_000_000,
        network,
    )

    assert result.communication_steps == 3

    assert result.critical_path_bytes == 750_000

    assert result.total_ms == pytest.approx(0.78)


@pytest.mark.parametrize(
    "operation,algorithm",
    [
        ("allreduce", "ring"),
        ("allreduce", "tree"),
        ("allgather", "ring"),
        ("reduce_scatter", "ring"),
    ],
)
def test_single_worker_no_communication(
    operation,
    algorithm,
    network,
):

    result = model_collective(
        operation,
        algorithm,
        1,
        1024,
        network,
    )

    assert result.total_seconds == 0

    assert result.communication_steps == 0

    assert result.effective_payload_gbps is None


def test_non_power_of_two_tree(network):

    result = model_collective(
        "allreduce",
        "tree",
        5,
        1024,
        network,
    )

    assert result.communication_steps == 6


def test_small_message_tree_advantage(network):

    report = compare_collective_algorithms(
        8,
        1,
        network,
    )

    assert (
        report["lower_latency_algorithm"]
        == "tree"
    )


def test_large_message_ring_advantage(network):

    report = compare_collective_algorithms(
        8,
        1_000_000,
        network,
    )

    assert (
        report["lower_latency_algorithm"]
        == "ring"
    )


def test_bandwidth_sensitivity():

    slow = model_collective(
        "allreduce",
        "ring",
        8,
        1_000_000,
        NetworkSpec(bandwidth_gbps=25),
    )

    fast = model_collective(
        "allreduce",
        "ring",
        8,
        1_000_000,
        NetworkSpec(bandwidth_gbps=100),
    )

    assert fast.total_seconds < slow.total_seconds

    assert fast.startup_seconds == slow.startup_seconds


def test_precision_payload():

    spec = DistributedInferenceSpec()

    assert activation_payload_bytes(
        spec,
        "float32",
    ) == 3584

    assert activation_payload_bytes(
        spec,
        "float16",
    ) == 1792


@pytest.mark.parametrize(
    "fraction,expected",
    [
        (0, 30),
        (0.25, 27.5),
        (0.5, 25),
        (0.75, 22.5),
        (1, 20),
    ],
)
def test_overlap_exact(fraction, expected):

    result = model_overlap(
        20,
        10,
        fraction,
    )

    assert result["total_ms"] == (
        pytest.approx(expected)
    )


def test_overlap_communication_dominant():

    result = model_overlap(
        10,
        30,
        1,
    )

    assert result["total_ms"] == 30

    assert result["hidden_communication_ms"] == 10


@pytest.mark.parametrize(
    "fraction",
    [-0.1, 1.1, float("nan")],
)
def test_invalid_overlap(fraction):

    with pytest.raises(ValueError):

        model_overlap(
            10,
            20,
            fraction,
        )


def test_single_worker_inference(network):

    result = evaluate_distributed_inference(
        workers=1,
        precision="float32",
        algorithm="ring",
        network=network,
        overlap_fraction=0,
    )

    assert result["modeled_speedup"] == 1

    assert result["parallel_efficiency_percent"] == 100


@pytest.mark.parametrize(
    "workers",
    [2, 4, 8, 16, 32],
)
@pytest.mark.parametrize(
    "algorithm",
    ["ring", "tree"],
)
def test_speedup_bound(
    workers,
    algorithm,
    network,
):

    result = evaluate_distributed_inference(
        workers=workers,
        precision="float32",
        algorithm=algorithm,
        network=network,
        overlap_fraction=0.5,
    )

    assert result["modeled_speedup"] <= workers

    assert (
        0 < result["parallel_efficiency_percent"]
        <= 100
    )


def test_precision_communication_reduction(network):

    arguments = {
        "workers": 8,
        "algorithm": "ring",
        "network": network,
        "overlap_fraction": 0,
    }

    fp32 = evaluate_distributed_inference(
        precision="float32",
        **arguments,
    )

    fp16 = evaluate_distributed_inference(
        precision="float16",
        **arguments,
    )

    assert (
        fp16["timing"]["communication_ms"]
        < fp32["timing"]["communication_ms"]
    )

    assert (
        fp16["timing"]["compute_ms"]
        == fp32["timing"]["compute_ms"]
    )


def test_invalid_collective(network):

    with pytest.raises(ValueError):

        model_collective(
            "allgather",
            "tree",
            4,
            1024,
            network,
        )


def test_invalid_worker_count(network):

    with pytest.raises(ValueError):

        model_collective(
            "allreduce",
            "ring",
            0,
            1024,
            network,
        )


def test_invalid_payload(network):

    with pytest.raises(ValueError):

        model_collective(
            "allreduce",
            "ring",
            4,
            0,
            network,
        )


def test_verifier_detects_corruption(network):

    result = model_collective(
        "allreduce",
        "ring",
        4,
        1024,
        network,
    )

    record = {
        **result.snapshot(),
        "network": network.snapshot(),
    }

    verify_collective(record)

    record["total_seconds"] *= 2

    with pytest.raises(ValueError):

        verify_collective(record)


def test_complete_pilot_pipeline(tmp_path):

    directory = tmp_path / "e07"

    summary = execute(
        "configs/e07_experiment.json",
        "pilot",
        directory,
    )

    assert summary["collective_configurations"] == 36

    assert summary["inference_configurations"] == 32

    assert summary["total_configurations"] == 68

    report = analyze(directory)

    assert report["collective_count"] == 36

    verification = verify(directory)

    assert verification["verification_passed"]

    assert verification[
        "verified_total_configurations"
    ] == 68

    assert (
        directory / "artifact_manifest.json"
    ).is_file()
