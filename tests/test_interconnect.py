"""Regression tests for E05 interconnect experiments."""

import math

import pytest

from interconnect.pcie_model import (
    PCIeLinkSpec,
    estimate_transfer,
    MiB,
    GiB,
)

from interconnect.cxl_model import (
    CXLMemorySpec,
    estimate_cxl_access,
    compare_local_and_cxl,
)

from interconnect.fabric_scheduler import (
    FabricScheduler,
    TransferRequest,
    validate_schedule,
)

from workloads.fabric_workload import (
    generate_fabric_workload,
)

from evaluation.fabric_metrics import (
    percentile,
    describe,
    jain_fairness,
    evaluate_schedule,
)

from interconnect.benchmark_fabric import (
    build_analytical_matrix,
    build_cxl_matrix,
    build_schedule_matrix,
    run_benchmark,
)


# --------------------------------------------------
# PCIe analytical model
# --------------------------------------------------

@pytest.mark.parametrize(
    "generation,expected",
    [
        (3, 15.753846153846154),
        (4, 31.50769230769231),
        (5, 63.01538461538462),
    ],
)
def test_pcie_theoretical_bandwidth(
    generation,
    expected,
):
    link = PCIeLinkSpec(
        generation=generation,
        lanes=16,
    )

    assert link.theoretical_bandwidth_gb_s == (
        pytest.approx(expected)
    )


def test_pcie_lane_scaling():
    narrow = PCIeLinkSpec(lanes=4)
    wide = PCIeLinkSpec(lanes=16)

    assert (
        wide.theoretical_bandwidth_bytes_s
        == pytest.approx(
            4 * narrow.theoretical_bandwidth_bytes_s
        )
    )


def test_pcie_payload_efficiency():
    link = PCIeLinkSpec(
        payload_efficiency=0.85,
    )

    assert (
        link.effective_bandwidth_bytes_s
        == pytest.approx(
            link.theoretical_bandwidth_bytes_s
            * 0.85
        )
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"generation": 2},
        {"generation": 6},
        {"lanes": 3},
        {"lanes": 0},
        {"payload_efficiency": 0},
        {"payload_efficiency": 1.1},
        {"payload_efficiency": float("nan")},
        {"fixed_latency_ns": -1},
    ],
)
def test_invalid_pcie_parameters(kwargs):
    with pytest.raises(ValueError):
        PCIeLinkSpec(**kwargs)


def test_transfer_latency_accounting():
    link = PCIeLinkSpec()

    result = estimate_transfer(
        link,
        24 * MiB,
    )

    expected = (
        24 * MiB
        / link.effective_bandwidth_bytes_s
        * 1e9
        + link.fixed_latency_ns
    )

    assert result["total_latency_ns"] == (
        pytest.approx(expected)
    )


def test_destination_memory_bottleneck():
    result = estimate_transfer(
        PCIeLinkSpec(),
        24 * MiB,
        source_bandwidth_gib_s=500,
        destination_bandwidth_gib_s=20,
    )

    assert result["bottlenecks"] == [
        "destination_memory"
    ]

    assert result["effective_bandwidth_gib_s"] == (
        pytest.approx(20)
    )


def test_source_memory_bottleneck():
    result = estimate_transfer(
        PCIeLinkSpec(),
        MiB,
        source_bandwidth_gib_s=10,
        destination_bandwidth_gib_s=40,
    )

    assert result["bottlenecks"] == [
        "source_memory"
    ]


def test_precision_reduces_serialization_cost():
    link = PCIeLinkSpec()

    fp32 = estimate_transfer(link, 48 * MiB)
    fp16 = estimate_transfer(link, 24 * MiB)

    assert fp16["serialization_ns"] == (
        pytest.approx(
            fp32["serialization_ns"] / 2
        )
    )

    assert (
        fp16["total_latency_ns"]
        < fp32["total_latency_ns"]
    )


@pytest.mark.parametrize(
    "payload",
    [0, -1, 1.5, True],
)
def test_invalid_transfer_payload(payload):
    with pytest.raises(ValueError):
        estimate_transfer(
            PCIeLinkSpec(),
            payload,
        )


# --------------------------------------------------
# CXL analytical model
# --------------------------------------------------

def test_cxl_bandwidth_limit():
    device = CXLMemorySpec()

    expected = min(
        device.link.effective_bandwidth_bytes_s
        * device.protocol_efficiency,
        device.device_bandwidth_gib_s * GiB,
    )

    assert (
        device.effective_bandwidth_bytes_s
        == pytest.approx(expected)
    )


def test_cxl_fixed_latency():
    device = CXLMemorySpec()

    assert device.fixed_access_latency_ns == (
        pytest.approx(450)
    )


def test_cxl_access_accounting():
    device = CXLMemorySpec()

    result = estimate_cxl_access(
        device,
        MiB,
    )

    expected = (
        device.fixed_access_latency_ns
        + MiB
        / device.effective_bandwidth_bytes_s
        * 1e9
    )

    assert result["total_latency_ns"] == (
        pytest.approx(expected)
    )


def test_cxl_capacity_limit():
    device = CXLMemorySpec(
        capacity_bytes=MiB,
    )

    with pytest.raises(MemoryError):
        estimate_cxl_access(
            device,
            2 * MiB,
        )


def test_cxl_local_comparison():
    result = compare_local_and_cxl(
        CXLMemorySpec(),
        4096,
    )

    assert result["latency_ratio"] > 1

    assert result["additional_latency_ns"] == (
        pytest.approx(
            result["cxl_latency_ns"]
            - result["local_latency_ns"]
        )
    )


def test_cxl_read_write_symmetry():
    device = CXLMemorySpec()

    read = estimate_cxl_access(
        device,
        MiB,
        operation="read",
    )

    write = estimate_cxl_access(
        device,
        MiB,
        operation="write",
    )

    assert read["total_latency_ns"] == (
        write["total_latency_ns"]
    )


def test_cxl_invalid_operation():
    with pytest.raises(ValueError):
        estimate_cxl_access(
            CXLMemorySpec(),
            MiB,
            operation="delete",
        )


# --------------------------------------------------
# Discrete-event scheduler
# --------------------------------------------------

def example_requests():
    return [
        TransferRequest("a", 0, 0.0, 8 * MiB),
        TransferRequest("b", 1, 0.0, 2 * MiB),
        TransferRequest("c", 2, 0.0, 4 * MiB),
    ]


def completion_order(result):
    return [
        record["request_id"]
        for record in sorted(
            result["records"],
            key=lambda record: (
                record["completion_ns"]
            ),
        )
    ]


def test_fifo_completion_order():
    result = FabricScheduler(
        policy="fifo",
    ).simulate(example_requests())

    assert completion_order(result) == [
        "a", "b", "c"
    ]


def test_sjf_completion_order():
    result = FabricScheduler(
        policy="sjf",
    ).simulate(example_requests())

    assert completion_order(result) == [
        "b", "c", "a"
    ]


def test_round_robin_completion_order():
    result = FabricScheduler(
        policy="rr",
        quantum_bytes=2 * MiB,
    ).simulate(example_requests())

    assert completion_order(result) == [
        "b", "c", "a"
    ]

    assert result["total_chunks"] == 7


@pytest.mark.parametrize(
    "policy",
    ["fifo", "sjf", "rr"],
)
def test_scheduler_conservation(policy):
    result = FabricScheduler(
        policy=policy,
    ).simulate(example_requests())

    assert validate_schedule(result)

    assert result["completed_requests"] == 3

    assert result["total_payload_bytes"] == (
        14 * MiB
    )

    assert result["link_utilization_percent"] == (
        pytest.approx(100)
    )


def test_single_request_no_queueing():
    result = FabricScheduler().simulate([
        TransferRequest(
            "single",
            0,
            0.0,
            MiB,
        )
    ])

    record = result["records"][0]

    assert record["queueing_ns"] == (
        pytest.approx(0)
    )

    assert record["initial_wait_ns"] == (
        pytest.approx(0)
    )


def test_scheduler_idle_period():
    requests = [
        TransferRequest("a", 0, 0.0, MiB),
        TransferRequest("b", 1, 1e9, MiB),
    ]

    result = FabricScheduler().simulate(
        requests
    )

    assert result["idle_ns"] > 0

    assert (
        result["link_utilization_percent"]
        < 100
    )


def test_sjf_does_not_preempt():
    requests = [
        TransferRequest("large", 0, 0.0, 8 * MiB),
        TransferRequest("small", 1, 1.0, MiB),
    ]

    result = FabricScheduler(
        policy="sjf",
    ).simulate(requests)

    assert completion_order(result) == [
        "large", "small"
    ]


def test_round_robin_arrival_during_service():
    requests = [
        TransferRequest("large", 0, 0.0, 8 * MiB),
        TransferRequest("small", 1, 1.0, MiB),
    ]

    result = FabricScheduler(
        policy="rr",
        quantum_bytes=MiB,
    ).simulate(requests)

    assert completion_order(result) == [
        "small", "large"
    ]


def test_round_robin_dispatch_overhead():
    fifo = FabricScheduler(
        policy="fifo",
    ).simulate(example_requests())

    rr = FabricScheduler(
        policy="rr",
        quantum_bytes=MiB,
    ).simulate(example_requests())

    assert rr["busy_ns"] > fifo["busy_ns"]

    assert (
        rr["busy_ns"] - fifo["busy_ns"]
        == pytest.approx(
            (rr["total_chunks"] - fifo["total_chunks"])
            * rr["chunk_overhead_ns"]
        )
    )


def test_duplicate_request_rejected():
    request = TransferRequest(
        "duplicate",
        0,
        0.0,
        MiB,
    )

    with pytest.raises(ValueError):
        FabricScheduler().simulate([
            request,
            request,
        ])


def test_empty_trace_rejected():
    with pytest.raises(ValueError):
        FabricScheduler().simulate([])


def test_invalid_scheduler_policy():
    with pytest.raises(ValueError):
        FabricScheduler(policy="invalid")


def test_invalid_quantum():
    with pytest.raises(ValueError):
        FabricScheduler(quantum_bytes=0)


# --------------------------------------------------
# Reproducible workloads
# --------------------------------------------------

def test_workload_reproducibility():
    first = generate_fabric_workload(
        seed=42,
        request_count=30,
    )

    second = generate_fabric_workload(
        seed=42,
        request_count=30,
    )

    assert first.requests == second.requests

    assert first.trace_sha256() == (
        second.trace_sha256()
    )


def test_workload_precision_matching():
    fp32 = generate_fabric_workload(
        precision="float32",
        request_count=30,
    )

    fp16 = generate_fabric_workload(
        precision="float16",
        request_count=30,
    )

    assert fp32.trace_sha256() == (
        fp16.trace_sha256()
    )

    assert fp32.total_payload_bytes == (
        2 * fp16.total_payload_bytes
    )

    for first, second in zip(
        fp32.requests,
        fp16.requests,
    ):
        assert first.arrival_ns == (
            second.arrival_ns
        )

        assert first.worker_id == (
            second.worker_id
        )

        assert first.payload_bytes == (
            2 * second.payload_bytes
        )


def test_workload_different_seeds():
    first = generate_fabric_workload(
        seed=42,
        request_count=30,
    )

    second = generate_fabric_workload(
        seed=43,
        request_count=30,
    )

    assert first.trace_sha256() != (
        second.trace_sha256()
    )


def test_workload_load_scaling():
    low = generate_fabric_workload(
        offered_load=0.5,
        request_count=30,
    )

    high = generate_fabric_workload(
        offered_load=1.0,
        request_count=30,
    )

    for first, second in zip(
        low.requests,
        high.requests,
    ):
        assert first.arrival_ns == (
            pytest.approx(
                2 * second.arrival_ns
            )
        )


def test_worker_identifier_bounds():
    workload = generate_fabric_workload(
        worker_count=4,
        request_count=50,
    )

    assert all(
        0 <= request.worker_id < 4
        for request in workload.requests
    )


# --------------------------------------------------
# Statistical evaluation
# --------------------------------------------------

def test_percentile_interpolation():
    assert percentile(
        [0, 10],
        0.95,
    ) == pytest.approx(9.5)


def test_descriptive_statistics():
    result = describe([1, 2, 3, 4, 5])

    assert result["count"] == 5
    assert result["mean"] == 3
    assert result["median"] == 3
    assert result["p95"] == pytest.approx(4.8)


def test_equal_worker_fairness():
    assert jain_fairness(
        [1, 1, 1, 1]
    ) == pytest.approx(1)


def test_unequal_worker_fairness():
    assert jain_fairness(
        [1, 0, 0, 0]
    ) == pytest.approx(0.25)


def test_zero_fairness_sample():
    assert jain_fairness(
        [0, 0]
    ) is None


def test_schedule_evaluation():
    result = FabricScheduler().simulate(
        example_requests()
    )

    metrics = evaluate_schedule(result)

    assert metrics["request_count"] == 3

    assert metrics["active_worker_count"] == 3

    assert (
        metrics["response_latency_ms"]["p99"]
        >= metrics["response_latency_ms"]["p50"]
    )

    assert (
        0 < metrics["worker_fairness_index"] <= 1
    )

    assert (
        metrics["normalized_slowdown"]["minimum"]
        >= 1 - 1e-9
    )


# --------------------------------------------------
# Experimental matrix and integration
# --------------------------------------------------

@pytest.mark.parametrize(
    "pilot,analytical,cxl,scheduling",
    [
        (True, 16, 2, 12),
        (False, 324, 90, 360),
    ],
)
def test_experimental_matrix(
    pilot,
    analytical,
    cxl,
    scheduling,
):
    matrices = [
        (
            build_analytical_matrix(pilot),
            analytical,
        ),
        (
            build_cxl_matrix(pilot),
            cxl,
        ),
        (
            build_schedule_matrix(pilot),
            scheduling,
        ),
    ]

    for matrix, expected in matrices:
        assert len(matrix) == expected

        assert len(set(matrix)) == expected


def test_end_to_end_pilot(tmp_path):
    summary = run_benchmark(
        tmp_path,
        pilot=True,
    )

    assert summary["completed_runs"] == 12
    assert summary["failed_runs"] == 0
    assert summary["total_requests"] == 600
    assert summary["matched_trace_groups"] == 2

    assert (
        summary["combined_experimental_runs"]
        == 30
    )

    for filename in (
        "configuration.json",
        "environment.json",
        "analytical_records.json",
        "cxl_records.json",
        "schedule_records.json",
        "summary.json",
    ):
        assert (tmp_path / filename).is_file()
