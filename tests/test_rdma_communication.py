"""Analytical and regression tests for E08."""

import pytest

from interconnect.rdma_model import (
    RDMANetworkSpec,
    SUPPORTED_PROTOCOLS,
    model_transfer,
    compare_transfers,
    calculate_registration_cost,
    percentage_reduction,
)

from interconnect.roce_model import (
    PacketizationSpec,
    packetize_transfer,
    evaluate_packetized_transfer,
    compare_mtu_configurations,
)

from interconnect.network_scheduler import (
    NetworkTransferRequest,
    FIFONetworkScheduler,
    generate_network_workload,
    reference_network_service_us,
    compare_network_schedulers,
    distribution_statistics,
    percentile,
)

from interconnect.network_cache_migration import (
    KVCacheNetworkSpec,
    evaluate_cache_migration,
    compare_cache_precisions,
    build_cache_requests,
    compare_cache_protocols,
)

from experiments.run_e08 import (
    expected_counts,
    canonical_hash,
    read_json,
)

from experiments.analyze_e08 import (
    signed_statistics,
)

from experiments.verify_e08 import (
    verify_analytical,
    verify_simulation,
)


def test_effective_bandwidth():
    network = RDMANetworkSpec(
        bandwidth_gbps=100,
        link_efficiency=0.8,
    )

    assert (
        network
        .effective_bandwidth_bytes_per_second
        == 10_000_000_000
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"bandwidth_gbps": 0},
        {"link_efficiency": 1.1},
        {"memory_bandwidth_gbps": -1},
        {"propagation_latency_us": -1},
        {"page_size_bytes": 0},
        {"tcp_cpu_setup_us": float("nan")},
        {"bandwidth_gbps": True},
    ],
)
def test_invalid_network(kwargs):
    with pytest.raises(ValueError):
        RDMANetworkSpec(**kwargs)


@pytest.mark.parametrize(
    "protocol",
    SUPPORTED_PROTOCOLS,
)
def test_transfer_decomposition(protocol):
    result = model_transfer(
        protocol,
        1048576,
    )

    expected = (
        result.propagation_us
        + result.serialization_us
        + result.memory_copy_us
        + result.registration_us
        + result.total_cpu_service_us
    )

    assert (
        result.total_latency_us
        == pytest.approx(expected)
    )


def test_tcp_copy_bytes():
    result = model_transfer(
        "tcp",
        4096,
    )

    assert result.host_copy_count == 2
    assert result.host_copy_bytes == 8192


@pytest.mark.parametrize(
    "protocol",
    [
        "rdma_read",
        "rdma_write",
        "rdma_send",
    ],
)
def test_rdma_zero_intermediate_copy(protocol):
    result = model_transfer(
        protocol,
        4096,
    )

    assert result.host_copy_count == 0
    assert result.host_copy_bytes == 0


def test_one_sided_responder_cpu():
    result = model_transfer(
        "rdma_write",
        4096,
    )

    assert result.responder_cpu_us == 0


def test_two_sided_responder_cpu():
    result = model_transfer(
        "rdma_send",
        4096,
    )

    assert result.responder_cpu_us > 0


def test_read_extra_propagation():
    read = model_transfer(
        "rdma_read",
        4096,
    )

    write = model_transfer(
        "rdma_write",
        4096,
    )

    assert (
        read.total_latency_us
        - write.total_latency_us
        == pytest.approx(1.0)
    )


def test_registration_page_rounding():
    result = calculate_registration_cost(
        4097,
        RDMANetworkSpec(),
        "per_transfer",
    )

    assert result["registered_pages"] == 4

    assert (
        result["registration_us"]
        == pytest.approx(16.08)
    )


def test_cached_registration():
    result = calculate_registration_cost(
        4096,
        RDMANetworkSpec(),
        "cached",
    )

    assert result["registered_pages"] == 2
    assert result["registration_us"] == 0


def test_registration_can_hurt_small_messages():
    tcp = model_transfer(
        "tcp",
        1,
    )

    rdma = model_transfer(
        "rdma_write",
        1,
        registration_mode="per_transfer",
    )

    assert (
        rdma.total_latency_us
        > tcp.total_latency_us
    )


def test_invalid_wire_size():
    with pytest.raises(ValueError):
        model_transfer(
            "tcp",
            100,
            wire_bytes=99,
        )


def test_invalid_protocol():
    with pytest.raises(ValueError):
        model_transfer(
            "unknown",
            100,
        )


def test_invalid_registration_mode():
    with pytest.raises(ValueError):
        model_transfer(
            "tcp",
            100,
            registration_mode="unknown",
        )


def test_matched_payload_requirement():
    with pytest.raises(ValueError):
        compare_transfers(
            model_transfer("tcp", 100),
            model_transfer("rdma_write", 200),
        )


def test_percentage_reduction():
    assert percentage_reduction(
        100, 50
    ) == 50

    assert percentage_reduction(
        100, 150
    ) == -50

    assert percentage_reduction(
        0, 0
    ) is None


def test_minimum_ethernet_frame():
    result = packetize_transfer(
        "tcp",
        1,
    )

    assert result.data_packet_count == 1
    assert result.total_wire_bytes == 84


def test_tcp_exact_packet_boundary():
    result = packetize_transfer(
        "tcp",
        1460,
    )

    assert result.data_packet_count == 1
    assert result.total_wire_bytes == 1538


def test_tcp_packet_boundary_plus_one():
    result = packetize_transfer(
        "tcp",
        1461,
    )

    assert result.data_packet_count == 2
    assert result.total_wire_bytes == 1622


def test_rdma_write_packet_boundary():
    result = packetize_transfer(
        "rdma_write",
        1440,
    )

    assert result.data_packet_count == 1
    assert result.total_wire_bytes == 1538


def test_rdma_alignment_padding():
    result = packetize_transfer(
        "rdma_write",
        1441,
    )

    assert result.data_packet_count == 2
    assert result.padding_bytes == 3


def test_rdma_read_control_packet():
    result = packetize_transfer(
        "rdma_read",
        4096,
    )

    assert result.control_packet_count == 1
    assert result.control_wire_bytes == 98


@pytest.mark.parametrize(
    "protocol",
    SUPPORTED_PROTOCOLS,
)
def test_jumbo_frame_reduction(protocol):
    report = compare_mtu_configurations(
        protocol,
        1048576,
    )

    assert (
        report[
            "packet_count_reduction_percent"
        ] > 0
    )

    assert (
        report[
            "wire_byte_reduction_percent"
        ] > 0
    )


def test_invalid_mtu():
    with pytest.raises(ValueError):
        PacketizationSpec(
            mtu_bytes=40,
        )


@pytest.mark.parametrize(
    "protocol",
    SUPPORTED_PROTOCOLS,
)
@pytest.mark.parametrize(
    "registration",
    ["cached", "per_transfer"],
)
def test_independent_analytical_verifier(
    protocol,
    registration,
):
    record = evaluate_packetized_transfer(
        protocol,
        65537,
        registration_mode=registration,
    )

    verify_analytical(record)


def test_verifier_rejects_corrupt_latency():
    record = evaluate_packetized_transfer(
        "tcp",
        4096,
    )

    record["transfer"][
        "total_latency_us"
    ] += 1

    with pytest.raises(ValueError):
        verify_analytical(record)


@pytest.mark.parametrize(
    "precision,expected",
    [
        ("float32", 24576),
        ("float16", 12288),
    ],
)
def test_cache_bytes_per_token(
    precision,
    expected,
):
    model = KVCacheNetworkSpec()

    assert (
        model.bytes_per_token(precision)
        == expected
    )


def test_cache_batch_scaling():
    model = KVCacheNetworkSpec()

    assert (
        model.payload_bytes(
            128,
            "float16",
            batch_size=2,
        )
        == 128 * 12288 * 2
    )


def test_cache_precision_reduction():
    report = compare_cache_precisions(
        1024
    )

    assert (
        report["payload_reduction_percent"]
        == 50
    )

    assert (
        report["latency_reduction_percent"]
        > 0
    )


def test_cache_verification():
    record = evaluate_cache_migration(
        128,
        "float16",
    )

    verify_analytical(record)


def test_invalid_precision():
    with pytest.raises(ValueError):
        KVCacheNetworkSpec().bytes_per_token(
            "int4"
        )


def test_single_transfer_equivalence():
    scheduler = FIFONetworkScheduler(
        protocol="rdma_write"
    )

    result = scheduler.process_all([
        NetworkTransferRequest(
            "r1",
            0,
            4096,
        )
    ])[0]

    analytical = (
        evaluate_packetized_transfer(
            "rdma_write",
            4096,
        )
    )

    assert result.queueing_us == 0

    assert (
        result.response_latency_us
        == pytest.approx(
            analytical["transfer"][
                "total_latency_us"
            ]
        )
    )


def test_simultaneous_transfers_queue():
    scheduler = FIFONetworkScheduler(
        protocol="rdma_write"
    )

    results = scheduler.process_all([
        NetworkTransferRequest(
            "r1", 0, 4096
        ),
        NetworkTransferRequest(
            "r2", 0, 4096
        ),
    ])

    assert results[0].queueing_us == 0

    assert (
        results[1].queueing_us
        == pytest.approx(
            results[0].serialization_us
        )
    )


def test_spaced_transfers_no_queue():
    scheduler = FIFONetworkScheduler()

    results = scheduler.process_all([
        NetworkTransferRequest(
            "r1", 0, 4096
        ),
        NetworkTransferRequest(
            "r2", 1000, 4096
        ),
    ])

    assert all(
        result.queueing_us == 0
        for result in results
    )


def test_readiness_fifo():
    scheduler = FIFONetworkScheduler(
        protocol="tcp"
    )

    results = scheduler.process_all([
        NetworkTransferRequest(
            "large", 0, 1048576
        ),
        NetworkTransferRequest(
            "small", 1, 4096
        ),
    ])

    assert (
        results[0].request.request_id
        == "small"
    )


def test_duplicate_request_rejected():
    scheduler = FIFONetworkScheduler()

    request = NetworkTransferRequest(
        "r1", 0, 4096
    )

    with pytest.raises(ValueError):
        scheduler.process_all([
            request,
            request,
        ])


def test_empty_workload_rejected():
    with pytest.raises(ValueError):
        FIFONetworkScheduler().process_all(
            []
        )


def test_scheduler_cannot_reprocess():
    scheduler = FIFONetworkScheduler()

    requests = [
        NetworkTransferRequest(
            "r1", 0, 4096
        )
    ]

    scheduler.process_all(requests)

    with pytest.raises(RuntimeError):
        scheduler.process_all(requests)


def test_observation_window_validation():
    scheduler = FIFONetworkScheduler()

    scheduler.process_all([
        NetworkTransferRequest(
            "r1", 0, 4096
        )
    ])

    with pytest.raises(ValueError):
        scheduler.summary(0.1)


def test_network_utilization_bound():
    scheduler = FIFONetworkScheduler()

    scheduler.process_all(
        generate_network_workload(
            request_count=50
        )
    )

    summary = scheduler.summary()

    assert (
        0
        < summary[
            "network_utilization_percent"
        ]
        <= 100
    )


def test_independent_simulation_verifier():
    scheduler = FIFONetworkScheduler(
        protocol="rdma_read"
    )

    requests = generate_network_workload(
        request_count=20,
        seed=42,
    )

    scheduler.process_all(requests)

    verified = verify_simulation(
        [
            result.snapshot()
            for result in scheduler.results
        ],
        [
            request.snapshot()
            for request in requests
        ],
        scheduler.summary(),
    )

    assert len(verified) == 20


def test_seed_reproducibility():
    first = generate_network_workload(
        seed=42
    )

    second = generate_network_workload(
        seed=42
    )

    assert first == second


def test_different_seeds():
    assert (
        generate_network_workload(seed=42)
        != generate_network_workload(seed=43)
    )


def test_worker_labels_do_not_change_arrivals():
    first = generate_network_workload(
        worker_count=1,
        seed=42,
    )

    second = generate_network_workload(
        worker_count=8,
        seed=42,
    )

    assert [
        request.arrival_us
        for request in first
    ] == [
        request.arrival_us
        for request in second
    ]

    assert [
        request.payload_bytes
        for request in first
    ] == [
        request.payload_bytes
        for request in second
    ]


def test_bursty_arrivals_differ():
    uniform = generate_network_workload(
        distribution="uniform",
    )

    bursty = generate_network_workload(
        distribution="bursty",
    )

    assert [
        request.payload_bytes
        for request in uniform
    ] == [
        request.payload_bytes
        for request in bursty
    ]

    assert [
        request.arrival_us
        for request in uniform
    ] != [
        request.arrival_us
        for request in bursty
    ]


def test_reference_service():
    network = RDMANetworkSpec()

    packets = PacketizationSpec()

    expected = (
        evaluate_packetized_transfer(
            "tcp",
            4096,
            network,
            packets,
        )["transfer"]["serialization_us"]
    )

    assert (
        reference_network_service_us(
            [4096],
            network,
            packets,
        )
        == pytest.approx(expected)
    )


def test_matched_common_window():
    requests = generate_network_workload(
        request_count=20
    )

    baseline = FIFONetworkScheduler(
        protocol="tcp"
    )

    candidate = FIFONetworkScheduler(
        protocol="rdma_write"
    )

    baseline.process_all(requests)
    candidate.process_all(requests)

    report = compare_network_schedulers(
        baseline,
        candidate,
    )

    common = report[
        "common_observation_window"
    ]

    assert (
        common["baseline"][
            "payload_throughput_gbps"
        ]
        == pytest.approx(
            common["candidate"][
                "payload_throughput_gbps"
            ]
        )
    )

    assert report[
        "matched_request_count"
    ] == 20


def test_cache_request_builder():
    requests = build_cache_requests(
        [32, 128],
        [0, 100],
        precision="float16",
    )

    assert len(requests) == 2

    assert (
        requests[0].payload_bytes
        == 32 * 12288
    )


def test_cache_request_count_mismatch():
    with pytest.raises(ValueError):
        build_cache_requests(
            [32, 128],
            [0],
        )


def test_cache_protocol_comparison():
    requests = build_cache_requests(
        [32, 128],
        [0, 100],
    )

    report = compare_cache_protocols(
        requests
    )

    assert (
        report["matched_request_count"]
        == 2
    )


def test_percentile():
    assert percentile(
        [0, 10, 20, 30],
        95,
    ) == pytest.approx(28.5)


def test_empty_distribution():
    result = distribution_statistics([])

    assert result["count"] == 0
    assert result["mean"] is None


def test_signed_statistics():
    result = signed_statistics(
        [-20, 0, 10, 30, None]
    )

    assert result["mean"] == 5
    assert result["positive_count"] == 2
    assert result["negative_count"] == 1
    assert result["tie_count"] == 1
    assert result["undefined_count"] == 1


def test_canonical_hash_order():
    assert canonical_hash(
        {"a": 1, "b": 2}
    ) == canonical_hash(
        {"b": 2, "a": 1}
    )


def test_pilot_experiment_counts():
    config = read_json(
        "configs/e08_experiment.json"
    )

    result = expected_counts(
        config["pilot"]
    )

    assert result == {
        "analytical_configurations": 32,
        "cache_configurations": 32,
        "trace_count": 8,
        "baseline_executions": 8,
        "candidate_executions": 24,
        "matched_comparisons": 24,
        "matched_request_pairs": 960,
        "total_executions": 96,
    }


def test_full_experiment_counts():
    config = read_json(
        "configs/e08_experiment.json"
    )

    result = expected_counts(
        config["full"]
    )

    assert result == {
        "analytical_configurations": 480,
        "cache_configurations": 960,
        "trace_count": 1800,
        "baseline_executions": 1800,
        "candidate_executions": 10800,
        "matched_comparisons": 10800,
        "matched_request_pairs": 2160000,
        "total_executions": 14040,
    }
