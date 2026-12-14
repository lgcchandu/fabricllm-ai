"""Regression tests for adaptive fabric scheduling."""

import math

import pytest

from fabric.resource_model import (
    FabricSpec,
    ResourcePool,
    path_operations,
)

from fabric.workload_model import (
    FabricRequest,
    generate_workload,
    trace_sha256,
)

from fabric.scheduling_policy import (
    BaselineScheduler,
    PathEstimate,
)

from fabric.adaptive_scheduler import (
    AdaptiveScheduler,
    SchedulerWeights,
    ablation_weights,
)

from fabric.fabric_simulator import (
    FabricSimulator,
    percentile,
)

from experiments.run_e10 import (
    read_json,
    write_json,
    expected_counts,
    execute,
    compare_summaries,
)

from experiments.analyze_e10 import (
    analyze,
    describe,
)

from experiments.verify_e10 import verify


POLICIES = (
    "static_host",
    "static_offload",
    "round_robin",
    "least_loaded",
    "earliest_completion",
    "adaptive",
)


@pytest.fixture
def requests():

    return generate_workload(
        request_count=20,
        seed=42,
    )


@pytest.fixture
def request_example():

    return FabricRequest(
        request_id="R1",
        arrival_us=0.0,
        payload_bytes=4096,
        precision="float32",
        priority=2,
        deadline_us=1000.0,
        tenant_id="T0",
    )


@pytest.mark.parametrize(
    "capacity",
    [0, -1, 1.5, True],
)
def test_invalid_resource_capacity(capacity):

    with pytest.raises(ValueError):

        ResourcePool("test", capacity)


def test_resource_serialization():

    pool = ResourcePool("test", 1)

    first = pool.reserve(0, 10)

    second = pool.reserve(2, 5)

    assert first.start_us == 0

    assert first.end_us == 10

    assert second.start_us == 10

    assert second.end_us == 15

    assert second.waiting_us == 8


def test_resource_parallelism():

    pool = ResourcePool("test", 2)

    first = pool.reserve(0, 10)

    second = pool.reserve(0, 10)

    assert first.server != second.server

    assert first.start_us == second.start_us


def test_resource_clone():

    pool = ResourcePool("test", 1)

    pool.reserve(0, 10)

    clone = pool.clone()

    clone.reserve(10, 20)

    assert pool.available_us == [10]

    assert clone.available_us == [30]


def test_resource_backlog():

    pool = ResourcePool("test", 2)

    pool.reserve(0, 10)

    assert pool.backlog_us(0) == 5

    assert pool.backlog_us(10) == 0


def test_resource_pressure():

    pool = ResourcePool("test", 2)

    pool.reserve(0, 10)

    assert pool.pressure(0) == 0.5

    assert pool.pressure(10) == 0


def test_resource_utilization():

    pool = ResourcePool("test", 2)

    pool.reserve(0, 10)

    assert pool.utilization(10) == 0.5


@pytest.mark.parametrize(
    "ready,service",
    [
        (-1, 10),
        (0, -1),
        (math.inf, 1),
        (0, math.nan),
    ],
)
def test_invalid_reservations(
    ready,
    service,
):

    pool = ResourcePool("test", 1)

    with pytest.raises(ValueError):

        pool.reserve(
            ready,
            service,
        )


@pytest.mark.parametrize(
    "condition,now,expected",
    [
        ("stable", 0, 200),
        ("stable", 30000, 200),
        ("degraded", 0, 50),
        ("recovering", 10000, 200),
        ("recovering", 20000, 50),
        ("recovering", 39999, 50),
        ("recovering", 40000, 200),
    ],
)
def test_dynamic_bandwidth(
    condition,
    now,
    expected,
):

    spec = FabricSpec(
        condition=condition
    )

    assert spec.dma_a_bandwidth(
        now
    ) == expected


@pytest.mark.parametrize(
    "kwargs",
    [
        {"host_cores": 0},
        {"dma_a_gbps": 0},
        {"network_gbps": -1},
        {"condition": "unknown"},
        {"degradation_factor": 0},
        {"degradation_factor": 2},
        {"recovery_start_us": 1},
        {"ipu_a_processing_us_per_kib": -1},
    ],
)
def test_invalid_fabric_spec(kwargs):

    with pytest.raises(ValueError):

        FabricSpec(**kwargs)


@pytest.mark.parametrize(
    "path,expected",
    [
        (
            "host",
            ["host", "network"],
        ),
        (
            "offload_a",
            [
                "host",
                "dma_a",
                "ipu_a",
                "network",
                "host",
            ],
        ),
        (
            "offload_b",
            [
                "host",
                "dma_b",
                "ipu_b",
                "network",
                "host",
            ],
        ),
    ],
)
def test_path_operations(
    path,
    expected,
):

    operations = path_operations(
        path,
        1048576,
        FabricSpec(),
        0,
    )

    assert [
        name
        for name, _ in operations
    ] == expected

    assert all(
        service > 0
        for _, service in operations
    )


def test_dma_degradation_increases_service():

    stable = dict(
        path_operations(
            "offload_a",
            1048576,
            FabricSpec(
                condition="stable"
            ),
            0,
        )
    )

    degraded = dict(
        path_operations(
            "offload_a",
            1048576,
            FabricSpec(
                condition="degraded"
            ),
            0,
        )
    )

    assert (
        degraded["dma_a"]
        > stable["dma_a"]
    )


@pytest.mark.parametrize(
    "distribution",
    [
        "uniform",
        "mixed",
        "bursty",
        "phase_changing",
    ],
)
def test_deterministic_workload(distribution):

    first = generate_workload(
        distribution=distribution,
        seed=42,
    )

    second = generate_workload(
        distribution=distribution,
        seed=42,
    )

    assert first == second

    assert (
        trace_sha256(first)
        == trace_sha256(second)
    )


def test_precision_matched_arrivals():

    first = generate_workload(
        precision="float32"
    )

    second = generate_workload(
        precision="float16"
    )

    for a, b in zip(first, second):

        assert a.arrival_us == b.arrival_us

        assert (
            a.payload_bytes
            == 2 * b.payload_bytes
        )

        assert a.priority == b.priority

        assert a.deadline_us == b.deadline_us


def test_workload_order(requests):

    arrivals = [
        request.arrival_us
        for request in requests
    ]

    assert arrivals == sorted(arrivals)


def test_unique_request_ids(requests):

    assert len({
        request.request_id
        for request in requests
    }) == len(requests)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"request_count": 0},
        {"offered_load": 0},
        {"distribution": "unknown"},
        {"precision": "int8"},
        {"reference_cores": 0},
        {"burst_size": 0},
    ],
)
def test_invalid_workload(kwargs):

    with pytest.raises(ValueError):

        generate_workload(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"latency": -1},
        {"pressure": math.inf},
        {"deadline": math.nan},
        {
            "latency": 0,
            "backlog": 0,
            "pressure": 0,
            "deadline": 0,
        },
    ],
)
def test_invalid_weights(kwargs):

    with pytest.raises(ValueError):

        SchedulerWeights(**kwargs)


def test_earliest_completion(request_example):

    estimates = [
        PathEstimate(
            "host", 100, 10, 0.5, 20, 0
        ),
        PathEstimate(
            "offload_a", 50, 20, 0.5, 5, 0
        ),
    ]

    scheduler = BaselineScheduler(
        "earliest_completion"
    )

    assert scheduler.select(
        request_example,
        estimates,
    ) == "offload_a"


def test_latency_only_equivalence(
    request_example,
):

    estimates = [
        PathEstimate(
            "host", 100, 10, 0.5, 20, 0
        ),
        PathEstimate(
            "offload_a", 50, 20, 0.9, 5, 0
        ),
        PathEstimate(
            "offload_b", 70, 0, 0.1, 5, 0
        ),
    ]

    adaptive = AdaptiveScheduler(
        ablation_weights()["latency_only"]
    )

    earliest = BaselineScheduler(
        "earliest_completion"
    )

    assert adaptive.select(
        request_example,
        estimates,
    ) == earliest.select(
        request_example,
        estimates,
    )


def test_adaptive_deadline_penalty(
    request_example,
):

    scheduler = AdaptiveScheduler()

    first = PathEstimate(
        "host", 100, 0, 0, 5, 0
    )

    second = PathEstimate(
        "offload_a", 100, 0, 0, 5, 1
    )

    assert scheduler.score(
        request_example,
        first,
    ) < scheduler.score(
        request_example,
        second,
    )


@pytest.mark.parametrize(
    "policy",
    POLICIES,
)
def test_all_policies(
    policy,
    requests,
):

    result = FabricSimulator(
        policy=policy
    ).run(requests)

    summary = result["summary"]

    assert summary["request_count"] == 20

    assert summary["throughput_rps"] > 0

    assert (
        0
        <= summary["deadline_attainment"]
        <= 1
    )

    assert sum(
        summary["path_counts"].values()
    ) == 20

    assert (
        result["trace_sha256"]
        == trace_sha256(requests)
    )


@pytest.mark.parametrize(
    "policy",
    POLICIES,
)
def test_resource_nonoverlap(
    policy,
    requests,
):

    result = FabricSimulator(
        policy=policy
    ).run(requests)

    histories = {}

    for row in result["results"]:

        for operation in row["operations"]:

            key = (
                operation["resource"],
                operation["server"],
            )

            histories.setdefault(
                key,
                [],
            ).append(
                (
                    operation["start_us"],
                    operation["end_us"],
                )
            )

    for intervals in histories.values():

        intervals.sort()

        for first, second in zip(
            intervals,
            intervals[1:],
        ):

            assert (
                first[1]
                <= second[0] + 1e-7
            )


@pytest.mark.parametrize(
    "policy",
    POLICIES,
)
def test_utilization_bounds(
    policy,
    requests,
):

    result = FabricSimulator(
        policy=policy
    ).run(requests)

    assert all(
        -1e-9 <= value <= 1 + 1e-9
        for value in result[
            "summary"
        ]["resource_utilization"].values()
    )


def test_static_host(requests):

    result = FabricSimulator(
        policy="static_host"
    ).run(requests)

    assert result[
        "summary"
    ]["offload_fraction"] == 0


def test_static_offload(requests):

    result = FabricSimulator(
        policy="static_offload"
    ).run(requests)

    assert result[
        "summary"
    ]["offload_fraction"] == 1


def test_round_robin(requests):

    result = FabricSimulator(
        policy="round_robin"
    ).run(requests)

    paths = [
        "host",
        "offload_a",
        "offload_b",
    ]

    assert [
        row["path"]
        for row in result["results"]
    ] == [
        paths[i % 3]
        for i in range(len(requests))
    ]


def test_single_use(requests):

    simulator = FabricSimulator()

    simulator.run(requests)

    with pytest.raises(RuntimeError):

        simulator.run(requests)


def test_empty_workload():

    with pytest.raises(ValueError):

        FabricSimulator().run([])


def test_duplicate_requests(requests):

    with pytest.raises(ValueError):

        FabricSimulator().run(
            [requests[0], requests[0]]
        )


def test_percentiles():

    assert percentile(
        [1, 2, 3, 4],
        0.5,
    ) == 2.5


def test_descriptive_statistics():

    result = describe(
        [10, -10, 0, None]
    )

    assert result["mean"] == 0

    assert result["positive"] == 1

    assert result["negative"] == 1

    assert result["ties"] == 1

    assert result["undefined"] == 1


def test_pilot_counts():

    config = read_json(
        "configs/e10_experiment.json"
    )

    counts = expected_counts(
        config,
        "pilot",
    )

    assert counts[
        "primary_configurations"
    ] == 16

    assert counts[
        "total_executions"
    ] == 100


def test_full_counts():

    config = read_json(
        "configs/e10_experiment.json"
    )

    counts = expected_counts(
        config,
        "full",
    )

    assert counts[
        "primary_configurations"
    ] == 23040

    assert counts[
        "ablation_configurations"
    ] == 320

    assert counts[
        "total_executions"
    ] == 139520


def test_matched_comparison(requests):

    first = FabricSimulator(
        policy="static_host"
    ).run(requests)

    comparison = compare_summaries(
        first["summary"],
        first["summary"],
    )

    assert all(
        value is None or value == 0
        for value in comparison.values()
    )


def test_complete_pilot_pipeline(tmp_path):

    directory = tmp_path / "pilot"

    execute(
        "configs/e10_experiment.json",
        "pilot",
        directory,
    )

    analyze(directory)

    result = verify(directory)

    assert result["passed"]

    assert result[
        "verified_executions"
    ] == 100

    assert result[
        "verified_requests"
    ] == 4000

    assert result[
        "verified_figure_files"
    ] == 18


def test_corrupted_trace_rejected(tmp_path):

    config = read_json(
        "configs/e10_experiment.json"
    )

    config["pilot"]["request_count"] = 4

    config["pilot"]["precisions"] = [
        "float32"
    ]

    config["pilot"]["offered_loads"] = [
        1.2
    ]

    config["pilot"]["distributions"] = [
        "bursty"
    ]

    config["pilot"]["conditions"] = [
        "recovering"
    ]

    config_path = tmp_path / "config.json"

    write_json(
        config_path,
        config,
    )

    directory = tmp_path / "corruption"

    execute(
        config_path,
        "pilot",
        directory,
    )

    analyze(directory)

    path = next(
        (directory / "traces").glob(
            "*.json.gz"
        )
    )

    trace = read_json(path)

    trace["requests"][0][
        "payload_bytes"
    ] += 1

    write_json(
        path,
        trace,
    )

    with pytest.raises(AssertionError):

        verify(directory)
