"""Regression tests for E09 infrastructure offloading."""

from dataclasses import replace
import math

import pytest

from offload.host_model import (
    HostSpec,
    model_host_execution,
    model_submission,
    model_completion,
    model_offloaded_host_service,
    estimate_host_capacity_rps,
)

from offload.dma_model import (
    DMASpec,
    model_dma_transfer,
    estimate_dma_capacity_rps,
)

from offload.ipu_model import (
    IPUSpec,
    model_ipu_execution,
    model_offload_execution,
    model_network_transfer_us,
)

from offload.offload_policy import (
    OffloadPolicy,
    PolicySpec,
    choose_execution,
)

from offload.offload_scheduler import (
    OffloadRequest,
    OffloadSimulator,
    percentile,
)

from experiments.run_e09 import (
    DEFAULT_CONFIG,
    read_json,
    canonical_hash,
    expected_counts,
    generate_workload,
    compare_results,
    kv_payload_bytes,
    execute,
)

from experiments.analyze_e09 import (
    analyze,
    describe,
)

from experiments.verify_e09 import (
    verify,
)


def make_requests(
    count=8,
    interval_us=0.0,
    payload_bytes=1_048_576,
):

    return [
        OffloadRequest(
            request_id=f"R{index:04d}",
            arrival_us=index * interval_us,
            payload_bytes=payload_bytes,
        )
        for index in range(count)
    ]


def simulate(
    policy,
    requests=None,
    host=None,
    dma=None,
    ipu=None,
    batch_size=8,
    timeout=25.0,
    network=100.0,
):

    if requests is None:
        requests = make_requests()

    return OffloadSimulator(
        host_spec=host,
        dma_spec=dma,
        ipu_spec=ipu,
        policy_spec=PolicySpec(
            policy=policy,
            batch_size=batch_size,
            batch_timeout_us=timeout,
        ),
        network_bandwidth_gbps=network,
    ).run(requests)


@pytest.mark.parametrize(
    "payload",
    [
        4096,
        65536,
        1048576,
        16777216,
        268435456,
    ],
)
def test_host_cost_formula(payload):

    cost = model_host_execution(payload)

    expected = (
        5.0
        + payload / 1024 * 0.1
        + payload * 2 * 8 / 400000
    )

    assert cost.cpu_service_us == (
        pytest.approx(expected)
    )

    assert cost.copied_bytes == payload * 2


@pytest.mark.parametrize(
    "batch_size",
    [1, 2, 4, 8, 16],
)
def test_submission_completion(batch_size):

    assert model_submission(batch_size) == (
        pytest.approx(
            3.0 + batch_size * 0.25
        )
    )

    assert model_completion(batch_size) == (
        pytest.approx(
            2.0 + batch_size * 0.25
        )
    )

    assert model_offloaded_host_service(
        batch_size
    ) == pytest.approx(
        5.0 + batch_size * 0.5
    )


@pytest.mark.parametrize(
    "payload",
    [
        1,
        4096,
        1048576,
        1048577,
        16777216,
    ],
)
def test_dma_formula(payload):

    cost = model_dma_transfer(payload)

    descriptors = math.ceil(
        payload / 1048576
    )

    expected = (
        2.0
        + payload * 8 / 170000
        + descriptors * 0.1
    )

    assert cost.descriptors == descriptors

    assert cost.total_us == (
        pytest.approx(expected)
    )


def test_dma_traversals():

    first = model_dma_transfer(
        1048576,
        DMASpec(traversals=1),
    )

    second = model_dma_transfer(
        1048576,
        DMASpec(traversals=2),
    )

    assert second.total_us == (
        pytest.approx(
            first.total_us * 2
        )
    )


def test_dma_bandwidth_sensitivity():

    slow = model_dma_transfer(
        1048576,
        DMASpec(bandwidth_gbps=50),
    )

    fast = model_dma_transfer(
        1048576,
        DMASpec(bandwidth_gbps=400),
    )

    assert fast.total_us < slow.total_us


def test_dma_engine_capacity():

    one = estimate_dma_capacity_rps(
        1048576,
        DMASpec(engines=1),
    )

    two = estimate_dma_capacity_rps(
        1048576,
        DMASpec(engines=2),
    )

    assert two == pytest.approx(one * 2)


def test_host_core_capacity():

    one = estimate_host_capacity_rps(
        1048576,
        HostSpec(cores=1),
    )

    four = estimate_host_capacity_rps(
        1048576,
        HostSpec(cores=4),
    )

    assert four == pytest.approx(one * 4)


@pytest.mark.parametrize(
    "payload",
    [4096, 65536, 1048576],
)
def test_ipu_cost_formula(payload):

    cost = model_ipu_execution(payload)

    assert cost.total_us == pytest.approx(
        2 + payload / 1024 * 0.015
    )


def test_offload_cost_formula():

    cost = model_offload_execution(
        1048576,
        batch_size=1,
    )

    expected = (
        5.5
        + model_dma_transfer(
            1048576
        ).total_us
        + model_ipu_execution(
            1048576
        ).total_us
        + 1.0
    )

    assert cost.amortized_service_us == (
        pytest.approx(expected)
    )


def test_batch_amortization():

    single = model_offload_execution(
        1048576,
        batch_size=1,
    )

    batch = model_offload_execution(
        1048576,
        batch_size=8,
    )

    assert (
        batch.host_service_us
        < single.host_service_us
    )

    assert (
        batch.amortized_service_us
        < single.amortized_service_us
    )


def test_network_transfer_formula():

    assert model_network_transfer_us(
        1048576,
        100,
    ) == pytest.approx(
        1048576 * 8 / 85000 + 1
    )


@pytest.mark.parametrize(
    "factory",
    [
        lambda: HostSpec(cores=0),
        lambda: HostSpec(cores=True),
        lambda: HostSpec(setup_us=-1),
        lambda: HostSpec(
            memory_bandwidth_gbps=0
        ),
        lambda: HostSpec(
            intermediate_copies=-1
        ),
        lambda: DMASpec(engines=0),
        lambda: DMASpec(
            bandwidth_gbps=-1
        ),
        lambda: DMASpec(efficiency=1.1),
        lambda: DMASpec(efficiency=0),
        lambda: DMASpec(descriptor_bytes=0),
        lambda: DMASpec(traversals=0),
        lambda: IPUSpec(engines=0),
        lambda: IPUSpec(setup_us=-1),
        lambda: IPUSpec(
            processing_us_per_kib=float("nan")
        ),
        lambda: PolicySpec(batch_size=0),
        lambda: PolicySpec(
            batch_timeout_us=-1
        ),
        lambda: PolicySpec(
            adaptive_margin_us=-1
        ),
        lambda: OffloadRequest(
            "", 0, 4096
        ),
        lambda: OffloadRequest(
            "R1", -1, 4096
        ),
        lambda: OffloadRequest(
            "R1", 0, 0
        ),
        lambda: OffloadRequest(
            "R1", 0, 4096, -1
        ),
        lambda: OffloadSimulator(
            network_bandwidth_gbps=0
        ),
        lambda: OffloadSimulator(
            network_efficiency=1.5
        ),
    ],
)
def test_invalid_configuration(factory):

    with pytest.raises(ValueError):
        factory()


@pytest.mark.parametrize(
    "policy,expected",
    [
        ("host_only", False),
        ("full_offload", True),
        ("batched_offload", True),
        ("adaptive_offload", True),
    ],
)
def test_policy_selection(
    policy,
    expected,
):

    decision = choose_execution(
        PolicySpec(policy=policy),
        100.0,
        50.0,
    )

    assert decision.offload is expected


def test_adaptive_host_selection():

    decision = choose_execution(
        PolicySpec(
            policy="adaptive_offload"
        ),
        50.0,
        100.0,
    )

    assert not decision.offload


def test_adaptive_tie_selects_host():

    decision = choose_execution(
        PolicySpec(
            policy="adaptive_offload"
        ),
        100.0,
        100.0,
    )

    assert not decision.offload


def test_adaptive_margin():

    decision = choose_execution(
        PolicySpec(
            policy="adaptive_offload",
            adaptive_margin_us=20,
        ),
        100.0,
        90.0,
    )

    assert not decision.offload


def test_single_host_request():

    result = simulate(
        "host_only",
        make_requests(count=1),
    )

    expected = (
        model_host_execution(
            1048576
        ).cpu_service_us
        + model_network_transfer_us(
            1048576,
            100,
        )
    )

    assert result["requests"][0][
        "response_us"
    ] == pytest.approx(expected)


def test_single_offloaded_request():

    result = simulate(
        "full_offload",
        make_requests(count=1),
    )

    expected = (
        model_offload_execution(
            1048576
        ).amortized_service_us
        + model_network_transfer_us(
            1048576,
            100,
        )
    )

    assert result["requests"][0][
        "response_us"
    ] == pytest.approx(expected)


@pytest.mark.parametrize(
    "policy",
    [
        "host_only",
        "full_offload",
        "batched_offload",
        "adaptive_offload",
    ],
)
def test_resource_service_conservation(policy):

    result = simulate(policy)

    summary = result["summary"]

    for resource in (
        "host",
        "dma",
        "ipu",
        "network",
    ):

        assert summary[
            f"{resource}_service_us"
        ] == pytest.approx(
            summary["resources"][
                resource
            ]["busy_us"]
        )


@pytest.mark.parametrize(
    "policy",
    [
        "host_only",
        "full_offload",
        "batched_offload",
        "adaptive_offload",
    ],
)
def test_resource_nonoverlap(policy):

    result = simulate(
        policy,
        make_requests(count=20),
    )

    for history in result[
        "resource_history"
    ].values():

        ends = {}

        for operation in history:

            server = operation["server_id"]

            assert operation[
                "start_us"
            ] + 1e-8 >= ends.get(
                server,
                0,
            )

            ends[server] = operation[
                "end_us"
            ]


@pytest.mark.parametrize(
    "policy",
    [
        "host_only",
        "full_offload",
        "batched_offload",
        "adaptive_offload",
    ],
)
def test_resource_utilization_bounds(policy):

    result = simulate(policy)

    for resource in result[
        "summary"
    ]["resources"].values():

        assert (
            0
            <= resource["utilization"]
            <= 1 + 1e-9
        )


def test_full_batch_formation():

    result = simulate(
        "batched_offload",
        make_requests(count=8),
        batch_size=8,
    )

    assert {
        row["batch_size"]
        for row in result["requests"]
    } == {8}

    assert len(
        {
            row["batch_id"]
            for row in result["requests"]
        }
    ) == 1


def test_batch_timeout():

    result = simulate(
        "batched_offload",
        make_requests(count=1),
        timeout=25.0,
    )

    row = result["requests"][0]

    assert row["batch_size"] == 1

    assert row["batch_wait_us"] == (
        pytest.approx(25.0)
    )


def test_partial_final_batch():

    result = simulate(
        "batched_offload",
        make_requests(count=10),
        batch_size=8,
    )

    sizes = [
        row["batch_size"]
        for row in result["requests"]
    ]

    assert sizes.count(8) == 8

    assert sizes.count(2) == 2


def test_batch_completion_barrier():

    result = simulate(
        "batched_offload",
        make_requests(count=8),
    )

    assert len(
        {
            row["completion_us"]
            for row in result["requests"]
        }
    ) == 1


def test_batch_host_accounting():

    result = simulate(
        "batched_offload",
        make_requests(count=8),
    )

    assert result["summary"][
        "host_service_us"
    ] == pytest.approx(
        model_offloaded_host_service(8)
    )


def test_zero_timeout():

    result = simulate(
        "batched_offload",
        make_requests(
            count=3,
            interval_us=10,
        ),
        timeout=0,
    )

    assert all(
        row["batch_wait_us"] == 0
        for row in result["requests"]
    )


def test_host_only_no_offload():

    result = simulate("host_only")

    assert result["summary"][
        "offloaded_count"
    ] == 0


def test_full_offload_all_requests():

    result = simulate("full_offload")

    assert result["summary"][
        "offload_fraction"
    ] == 1


def test_offload_zero_host_copies():

    result = simulate("full_offload")

    assert result["summary"][
        "host_copied_bytes"
    ] == 0


def test_dma_payload_conservation():

    result = simulate("full_offload")

    assert result["summary"][
        "dma_transferred_bytes"
    ] == result["summary"][
        "payload_bytes"
    ]


def test_host_parallelism_effect():

    requests = make_requests(
        count=16,
        payload_bytes=1048576,
    )

    single = simulate(
        "host_only",
        requests,
        host=HostSpec(cores=1),
        network=400,
    )

    multiple = simulate(
        "host_only",
        requests,
        host=HostSpec(cores=4),
        network=400,
    )

    assert multiple["summary"][
        "observation_us"
    ] < single["summary"][
        "observation_us"
    ]


def test_duplicate_request_rejected():

    requests = [
        OffloadRequest("R1", 0, 4096),
        OffloadRequest("R1", 1, 4096),
    ]

    with pytest.raises(ValueError):

        OffloadSimulator().run(requests)


def test_empty_workload_rejected():

    with pytest.raises(ValueError):

        OffloadSimulator().run([])


def test_single_use_simulator():

    simulator = OffloadSimulator()

    simulator.run(
        make_requests(count=1)
    )

    with pytest.raises(RuntimeError):

        simulator.run(
            make_requests(count=1)
        )


def test_deterministic_simulation():

    first = simulate(
        "adaptive_offload"
    )

    second = simulate(
        "adaptive_offload"
    )

    assert canonical_hash(first) == (
        canonical_hash(second)
    )


def test_percentile_interpolation():

    assert percentile(
        [1, 2, 3, 4],
        0.5,
    ) == pytest.approx(2.5)


def test_precision_payload():

    config = read_json(DEFAULT_CONFIG)

    assert kv_payload_bytes(
        1,
        "float32",
        config,
    ) == 24576

    assert kv_payload_bytes(
        1,
        "float16",
        config,
    ) == 12288


@pytest.mark.parametrize(
    "distribution",
    [
        "uniform",
        "mixed",
        "bursty",
    ],
)
def test_matched_precision_arrivals(
    distribution,
):

    config = read_json(DEFAULT_CONFIG)

    matrix = config["full"]["contention"]

    common = {
        "config": config,
        "contention": matrix,
        "host_spec": HostSpec(),
        "network_bandwidth": 100,
        "offered_load": 0.9,
        "distribution": distribution,
        "seed": 42,
    }

    fp32 = generate_workload(
        precision="float32",
        **common,
    )

    fp16 = generate_workload(
        precision="float16",
        **common,
    )

    for left, right in zip(
        fp32["requests"],
        fp16["requests"],
    ):

        assert left["arrival_us"] == (
            right["arrival_us"]
        )

        assert left["payload_bytes"] == (
            right["payload_bytes"] * 2
        )


def test_expected_pilot_counts():

    counts = expected_counts(
        read_json(DEFAULT_CONFIG),
        "pilot",
    )

    assert counts[
        "analytical_configurations"
    ] == 12

    assert counts[
        "baseline_executions"
    ] == 8

    assert counts[
        "candidate_executions"
    ] == 24

    assert counts[
        "matched_request_pairs"
    ] == 960

    assert counts[
        "total_executions"
    ] == 44


def test_expected_full_counts():

    counts = expected_counts(
        read_json(DEFAULT_CONFIG),
        "full",
    )

    assert counts[
        "analytical_configurations"
    ] == 96

    assert counts[
        "baseline_executions"
    ] == 5670

    assert counts[
        "candidate_executions"
    ] == 17010

    assert counts[
        "matched_request_pairs"
    ] == 3402000

    assert counts[
        "total_executions"
    ] == 22776


def test_matched_comparison():

    requests = make_requests()

    baseline = simulate(
        "host_only",
        requests,
    )

    candidate = simulate(
        "full_offload",
        requests,
    )

    comparison = compare_results(
        baseline,
        candidate,
    )

    assert comparison[
        "matched_request_count"
    ] == len(requests)

    assert comparison[
        "baseline_common_throughput_rps"
    ] == comparison[
        "candidate_common_throughput_rps"
    ]


def test_unmatched_comparison_rejected():

    baseline = simulate(
        "host_only",
        make_requests(count=2),
    )

    candidate = simulate(
        "full_offload",
        make_requests(count=3),
    )

    with pytest.raises(ValueError):

        compare_results(
            baseline,
            candidate,
        )


def test_descriptive_outcomes():

    stats = describe(
        [10, -5, 0, None]
    )

    assert stats["count"] == 3

    assert stats["positive_count"] == 1

    assert stats["negative_count"] == 1

    assert stats["tie_count"] == 1

    assert stats["undefined_count"] == 1


def test_complete_pilot_pipeline(tmp_path):

    output = tmp_path / "e09-pilot"

    summary = execute(
        DEFAULT_CONFIG,
        "pilot",
        output,
    )

    assert summary["counts"][
        "total_executions"
    ] == 44

    report = analyze(output)

    assert report["pooled"][
        "comparison_count"
    ] == 24

    verification = verify(output)

    assert verification["passed"]

    assert verification[
        "verified_counts"
    ]["matched_request_pairs"] == 960

    assert verification[
        "verified_figure_files"
    ] == 16

    assert (
        output / "artifact_manifest.json"
    ).is_file()


def test_verifier_detects_analytical_corruption(
    tmp_path,
):

    from experiments.verify_e09 import (
        verify_analytical,
    )

    config = read_json(DEFAULT_CONFIG)

    record = {
        "payload_bytes": 4096,
        "dma_bandwidth_gbps": 100,
        "batch_size": 1,
        **model_offload_execution(
            4096,
            dma_spec=DMASpec(
                bandwidth_gbps=100
            ),
        ).snapshot(),
    }

    record["dma_us"] += 100

    with pytest.raises(AssertionError):

        verify_analytical(
            [record],
            config,
            "pilot",
        )
