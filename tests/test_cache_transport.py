"""Regression tests for E06 KV-cache transport."""

from dataclasses import replace

import pytest

from interconnect.pcie_model import PCIeLinkSpec

from disaggregated.request import InferenceRequest

from disaggregated.compute_model import (
    ComputeTimingModel,
)

from disaggregated.prefill_worker import (
    PrefillWorkerPool,
)

from disaggregated.decode_worker import (
    DecodeWorkerPool,
)

from disaggregated.cache_transport import (
    CacheTransport,
    MIB,
)

from workloads.disaggregated_workload import (
    generate_disaggregated_workload,
)


def make_prefill(
    request_id="r0",
    arrival_ns=0.0,
    prompt_tokens=512,
    output_tokens=32,
    precision="float32",
):

    request = InferenceRequest(
        request_id=request_id,
        arrival_ns=arrival_ns,
        prompt_tokens=prompt_tokens,
        output_tokens=output_tokens,
    )

    return PrefillWorkerPool(
        1,
        precision=precision,
    ).process(request)


def test_single_transfer_payload():

    transport = CacheTransport()

    result = transport.transfer_all([
        make_prefill()
    ])[0]

    assert result.payload_bytes == 12 * MIB
    assert not result.bypassed
    assert transport.validate()


def test_single_transfer_analytical_service():

    link = PCIeLinkSpec(
        generation=5,
        lanes=16,
        payload_efficiency=0.85,
        fixed_latency_ns=250.0,
    )

    transport = CacheTransport(
        link=link,
        policy="fifo",
        chunk_overhead_ns=100.0,
    )

    result = transport.transfer_all([
        make_prefill()
    ])[0]

    expected_ns = (
        result.payload_bytes
        / link.effective_bandwidth_bytes_s
        * 1e9
        + 250.0
        + 100.0
    )

    assert result.service_ns == (
        pytest.approx(expected_ns)
    )

    # Timestamp subtraction can leave sub-nanosecond roundoff.
    assert result.queueing_ns == (
        pytest.approx(0.0, abs=1e-3)
    )

    assert result.transfer_start_ns == result.ready_ns


def test_transfer_after_prefill():

    prefill = make_prefill()

    result = CacheTransport().transfer_all([
        prefill
    ])[0]

    assert (
        result.transfer_start_ns
        >= prefill.first_token_ns
    )

    assert (
        result.transfer_finish_ns
        > result.transfer_start_ns
    )


def test_precision_payload_reduction():

    fp32 = CacheTransport().transfer_all([
        make_prefill(
            precision="float32"
        )
    ])[0]

    fp16 = CacheTransport().transfer_all([
        make_prefill(
            precision="float16"
        )
    ])[0]

    assert fp32.payload_bytes == (
        2 * fp16.payload_bytes
    )

    assert fp16.service_ns < fp32.service_ns


def test_precision_preserves_prefill_timing():

    fp32 = make_prefill(
        precision="float32"
    )

    fp16 = make_prefill(
        precision="float16"
    )

    assert (
        fp32.first_token_ns
        == fp16.first_token_ns
    )


def test_single_token_bypass():

    transport = CacheTransport()

    result = transport.transfer_all([
        make_prefill(output_tokens=1)
    ])[0]

    assert result.bypassed
    assert result.payload_bytes == 0
    assert result.service_ns == 0
    assert result.queueing_ns == 0
    assert result.chunks == 0
    assert result.handoff_latency_ns == 0

    assert (
        result.transfer_finish_ns
        == result.prefill.first_token_ns
    )

    assert transport.schedule is None


def test_mixed_bypass_and_active_transfers():

    transport = CacheTransport()

    results = transport.transfer_all([
        make_prefill(
            request_id="r0",
            output_tokens=1,
        ),
        make_prefill(
            request_id="r1",
            output_tokens=32,
        ),
    ])

    assert len(results) == 2

    summary = transport.summary()

    assert summary["completed_requests"] == 2
    assert summary["completed_transfers"] == 1
    assert summary["bypassed_requests"] == 1

    assert summary["total_payload_bytes"] == (
        12 * MIB
    )


def test_fifo_contention():

    transport = CacheTransport(
        policy="fifo"
    )

    results = transport.transfer_all([
        make_prefill(request_id="r0"),
        make_prefill(request_id="r1"),
    ])

    first, second = results

    assert second.queueing_ns > 0

    assert (
        second.transfer_start_ns
        >= first.transfer_finish_ns
    )

    assert transport.validate()


@pytest.mark.parametrize(
    "policy",
    ["fifo", "sjf", "rr"],
)
def test_policy_payload_conservation(policy):

    transport = CacheTransport(
        policy=policy,
        quantum_bytes=MIB,
    )

    prefills = [
        make_prefill(
            request_id="r0",
            prompt_tokens=128,
        ),
        make_prefill(
            request_id="r1",
            prompt_tokens=512,
        ),
        make_prefill(
            request_id="r2",
            prompt_tokens=256,
        ),
    ]

    results = transport.transfer_all(
        prefills
    )

    expected_bytes = sum(
        result.transfer_payload_bytes
        for result in prefills
    )

    assert sum(
        result.payload_bytes
        for result in results
    ) == expected_bytes

    assert transport.validate()


def test_round_robin_chunk_accounting():

    transport = CacheTransport(
        policy="rr",
        quantum_bytes=MIB,
    )

    result = transport.transfer_all([
        make_prefill(
            prompt_tokens=512
        )
    ])[0]

    assert result.payload_bytes == 12 * MIB
    assert result.chunks == 12


def test_handoff_latency_decomposition():

    results = CacheTransport(
        policy="rr",
        quantum_bytes=MIB,
    ).transfer_all([
        make_prefill(request_id="r0"),
        make_prefill(request_id="r1"),
    ])

    for result in results:

        assert result.handoff_latency_ns == (
            pytest.approx(
                result.service_ns
                + result.queueing_ns
            )
        )


def test_bandwidth_sensitivity():

    slow_link = PCIeLinkSpec(
        generation=3,
        lanes=4,
    )

    fast_link = PCIeLinkSpec(
        generation=5,
        lanes=16,
    )

    prefill = make_prefill()

    slow = CacheTransport(
        link=slow_link
    ).transfer_all([prefill])[0]

    fast = CacheTransport(
        link=fast_link
    ).transfer_all([prefill])[0]

    assert slow.service_ns > fast.service_ns


def test_source_bandwidth_bottleneck():

    prefill = make_prefill()

    baseline = CacheTransport().transfer_all([
        prefill
    ])[0]

    limited = CacheTransport(
        source_bandwidth_gib_s=5.0
    ).transfer_all([prefill])[0]

    assert limited.service_ns > (
        baseline.service_ns
    )


def test_destination_bandwidth_bottleneck():

    prefill = make_prefill()

    baseline = CacheTransport().transfer_all([
        prefill
    ])[0]

    limited = CacheTransport(
        destination_bandwidth_gib_s=5.0
    ).transfer_all([prefill])[0]

    assert limited.service_ns > (
        baseline.service_ns
    )


def test_decode_readiness():

    transport = CacheTransport()

    result = transport.transfer_all([
        make_prefill()
    ])[0]

    decode_input = (
        transport.decode_inputs()[0]
    )

    assert (
        decode_input.cache_ready_ns
        == result.transfer_finish_ns
    )

    assert (
        decode_input.handoff_latency_ns
        == result.handoff_latency_ns
    )


def test_decode_input_ordering():

    transport = CacheTransport(
        policy="sjf"
    )

    transport.transfer_all([
        make_prefill(
            request_id="r2",
            prompt_tokens=512,
        ),
        make_prefill(
            request_id="r0",
            prompt_tokens=32,
        ),
        make_prefill(
            request_id="r1",
            prompt_tokens=128,
        ),
    ])

    inputs = transport.decode_inputs()

    timestamps = [
        item.cache_ready_ns
        for item in inputs
    ]

    assert timestamps == sorted(timestamps)


def test_transport_determinism():

    prefills = [
        make_prefill(
            request_id=f"r{i}"
        )
        for i in range(5)
    ]

    first = CacheTransport(
        policy="rr"
    ).transfer_all(prefills)

    second = CacheTransport(
        policy="rr"
    ).transfer_all(prefills)

    assert first == second


def test_transport_summary():

    transport = CacheTransport()

    transport.transfer_all([
        make_prefill(request_id="r0"),
        make_prefill(request_id="r1"),
    ])

    summary = transport.summary()

    assert summary["completed_requests"] == 2
    assert summary["completed_transfers"] == 2
    assert summary["bypassed_requests"] == 0

    assert summary["total_payload_bytes"] == (
        24 * MIB
    )

    assert (
        0 <= summary[
            "fabric_utilization_percent"
        ] <= 100
    )


def test_common_observation_window():

    transport = CacheTransport()

    result = transport.transfer_all([
        make_prefill()
    ])[0]

    short = transport.summary()

    extended = transport.summary(
        observation_end_ns=(
            result.transfer_finish_ns * 2
        )
    )

    assert extended[
        "fabric_utilization_percent"
    ] == pytest.approx(
        short[
            "fabric_utilization_percent"
        ] / 2
    )


def test_invalid_observation_window():

    transport = CacheTransport()

    result = transport.transfer_all([
        make_prefill()
    ])[0]

    with pytest.raises(ValueError):

        transport.summary(
            observation_end_ns=(
                result.transfer_finish_ns - 1
            )
        )


def test_empty_transport():

    transport = CacheTransport()

    assert transport.transfer_all([]) == ()

    summary = transport.summary()

    assert summary["completed_transfers"] == 0
    assert summary["total_payload_bytes"] == 0

    assert summary[
        "fabric_utilization_percent"
    ] == 0


def test_duplicate_prefill_request():

    prefill = make_prefill()

    with pytest.raises(ValueError):

        CacheTransport().transfer_all([
            prefill,
            prefill,
        ])


def test_invalid_prefill_object():

    with pytest.raises(ValueError):

        CacheTransport().transfer_all([
            None
        ])


def test_transport_single_execution():

    transport = CacheTransport()

    transport.transfer_all([
        make_prefill()
    ])

    with pytest.raises(RuntimeError):

        transport.transfer_all([
            make_prefill()
        ])


def test_transport_requires_execution():

    transport = CacheTransport()

    with pytest.raises(RuntimeError):

        transport.summary()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"policy": "invalid"},
        {"quantum_bytes": 0},
        {"chunk_overhead_ns": -1},
        {"chunk_overhead_ns": float("nan")},
        {"link": "invalid"},
    ],
)
def test_invalid_configuration(kwargs):

    with pytest.raises(ValueError):

        CacheTransport(**kwargs)


def test_corrupted_payload_detection():

    transport = CacheTransport()

    result = transport.transfer_all([
        make_prefill()
    ])[0]

    invalid = replace(
        result,
        payload_bytes=1,
    )

    with pytest.raises(ValueError):

        transport.validate_result(
            invalid
        )


def test_corrupted_latency_detection():

    transport = CacheTransport()

    result = transport.transfer_all([
        make_prefill()
    ])[0]

    invalid = replace(
        result,
        queueing_ns=(
            result.queueing_ns + 1000
        ),
    )

    with pytest.raises(ValueError):

        transport.validate_result(
            invalid
        )


def test_corrupted_chunk_detection():

    transport = CacheTransport()

    result = transport.transfer_all([
        make_prefill()
    ])[0]

    invalid = replace(
        result,
        chunks=0,
    )

    with pytest.raises(ValueError):

        transport.validate_result(
            invalid
        )


@pytest.mark.parametrize(
    "precision",
    ["float32", "float16"],
)
@pytest.mark.parametrize(
    "policy",
    ["fifo", "sjf", "rr"],
)
def test_complete_pipeline(
    precision,
    policy,
):

    workload = generate_disaggregated_workload(
        worker_count=4,
        offered_load=0.9,
        request_count=50,
        reference_service_ms=5000,
        seed=42,
    )

    timing_model = ComputeTimingModel()

    prefill_pool = PrefillWorkerPool(
        2,
        timing_model=timing_model,
        precision=precision,
    )

    prefills = prefill_pool.process_all(
        workload.requests
    )

    transport = CacheTransport(
        policy=policy
    )

    transfers = transport.transfer_all(
        prefills
    )

    decode_pool = DecodeWorkerPool(
        2,
        timing_model=timing_model,
        precision=precision,
    )

    decoded = decode_pool.process_all(
        transport.decode_inputs()
    )

    assert len(prefills) == 50
    assert len(transfers) == 50
    assert len(decoded) == 50

    assert sum(
        result.generated_tokens
        for result in decoded
    ) == workload.total_output_tokens

    assert {
        result.request.request_id
        for result in decoded
    } == {
        request.request_id
        for request in workload.requests
    }

    by_id = {
        result.request_id: result
        for result in transfers
    }

    for result in decoded:

        transfer = by_id[
            result.request.request_id
        ]

        assert (
            result.assignment.start_ns
            >= transfer.transfer_finish_ns
        )

        assert result.e2e_latency_ns == (
            pytest.approx(
                result.ttft_ns
                + transfer.handoff_latency_ns
                + result.decode_queueing_ns
                + result.decode_service_ns
            )
        )

    assert transport.validate()
    assert decode_pool.validate()

    observation_end_ns = max(
        result.completion_ns
        for result in decoded
    )

    transport_summary = transport.summary(
        observation_end_ns=observation_end_ns
    )

    prefill_summary = prefill_pool.summary(
        observation_end_ns=observation_end_ns
    )

    decode_summary = decode_pool.summary(
        observation_end_ns=observation_end_ns
    )

    assert (
        transport_summary[
            "total_payload_bytes"
        ]
        == prefill_summary[
            "total_transfer_payload_bytes"
        ]
    )

    assert decode_summary[
        "total_output_tokens"
    ] == workload.total_output_tokens


def test_single_token_pipeline():

    prefill = make_prefill(
        output_tokens=1
    )

    transport = CacheTransport()

    transport.transfer_all([
        prefill
    ])

    decoded = DecodeWorkerPool(
        1
    ).process_all(
        transport.decode_inputs()
    )[0]

    assert decoded.generated_tokens == 1
    assert decoded.assignment is None

    assert (
        decoded.completion_ns
        == prefill.first_token_ns
    )

    assert transport.summary()[
        "total_payload_bytes"
    ] == 0
