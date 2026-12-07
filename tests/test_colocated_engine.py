"""Regression tests for the E06 colocated baseline."""

from dataclasses import replace

import pytest

from disaggregated.request import (
    InferenceRequest,
    ModelSpec,
)

from disaggregated.compute_model import (
    ComputeTimingModel,
)

from disaggregated.colocated_engine import (
    ColocatedEngine,
)

from disaggregated.prefill_worker import (
    PrefillWorkerPool,
)

from disaggregated.decode_worker import (
    DecodeInput,
    DecodeWorkerPool,
)

from workloads.disaggregated_workload import (
    generate_disaggregated_workload,
)


def make_request(
    request_id="r0",
    arrival_ns=0.0,
    prompt_tokens=128,
    output_tokens=32,
):

    return InferenceRequest(
        request_id=request_id,
        arrival_ns=arrival_ns,
        prompt_tokens=prompt_tokens,
        output_tokens=output_tokens,
    )


def test_single_request():

    engine = ColocatedEngine(1)

    result = engine.process(
        make_request()
    )

    assert result.generated_tokens == 32
    assert result.decode_tokens == 31
    assert engine.validate()


def test_total_service_time():

    model = ComputeTimingModel()

    request = make_request()

    result = ColocatedEngine(
        1,
        timing_model=model,
    ).process(request)

    expected = (
        model.request_service_time_ns(
            request
        )
    )

    assert result.assignment.service_ns == (
        pytest.approx(expected)
    )


def test_prefill_first_token():

    model = ComputeTimingModel()

    result = ColocatedEngine(
        1,
        timing_model=model,
    ).process(make_request())

    assert result.ttft_ns == pytest.approx(
        model.prefill_time_ns(128)
    )


def test_no_communication():

    result = ColocatedEngine(1).process(
        make_request()
    )

    assert result.handoff_latency_ns == 0
    assert result.transfer_payload_bytes == 0
    assert result.decode_queueing_ns == 0


def test_single_worker_queueing():

    engine = ColocatedEngine(1)

    first = engine.process(
        make_request("r0")
    )

    second = engine.process(
        make_request("r1")
    )

    assert second.assignment.start_ns == (
        first.completion_ns
    )

    assert second.prefill_queueing_ns > 0

    assert second.ttft_ns == pytest.approx(
        second.prefill_queueing_ns
        + second.prefill_service_ns
    )


def test_parallel_workers():

    engine = ColocatedEngine(2)

    first = engine.process(
        make_request("r0")
    )

    second = engine.process(
        make_request("r1")
    )

    assert first.assignment.worker_id == 0
    assert second.assignment.worker_id == 1

    assert first.assignment.start_ns == 0
    assert second.assignment.start_ns == 0


def test_earliest_available_worker():

    engine = ColocatedEngine(2)

    engine.process(
        make_request(
            "r0",
            output_tokens=128,
        )
    )

    short = engine.process(
        make_request(
            "r1",
            output_tokens=16,
        )
    )

    third = engine.process(
        make_request(
            "r2",
            arrival_ns=100,
        )
    )

    assert third.assignment.worker_id == 1

    assert third.assignment.start_ns == (
        short.completion_ns
    )


def test_single_output_token():

    result = ColocatedEngine(1).process(
        make_request(output_tokens=1)
    )

    assert result.generated_tokens == 1
    assert result.decode_tokens == 0
    assert result.decode_service_ns == 0
    assert result.tpot_ns is None
    assert result.cache_growth_bytes == 0

    assert result.completion_ns == (
        result.first_token_ns
    )

    assert result.e2e_latency_ns == (
        result.ttft_ns
    )


def test_token_timestamps():

    result = ColocatedEngine(1).process(
        make_request()
    )

    timestamps = result.token_completion_ns

    assert len(timestamps) == 32

    assert timestamps == tuple(
        sorted(timestamps)
    )

    assert timestamps[0] == (
        result.first_token_ns
    )

    assert timestamps[-1] == (
        result.completion_ns
    )


def test_context_dependent_decode():

    model = ComputeTimingModel()

    result = ColocatedEngine(
        1,
        timing_model=model,
    ).process(
        make_request(output_tokens=5)
    )

    for step, interval in enumerate(
        result.inter_token_latencies_ns,
        start=1,
    ):

        assert interval == pytest.approx(
            model.decode_token_time_ns(
                128 + step
            )
        )


def test_tpot():

    result = ColocatedEngine(1).process(
        make_request(output_tokens=32)
    )

    assert result.tpot_ns == pytest.approx(
        result.decode_service_ns / 31
    )


def test_inter_token_conservation():

    result = ColocatedEngine(1).process(
        make_request()
    )

    intervals = (
        result.inter_token_latencies_ns
    )

    assert len(intervals) == 31

    assert sum(intervals) == pytest.approx(
        result.decode_service_ns
    )


def test_e2e_decomposition():

    engine = ColocatedEngine(1)

    engine.process(
        make_request("r0")
    )

    result = engine.process(
        make_request("r1")
    )

    assert result.e2e_latency_ns == (
        pytest.approx(
            result.prefill_queueing_ns
            + result.prefill_service_ns
            + result.decode_service_ns
        )
    )


def test_cache_accounting():

    model = ModelSpec()

    result = ColocatedEngine(1).process(
        make_request()
    )

    assert result.initial_kv_bytes == (
        model.kv_bytes(128)
    )

    assert result.final_kv_bytes == (
        model.kv_bytes(159)
    )

    assert result.cache_growth_bytes == (
        31 * 24576
    )


def test_precision_scaling():

    request = make_request()

    fp32 = ColocatedEngine(
        1,
        precision="float32",
    ).process(request)

    fp16 = ColocatedEngine(
        1,
        precision="float16",
    ).process(request)

    assert fp32.initial_kv_bytes == (
        2 * fp16.initial_kv_bytes
    )

    assert fp32.final_kv_bytes == (
        2 * fp16.final_kv_bytes
    )

    assert fp32.cache_growth_bytes == (
        2 * fp16.cache_growth_bytes
    )

    assert fp32.e2e_latency_ns == (
        fp16.e2e_latency_ns
    )


def test_custom_model():

    model = ModelSpec(
        num_layers=12,
        num_kv_heads=4,
        head_dim=64,
    )

    result = ColocatedEngine(
        1,
        model_spec=model,
    ).process(make_request())

    assert result.initial_kv_bytes == (
        model.kv_bytes(128)
    )


def test_fifo_ordering():

    requests = [
        make_request("r2", arrival_ns=20),
        make_request("r0", arrival_ns=0),
        make_request("r1", arrival_ns=10),
    ]

    results = ColocatedEngine(
        2
    ).process_all(requests)

    assert [
        result.request.request_id
        for result in results
    ] == ["r0", "r1", "r2"]


def test_deterministic_tie_breaking():

    requests = [
        make_request("r2"),
        make_request("r0"),
        make_request("r1"),
    ]

    results = ColocatedEngine(
        2
    ).process_all(requests)

    assert [
        result.request.request_id
        for result in results
    ] == ["r0", "r1", "r2"]

    assert results[0].assignment.worker_id == 0
    assert results[1].assignment.worker_id == 1


def test_duplicate_request():

    engine = ColocatedEngine(1)

    request = make_request()

    engine.process(request)

    with pytest.raises(ValueError):

        engine.process(request)


def test_invalid_request():

    with pytest.raises(ValueError):

        ColocatedEngine(1).process(None)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"worker_count": 0},
        {"worker_count": -1},
        {"worker_count": True},
        {
            "worker_count": 1,
            "precision": "invalid",
        },
        {
            "worker_count": 1,
            "timing_model": "invalid",
        },
        {
            "worker_count": 1,
            "model_spec": "invalid",
        },
    ],
)
def test_invalid_configuration(kwargs):

    with pytest.raises(ValueError):

        ColocatedEngine(**kwargs)


@pytest.mark.parametrize(
    "distribution",
    ["uniform", "mixed", "bursty"],
)
@pytest.mark.parametrize(
    "precision",
    ["float32", "float16"],
)
def test_workload_conservation(
    distribution,
    precision,
):

    workload = generate_disaggregated_workload(
        worker_count=4,
        request_count=100,
        distribution=distribution,
        reference_service_ms=5000,
        seed=42,
    )

    engine = ColocatedEngine(
        4,
        precision=precision,
    )

    results = engine.process_all(
        workload.requests
    )

    assert len(results) == 100

    assert sum(
        result.generated_tokens
        for result in results
    ) == workload.total_output_tokens

    assert {
        result.request.request_id
        for result in results
    } == {
        request.request_id
        for request in workload.requests
    }

    assert engine.validate()


def test_determinism():

    workload = generate_disaggregated_workload(
        request_count=50,
        reference_service_ms=5000,
        seed=42,
    )

    first = ColocatedEngine(
        4
    ).process_all(workload.requests)

    second = ColocatedEngine(
        4
    ).process_all(workload.requests)

    assert first == second


def test_single_request_architecture_parity():

    request = make_request()

    model = ComputeTimingModel()

    colocated = ColocatedEngine(
        2,
        timing_model=model,
    ).process(request)

    prefill = PrefillWorkerPool(
        1,
        timing_model=model,
    ).process(request)

    decoded = DecodeWorkerPool(
        1,
        timing_model=model,
    ).process(
        DecodeInput(
            prefill=prefill,
            cache_ready_ns=(
                prefill.first_token_ns
            ),
        )
    )

    # Zero-cost handoff is a test fixture.
    # With no queueing or communication,
    # both architectures must agree.

    assert colocated.ttft_ns == (
        pytest.approx(decoded.ttft_ns)
    )

    assert colocated.tpot_ns == (
        pytest.approx(decoded.tpot_ns)
    )

    assert colocated.e2e_latency_ns == (
        pytest.approx(decoded.e2e_latency_ns)
    )

    assert colocated.final_kv_bytes == (
        decoded.final_kv_bytes
    )

    assert colocated.token_completion_ns == (
        pytest.approx(
            decoded.token_completion_ns
        )
    )


def test_summary_conservation():

    workload = generate_disaggregated_workload(
        request_count=50,
        reference_service_ms=5000,
    )

    engine = ColocatedEngine(4)

    engine.process_all(
        workload.requests
    )

    summary = engine.summary()

    assert summary["completed_requests"] == 50

    assert summary[
        "total_compute_workers"
    ] == 4

    assert summary[
        "total_prompt_tokens"
    ] == workload.total_prompt_tokens

    assert summary[
        "total_output_tokens"
    ] == workload.total_output_tokens

    assert summary[
        "total_transfer_payload_bytes"
    ] == 0

    assert summary[
        "total_busy_ns"
    ] == pytest.approx(
        summary["total_prefill_service_ns"]
        + summary["total_decode_service_ns"]
    )


def test_worker_utilization():

    engine = ColocatedEngine(1)

    engine.process(
        make_request()
    )

    summary = engine.summary()

    assert summary[
        "utilization_percent"
    ] == pytest.approx(100.0)


def test_common_observation_window():

    engine = ColocatedEngine(1)

    result = engine.process(
        make_request()
    )

    summary = engine.summary(
        observation_end_ns=(
            result.completion_ns * 2
        )
    )

    assert summary[
        "utilization_percent"
    ] == pytest.approx(50.0)


def test_request_throughput():

    engine = ColocatedEngine(1)

    result = engine.process(
        make_request()
    )

    summary = engine.summary()

    expected = (
        1e9 / result.completion_ns
    )

    assert summary[
        "request_throughput_rps"
    ] == pytest.approx(expected)


def test_output_token_throughput():

    engine = ColocatedEngine(1)

    result = engine.process(
        make_request(output_tokens=32)
    )

    summary = engine.summary()

    expected = (
        32 * 1e9 / result.completion_ns
    )

    assert summary[
        "output_token_throughput_tps"
    ] == pytest.approx(expected)


def test_empty_engine():

    engine = ColocatedEngine(4)

    assert engine.process_all([]) == ()

    summary = engine.summary()

    assert summary["completed_requests"] == 0
    assert summary["total_output_tokens"] == 0

    assert summary[
        "request_throughput_rps"
    ] == 0

    assert summary[
        "utilization_percent"
    ] == 0


def test_invalid_observation_window():

    engine = ColocatedEngine(1)

    result = engine.process(
        make_request()
    )

    with pytest.raises(ValueError):

        engine.summary(
            observation_end_ns=(
                result.completion_ns - 1
            )
        )


def test_corrupted_token_count():

    engine = ColocatedEngine(1)

    result = engine.process(
        make_request()
    )

    invalid = replace(
        result,
        token_completion_ns=(
            result.token_completion_ns[:-1]
        ),
    )

    with pytest.raises(ValueError):

        engine.validate_result(invalid)


def test_corrupted_cache_accounting():

    engine = ColocatedEngine(1)

    result = engine.process(
        make_request()
    )

    invalid = replace(
        result,
        final_kv_bytes=0,
    )

    with pytest.raises(ValueError):

        engine.validate_result(invalid)


def test_corrupted_compute_service():

    engine = ColocatedEngine(1)

    result = engine.process(
        make_request()
    )

    invalid = replace(
        result,
        decode_service_ns=(
            result.decode_service_ns + 1000
        ),
    )

    with pytest.raises(ValueError):

        engine.validate_result(invalid)


def test_corrupted_token_timing():

    engine = ColocatedEngine(1)

    result = engine.process(
        make_request()
    )

    timestamps = list(
        result.token_completion_ns
    )

    timestamps[1] += 1000

    invalid = replace(
        result,
        token_completion_ns=tuple(
            timestamps
        ),
    )

    with pytest.raises(ValueError):

        engine.validate_result(invalid)


def test_snapshot():

    result = ColocatedEngine(1).process(
        make_request()
    )

    snapshot = result.snapshot()

    assert snapshot["experiment_id"] == "E06"

    assert snapshot[
        "measurement_type"
    ] == "simulated"

    assert snapshot[
        "architecture"
    ] == "colocated"

    assert snapshot[
        "generated_tokens"
    ] == 32

    assert snapshot[
        "transfer_payload_bytes"
    ] == 0
