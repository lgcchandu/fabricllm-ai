"""Regression tests for E06 autoregressive decode."""

from dataclasses import replace

import pytest

from disaggregated.request import (
    InferenceRequest,
    ModelSpec,
)

from disaggregated.compute_model import (
    ComputeTimingModel,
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


def make_prefill(
    request_id="r0",
    arrival_ns=0.0,
    prompt_tokens=128,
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


def make_decode_input(
    handoff_ns=0.0,
    **kwargs,
):

    prefill = make_prefill(**kwargs)

    return DecodeInput(
        prefill=prefill,
        cache_ready_ns=(
            prefill.first_token_ns + handoff_ns
        ),
    )


def test_decode_input_handoff():

    item = make_decode_input(
        handoff_ns=1000
    )

    assert item.handoff_latency_ns == 1000


def test_invalid_cache_ready_time():

    prefill = make_prefill()

    with pytest.raises(ValueError):
        DecodeInput(
            prefill,
            prefill.first_token_ns - 1,
        )


@pytest.mark.parametrize(
    "ready_ns",
    [-1, float("nan"), float("inf")],
)
def test_invalid_cache_timestamp(ready_ns):

    with pytest.raises(ValueError):
        DecodeInput(
            make_prefill(),
            ready_ns,
        )


def test_invalid_prefill_input():

    with pytest.raises(ValueError):
        DecodeInput(None, 0)


def test_decode_token_conservation():

    pool = DecodeWorkerPool(1)

    result = pool.process(
        make_decode_input(
            output_tokens=32
        )
    )

    assert result.generated_tokens == 32
    assert result.decode_tokens == 31

    assert len(
        result.token_completion_ns
    ) == 32

    assert pool.validate()


def test_decode_service_time():

    model = ComputeTimingModel()

    pool = DecodeWorkerPool(
        1,
        timing_model=model,
    )

    result = pool.process(
        make_decode_input(
            prompt_tokens=128,
            output_tokens=32,
        )
    )

    expected = model.decode_time_ns(
        128, 32
    )

    assert result.decode_service_ns == (
        pytest.approx(expected)
    )


def test_decode_starts_after_cache_arrival():

    item = make_decode_input(
        handoff_ns=10_000_000
    )

    result = DecodeWorkerPool(1).process(
        item
    )

    assert (
        result.assignment.start_ns
        == item.cache_ready_ns
    )


def test_token_timestamp_ordering():

    result = DecodeWorkerPool(1).process(
        make_decode_input()
    )

    timestamps = result.token_completion_ns

    assert timestamps == tuple(
        sorted(timestamps)
    )

    assert timestamps[0] == (
        result.first_token_ns
    )

    assert timestamps[-1] == (
        result.completion_ns
    )


def test_context_dependent_token_timing():

    model = ComputeTimingModel()

    result = DecodeWorkerPool(
        1,
        timing_model=model,
    ).process(
        make_decode_input(
            prompt_tokens=128,
            output_tokens=5,
        )
    )

    timestamps = result.token_completion_ns

    assert (
        timestamps[1]
        - result.assignment.start_ns
    ) == pytest.approx(
        model.decode_token_time_ns(129)
    )

    for index in range(2, 5):

        observed = (
            timestamps[index]
            - timestamps[index - 1]
        )

        expected = model.decode_token_time_ns(
            128 + index
        )

        assert observed == pytest.approx(
            expected
        )


def test_ttft_preserved():

    item = make_decode_input(
        handoff_ns=50_000_000
    )

    result = DecodeWorkerPool(1).process(
        item
    )

    assert result.ttft_ns == (
        item.prefill.ttft_ns
    )


def test_tpot_includes_handoff():

    item = make_decode_input(
        handoff_ns=100_000_000,
        output_tokens=5,
    )

    result = DecodeWorkerPool(1).process(
        item
    )

    expected = (
        item.handoff_latency_ns
        + result.decode_service_ns
    ) / 4

    assert result.tpot_ns == pytest.approx(
        expected
    )


def test_e2e_latency_decomposition():

    item = make_decode_input(
        handoff_ns=20_000_000
    )

    result = DecodeWorkerPool(1).process(
        item
    )

    expected = (
        result.ttft_ns
        + item.handoff_latency_ns
        + result.decode_queueing_ns
        + result.decode_service_ns
    )

    assert result.e2e_latency_ns == (
        pytest.approx(expected)
    )


def test_decode_queueing():

    pool = DecodeWorkerPool(1)

    first = pool.process(
        make_decode_input(
            request_id="r0"
        )
    )

    second = pool.process(
        make_decode_input(
            request_id="r1"
        )
    )

    assert second.assignment.start_ns == (
        first.completion_ns
    )

    assert second.decode_queueing_ns > 0

    assert pool.validate()


def test_parallel_decode_workers():

    pool = DecodeWorkerPool(2)

    first = pool.process(
        make_decode_input(
            request_id="r0"
        )
    )

    second = pool.process(
        make_decode_input(
            request_id="r1"
        )
    )

    assert first.assignment.worker_id == 0
    assert second.assignment.worker_id == 1

    assert (
        first.assignment.start_ns
        == second.assignment.start_ns
    )

    assert second.decode_queueing_ns == 0


def test_single_output_token_bypass():

    pool = DecodeWorkerPool(1)

    result = pool.process(
        make_decode_input(
            output_tokens=1
        )
    )

    assert result.assignment is None
    assert result.generated_tokens == 1
    assert result.decode_tokens == 0
    assert result.decode_service_ns == 0
    assert result.decode_queueing_ns == 0
    assert result.tpot_ns is None

    assert result.completion_ns == (
        result.first_token_ns
    )

    assert result.e2e_latency_ns == (
        result.ttft_ns
    )

    assert len(pool.pool.assignments) == 0


def test_single_token_rejects_handoff():

    with pytest.raises(ValueError):
        make_decode_input(
            output_tokens=1,
            handoff_ns=1000,
        )


def test_kv_cache_growth():

    result = DecodeWorkerPool(1).process(
        make_decode_input(
            prompt_tokens=128,
            output_tokens=32,
        )
    )

    model = ModelSpec()

    assert result.initial_kv_bytes == (
        model.kv_bytes(128)
    )

    assert result.final_kv_bytes == (
        model.kv_bytes(159)
    )

    assert result.cache_growth_bytes == (
        31 * 24576
    )


def test_single_token_cache_unchanged():

    result = DecodeWorkerPool(1).process(
        make_decode_input(
            output_tokens=1
        )
    )

    assert result.cache_growth_bytes == 0

    assert (
        result.initial_kv_bytes
        == result.final_kv_bytes
    )


def test_precision_payload_scaling():

    fp32 = DecodeWorkerPool(
        1,
        precision="float32",
    ).process(
        make_decode_input(
            precision="float32"
        )
    )

    fp16 = DecodeWorkerPool(
        1,
        precision="float16",
    ).process(
        make_decode_input(
            precision="float16"
        )
    )

    assert fp32.initial_kv_bytes == (
        2 * fp16.initial_kv_bytes
    )

    assert fp32.final_kv_bytes == (
        2 * fp16.final_kv_bytes
    )

    assert fp32.cache_growth_bytes == (
        2 * fp16.cache_growth_bytes
    )

    assert fp32.decode_service_ns == (
        fp16.decode_service_ns
    )


def test_precision_mismatch():

    pool = DecodeWorkerPool(
        1,
        precision="float16",
    )

    with pytest.raises(ValueError):
        pool.process(
            make_decode_input(
                precision="float32"
            )
        )


def test_model_cache_size_mismatch():

    pool = DecodeWorkerPool(
        1,
        model_spec=ModelSpec(
            num_layers=12
        ),
    )

    with pytest.raises(ValueError):
        pool.process(
            make_decode_input()
        )


def test_duplicate_decode_request():

    pool = DecodeWorkerPool(1)

    item = make_decode_input()

    pool.process(item)

    with pytest.raises(ValueError):
        pool.process(item)


def test_unordered_decode_inputs():

    pool = DecodeWorkerPool(1)

    pool.process(
        make_decode_input(
            request_id="r0",
            handoff_ns=1000,
        )
    )

    with pytest.raises(ValueError):
        pool.process(
            make_decode_input(
                request_id="r1",
                handoff_ns=0,
            )
        )


def test_process_all_sorts_cache_ready_times():

    inputs = [
        make_decode_input(
            request_id="r2",
            handoff_ns=2000,
        ),
        make_decode_input(
            request_id="r0",
            handoff_ns=0,
        ),
        make_decode_input(
            request_id="r1",
            handoff_ns=1000,
        ),
    ]

    results = DecodeWorkerPool(
        2
    ).process_all(inputs)

    assert [
        result.request.request_id
        for result in results
    ] == ["r0", "r1", "r2"]


def test_inter_token_latency_conservation():

    result = DecodeWorkerPool(1).process(
        make_decode_input(
            handoff_ns=50_000_000
        )
    )

    intervals = (
        result.inter_token_latencies_ns
    )

    assert len(intervals) == 31

    assert sum(intervals) == pytest.approx(
        result.completion_ns
        - result.first_token_ns
    )

    assert sum(intervals) / len(
        intervals
    ) == pytest.approx(
        result.tpot_ns
    )


def test_prefill_decode_integration():

    workload = generate_disaggregated_workload(
        request_count=50,
        seed=42,
        reference_service_ms=5000,
    )

    timing_model = ComputeTimingModel()

    prefill_pool = PrefillWorkerPool(
        2,
        timing_model=timing_model,
    )

    prefill_results = (
        prefill_pool.process_all(
            workload.requests
        )
    )

    inputs = [
        DecodeInput(
            prefill=result,
            cache_ready_ns=(
                result.first_token_ns
                + 1_000_000
            ),
        )
        for result in prefill_results
    ]

    decode_pool = DecodeWorkerPool(
        2,
        timing_model=timing_model,
    )

    results = decode_pool.process_all(
        inputs
    )

    assert len(results) == 50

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

    assert decode_pool.validate()


def test_decode_determinism():

    inputs = [
        make_decode_input(
            request_id=f"r{i}",
            handoff_ns=i * 1000,
        )
        for i in range(10)
    ]

    first = DecodeWorkerPool(
        2
    ).process_all(inputs)

    second = DecodeWorkerPool(
        2
    ).process_all(inputs)

    assert first == second


def test_decode_summary():

    pool = DecodeWorkerPool(2)

    pool.process_all([
        make_decode_input(
            request_id="r0",
            output_tokens=32,
        ),
        make_decode_input(
            request_id="r1",
            output_tokens=1,
        ),
    ])

    summary = pool.summary()

    assert summary["completed_requests"] == 2

    assert summary[
        "decode_executed_requests"
    ] == 1

    assert summary[
        "single_token_requests"
    ] == 1

    assert summary[
        "total_output_tokens"
    ] == 33

    assert summary[
        "total_decode_tokens"
    ] == 31

    assert (
        0 <= summary["utilization_percent"]
        <= 100
    )


def test_empty_decode_pool():

    summary = DecodeWorkerPool(2).summary()

    assert summary["completed_requests"] == 0
    assert summary["total_output_tokens"] == 0
    assert summary["utilization_percent"] == 0


def test_invalid_observation_window():

    pool = DecodeWorkerPool(1)

    result = pool.process(
        make_decode_input()
    )

    with pytest.raises(ValueError):
        pool.summary(
            observation_end_ns=(
                result.completion_ns - 1
            )
        )


def test_decode_snapshot():

    result = DecodeWorkerPool(1).process(
        make_decode_input()
    )

    snapshot = result.snapshot()

    assert snapshot["experiment_id"] == "E06"

    assert snapshot[
        "measurement_type"
    ] == "simulated"

    assert snapshot["generated_tokens"] == 32

    assert len(
        snapshot["token_completion_ns"]
    ) == 32


def test_corrupted_token_count_detection():

    pool = DecodeWorkerPool(1)

    result = pool.process(
        make_decode_input()
    )

    invalid = replace(
        result,
        token_completion_ns=(
            result.token_completion_ns[:-1]
        ),
    )

    with pytest.raises(ValueError):
        pool.validate_result(invalid)


def test_corrupted_cache_size_detection():

    pool = DecodeWorkerPool(1)

    result = pool.process(
        make_decode_input()
    )

    invalid = replace(
        result,
        final_kv_bytes=0,
    )

    with pytest.raises(ValueError):
        pool.validate_result(invalid)


def test_invalid_decode_precision():

    with pytest.raises(ValueError):
        DecodeWorkerPool(
            1,
            precision="invalid",
        )
