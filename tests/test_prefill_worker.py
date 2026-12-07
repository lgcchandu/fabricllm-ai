"""Regression tests for E06 compute and prefill models."""

import pytest

from disaggregated.request import (
    InferenceRequest,
    ModelSpec,
)

from disaggregated.compute_model import (
    ComputeTimingModel,
    mean_reference_service_ms,
)

from disaggregated.worker_pool import WorkerPool

from disaggregated.prefill_worker import (
    PrefillWorkerPool,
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


def test_prefill_formula():

    model = ComputeTimingModel(
        prefill_fixed_ms=10.0,
        prefill_linear_ms=2.0,
        prefill_quadratic_ms=0.01,
    )

    expected_ms = (
        10.0 + 2.0 * 100 + 0.01 * 100 ** 2
    )

    assert model.prefill_time_ns(
        100
    ) == pytest.approx(
        expected_ms * 1_000_000
    )


def test_prefill_monotonicity():

    model = ComputeTimingModel()

    assert (
        model.prefill_time_ns(512)
        > model.prefill_time_ns(32)
    )


def test_decode_context_scaling():

    model = ComputeTimingModel()

    assert (
        model.decode_token_time_ns(512)
        > model.decode_token_time_ns(32)
    )


def test_decode_closed_form():

    model = ComputeTimingModel()

    prompt = 128
    output = 32

    expected = sum(
        model.decode_token_time_ns(
            prompt + step
        )
        for step in range(1, output)
    )

    assert model.decode_time_ns(
        prompt, output
    ) == pytest.approx(expected)


def test_single_token_decode():

    assert ComputeTimingModel().decode_time_ns(
        128, 1
    ) == 0.0


def test_total_compute_service():

    model = ComputeTimingModel()
    request = make_request()

    expected = (
        model.prefill_time_ns(
            request.prompt_tokens
        )
        + model.decode_time_ns(
            request.prompt_tokens,
            request.output_tokens,
        )
    )

    assert model.request_service_time_ns(
        request
    ) == pytest.approx(expected)


def test_reference_service_time():

    model = ComputeTimingModel()

    requests = [
        make_request("r0", prompt_tokens=32),
        make_request("r1", prompt_tokens=512),
    ]

    expected = sum(
        model.request_service_time_ns(r)
        for r in requests
    ) / 2 / 1_000_000

    assert mean_reference_service_ms(
        requests, model
    ) == pytest.approx(expected)


def test_empty_reference_population():

    with pytest.raises(ValueError):
        mean_reference_service_ms(
            [], ComputeTimingModel()
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"prefill_fixed_ms": -1},
        {"prefill_linear_ms": float("nan")},
        {"prefill_quadratic_ms": float("inf")},
        {"decode_fixed_ms": -1},
        {"decode_context_ms": -1},
        {"calibration_status": "unknown"},
        {
            "prefill_fixed_ms": 0,
            "prefill_linear_ms": 0,
            "prefill_quadratic_ms": 0,
        },
        {
            "decode_fixed_ms": 0,
            "decode_context_ms": 0,
        },
    ],
)
def test_invalid_compute_configuration(kwargs):

    with pytest.raises(ValueError):
        ComputeTimingModel(**kwargs)


def test_single_worker_queueing():

    pool = WorkerPool(1)

    first = pool.assign("r0", 0, 100)
    second = pool.assign("r1", 20, 50)

    assert first.start_ns == 0
    assert first.finish_ns == 100

    assert second.start_ns == 100
    assert second.finish_ns == 150
    assert second.queueing_ns == 80

    assert pool.validate()


def test_parallel_worker_execution():

    pool = WorkerPool(2)

    first = pool.assign("r0", 0, 100)
    second = pool.assign("r1", 0, 50)

    assert first.worker_id == 0
    assert second.worker_id == 1

    assert first.start_ns == 0
    assert second.start_ns == 0

    assert pool.validate()


def test_earliest_available_worker():

    pool = WorkerPool(2)

    pool.assign("r0", 0, 100)
    pool.assign("r1", 0, 50)

    third = pool.assign("r2", 10, 20)

    assert third.worker_id == 1
    assert third.start_ns == 50
    assert third.finish_ns == 70


def test_worker_idle_time():

    pool = WorkerPool(1)

    pool.assign("r0", 0, 100)
    second = pool.assign("r1", 200, 50)

    assert second.start_ns == 200
    assert second.queueing_ns == 0


def test_worker_utilization():

    pool = WorkerPool(2)

    pool.assign("r0", 0, 100)
    pool.assign("r1", 0, 50)

    summary = pool.summary(
        observation_end_ns=100
    )

    assert summary["total_busy_ns"] == 150
    assert summary["total_capacity_ns"] == 200

    assert summary[
        "utilization_percent"
    ] == pytest.approx(75.0)


def test_extended_observation_window():

    pool = WorkerPool(1)

    pool.assign("r0", 0, 100)

    summary = pool.summary(
        observation_end_ns=200
    )

    assert summary[
        "utilization_percent"
    ] == pytest.approx(50.0)


def test_invalid_observation_window():

    pool = WorkerPool(1)

    pool.assign("r0", 0, 100)

    with pytest.raises(ValueError):
        pool.summary(
            observation_end_ns=50
        )


def test_empty_worker_pool():

    pool = WorkerPool(2)

    summary = pool.summary()

    assert summary["assignment_count"] == 0
    assert summary["utilization_percent"] == 0


def test_duplicate_assignment():

    pool = WorkerPool(1)

    pool.assign("r0", 0, 100)

    with pytest.raises(ValueError):
        pool.assign("r0", 100, 100)


def test_unordered_ready_times():

    pool = WorkerPool(1)

    pool.assign("r0", 100, 100)

    with pytest.raises(ValueError):
        pool.assign("r1", 50, 100)


@pytest.mark.parametrize(
    "ready,service",
    [
        (-1, 100),
        (0, -1),
        (float("nan"), 100),
        (0, float("inf")),
    ],
)
def test_invalid_worker_timing(ready, service):

    pool = WorkerPool(1)

    with pytest.raises(ValueError):
        pool.assign(
            "r0", ready, service
        )


def test_prefill_first_token():

    pool = PrefillWorkerPool(1)
    request = make_request()

    result = pool.process(request)

    assert (
        result.first_token_ns
        == result.assignment.finish_ns
    )

    assert result.ttft_ns == pytest.approx(
        pool.timing_model.prefill_time_ns(
            request.prompt_tokens
        )
    )


def test_prefill_queueing_in_ttft():

    pool = PrefillWorkerPool(1)

    first = pool.process(
        make_request("r0")
    )

    second = pool.process(
        make_request("r1")
    )

    assert second.assignment.start_ns == (
        first.assignment.finish_ns
    )

    assert second.ttft_ns == pytest.approx(
        second.assignment.queueing_ns
        + second.assignment.service_ns
    )


def test_prefill_cache_payload():

    pool = PrefillWorkerPool(
        1, precision="float32"
    )

    result = pool.process(
        make_request(prompt_tokens=512)
    )

    assert result.kv_payload_bytes == (
        12 * 1024 * 1024
    )


def test_precision_does_not_change_compute():

    request = make_request(
        prompt_tokens=512
    )

    fp32 = PrefillWorkerPool(
        1, precision="float32"
    ).process(request)

    fp16 = PrefillWorkerPool(
        1, precision="float16"
    ).process(request)

    assert (
        fp32.assignment.service_ns
        == fp16.assignment.service_ns
    )

    assert (
        fp32.kv_payload_bytes
        == 2 * fp16.kv_payload_bytes
    )


def test_single_output_token_skips_transfer():

    pool = PrefillWorkerPool(1)

    result = pool.process(
        make_request(output_tokens=1)
    )

    assert not result.transfer_required
    assert result.transfer_payload_bytes == 0
    assert result.kv_payload_bytes > 0


def test_custom_model_specification():

    model = ModelSpec(
        num_layers=12,
        num_kv_heads=4,
        head_dim=64,
    )

    pool = PrefillWorkerPool(
        1, model_spec=model
    )

    request = make_request()

    result = pool.process(request)

    assert result.kv_payload_bytes == (
        model.kv_bytes(
            request.prompt_tokens
        )
    )


def test_prefill_workload_conservation():

    workload = generate_disaggregated_workload(
        request_count=50,
        seed=42,
    )

    pool = PrefillWorkerPool(4)

    results = pool.process_all(
        workload.requests
    )

    summary = pool.summary()

    assert len(results) == 50

    assert summary[
        "completed_prefill_requests"
    ] == 50

    assert summary[
        "first_tokens_generated"
    ] == 50

    assert summary[
        "total_prompt_tokens"
    ] == workload.total_prompt_tokens

    assert pool.pool.validate()


def test_prefill_determinism():

    workload = generate_disaggregated_workload(
        request_count=50,
        seed=42,
    )

    first = PrefillWorkerPool(4)
    second = PrefillWorkerPool(4)

    first_results = first.process_all(
        workload.requests
    )

    second_results = second.process_all(
        workload.requests
    )

    assert first_results == second_results


def test_prefill_ready_order():

    requests = [
        make_request("r2", arrival_ns=20),
        make_request("r0", arrival_ns=0),
        make_request("r1", arrival_ns=10),
    ]

    pool = PrefillWorkerPool(2)

    results = pool.process_all(requests)

    assert [
        result.request.request_id
        for result in results
    ] == ["r0", "r1", "r2"]


def test_prefill_snapshot():

    result = PrefillWorkerPool(1).process(
        make_request()
    )

    snapshot = result.snapshot()

    assert snapshot["experiment_id"] == "E06"

    assert snapshot[
        "measurement_type"
    ] == "simulated"

    assert snapshot["transfer_required"]


def test_invalid_prefill_precision():

    with pytest.raises(ValueError):
        PrefillWorkerPool(
            1, precision="invalid"
        )


def test_compute_model_disclosure():

    snapshot = ComputeTimingModel().snapshot()

    assert snapshot[
        "calibration_status"
    ] == "illustrative"

    assert snapshot[
        "measurement_type"
    ] == "modeled"
