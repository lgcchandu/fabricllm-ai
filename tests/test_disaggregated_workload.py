"""Regression tests for E06 request and workload models."""

from dataclasses import FrozenInstanceError, replace

import pytest

from disaggregated.request import (
    InferenceRequest,
    ModelSpec,
)

from workloads.disaggregated_workload import (
    generate_disaggregated_workload,
    validate_workload,
)


def test_default_model_configuration():

    model = ModelSpec()

    assert model.num_layers == 24
    assert model.num_kv_heads == 2
    assert model.head_dim == 64


@pytest.mark.parametrize(
    "precision,expected",
    [
        ("float32", 24576),
        ("float16", 12288),
    ],
)
def test_kv_bytes_per_token(precision, expected):

    assert ModelSpec().kv_bytes(
        1, precision
    ) == expected


def test_kv_payload_512_tokens():

    request = InferenceRequest(
        "request_0", 0, 512, 32
    )

    assert request.kv_payload_bytes(
        "float32"
    ) == 12 * 1024 * 1024

    assert request.kv_payload_bytes(
        "float16"
    ) == 6 * 1024 * 1024


def test_batch_scaling():

    model = ModelSpec()

    assert model.kv_bytes(
        128, batch_size=4
    ) == 4 * model.kv_bytes(128)


def test_precision_reduction():

    request = InferenceRequest(
        "request_0", 0, 128, 16
    )

    assert request.kv_payload_bytes(
        "float32"
    ) == 2 * request.kv_payload_bytes(
        "float16"
    )


def test_token_accounting():

    request = InferenceRequest(
        "request_0", 0, 128, 32
    )

    assert request.total_tokens == 160
    assert request.remaining_decode_tokens == 31


def test_single_output_token():

    request = InferenceRequest(
        "request_0", 0, 32, 1
    )

    assert request.remaining_decode_tokens == 0


def test_request_immutability():

    request = InferenceRequest(
        "request_0", 0, 32, 16
    )

    with pytest.raises(FrozenInstanceError):
        request.prompt_tokens = 64


@pytest.mark.parametrize(
    "arrival",
    [-1, float("nan"), float("inf"), True],
)
def test_invalid_arrival(arrival):

    with pytest.raises(ValueError):
        InferenceRequest(
            "request_0", arrival, 32, 16
        )


@pytest.mark.parametrize(
    "prompt,output",
    [
        (0, 16),
        (32, 0),
        (-1, 16),
        (32, -1),
        (32.5, 16),
        (True, 16),
    ],
)
def test_invalid_token_lengths(prompt, output):

    with pytest.raises(ValueError):
        InferenceRequest(
            "request_0", 0, prompt, output
        )


def test_invalid_request_identifier():

    with pytest.raises(ValueError):
        InferenceRequest("", 0, 32, 16)


def test_invalid_precision():

    with pytest.raises(ValueError):
        ModelSpec().kv_bytes(
            32, "unsupported"
        )


def test_invalid_model_configuration():

    with pytest.raises(ValueError):
        ModelSpec(num_layers=0)


def test_workload_reproducibility():

    first = generate_disaggregated_workload(
        seed=42
    )

    second = generate_disaggregated_workload(
        seed=42
    )

    assert first.requests == second.requests

    assert (
        first.trace_sha256
        == second.trace_sha256
    )


def test_different_seeds():

    first = generate_disaggregated_workload(
        seed=42
    )

    second = generate_disaggregated_workload(
        seed=43
    )

    assert (
        first.trace_sha256
        != second.trace_sha256
    )


@pytest.mark.parametrize(
    "distribution",
    ["uniform", "mixed", "bursty"],
)
def test_workload_conservation(distribution):

    workload = generate_disaggregated_workload(
        distribution=distribution,
        request_count=100,
    )

    assert workload.request_count == 100

    assert len({
        request.request_id
        for request in workload.requests
    }) == 100

    assert validate_workload(workload)


def test_arrival_ordering():

    workload = generate_disaggregated_workload()

    arrivals = [
        request.arrival_ns
        for request in workload.requests
    ]

    assert arrivals == sorted(arrivals)
    assert arrivals[0] == 0.0


def test_reference_arrival_rate():

    workload = generate_disaggregated_workload(
        worker_count=4,
        offered_load=0.9,
        reference_service_ms=100.0,
    )

    assert workload.reference_capacity_rps == 40.0

    assert (
        workload.target_arrival_rate_rps
        == pytest.approx(36.0)
    )


def test_load_changes_arrivals_not_lengths():

    low = generate_disaggregated_workload(
        offered_load=0.5,
        seed=42,
    )

    high = generate_disaggregated_workload(
        offered_load=1.2,
        seed=42,
    )

    low_lengths = [
        (r.prompt_tokens, r.output_tokens)
        for r in low.requests
    ]

    high_lengths = [
        (r.prompt_tokens, r.output_tokens)
        for r in high.requests
    ]

    assert low_lengths == high_lengths

    assert (
        high.requests[-1].arrival_ns
        < low.requests[-1].arrival_ns
    )


def test_uniform_and_bursty_lengths_match():

    uniform = generate_disaggregated_workload(
        distribution="uniform",
        seed=42,
    )

    bursty = generate_disaggregated_workload(
        distribution="bursty",
        seed=42,
    )

    assert [
        (r.prompt_tokens, r.output_tokens)
        for r in uniform.requests
    ] == [
        (r.prompt_tokens, r.output_tokens)
        for r in bursty.requests
    ]

    assert (
        uniform.trace_sha256
        != bursty.trace_sha256
    )


def test_trace_independent_of_precision():

    workload = generate_disaggregated_workload()

    original_hash = workload.trace_sha256

    fp32 = sum(
        r.kv_payload_bytes("float32")
        for r in workload.requests
    )

    fp16 = sum(
        r.kv_payload_bytes("float16")
        for r in workload.requests
    )

    assert fp32 == 2 * fp16
    assert workload.trace_sha256 == original_hash


def test_workload_snapshot():

    workload = generate_disaggregated_workload(
        request_count=10
    )

    snapshot = workload.snapshot()

    assert snapshot["experiment_id"] == "E06"
    assert snapshot["request_count"] == 10
    assert len(snapshot["requests"]) == 10
    assert len(snapshot["trace_sha256"]) == 64


def test_single_request_workload():

    workload = generate_disaggregated_workload(
        request_count=1
    )

    assert workload.request_count == 1
    assert workload.requests[0].arrival_ns == 0


def test_duplicate_request_detection():

    workload = generate_disaggregated_workload(
        request_count=2
    )

    invalid = replace(
        workload,
        requests=(
            workload.requests[0],
            workload.requests[0],
        ),
    )

    with pytest.raises(ValueError):
        validate_workload(invalid)


def test_unordered_request_detection():

    workload = generate_disaggregated_workload(
        request_count=3
    )

    invalid = replace(
        workload,
        requests=tuple(
            reversed(workload.requests)
        ),
    )

    with pytest.raises(ValueError):
        validate_workload(invalid)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"worker_count": 0},
        {"request_count": 0},
        {"offered_load": 0},
        {"offered_load": float("nan")},
        {"reference_service_ms": -1},
        {"reference_service_ms": float("inf")},
        {"distribution": "invalid"},
        {"burst_length": 0},
        {"seed": 1.5},
    ],
)
def test_invalid_workload_configuration(kwargs):

    with pytest.raises(ValueError):
        generate_disaggregated_workload(
            **kwargs
        )
