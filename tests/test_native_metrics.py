"""Regression tests for E03 native benchmarks."""

import pytest

from evaluation.native_metrics import (
    describe,
    summarize_native,
    validate_measurement,
)
from profiling.benchmark_native import (
    build_matrix,
    parse_measurement,
)


def bandwidth_record(
    threads=1,
    repetition=0,
    elapsed=0.25,
):
    size = 1024 * 1024
    iterations = 256
    processed = size * iterations

    return {
        "operation": "copy",
        "working_set_bytes": size,
        "threads": threads,
        "iterations": iterations,
        "bytes_processed": processed,
        "accesses": 0,
        "elapsed_seconds": elapsed,
        "bandwidth_gib_per_second": (
            processed / (elapsed * 1024 ** 3)
        ),
        "latency_ns": 0.0,
        "checksum": 123,
        "repetition": repetition,
        "status": "completed",
    }


def latency_record():
    return {
        "operation": "random_latency",
        "working_set_bytes": 16384,
        "threads": 1,
        "iterations": 1,
        "bytes_processed": 0,
        "accesses": 1000000,
        "elapsed_seconds": 0.01,
        "bandwidth_gib_per_second": 0.0,
        "latency_ns": 10.0,
        "checksum": 42,
        "repetition": 0,
        "status": "completed",
    }


def test_descriptive_statistics():
    result = describe([1.0, 2.0, 3.0])

    assert result["count"] == 3
    assert result["mean"] == 2.0
    assert result["median"] == 2.0
    assert result["stdev"] == 1.0


def test_empty_statistics():
    result = describe([])

    assert result["count"] == 0
    assert result["median"] is None


def test_single_measurement():
    assert describe([1.0])["stdev"] is None


def test_nonfinite_statistics():
    with pytest.raises(ValueError):
        describe([float("nan")])


@pytest.mark.parametrize(
    "operation",
    ["read", "write", "copy"],
)
def test_valid_bandwidth(operation):
    record = bandwidth_record()
    record["operation"] = operation

    assert validate_measurement(record)


def test_valid_latency():
    assert validate_measurement(
        latency_record()
    )


def test_invalid_byte_accounting():
    record = bandwidth_record()
    record["bytes_processed"] += 1

    with pytest.raises(ValueError):
        validate_measurement(record)


def test_invalid_bandwidth_calculation():
    record = bandwidth_record()
    record["bandwidth_gib_per_second"] *= 2

    with pytest.raises(ValueError):
        validate_measurement(record)


def test_invalid_latency_calculation():
    record = latency_record()
    record["latency_ns"] = 100

    with pytest.raises(ValueError):
        validate_measurement(record)


def test_invalid_latency_thread_count():
    record = latency_record()
    record["threads"] = 2

    with pytest.raises(ValueError):
        validate_measurement(record)


@pytest.mark.parametrize(
    "elapsed",
    [0, -1, float("nan"), float("inf")],
)
def test_invalid_elapsed(elapsed):
    record = bandwidth_record()
    record["elapsed_seconds"] = elapsed

    with pytest.raises(ValueError):
        validate_measurement(record)


def test_thread_scaling():
    records = [
        bandwidth_record(
            threads=1,
            elapsed=0.25,
        ),
        bandwidth_record(
            threads=2,
            elapsed=0.125,
        ),
    ]

    result = summarize_native(records)

    scaling = result["thread_scaling"][0]

    assert scaling["speedup"] == 2.0

    assert (
        scaling["parallel_efficiency_percent"]
        == 100.0
    )


def test_duplicate_records():
    record = bandwidth_record()

    with pytest.raises(ValueError):
        summarize_native([record, record])


def test_failed_record_preserved():
    record = bandwidth_record()
    record["status"] = "failed"

    result = summarize_native([record])

    assert result["failed_runs"] == 1
    assert result["completed_runs"] == 0


def test_parse_native_output():
    output = (
        "copy,1048576,1,256,"
        "268435456,0,0.25,1,0,123"
    )

    result = parse_measurement(output)

    assert result["operation"] == "copy"

    assert (
        result["bandwidth_gib_per_second"]
        == 1.0
    )


@pytest.mark.parametrize(
    "output",
    ["", "invalid", "copy,1,2"],
)
def test_malformed_output(output):
    with pytest.raises(ValueError):
        parse_measurement(output)


def test_pilot_matrix():
    configurations, repetitions = build_matrix(
        pilot=True
    )

    assert len(configurations) == 21
    assert repetitions == 2

    assert len(configurations) * repetitions == 42


def test_full_matrix():
    configurations, repetitions = build_matrix(
        pilot=False
    )

    assert len(configurations) == 80
    assert repetitions == 5

    assert len(configurations) * repetitions == 400

    assert len(set(configurations)) == 80


def test_random_latency_single_thread():
    configurations, _ = build_matrix()

    assert all(
        threads == 1
        for operation, _, threads
        in configurations
        if operation == "random_latency"
    )
