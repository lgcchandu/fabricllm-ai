"""Tests for memory sampling and research metrics."""

import time

import pytest

from evaluation.metrics import (
    describe,
    relative_improvement,
    summarize_profiling,
)
from profiling.memory_monitor import MemoryMonitor


def test_descriptive_statistics():
    result = describe([1, 2, 3])

    assert result["count"] == 3
    assert result["mean"] == 2
    assert result["median"] == 2
    assert result["minimum"] == 1
    assert result["maximum"] == 3
    assert result["standard_deviation"] == 1


def test_empty_statistics():
    result = describe([])

    assert result["count"] == 0
    assert result["mean"] is None


def test_single_observation():
    result = describe([5])

    assert result["mean"] == 5
    assert result["standard_deviation"] is None


def test_missing_values():
    result = describe([1, None, 3])

    assert result["count"] == 2
    assert result["mean"] == 2


@pytest.mark.parametrize(
    "invalid",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
    ],
)
def test_invalid_measurements(invalid):
    with pytest.raises(ValueError):
        describe([invalid])


def test_latency_improvement():
    assert relative_improvement(
        100, 75
    ) == pytest.approx(25)


def test_throughput_improvement():
    assert relative_improvement(
        100,
        125,
        lower_is_better=False,
    ) == pytest.approx(25)


def test_performance_regression():
    assert relative_improvement(
        100, 120
    ) == pytest.approx(-20)


@pytest.mark.parametrize("baseline", [0, -1])
def test_invalid_baseline(baseline):
    with pytest.raises(ValueError):
        relative_improvement(baseline, 10)


def test_memory_monitor():
    monitor = MemoryMonitor(interval_ms=5)

    monitor.start()
    time.sleep(0.03)
    result = monitor.stop()

    assert result["sample_count"] >= 2

    assert (
        result["sampled_peak_rss_bytes"]
        >= result["initial_rss_bytes"]
    )

    assert (
        result["sampled_peak_rss_bytes"]
        >= result["final_rss_bytes"]
    )

    assert result["sampled_peak_delta_bytes"] >= 0


@pytest.mark.parametrize("interval", [0, -1, True, 1.5])
def test_invalid_sampling_interval(interval):
    with pytest.raises(ValueError):
        MemoryMonitor(interval)


def test_monitor_double_start():
    monitor = MemoryMonitor()
    monitor.start()

    try:
        with pytest.raises(RuntimeError):
            monitor.start()
    finally:
        monitor.stop()


def test_monitor_stop_before_start():
    monitor = MemoryMonitor()

    with pytest.raises(RuntimeError):
        monitor.stop()


def make_record(
    repetition=0,
    status="completed",
):
    record = {
        "prompt_tokens": 32,
        "output_tokens": 8,
        "repetition": repetition,
        "status": status,
    }

    if status == "completed":
        record["metrics"] = {
            "prefill_forward_ms": 10,
            "ttft_ms": 11,
            "tpot_ms": 5,
            "generation_ms": 46,
            "output_tokens_per_second": 173.9,
            "decode_tokens_per_second": 200,
            "generated_token_ids": [[1] * 8],
            "final_cache": {
                "logical_bytes": 1024,
            },
        }

        record["memory"] = {
            "sampled_peak_rss_mib": 100,
        }

    return record


def test_profiling_summary():
    records = [
        make_record(0),
        make_record(1),
        make_record(2),
    ]

    summary = summarize_profiling(records)

    assert summary["total_runs"] == 3
    assert summary["completed_runs"] == 3
    assert summary["failed_runs"] == 0
    assert summary["configuration_count"] == 1
    assert summary["all_runs_completed"] is True

    group = summary["configurations"][0]

    assert group["identical_repeated_outputs"] is True
    assert group["metrics"]["ttft_ms"]["mean"] == 11


def test_failed_runs_preserved():
    records = [
        make_record(0),
        make_record(1, "failed"),
    ]

    summary = summarize_profiling(records)

    assert summary["total_runs"] == 2
    assert summary["completed_runs"] == 1
    assert summary["failed_runs"] == 1
    assert summary["all_runs_completed"] is False


def test_inconsistent_outputs():
    first = make_record(0)
    second = make_record(1)

    second["metrics"]["generated_token_ids"] = [
        [2] * 8
    ]

    summary = summarize_profiling(
        [first, second]
    )

    assert summary["configurations"][0][
        "identical_repeated_outputs"
    ] is False


def test_empty_experiment():
    summary = summarize_profiling([])

    assert summary["total_runs"] == 0
    assert summary["all_runs_completed"] is False
