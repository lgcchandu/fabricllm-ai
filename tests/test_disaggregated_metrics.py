"""Analytical and integration tests for E06 metrics."""

from dataclasses import replace
import json
import math

import pytest

from disaggregated.request import InferenceRequest

from disaggregated.colocated_engine import (
    ColocatedEngine,
)

from disaggregated.disaggregated_engine import (
    DisaggregatedEngine,
)

from evaluation.disaggregated_metrics import (
    NS_PER_MS,
    NS_PER_SECOND,
    SLOProfile,
    DEFAULT_SLO_PROFILES,
    validate_nonnegative,
    percentile,
    distribution_statistics,
    validate_result,
    validate_results,
    latency_distributions,
    latency_decomposition,
    evaluate_slo,
    evaluate_engine,
)


def workload():

    return [
        InferenceRequest("a", 0, 512, 16),
        InferenceRequest("b", 1, 32, 8),
        InferenceRequest("c", 2, 64, 1),
        InferenceRequest("d", 3, 128, 32),
    ]


def completed_engine():

    engine = ColocatedEngine(4)

    engine.process_all(workload())

    return engine


@pytest.mark.parametrize(
    "value",
    [
        -1,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        "10",
        None,
    ],
)
def test_invalid_numeric_value(value):

    with pytest.raises(ValueError):

        validate_nonnegative(
            "test",
            value,
        )


def test_percentile_known_values():

    values = [10, 20, 30, 40, 50]

    assert percentile(values, 0) == 10
    assert percentile(values, 50) == 30
    assert percentile(values, 90) == 46
    assert percentile(values, 95) == 48

    assert percentile(values, 99) == (
        pytest.approx(49.6)
    )

    assert percentile(values, 100) == 50


def test_percentile_unsorted_values():

    assert percentile(
        [50, 10, 30, 20, 40],
        50,
    ) == 30


def test_percentile_single_value():

    for q in (0, 50, 95, 99, 100):

        assert percentile([42], q) == 42


def test_percentile_empty():

    assert percentile([], 95) is None


@pytest.mark.parametrize(
    "q",
    [-1, 101, float("nan"), True],
)
def test_invalid_percentile(q):

    with pytest.raises(ValueError):

        percentile([1, 2, 3], q)


def test_distribution_known_values():

    stats = distribution_statistics(
        [10, 20, 30, 40, 50]
    )

    assert stats["count"] == 5
    assert stats["minimum"] == 10
    assert stats["maximum"] == 50
    assert stats["mean"] == 30

    assert stats["std"] == pytest.approx(
        math.sqrt(200)
    )

    assert stats["p50"] == 30
    assert stats["p95"] == 48


def test_distribution_empty():

    stats = distribution_statistics([])

    assert stats["count"] == 0

    assert all(
        value is None
        for key, value in stats.items()
        if key != "count"
    )


def test_distribution_single_value():

    stats = distribution_statistics([7])

    assert stats["count"] == 1
    assert stats["std"] == 0
    assert stats["p99"] == 7


def test_default_slo_profiles():

    assert [
        profile.name
        for profile in DEFAULT_SLO_PROFILES
    ] == [
        "strict",
        "standard",
        "relaxed",
    ]


@pytest.mark.parametrize(
    "name,ttft,tpot",
    [
        ("", 100, 25),
        (" ", 100, 25),
        ("test", 0, 25),
        ("test", 100, 0),
        ("test", -100, 25),
        ("test", 100, -25),
        ("test", float("nan"), 25),
        ("test", 100, float("inf")),
    ],
)
def test_invalid_slo_profile(
    name,
    ttft,
    tpot,
):

    with pytest.raises(ValueError):

        SLOProfile(
            name,
            ttft,
            tpot,
        )


@pytest.mark.parametrize(
    "precision",
    ["float32", "float16"],
)
@pytest.mark.parametrize(
    "allocation",
    [(1, 3), (2, 2), (3, 1)],
)
def test_both_architectures(
    precision,
    allocation,
):

    requests = workload()

    baseline = ColocatedEngine(
        sum(allocation),
        precision=precision,
    )

    candidate = DisaggregatedEngine(
        *allocation,
        precision=precision,
    )

    baseline.process_all(requests)
    candidate.process_all(requests)

    for engine in (baseline, candidate):

        report = evaluate_engine(engine)

        assert report["measurement_type"] == (
            "simulated"
        )

        assert report["workload"][
            "completed_requests"
        ] == 4

        assert report["workload"][
            "output_tokens"
        ] == 57

        assert report["workload"][
            "decode_tokens"
        ] == 53

        latency = report["latency"]

        assert latency["ttft_ms"]["count"] == 4
        assert latency["tpot_ms"]["count"] == 3
        assert latency["itl_ms"]["count"] == 53

        assert latency[
            "e2e_latency_ms"
        ]["count"] == 4

        assert latency[
            "single_token_requests"
        ] == 1

        assert latency[
            "undefined_tpot_requests"
        ] == 1

        assert (
            0
            <= report["resources"][
                "compute_utilization_percent"
            ]
            <= 100 + 1e-7
        )

        json.dumps(
            report,
            allow_nan=False,
        )


def test_common_observation_window():

    baseline = ColocatedEngine(4)
    candidate = DisaggregatedEngine(2, 2)

    baseline.process_all(workload())
    candidate.process_all(workload())

    end = max(
        max(
            result.completion_ns
            for result in baseline.results
        ),
        max(
            result.completion_ns
            for result in candidate.results
        ),
    )

    b = evaluate_engine(
        baseline,
        observation_end_ns=end,
    )

    d = evaluate_engine(
        candidate,
        observation_end_ns=end,
    )

    assert b["throughput"] == d["throughput"]

    assert b["throughput"][
        "request_throughput_rps"
    ] == pytest.approx(
        4 * NS_PER_SECOND / end
    )

    assert b["throughput"][
        "output_token_throughput_tps"
    ] == pytest.approx(
        57 * NS_PER_SECOND / end
    )


def test_latency_decomposition():

    engine = completed_engine()

    report = latency_decomposition(
        engine.results
    )

    components = report["components"]

    assert sum(
        item["total_ms"]
        for item in components.values()
    ) == pytest.approx(
        report["total_request_latency_ms"]
    )

    assert sum(
        item["share_percent"]
        for item in components.values()
    ) == pytest.approx(100.0)

    assert components[
        "cache_handoff"
    ]["total_ms"] == 0


def test_disaggregated_handoff():

    engine = DisaggregatedEngine(2, 2)

    engine.process_all(workload())

    report = evaluate_engine(engine)

    handoff = report[
        "latency_decomposition"
    ]["components"]["cache_handoff"]

    assert handoff["total_ms"] > 0

    assert handoff["total_ms"] == (
        pytest.approx(
            report["communication"][
                "total_handoff_latency_ms"
            ]
        )
    )


def test_single_token_metrics():

    engine = DisaggregatedEngine(1, 1)

    engine.process_all([
        InferenceRequest(
            "single",
            0,
            32,
            1,
        )
    ])

    report = evaluate_engine(engine)

    latency = report["latency"]

    assert latency["ttft_ms"]["count"] == 1
    assert latency["tpot_ms"]["count"] == 0
    assert latency["itl_ms"]["count"] == 0

    assert latency["tpot_ms"]["mean"] is None

    assert latency[
        "e2e_latency_ms"
    ] == latency["ttft_ms"]


def test_single_token_slo():

    engine = ColocatedEngine(1)

    result, = engine.process_all([
        InferenceRequest(
            "single",
            0,
            32,
            1,
        )
    ])

    profile = SLOProfile(
        "test",
        result.ttft_ns / NS_PER_MS + 1,
        0.001,
    )

    report = evaluate_slo(
        [result],
        profile,
        result.completion_ns,
    )

    assert report["joint_met_requests"] == 1

    assert report[
        "joint_attainment_percent"
    ] == 100

    assert report[
        "tpot_eligible_requests"
    ] == 0

    assert report[
        "tpot_attainment_percent"
    ] is None


def test_slo_all_requests_pass():

    engine = completed_engine()

    profile = SLOProfile(
        "all_pass",
        1e9,
        1e9,
    )

    report = evaluate_engine(
        engine,
        slo_profiles=[profile],
    )

    slo = report["slo"]["all_pass"]

    assert slo["joint_met_requests"] == 4

    assert slo[
        "joint_attainment_percent"
    ] == 100

    assert slo["goodput_rps"] == (
        report["throughput"][
            "request_throughput_rps"
        ]
    )


def test_slo_all_requests_fail():

    engine = completed_engine()

    profile = SLOProfile(
        "all_fail",
        1e-12,
        1e-12,
    )

    report = evaluate_engine(
        engine,
        slo_profiles=[profile],
    )

    slo = report["slo"]["all_fail"]

    assert slo["joint_met_requests"] == 0
    assert slo["joint_failed_requests"] == 4
    assert slo["goodput_rps"] == 0

    assert slo[
        "joint_attainment_percent"
    ] == 0


def test_slo_exact_threshold():

    engine = completed_engine()

    result = engine.results[0]

    profile = SLOProfile(
        "boundary",
        result.ttft_ns / NS_PER_MS,
        result.tpot_ns / NS_PER_MS,
    )

    report = evaluate_slo(
        [result],
        profile,
        result.completion_ns,
    )

    assert report["joint_met_requests"] == 1


def test_slo_monotonicity():

    engine = completed_engine()

    report = evaluate_engine(engine)

    strict = report["slo"][
        "strict"
    ]["joint_met_requests"]

    standard = report["slo"][
        "standard"
    ]["joint_met_requests"]

    relaxed = report["slo"][
        "relaxed"
    ]["joint_met_requests"]

    assert strict <= standard <= relaxed


def test_extended_observation_window():

    engine = completed_engine()

    original = evaluate_engine(engine)

    end = original[
        "observation_window"
    ]["end_ns"]

    extended = evaluate_engine(
        engine,
        observation_end_ns=end * 2,
    )

    assert extended["latency"] == (
        original["latency"]
    )

    assert extended["throughput"][
        "request_throughput_rps"
    ] == pytest.approx(
        original["throughput"][
            "request_throughput_rps"
        ] / 2
    )

    assert extended["resources"][
        "compute_utilization_percent"
    ] == pytest.approx(
        original["resources"][
            "compute_utilization_percent"
        ] / 2
    )


@pytest.mark.parametrize(
    "architecture",
    ["colocated", "disaggregated"],
)
def test_empty_workload(architecture):

    if architecture == "colocated":

        engine = ColocatedEngine(2)

    else:

        engine = DisaggregatedEngine(1, 1)

    engine.process_all([])

    report = evaluate_engine(engine)

    assert report["workload"][
        "completed_requests"
    ] == 0

    assert report["throughput"][
        "request_throughput_rps"
    ] == 0

    assert report["latency"][
        "ttft_ms"
    ]["mean"] is None

    assert report["slo"][
        "standard"
    ]["joint_attainment_percent"] is None

    json.dumps(
        report,
        allow_nan=False,
    )


def test_duplicate_requests():

    engine = completed_engine()

    result = engine.results[0]

    with pytest.raises(ValueError):

        validate_results(
            [result, result]
        )


def test_duplicate_slo_profiles():

    engine = completed_engine()

    profile = SLOProfile(
        "duplicate",
        100,
        25,
    )

    with pytest.raises(ValueError):

        evaluate_engine(
            engine,
            slo_profiles=[
                profile,
                profile,
            ],
        )


def test_invalid_observation_window():

    engine = completed_engine()

    with pytest.raises(ValueError):

        evaluate_engine(
            engine,
            observation_end_ns=0,
        )


def test_invalid_slo_observation_window():

    engine = completed_engine()

    with pytest.raises(ValueError):

        evaluate_slo(
            engine.results,
            DEFAULT_SLO_PROFILES[0],
            1,
        )


def test_corrupted_token_timestamps():

    engine = completed_engine()

    result = engine.results[0]

    invalid = replace(
        result,
        token_completion_ns=(
            result.token_completion_ns[:-1]
        ),
    )

    with pytest.raises(ValueError):

        validate_result(invalid)


def test_corrupted_latency_component():

    engine = completed_engine()

    result = engine.results[0]

    invalid = replace(
        result,
        prefill_service_ns=(
            result.prefill_service_ns + 1000
        ),
    )

    with pytest.raises(ValueError):

        validate_result(invalid)


def test_deterministic_metrics():

    first = completed_engine()
    second = completed_engine()

    assert evaluate_engine(first) == (
        evaluate_engine(second)
    )
