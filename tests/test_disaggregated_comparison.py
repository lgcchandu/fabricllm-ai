"""Tests for E06 matched architectural comparison."""

import json

import pytest

from disaggregated.request import InferenceRequest

from disaggregated.colocated_engine import (
    ColocatedEngine,
)

from disaggregated.disaggregated_engine import (
    DisaggregatedEngine,
)

from evaluation.disaggregated_metrics import (
    SLOProfile,
    evaluate_engine,
)

from evaluation.disaggregated_comparison import (
    compare_metric,
    validate_matched_engines,
    compare_latency_distributions,
    compare_throughput,
    compare_slo_profiles,
    compare_request_pairs,
    summarize_request_comparisons,
    identify_bottlenecks,
    compare_architectures,
)


def workload():

    return [
        InferenceRequest("a", 0, 512, 16),
        InferenceRequest("b", 1, 32, 8),
        InferenceRequest("c", 2, 64, 1),
        InferenceRequest("d", 3, 128, 32),
    ]


def matched_engines(
    allocation=(2, 2),
    precision="float32",
    requests=None,
):

    requests = (
        workload()
        if requests is None
        else requests
    )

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

    return baseline, candidate


def test_lower_is_better_improvement():

    result = compare_metric(
        100,
        75,
    )

    assert result["absolute_difference"] == -25
    assert result["absolute_improvement"] == 25
    assert result["percentage_improvement"] == 25
    assert result["outcome"] == "improved"


def test_lower_is_better_regression():

    result = compare_metric(
        100,
        125,
    )

    assert result["absolute_improvement"] == -25
    assert result["percentage_improvement"] == -25
    assert result["outcome"] == "regressed"


def test_higher_is_better_improvement():

    result = compare_metric(
        100,
        150,
        lower_is_better=False,
    )

    assert result["absolute_improvement"] == 50
    assert result["percentage_improvement"] == 50
    assert result["outcome"] == "improved"


def test_higher_is_better_regression():

    result = compare_metric(
        100,
        80,
        lower_is_better=False,
    )

    assert result["percentage_improvement"] == -20
    assert result["outcome"] == "regressed"


def test_equal_metrics():

    result = compare_metric(
        100,
        100,
    )

    assert result["absolute_improvement"] == 0
    assert result["percentage_improvement"] == 0
    assert result["outcome"] == "tie"


def test_zero_baseline():

    result = compare_metric(
        0,
        10,
    )

    assert result["absolute_improvement"] == -10
    assert result["percentage_improvement"] is None
    assert result["outcome"] == "regressed"


def test_zero_both():

    result = compare_metric(
        0,
        0,
    )

    assert result["absolute_improvement"] == 0
    assert result["percentage_improvement"] is None
    assert result["outcome"] == "tie"


@pytest.mark.parametrize(
    "baseline,candidate",
    [
        (None, 10),
        (10, None),
        (None, None),
    ],
)
def test_undefined_metrics(
    baseline,
    candidate,
):

    result = compare_metric(
        baseline,
        candidate,
    )

    assert result["outcome"] == "undefined"
    assert result["absolute_improvement"] is None
    assert result["percentage_improvement"] is None


@pytest.mark.parametrize(
    "value",
    [
        -1,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        "10",
    ],
)
def test_invalid_metric(value):

    with pytest.raises(ValueError):

        compare_metric(
            100,
            value,
        )


def test_invalid_metric_direction():

    with pytest.raises(ValueError):

        compare_metric(
            100,
            80,
            lower_is_better="yes",
        )


@pytest.mark.parametrize(
    "precision",
    ["float32", "float16"],
)
@pytest.mark.parametrize(
    "allocation",
    [(1, 3), (2, 2), (3, 1)],
)
def test_matched_architectures(
    precision,
    allocation,
):

    baseline, candidate = matched_engines(
        allocation,
        precision,
    )

    report = compare_architectures(
        baseline,
        candidate,
    )

    assert report["measurement_type"] == (
        "simulated"
    )

    matched = report["matched_configuration"]

    assert matched["validated"]
    assert matched["request_count"] == 4
    assert matched["precision"] == precision

    assert matched[
        "total_compute_workers"
    ] == sum(allocation)

    assert len(
        report["paired_requests"]
    ) == 4

    assert matched["workload"][
        "output_tokens"
    ] == 57

    json.dumps(
        report,
        allow_nan=False,
    )


def test_request_pairing():

    baseline, candidate = matched_engines()

    pairs = validate_matched_engines(
        baseline,
        candidate,
    )

    assert len(pairs) == 4

    for b, c in pairs:

        assert b.request == c.request

        assert b.generated_tokens == (
            c.generated_tokens
        )

        assert b.initial_kv_bytes == (
            c.initial_kv_bytes
        )

        assert b.final_kv_bytes == (
            c.final_kv_bytes
        )


def test_mismatched_worker_count():

    baseline = ColocatedEngine(4)
    candidate = DisaggregatedEngine(1, 1)

    baseline.process_all(workload())
    candidate.process_all(workload())

    with pytest.raises(ValueError):

        validate_matched_engines(
            baseline,
            candidate,
        )


def test_mismatched_precision():

    baseline = ColocatedEngine(
        4,
        precision="float32",
    )

    candidate = DisaggregatedEngine(
        2,
        2,
        precision="float16",
    )

    baseline.process_all(workload())
    candidate.process_all(workload())

    with pytest.raises(ValueError):

        validate_matched_engines(
            baseline,
            candidate,
        )


def test_mismatched_request_count():

    baseline = ColocatedEngine(4)
    candidate = DisaggregatedEngine(2, 2)

    baseline.process_all(workload())

    candidate.process_all(
        workload()[:-1]
    )

    with pytest.raises(ValueError):

        validate_matched_engines(
            baseline,
            candidate,
        )


def test_mismatched_arrival_times():

    baseline = ColocatedEngine(4)
    candidate = DisaggregatedEngine(2, 2)

    requests = workload()

    modified = [
        InferenceRequest(
            request.request_id,
            request.arrival_ns + 100,
            request.prompt_tokens,
            request.output_tokens,
        )
        for request in requests
    ]

    baseline.process_all(requests)
    candidate.process_all(modified)

    with pytest.raises(ValueError):

        validate_matched_engines(
            baseline,
            candidate,
        )


def test_mismatched_request_identifiers():

    baseline = ColocatedEngine(4)
    candidate = DisaggregatedEngine(2, 2)

    requests = workload()

    modified = [
        InferenceRequest(
            "modified_" + request.request_id,
            request.arrival_ns,
            request.prompt_tokens,
            request.output_tokens,
        )
        for request in requests
    ]

    baseline.process_all(requests)
    candidate.process_all(modified)

    with pytest.raises(ValueError):

        validate_matched_engines(
            baseline,
            candidate,
        )


def test_invalid_architecture_order():

    baseline, candidate = matched_engines()

    with pytest.raises(ValueError):

        validate_matched_engines(
            candidate,
            baseline,
        )


def test_common_window_throughput():

    baseline, candidate = matched_engines()

    report = compare_architectures(
        baseline,
        candidate,
    )

    common = report[
        "common_observation_window"
    ]

    for field in (
        "request_throughput_rps",
        "output_token_throughput_tps",
    ):

        comparison = common[
            "throughput"
        ][field]

        assert comparison["outcome"] == "tie"

        assert comparison[
            "percentage_improvement"
        ] == 0


def test_completion_window():

    baseline, candidate = matched_engines()

    report = compare_architectures(
        baseline,
        candidate,
    )

    windows = report[
        "architecture_completion_windows"
    ]

    expected = max(
        windows["baseline"][
            "observation_window"
        ]["end_ns"],
        windows["candidate"][
            "observation_window"
        ]["end_ns"],
    )

    assert report[
        "common_observation_window"
    ]["end_ns"] == expected


def test_latency_distribution_counts():

    baseline, candidate = matched_engines()

    report = compare_architectures(
        baseline,
        candidate,
    )

    latency = report["latency"]

    assert latency["ttft_ms"]["count"] == 4
    assert latency["tpot_ms"]["count"] == 3
    assert latency["itl_ms"]["count"] == 53

    assert latency[
        "e2e_latency_ms"
    ]["count"] == 4


def test_paired_outcome_conservation():

    baseline, candidate = matched_engines()

    pairs = validate_matched_engines(
        baseline,
        candidate,
    )

    records = compare_request_pairs(
        pairs
    )

    report = summarize_request_comparisons(
        records
    )

    for metric in report.values():

        assert sum(
            metric["outcome_counts"].values()
        ) == 4

    assert report["tpot_ms"][
        "outcome_counts"
    ]["undefined"] == 1

    assert report["tpot_ms"][
        "valid_count"
    ] == 3


def test_paired_mean_consistency():

    baseline, candidate = matched_engines()

    report = compare_architectures(
        baseline,
        candidate,
    )

    for metric in (
        "ttft_ms",
        "tpot_ms",
        "e2e_latency_ms",
    ):

        paired_mean = report[
            "paired_request_summary"
        ][metric][
            "mean_signed_improvement_ms"
        ]

        aggregate = report["latency"][
            metric
        ]["statistics"]["mean"][
            "absolute_improvement"
        ]

        assert paired_mean == pytest.approx(
            aggregate,
            abs=1e-9,
        )


def test_communication_zero_baseline():

    baseline, candidate = matched_engines()

    report = compare_architectures(
        baseline,
        candidate,
    )

    transfer = report["communication"][
        "total_transfer_payload_bytes"
    ]

    assert transfer["baseline"] == 0
    assert transfer["candidate"] > 0

    assert transfer[
        "percentage_improvement"
    ] is None

    assert transfer["outcome"] == (
        "regressed"
    )


def test_latency_component_conservation():

    baseline, candidate = matched_engines()

    report = compare_architectures(
        baseline,
        candidate,
    )

    components = report[
        "latency_components"
    ]

    component_improvement = sum(
        value["mean_ms"][
            "absolute_improvement"
        ]
        for value in components.values()
    )

    total_improvement = report[
        "latency"
    ]["e2e_latency_ms"][
        "statistics"
    ]["mean"][
        "absolute_improvement"
    ]

    assert component_improvement == (
        pytest.approx(
            total_improvement,
            abs=1e-9,
        )
    )


def test_slo_comparison():

    baseline, candidate = matched_engines()

    profile = SLOProfile(
        "all_pass",
        1e9,
        1e9,
    )

    report = compare_architectures(
        baseline,
        candidate,
        slo_profiles=[profile],
    )

    common = report[
        "common_observation_window"
    ]["slo"]["all_pass"]["metrics"]

    assert common[
        "joint_met_requests"
    ]["baseline"] == 4

    assert common[
        "joint_met_requests"
    ]["candidate"] == 4

    assert common[
        "goodput_rps"
    ]["outcome"] == "tie"


def test_unmatched_slo_thresholds():

    baseline, candidate = matched_engines()

    b = evaluate_engine(
        baseline,
        slo_profiles=[
            SLOProfile("test", 100, 25)
        ],
    )

    c = evaluate_engine(
        candidate,
        slo_profiles=[
            SLOProfile("test", 200, 25)
        ],
    )

    with pytest.raises(ValueError):

        compare_slo_profiles(
            b,
            c,
        )


def test_single_token_workload():

    baseline, candidate = matched_engines(
        requests=[
            InferenceRequest(
                "single",
                0,
                32,
                1,
            )
        ],
    )

    report = compare_architectures(
        baseline,
        candidate,
    )

    assert report["latency"][
        "tpot_ms"
    ]["count"] == 0

    assert report["latency"][
        "tpot_ms"
    ]["statistics"]["mean"][
        "outcome"
    ] == "undefined"

    assert report["communication"][
        "total_transfer_payload_bytes"
    ]["candidate"] == 0


def test_empty_workload():

    baseline, candidate = matched_engines(
        requests=[],
    )

    report = compare_architectures(
        baseline,
        candidate,
    )

    assert report[
        "matched_configuration"
    ]["request_count"] == 0

    assert report["paired_requests"] == []

    assert report["latency"][
        "ttft_ms"
    ]["statistics"]["mean"][
        "outcome"
    ] == "undefined"

    assert report["bottleneck_indicators"][
        "candidate"
    ]["dominant_latency_component"] is None

    json.dumps(
        report,
        allow_nan=False,
    )


def test_bottleneck_ranking():

    baseline, candidate = matched_engines()

    report = identify_bottlenecks(
        evaluate_engine(candidate)
    )

    totals = [
        component["total_ms"]
        for component in report[
            "ranked_latency_components"
        ]
    ]

    assert totals == sorted(
        totals,
        reverse=True,
    )

    assert report[
        "dominant_latency_component"
    ] == report[
        "ranked_latency_components"
    ][0]["component"]


def test_input_order_independence():

    baseline = ColocatedEngine(4)
    candidate = DisaggregatedEngine(2, 2)

    baseline.process_all(workload())

    candidate.process_all(
        reversed(workload())
    )

    pairs = validate_matched_engines(
        baseline,
        candidate,
    )

    assert len(pairs) == 4


def test_comparison_determinism():

    first = matched_engines()
    second = matched_engines()

    assert compare_architectures(
        *first
    ) == compare_architectures(
        *second
    )
