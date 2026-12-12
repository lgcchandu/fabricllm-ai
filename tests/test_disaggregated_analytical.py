"""Independent analytical checks for E06."""

import pytest

from disaggregated.request import InferenceRequest

from disaggregated.compute_model import (
    ComputeTimingModel,
)

from disaggregated.colocated_engine import (
    ColocatedEngine,
)

from disaggregated.disaggregated_engine import (
    DisaggregatedEngine,
)

from evaluation.disaggregated_metrics import (
    evaluate_engine,
    SLOProfile,
)

from experiments.run_e06 import (
    expected_reference_service_ms,
    expected_comparisons,
    canonical_hash,
)

from experiments.analyze_e06 import (
    signed_statistics,
)

from experiments.verify_e06 import (
    independent_percentile,
    verify_distribution,
)


MS = 1_000_000


def simple_timing():

    return ComputeTimingModel(
        prefill_fixed_ms=10,
        prefill_linear_ms=0,
        prefill_quadratic_ms=0,
        decode_fixed_ms=2,
        decode_context_ms=0,
    )


def test_exact_colocated_single_request():

    engine = ColocatedEngine(
        1,
        timing_model=simple_timing(),
    )

    result, = engine.process_all([
        InferenceRequest("a", 0, 32, 4)
    ])

    assert result.ttft_ns == 10 * MS
    assert result.tpot_ns == 2 * MS
    assert result.e2e_latency_ns == 16 * MS

    assert tuple(
        result.token_completion_ns
    ) == (
        10 * MS,
        12 * MS,
        14 * MS,
        16 * MS,
    )


def test_exact_disaggregated_single_request():

    engine = DisaggregatedEngine(
        1,
        1,
        timing_model=simple_timing(),
    )

    result, = engine.process_all([
        InferenceRequest("a", 0, 32, 4)
    ])

    assert result.ttft_ns == 10 * MS

    assert result.decode_service_ns == 6 * MS

    assert result.prefill_queueing_ns == 0

    assert result.decode_queueing_ns == pytest.approx(
        0,
        abs=1e-3,
    )

    assert result.handoff_latency_ns > 0

    assert result.e2e_latency_ns == pytest.approx(
        16 * MS + result.handoff_latency_ns
    )


def test_exact_colocated_queueing():

    engine = ColocatedEngine(
        1,
        timing_model=simple_timing(),
    )

    results = engine.process_all([
        InferenceRequest("a", 0, 32, 4),
        InferenceRequest("b", 0, 32, 4),
    ])

    assert results[0].completion_ns == 16 * MS
    assert results[1].completion_ns == 32 * MS

    assert results[1].prefill_queueing_ns == 16 * MS
    assert results[1].ttft_ns == 26 * MS


def test_idle_worker_behavior():

    engine = ColocatedEngine(
        1,
        timing_model=simple_timing(),
    )

    results = engine.process_all([
        InferenceRequest("a", 0, 32, 4),
        InferenceRequest("b", 100 * MS, 32, 4),
    ])

    assert results[1].prefill_queueing_ns == 0
    assert results[1].ttft_ns == 10 * MS
    assert results[1].completion_ns == 116 * MS

    report = evaluate_engine(engine)

    assert report["resources"][
        "compute_utilization_percent"
    ] == pytest.approx(
        100 * 32 / 116
    )


def test_precision_payload_reduction():

    payloads = {}

    for precision in (
        "float32",
        "float16",
    ):

        engine = DisaggregatedEngine(
            1,
            1,
            precision=precision,
            timing_model=simple_timing(),
        )

        result, = engine.process_all([
            InferenceRequest("a", 0, 32, 4)
        ])

        payloads[precision] = (
            result.transfer_payload_bytes
        )

    assert payloads["float32"] > 0

    assert payloads["float16"] * 2 == (
        payloads["float32"]
    )


def test_single_token_no_transfer():

    engine = DisaggregatedEngine(
        1,
        1,
        timing_model=simple_timing(),
    )

    result, = engine.process_all([
        InferenceRequest("a", 0, 32, 1)
    ])

    assert result.e2e_latency_ns == 10 * MS
    assert result.transfer_payload_bytes == 0
    assert result.handoff_latency_ns == 0
    assert result.tpot_ns is None


def test_analytical_slo_boundary():

    engine = ColocatedEngine(
        1,
        timing_model=simple_timing(),
    )

    engine.process_all([
        InferenceRequest("a", 0, 32, 4)
    ])

    report = evaluate_engine(
        engine,
        slo_profiles=[
            SLOProfile("exact", 10, 2),
            SLOProfile("ttft_fail", 9.9, 2),
            SLOProfile("tpot_fail", 10, 1.9),
        ],
    )

    assert report["slo"]["exact"][
        "joint_met_requests"
    ] == 1

    assert report["slo"]["ttft_fail"][
        "joint_met_requests"
    ] == 0

    assert report["slo"]["tpot_fail"][
        "joint_met_requests"
    ] == 0

    assert report["slo"]["exact"][
        "goodput_rps"
    ] == pytest.approx(62.5)


@pytest.mark.parametrize(
    "distribution",
    ["uniform", "bursty", "mixed"],
)
def test_reference_service_demand(distribution):

    expected = (
        10 + 2 * (60 - 1)
        if distribution != "mixed"
        else 10 + 2 * (38.4 - 1)
    )

    assert expected_reference_service_ms(
        distribution,
        simple_timing(),
    ) == pytest.approx(expected)


def test_expected_full_comparisons():

    config = {
        "worker_counts": [4, 8, 16],
        "prefill_percentages": [25, 50, 75],
        "precisions": ["float32", "float16"],
        "offered_loads": [0.5, 0.9, 1.2],
        "distributions": ["uniform", "mixed", "bursty"],
        "seeds": [42, 43, 44, 45, 46],
    }

    assert expected_comparisons(config) == 810


def test_canonical_hash():

    assert canonical_hash(
        {"a": 1, "b": 2}
    ) == canonical_hash(
        {"b": 2, "a": 1}
    )

    assert canonical_hash(
        {"a": 1}
    ) != canonical_hash(
        {"a": 2}
    )


def test_signed_statistics():

    report = signed_statistics([
        -20,
        0,
        10,
        30,
        None,
    ])

    assert report["count"] == 4
    assert report["undefined_count"] == 1
    assert report["mean"] == 5
    assert report["positive_count"] == 2
    assert report["negative_count"] == 1
    assert report["tie_count"] == 1


def test_independent_percentile():

    assert independent_percentile(
        [10, 20, 30, 40, 50],
        95,
    ) == pytest.approx(48)


def test_independent_distribution_rejection():

    invalid = {
        "count": 3,
        "minimum": 1,
        "maximum": 3,
        "mean": 100,
        "std": 0,
        "p50": 2,
        "p90": 2.8,
        "p95": 2.9,
        "p99": 2.98,
    }

    with pytest.raises(ValueError):

        verify_distribution(
            [1, 2, 3],
            invalid,
        )
