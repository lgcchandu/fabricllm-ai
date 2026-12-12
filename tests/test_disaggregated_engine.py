"""Integration tests for E06 orchestration."""

import json

import pytest

from disaggregated.request import InferenceRequest

from disaggregated.disaggregated_engine import (
    DisaggregatedEngine,
)

from disaggregated.colocated_engine import (
    ColocatedEngine,
)


def workload():

    return [
        InferenceRequest("a", 0, 512, 16),
        InferenceRequest("b", 1, 32, 8),
        InferenceRequest("c", 2, 64, 1),
        InferenceRequest("d", 3, 128, 32),
    ]


@pytest.mark.parametrize(
    "precision",
    ["float32", "float16"],
)
@pytest.mark.parametrize(
    "allocation",
    [(1, 3), (2, 2), (3, 1)],
)
def test_matched_baseline(
    precision,
    allocation,
):

    requests = workload()

    engine = DisaggregatedEngine(
        *allocation,
        precision=precision,
    )

    baseline = ColocatedEngine(
        sum(allocation),
        precision=precision,
    )

    results = engine.process_all(requests)

    reference = baseline.process_all(requests)

    assert engine.validate()

    for r, b in zip(results, reference):

        assert r.request == b.request

        assert (
            r.generated_tokens
            == b.generated_tokens
        )

        assert (
            r.initial_kv_bytes
            == b.initial_kv_bytes
        )

        assert (
            r.final_kv_bytes
            == b.final_kv_bytes
        )

        assert r.prefill_service_ns == (
            pytest.approx(
                b.prefill_service_ns
            )
        )

        assert r.decode_service_ns == (
            pytest.approx(
                b.decode_service_ns
            )
        )

        assert r.e2e_latency_ns == (
            pytest.approx(
                sum(
                    (
                        r.prefill_queueing_ns,
                        r.prefill_service_ns,
                        r.handoff_latency_ns,
                        r.decode_queueing_ns,
                        r.decode_service_ns,
                    )
                )
            )
        )

        json.dumps(
            r.snapshot(),
            allow_nan=False,
        )

    end = max(
        max(
            r.completion_ns
            for r in results
        ),
        max(
            r.completion_ns
            for r in reference
        ),
    )

    s = engine.summary(end)

    b = baseline.summary(end)

    assert (
        s["total_output_tokens"]
        == b["total_output_tokens"]
    )

    assert s["total_busy_ns"] == (
        pytest.approx(
            b["total_busy_ns"]
        )
    )

    assert s["request_throughput_rps"] == (
        pytest.approx(
            4e9 / end
        )
    )

    assert s["total_transfer_payload_bytes"] == (
        sum(
            r.initial_kv_bytes
            for r in results
            if r.decode_tokens
        )
    )

    for key in (
        "utilization_percent",
        "prefill_utilization_percent",
        "decode_utilization_percent",
        "fabric_utilization_percent",
    ):

        assert (
            0 <= s[key] <= 100 + 1e-7
        )

    json.dumps(
        s,
        allow_nan=False,
    )


def test_single_token_bypass():

    e = DisaggregatedEngine(1, 1)

    r, = e.process_all(
        [
            InferenceRequest(
                "a",
                10,
                32,
                1,
            )
        ]
    )

    assert r.tpot_ns is None

    assert (
        r.completion_ns
        == r.first_token_ns
    )

    assert (
        r.transfer_payload_bytes
        == r.handoff_latency_ns
        == 0
    )

    assert r.decode.assignment is None

    assert e.summary()[
        "decode_utilization_percent"
    ] == 0


def test_ready_order_and_determinism():

    a = DisaggregatedEngine(2, 2)

    b = DisaggregatedEngine(2, 2)

    x = a.process_all(workload())

    y = b.process_all(
        reversed(workload())
    )

    assert [
        r.snapshot()
        for r in x
    ] == [
        r.snapshot()
        for r in y
    ]

    assert (
        x[1].first_token_ns
        < x[0].first_token_ns
    )

    assert (
        x[1].decode.assignment.ready_ns
        < x[0].decode.assignment.ready_ns
    )


def test_empty():

    e = DisaggregatedEngine(1, 1)

    assert e.process_all([]) == ()

    assert e.summary()[
        "request_throughput_rps"
    ] == 0


def test_invalid_input_and_reuse():

    e = DisaggregatedEngine(1, 1)

    with pytest.raises(RuntimeError):
        e.summary()

    with pytest.raises(ValueError):
        e.process_all([None])

    with pytest.raises(ValueError):
        e.process_all(
            [workload()[0]] * 2
        )

    e.process_all(workload())

    with pytest.raises(RuntimeError):
        e.process_all(workload())

    with pytest.raises(ValueError):
        e.summary(0)
