"""Matched architectural comparison for FabricLLM E06.

All performance measurements represent simulated inference.
Positive improvement values favor disaggregated inference.
Negative improvement values favor colocated inference.
"""

import math
from numbers import Real

from evaluation.disaggregated_metrics import (
    DEFAULT_SLO_PROFILES,
    NS_PER_MS,
    evaluate_engine,
    validate_results,
    distribution_statistics,
)


def compare_metric(
    baseline,
    candidate,
    lower_is_better=True,
):
    """Compare two finite, nonnegative performance metrics."""

    if not isinstance(lower_is_better, bool):
        raise ValueError(
            "lower_is_better must be boolean"
        )

    for value in (baseline, candidate):

        if value is None:
            continue

        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(value)
            or value < 0
        ):
            raise ValueError(
                "Metrics must be finite and nonnegative"
            )

    result = {
        "baseline": baseline,
        "candidate": candidate,
        "lower_is_better": lower_is_better,
        "absolute_difference": None,
        "absolute_improvement": None,
        "percentage_improvement": None,
        "outcome": "undefined",
    }

    if baseline is None or candidate is None:
        return result

    difference = candidate - baseline

    improvement = (
        -difference
        if lower_is_better
        else difference
    )

    tied = math.isclose(
        baseline,
        candidate,
        rel_tol=1e-12,
        abs_tol=1e-12,
    )

    result.update({
        "absolute_difference": difference,
        "absolute_improvement": improvement,
        "percentage_improvement": (
            100.0 * improvement / baseline
            if baseline > 0
            else None
        ),
        "outcome": (
            "tie"
            if tied
            else (
                "improved"
                if improvement > 0
                else "regressed"
            )
        ),
    })

    return result


def validate_matched_engines(
    baseline,
    candidate,
):
    """Enforce matched experimental conditions."""

    baseline.validate()
    candidate.validate()

    b_summary = baseline.summary()
    c_summary = candidate.summary()

    if b_summary["architecture"] != "colocated":
        raise ValueError(
            "Baseline must use colocated inference"
        )

    if c_summary["architecture"] != "disaggregated":
        raise ValueError(
            "Candidate must use disaggregated inference"
        )

    fields = (
        "precision",
        "total_compute_workers",
        "timing_model",
        "model_spec",
        "completed_requests",
        "total_prompt_tokens",
        "total_output_tokens",
        "total_decode_tokens",
        "total_initial_kv_bytes",
        "total_final_kv_bytes",
        "total_cache_growth_bytes",
    )

    for field in fields:

        if b_summary[field] != c_summary[field]:

            raise ValueError(
                f"Unmatched configuration: {field}"
            )

    b_results = validate_results(
        baseline.results
    )

    c_results = validate_results(
        candidate.results
    )

    b_by_id = {
        result.request.request_id: result
        for result in b_results
    }

    c_by_id = {
        result.request.request_id: result
        for result in c_results
    }

    if set(b_by_id) != set(c_by_id):

        raise ValueError(
            "Request identifier mismatch"
        )

    pairs = []

    for request_id in sorted(b_by_id):

        b = b_by_id[request_id]
        c = c_by_id[request_id]

        if b.request != c.request:

            raise ValueError(
                f"Request mismatch: {request_id}"
            )

        for field in (
            "generated_tokens",
            "decode_tokens",
            "initial_kv_bytes",
            "final_kv_bytes",
            "cache_growth_bytes",
        ):

            if getattr(b, field) != getattr(c, field):

                raise ValueError(
                    f"Request conservation failure: "
                    f"{request_id}, {field}"
                )

        for field in (
            "prefill_service_ns",
            "decode_service_ns",
        ):

            if not math.isclose(
                getattr(b, field),
                getattr(c, field),
                rel_tol=1e-12,
                abs_tol=1e-3,
            ):

                raise ValueError(
                    f"Compute service mismatch: "
                    f"{request_id}, {field}"
                )

        pairs.append((b, c))

    return tuple(pairs)


def compare_latency_distributions(
    baseline,
    candidate,
):
    """Compare aggregate latency statistics."""

    report = {}

    for metric in (
        "ttft_ms",
        "tpot_ms",
        "itl_ms",
        "e2e_latency_ms",
    ):

        b = baseline["latency"][metric]
        c = candidate["latency"][metric]

        if b["count"] != c["count"]:

            raise ValueError(
                f"Unmatched distribution: {metric}"
            )

        report[metric] = {
            "count": b["count"],
            "statistics": {
                field: compare_metric(
                    b[field],
                    c[field],
                    lower_is_better=True,
                )
                for field in (
                    "minimum",
                    "maximum",
                    "mean",
                    "std",
                    "p50",
                    "p90",
                    "p95",
                    "p99",
                )
            },
        }

    return report


def compare_throughput(
    baseline,
    candidate,
):
    """Compare request and output-token throughput."""

    return {
        field: compare_metric(
            baseline["throughput"][field],
            candidate["throughput"][field],
            lower_is_better=False,
        )
        for field in (
            "request_throughput_rps",
            "output_token_throughput_tps",
        )
    }


def compare_slo_profiles(
    baseline,
    candidate,
):
    """Compare SLO attainment and compliant throughput."""

    b_profiles = baseline["slo"]
    c_profiles = candidate["slo"]

    if set(b_profiles) != set(c_profiles):

        raise ValueError(
            "Unmatched SLO profiles"
        )

    comparisons = {}

    for name in b_profiles:

        b = b_profiles[name]
        c = c_profiles[name]

        if b["profile"] != c["profile"]:

            raise ValueError(
                f"Unmatched SLO thresholds: {name}"
            )

        if (
            b["request_count"]
            != c["request_count"]
            or b["tpot_eligible_requests"]
            != c["tpot_eligible_requests"]
        ):

            raise ValueError(
                f"Unmatched SLO eligibility: {name}"
            )

        comparisons[name] = {
            "profile": b["profile"],
            "metrics": {
                field: compare_metric(
                    b[field],
                    c[field],
                    lower_is_better=False,
                )
                for field in (
                    "ttft_attainment_percent",
                    "tpot_attainment_percent",
                    "joint_attainment_percent",
                    "joint_met_requests",
                    "goodput_rps",
                    "compliant_token_throughput_tps",
                )
            },
        }

    return comparisons


def compare_latency_components(
    baseline,
    candidate,
):
    """Compare aggregate latency decomposition."""

    b_components = baseline[
        "latency_decomposition"
    ]["components"]

    c_components = candidate[
        "latency_decomposition"
    ]["components"]

    if set(b_components) != set(c_components):

        raise ValueError(
            "Latency component mismatch"
        )

    return {
        name: {
            "total_ms": compare_metric(
                b_components[name]["total_ms"],
                c_components[name]["total_ms"],
            ),
            "mean_ms": compare_metric(
                b_components[name]["mean_ms"],
                c_components[name]["mean_ms"],
            ),
            "baseline_share_percent": (
                b_components[name]["share_percent"]
            ),
            "candidate_share_percent": (
                c_components[name]["share_percent"]
            ),
        }
        for name in b_components
    }


def compare_request_pairs(pairs):
    """Preserve request-level improvements and regressions."""

    records = []

    for baseline, candidate in pairs:

        metrics = {}

        for name, field in (
            ("ttft_ms", "ttft_ns"),
            ("tpot_ms", "tpot_ns"),
            ("e2e_latency_ms", "e2e_latency_ns"),
        ):

            b = getattr(baseline, field)
            c = getattr(candidate, field)

            metrics[name] = compare_metric(
                None if b is None else b / NS_PER_MS,
                None if c is None else c / NS_PER_MS,
            )

        records.append({
            "request_id": (
                baseline.request.request_id
            ),
            "arrival_ns": (
                baseline.request.arrival_ns
            ),
            "prompt_tokens": (
                baseline.request.prompt_tokens
            ),
            "output_tokens": (
                baseline.request.output_tokens
            ),
            "metrics": metrics,
        })

    return records


def summarize_request_comparisons(records):
    """Summarize paired request outcomes."""

    report = {}

    for metric in (
        "ttft_ms",
        "tpot_ms",
        "e2e_latency_ms",
    ):

        values = [
            record["metrics"][metric]
            for record in records
        ]

        counts = {
            outcome: sum(
                value["outcome"] == outcome
                for value in values
            )
            for outcome in (
                "improved",
                "regressed",
                "tie",
                "undefined",
            )
        }

        valid_count = (
            len(values) - counts["undefined"]
        )

        improvements = [
            value["absolute_improvement"]
            for value in values
            if value["outcome"] == "improved"
        ]

        regressions = [
            -value["absolute_improvement"]
            for value in values
            if value["outcome"] == "regressed"
        ]

        signed_differences = [
            value["absolute_improvement"]
            for value in values
            if value["absolute_improvement"]
            is not None
        ]

        report[metric] = {
            "request_count": len(values),
            "valid_count": valid_count,
            "outcome_counts": counts,
            "improved_percent": (
                100.0
                * counts["improved"]
                / valid_count
                if valid_count
                else None
            ),
            "mean_signed_improvement_ms": (
                math.fsum(signed_differences)
                / valid_count
                if valid_count
                else None
            ),
            "improvement_magnitude_ms": (
                distribution_statistics(
                    improvements
                )
            ),
            "regression_magnitude_ms": (
                distribution_statistics(
                    regressions
                )
            ),
        }

    return report


def identify_bottlenecks(report):
    """Describe dominant modeled latency components.

    This is descriptive, not causal bottleneck proof.
    """

    components = report[
        "latency_decomposition"
    ]["components"]

    ranked = sorted(
        (
            {
                "component": name,
                "total_ms": value["total_ms"],
                "share_percent": (
                    value["share_percent"]
                ),
            }
            for name, value in components.items()
        ),
        key=lambda item: (
            -item["total_ms"],
            item["component"],
        ),
    )

    resources = report["resources"]

    return {
        "dominant_latency_component": (
            ranked[0]["component"]
            if ranked and ranked[0]["total_ms"] > 0
            else None
        ),
        "ranked_latency_components": ranked,
        "compute_utilization_percent": (
            resources[
                "compute_utilization_percent"
            ]
        ),
        "prefill_utilization_percent": (
            resources[
                "prefill_utilization_percent"
            ]
        ),
        "decode_utilization_percent": (
            resources[
                "decode_utilization_percent"
            ]
        ),
        "fabric_utilization_percent": (
            resources[
                "fabric_utilization_percent"
            ]
        ),
        "interpretation": (
            "Descriptive modeled latency and "
            "resource utilization indicators"
        ),
    }


def compare_communication(
    baseline,
    candidate,
):
    """Quantify architecture-specific communication costs."""

    return {
        field: compare_metric(
            baseline["communication"][field],
            candidate["communication"][field],
            lower_is_better=True,
        )
        for field in (
            "total_transfer_payload_bytes",
            "total_handoff_latency_ms",
        )
    }


def compare_architectures(
    baseline,
    candidate,
    slo_profiles=DEFAULT_SLO_PROFILES,
):
    """Evaluate matched colocated and disaggregated engines."""

    profiles = tuple(slo_profiles)

    pairs = validate_matched_engines(
        baseline,
        candidate,
    )

    b_native = evaluate_engine(
        baseline,
        slo_profiles=profiles,
    )

    c_native = evaluate_engine(
        candidate,
        slo_profiles=profiles,
    )

    common_end = max(
        b_native["observation_window"]["end_ns"],
        c_native["observation_window"]["end_ns"],
    )

    b_common = evaluate_engine(
        baseline,
        observation_end_ns=common_end,
        slo_profiles=profiles,
    )

    c_common = evaluate_engine(
        candidate,
        observation_end_ns=common_end,
        slo_profiles=profiles,
    )

    if b_common["throughput"] != c_common["throughput"]:

        raise ValueError(
            "Common-window throughput conservation failure"
        )

    request_records = compare_request_pairs(
        pairs
    )

    return {
        "experiment_id": "E06",
        "measurement_type": "simulated",
        "baseline_architecture": "colocated",
        "candidate_architecture": "disaggregated",
        "comparison_direction": (
            "positive_improvement_favors_candidate"
        ),
        "matched_configuration": {
            "validated": True,
            "request_count": len(pairs),
            "precision": b_native["precision"],
            "total_compute_workers": (
                b_native["resources"][
                    "total_compute_workers"
                ]
            ),
            "model_spec": (
                b_native["engine_summary"][
                    "model_spec"
                ]
            ),
            "timing_model": (
                b_native["engine_summary"][
                    "timing_model"
                ]
            ),
            "workload": b_native["workload"],
        },
        "architecture_completion_windows": {
            "baseline": b_native,
            "candidate": c_native,
            "completion_time_ns": compare_metric(
                b_native[
                    "observation_window"
                ]["end_ns"],
                c_native[
                    "observation_window"
                ]["end_ns"],
            ),
            "throughput": compare_throughput(
                b_native,
                c_native,
            ),
            "slo": compare_slo_profiles(
                b_native,
                c_native,
            ),
        },
        "common_observation_window": {
            "end_ns": common_end,
            "baseline": b_common,
            "candidate": c_common,
            "throughput": compare_throughput(
                b_common,
                c_common,
            ),
            "slo": compare_slo_profiles(
                b_common,
                c_common,
            ),
        },
        "latency": compare_latency_distributions(
            b_native,
            c_native,
        ),
        "latency_components": (
            compare_latency_components(
                b_native,
                c_native,
            )
        ),
        "communication": compare_communication(
            b_native,
            c_native,
        ),
        "bottleneck_indicators": {
            "baseline": identify_bottlenecks(
                b_common
            ),
            "candidate": identify_bottlenecks(
                c_common
            ),
        },
        "paired_requests": request_records,
        "paired_request_summary": (
            summarize_request_comparisons(
                request_records
            )
        ),
        "limitations": [
            "Discrete-event simulation, not physical inference.",
            "Matched compute service timing assumptions.",
            "No continuous batching or GPU execution.",
            "Utilization is descriptive, not a quality score.",
            "Undefined relative changes are preserved as null.",
            "No statistical significance claim from one workload.",
        ],
    }
