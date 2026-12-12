"""Common performance metrics for E06 inference simulations.

Supports colocated and disaggregated inference engines.

All timings represent simulated execution, not measured
transformer inference on physical hardware.
"""

from dataclasses import dataclass, asdict
from numbers import Real
import math
import statistics


NS_PER_MS = 1_000_000.0
NS_PER_SECOND = 1_000_000_000.0


def validate_nonnegative(name, value):
    """Validate a finite, nonnegative numerical value."""

    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError(
            f"{name} must be finite and nonnegative"
        )

    return float(value)


def percentile(values, q):
    """Calculate a linear-interpolated percentile."""

    q = validate_nonnegative("percentile", q)

    if q > 100:
        raise ValueError(
            "Percentile must be between 0 and 100"
        )

    ordered = sorted(
        validate_nonnegative("sample", value)
        for value in values
    )

    if not ordered:
        return None

    position = (len(ordered) - 1) * q / 100.0

    lower = math.floor(position)
    upper = math.ceil(position)

    if lower == upper:
        return ordered[lower]

    fraction = position - lower

    return (
        ordered[lower]
        + fraction
        * (ordered[upper] - ordered[lower])
    )


def distribution_statistics(values):
    """Summarize a nonnegative numerical distribution."""

    values = tuple(
        validate_nonnegative("sample", value)
        for value in values
    )

    if not values:
        return {
            "count": 0,
            "minimum": None,
            "maximum": None,
            "mean": None,
            "std": None,
            "p50": None,
            "p90": None,
            "p95": None,
            "p99": None,
        }

    return {
        "count": len(values),
        "minimum": min(values),
        "maximum": max(values),
        "mean": statistics.fmean(values),
        "std": statistics.pstdev(values),
        "p50": percentile(values, 50),
        "p90": percentile(values, 90),
        "p95": percentile(values, 95),
        "p99": percentile(values, 99),
    }


@dataclass(frozen=True)
class SLOProfile:
    """Predefined latency objectives."""

    name: str
    ttft_ms: float
    tpot_ms: float

    def __post_init__(self):

        if (
            not isinstance(self.name, str)
            or not self.name.strip()
        ):
            raise ValueError(
                "SLO name must be nonempty"
            )

        for name in ("ttft_ms", "tpot_ms"):

            value = validate_nonnegative(
                name,
                getattr(self, name),
            )

            if value == 0:
                raise ValueError(
                    f"{name} must be positive"
                )

    def snapshot(self):
        return asdict(self)


DEFAULT_SLO_PROFILES = (
    SLOProfile("strict", 100.0, 25.0),
    SLOProfile("standard", 500.0, 50.0),
    SLOProfile("relaxed", 1000.0, 100.0),
)


def validate_result(result):
    """Check request, token and latency conservation."""

    request = result.request

    if (
        result.generated_tokens
        != request.output_tokens
    ):
        raise ValueError(
            "Output token conservation failure"
        )

    timestamps = tuple(
        validate_nonnegative(
            "token timestamp",
            value,
        )
        for value in result.token_completion_ns
    )

    if len(timestamps) != result.generated_tokens:
        raise ValueError(
            "Token timestamp count mismatch"
        )

    if not timestamps:
        raise ValueError(
            "Completed request has no output tokens"
        )

    if timestamps[0] < request.arrival_ns:
        raise ValueError(
            "First token precedes request arrival"
        )

    if any(
        current < previous
        for previous, current in zip(
            timestamps,
            timestamps[1:],
        )
    ):
        raise ValueError(
            "Token timestamps are not monotonic"
        )

    if not math.isclose(
        timestamps[0],
        result.first_token_ns,
        rel_tol=1e-12,
        abs_tol=1e-3,
    ):
        raise ValueError(
            "First token timestamp mismatch"
        )

    if not math.isclose(
        timestamps[-1],
        result.completion_ns,
        rel_tol=1e-12,
        abs_tol=1e-3,
    ):
        raise ValueError(
            "Completion timestamp mismatch"
        )

    expected_ttft = (
        timestamps[0] - request.arrival_ns
    )

    expected_e2e = (
        timestamps[-1] - request.arrival_ns
    )

    for name, actual, expected in (
        (
            "TTFT",
            result.ttft_ns,
            expected_ttft,
        ),
        (
            "E2E latency",
            result.e2e_latency_ns,
            expected_e2e,
        ),
    ):

        actual = validate_nonnegative(
            name,
            actual,
        )

        if not math.isclose(
            actual,
            expected,
            rel_tol=1e-12,
            abs_tol=1e-3,
        ):
            raise ValueError(
                f"{name} mismatch"
            )

    expected_itl = tuple(
        current - previous
        for previous, current in zip(
            timestamps,
            timestamps[1:],
        )
    )

    actual_itl = tuple(
        result.inter_token_latencies_ns
    )

    if len(actual_itl) != len(expected_itl):
        raise ValueError(
            "Inter-token latency count mismatch"
        )

    for actual, expected in zip(
        actual_itl,
        expected_itl,
    ):

        actual = validate_nonnegative(
            "inter-token latency",
            actual,
        )

        if not math.isclose(
            actual,
            expected,
            rel_tol=1e-12,
            abs_tol=1e-3,
        ):
            raise ValueError(
                "Inter-token latency mismatch"
            )

    if result.generated_tokens == 1:

        if result.tpot_ns is not None:
            raise ValueError(
                "Single-token TPOT must be undefined"
            )

    else:

        expected_tpot = (
            timestamps[-1] - timestamps[0]
        ) / (result.generated_tokens - 1)

        actual_tpot = validate_nonnegative(
            "TPOT",
            result.tpot_ns,
        )

        if not math.isclose(
            actual_tpot,
            expected_tpot,
            rel_tol=1e-12,
            abs_tol=1e-3,
        ):
            raise ValueError(
                "TPOT mismatch"
            )

    components = (
        result.prefill_queueing_ns,
        result.prefill_service_ns,
        result.handoff_latency_ns,
        result.decode_queueing_ns,
        result.decode_service_ns,
    )

    total = math.fsum(
        validate_nonnegative(
            "latency component",
            value,
        )
        for value in components
    )

    if not math.isclose(
        total,
        result.e2e_latency_ns,
        rel_tol=1e-12,
        abs_tol=1e-3,
    ):
        raise ValueError(
            "Latency decomposition mismatch"
        )

    return True


def validate_results(results):
    """Validate completed requests and unique identifiers."""

    results = tuple(results)

    identifiers = [
        result.request.request_id
        for result in results
    ]

    if len(set(identifiers)) != len(identifiers):
        raise ValueError(
            "Duplicate request identifiers"
        )

    for result in results:
        validate_result(result)

    return results


def latency_distributions(results):
    """Return request-weighted and token-weighted metrics."""

    results = validate_results(results)

    ttft = [
        result.ttft_ns / NS_PER_MS
        for result in results
    ]

    tpot = [
        result.tpot_ns / NS_PER_MS
        for result in results
        if result.tpot_ns is not None
    ]

    itl = [
        value / NS_PER_MS
        for result in results
        for value in result.inter_token_latencies_ns
    ]

    e2e = [
        result.e2e_latency_ns / NS_PER_MS
        for result in results
    ]

    return {
        "ttft_ms": distribution_statistics(ttft),
        "tpot_ms": distribution_statistics(tpot),
        "itl_ms": distribution_statistics(itl),
        "e2e_latency_ms": distribution_statistics(e2e),
        "single_token_requests": sum(
            result.generated_tokens == 1
            for result in results
        ),
        "undefined_tpot_requests": (
            len(results) - len(tpot)
        ),
        "itl_weighting": "token_pair",
        "tpot_weighting": "request",
    }


def latency_decomposition(results):
    """Aggregate request-level latency components."""

    results = validate_results(results)

    fields = {
        "prefill_queueing": "prefill_queueing_ns",
        "prefill_service": "prefill_service_ns",
        "cache_handoff": "handoff_latency_ns",
        "decode_queueing": "decode_queueing_ns",
        "decode_service": "decode_service_ns",
    }

    totals = {
        name: math.fsum(
            getattr(result, attribute)
            for result in results
        ) / NS_PER_MS
        for name, attribute in fields.items()
    }

    total_latency = math.fsum(
        result.e2e_latency_ns
        for result in results
    ) / NS_PER_MS

    return {
        "request_count": len(results),
        "total_request_latency_ms": total_latency,
        "components": {
            name: {
                "total_ms": value,
                "mean_ms": (
                    value / len(results)
                    if results
                    else None
                ),
                "share_percent": (
                    100.0 * value / total_latency
                    if total_latency
                    else None
                ),
            }
            for name, value in totals.items()
        },
    }


def evaluate_slo(
    results,
    profile,
    observation_duration_ns,
):
    """Calculate SLO attainment and request goodput.

    Single-token requests are evaluated using TTFT only.
    """

    results = validate_results(results)

    if not isinstance(profile, SLOProfile):
        raise ValueError(
            "Expected SLOProfile"
        )

    duration = validate_nonnegative(
        "observation duration",
        observation_duration_ns,
    )

    if results and duration == 0:
        raise ValueError(
            "Nonempty workload requires positive duration"
        )

    latest = max(
        (
            result.completion_ns
            for result in results
        ),
        default=0.0,
    )

    if duration < latest:
        raise ValueError(
            "Observation window excludes completed requests"
        )

    ttft_met = 0
    tpot_met = 0
    tpot_eligible = 0
    joint_met = 0
    compliant_tokens = 0

    for result in results:

        first_ok = (
            result.ttft_ns / NS_PER_MS
            <= profile.ttft_ms
        )

        ttft_met += int(first_ok)

        if result.tpot_ns is None:

            decode_ok = True

        else:

            tpot_eligible += 1

            decode_ok = (
                result.tpot_ns / NS_PER_MS
                <= profile.tpot_ms
            )

            tpot_met += int(decode_ok)

        if first_ok and decode_ok:

            joint_met += 1
            compliant_tokens += result.generated_tokens

    count = len(results)

    return {
        "profile": profile.snapshot(),
        "request_count": count,
        "ttft_met_requests": ttft_met,
        "tpot_eligible_requests": tpot_eligible,
        "tpot_met_requests": tpot_met,
        "joint_met_requests": joint_met,
        "joint_failed_requests": count - joint_met,
        "ttft_attainment_percent": (
            100.0 * ttft_met / count
            if count
            else None
        ),
        "tpot_attainment_percent": (
            100.0 * tpot_met / tpot_eligible
            if tpot_eligible
            else None
        ),
        "joint_attainment_percent": (
            100.0 * joint_met / count
            if count
            else None
        ),
        "goodput_rps": (
            joint_met * NS_PER_SECOND / duration
            if duration
            else 0.0
        ),
        "compliant_output_tokens": compliant_tokens,
        "compliant_token_throughput_tps": (
            compliant_tokens * NS_PER_SECOND / duration
            if duration
            else 0.0
        ),
    }


def evaluate_engine(
    engine,
    observation_end_ns=None,
    slo_profiles=DEFAULT_SLO_PROFILES,
):
    """Evaluate a completed inference engine."""

    engine.validate()

    results = validate_results(engine.results)

    profiles = tuple(slo_profiles)

    if any(
        not isinstance(profile, SLOProfile)
        for profile in profiles
    ):
        raise ValueError(
            "Invalid SLO profile"
        )

    names = [
        profile.name
        for profile in profiles
    ]

    if len(set(names)) != len(names):
        raise ValueError(
            "Duplicate SLO profile names"
        )

    latest = max(
        (
            result.completion_ns
            for result in results
        ),
        default=0.0,
    )

    end = (
        latest
        if observation_end_ns is None
        else validate_nonnegative(
            "observation end",
            observation_end_ns,
        )
    )

    if end < latest:
        raise ValueError(
            "Observation window excludes completed requests"
        )

    summary = engine.summary(
        observation_end_ns=end
    )

    count = len(results)

    output_tokens = sum(
        result.generated_tokens
        for result in results
    )

    if summary["completed_requests"] != count:
        raise ValueError(
            "Completed request count mismatch"
        )

    if summary["total_output_tokens"] != output_tokens:
        raise ValueError(
            "Output token count mismatch"
        )

    duration = validate_nonnegative(
        "observation duration",
        summary["observation_duration_ns"],
    )

    if not math.isclose(
        duration,
        end,
        rel_tol=1e-12,
        abs_tol=1e-3,
    ):
        raise ValueError(
            "Observation duration mismatch"
        )

    if count and duration == 0:
        raise ValueError(
            "Nonempty workload requires positive duration"
        )

    return {
        "experiment_id": "E06",
        "measurement_type": "simulated",
        "architecture": summary["architecture"],
        "precision": summary["precision"],
        "observation_window": {
            "type": (
                "architecture_completion"
                if observation_end_ns is None
                else "explicit"
            ),
            "start_ns": 0.0,
            "end_ns": end,
            "duration_seconds": (
                duration / NS_PER_SECOND
            ),
            "last_completion_ns": latest,
        },
        "workload": {
            "completed_requests": count,
            "prompt_tokens": sum(
                result.request.prompt_tokens
                for result in results
            ),
            "output_tokens": output_tokens,
            "decode_tokens": sum(
                result.decode_tokens
                for result in results
            ),
        },
        "latency": latency_distributions(results),
        "latency_decomposition": (
            latency_decomposition(results)
        ),
        "throughput": {
            "request_throughput_rps": (
                count * NS_PER_SECOND / duration
                if duration
                else 0.0
            ),
            "output_token_throughput_tps": (
                output_tokens * NS_PER_SECOND / duration
                if duration
                else 0.0
            ),
        },
        "resources": {
            "total_compute_workers": (
                summary["total_compute_workers"]
            ),
            "compute_utilization_percent": (
                summary["utilization_percent"]
            ),
            "prefill_utilization_percent": (
                summary.get(
                    "prefill_utilization_percent"
                )
            ),
            "decode_utilization_percent": (
                summary.get(
                    "decode_utilization_percent"
                )
            ),
            "fabric_utilization_percent": (
                summary["fabric_utilization_percent"]
            ),
            "total_busy_ns": summary["total_busy_ns"],
            "total_capacity_ns": (
                summary["total_capacity_ns"]
            ),
        },
        "communication": {
            "total_transfer_payload_bytes": (
                summary["total_transfer_payload_bytes"]
            ),
            "total_handoff_latency_ms": (
                summary["total_handoff_latency_ns"]
                / NS_PER_MS
            ),
        },
        "slo": {
            profile.name: evaluate_slo(
                results,
                profile,
                duration,
            )
            for profile in profiles
        },
        "engine_summary": summary,
    }
