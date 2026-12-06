"""Descriptive statistics for AI systems experiments."""

import math
import statistics
from collections import defaultdict
from typing import Any


def describe(values) -> dict[str, Any]:
    """Summarize finite numerical observations."""

    observations = []

    for value in values:
        if value is None:
            continue

        if isinstance(value, bool):
            raise ValueError(
                "Boolean values are not measurements."
            )

        number = float(value)

        if not math.isfinite(number):
            raise ValueError(
                "Measurements must be finite."
            )

        observations.append(number)

    count = len(observations)

    if count == 0:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "minimum": None,
            "maximum": None,
            "standard_deviation": None,
        }

    return {
        "count": count,
        "mean": statistics.mean(observations),
        "median": statistics.median(observations),
        "minimum": min(observations),
        "maximum": max(observations),
        "standard_deviation": (
            statistics.stdev(observations)
            if count > 1
            else None
        ),
    }


def relative_improvement(
    baseline: float,
    candidate: float,
    lower_is_better: bool = True,
) -> float:
    """Calculate relative improvement against a valid baseline."""

    baseline = float(baseline)
    candidate = float(candidate)

    if not math.isfinite(baseline):
        raise ValueError("Baseline must be finite.")

    if not math.isfinite(candidate):
        raise ValueError("Candidate must be finite.")

    if baseline <= 0 or candidate < 0:
        raise ValueError(
            "Baseline must be positive and candidate nonnegative."
        )

    difference = (
        baseline - candidate
        if lower_is_better
        else candidate - baseline
    )

    return 100 * difference / baseline


def summarize_profiling(
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Summarize profiling results by workload configuration."""

    groups = defaultdict(list)

    for record in records:
        key = (
            record["prompt_tokens"],
            record["output_tokens"],
        )

        groups[key].append(record)

    configurations = []

    for (prompt, output), group in sorted(
        groups.items()
    ):
        completed = [
            record
            for record in group
            if record["status"] == "completed"
        ]

        measurements = [
            record["metrics"]
            for record in completed
        ]

        metrics = {}

        for name in (
            "prefill_forward_ms",
            "ttft_ms",
            "tpot_ms",
            "generation_ms",
            "output_tokens_per_second",
            "decode_tokens_per_second",
        ):
            metrics[name] = describe(
                measurement.get(name)
                for measurement in measurements
            )

        metrics["final_cache_bytes"] = describe(
            measurement["final_cache"]["logical_bytes"]
            for measurement in measurements
        )

        metrics["sampled_peak_rss_mib"] = describe(
            record["memory"]["sampled_peak_rss_mib"]
            for record in completed
        )

        outputs = [
            measurement["generated_token_ids"]
            for measurement in measurements
        ]

        identical = (
            all(output == outputs[0] for output in outputs)
            if len(outputs) >= 2
            else None
        )

        configurations.append(
            {
                "prompt_tokens": prompt,
                "output_tokens": output,
                "attempted_runs": len(group),
                "completed_runs": len(completed),
                "failed_runs": len(group) - len(completed),
                "identical_repeated_outputs": identical,
                "metrics": metrics,
            }
        )

    completed_count = sum(
        record["status"] == "completed"
        for record in records
    )

    return {
        "experiment_id": "E01",
        "measurement_type": "measured",
        "total_runs": len(records),
        "completed_runs": completed_count,
        "failed_runs": len(records) - completed_count,
        "configuration_count": len(configurations),
        "all_runs_completed": (
            bool(records)
            and completed_count == len(records)
        ),
        "configurations": configurations,
        "statistical_scope": (
            "Exploratory descriptive statistics; "
            "not a significance or tail-latency study."
        ),
    }
