"""E05: Statistical evaluation of fabric simulations."""

from collections import defaultdict
import math
import statistics

from interconnect.fabric_scheduler import (
    validate_schedule,
)


def percentile(values, probability):
    """Calculate a linearly interpolated percentile."""

    values = sorted(float(value) for value in values)

    if not values:
        raise ValueError("Empty metric sample.")

    if not 0 <= probability <= 1:
        raise ValueError("Invalid percentile.")

    if not all(math.isfinite(v) for v in values):
        raise ValueError("Nonfinite metric sample.")

    position = (len(values) - 1) * probability

    lower = math.floor(position)
    upper = math.ceil(position)

    if lower == upper:
        return values[lower]

    fraction = position - lower

    return (
        values[lower]
        + fraction * (
            values[upper] - values[lower]
        )
    )


def describe(values):
    """Return descriptive statistics."""

    values = [float(value) for value in values]

    if not values:
        raise ValueError("Empty metric sample.")

    if not all(math.isfinite(v) for v in values):
        raise ValueError("Nonfinite metric sample.")

    return {
        "count": len(values),
        "mean": statistics.mean(values),
        "median": statistics.median(values),
        "minimum": min(values),
        "maximum": max(values),
        "standard_deviation": (
            statistics.stdev(values)
            if len(values) > 1
            else 0.0
        ),
        "p50": percentile(values, 0.50),
        "p95": percentile(values, 0.95),
        "p99": percentile(values, 0.99),
    }


def jain_fairness(values):
    """Calculate Jain's fairness index."""

    values = [float(value) for value in values]

    if not values:
        raise ValueError("Empty fairness sample.")

    if any(
        not math.isfinite(value)
        or value < 0
        for value in values
    ):
        raise ValueError("Invalid fairness sample.")

    denominator = (
        len(values)
        * sum(value ** 2 for value in values)
    )

    if denominator == 0:
        return None

    return sum(values) ** 2 / denominator


def evaluate_schedule(result):
    """Evaluate one completed fabric simulation."""

    validate_schedule(result)

    records = result["records"]

    bandwidth = result[
        "effective_bandwidth_bytes_s"
    ]

    setup_ns = result["link"]["fixed_latency_ns"]

    dispatch_ns = result["chunk_overhead_ns"]

    response_ms = []
    queueing_ms = []
    service_ms = []
    initial_wait_ms = []
    normalized_slowdowns = []

    worker_scores = defaultdict(list)

    size_groups = {
        "small": [],
        "medium": [],
        "large": [],
    }

    for record in records:
        response = record["response_ns"]

        # Common isolated, nonpreemptive baseline.
        # Includes one setup and one dispatch.
        baseline_ns = (
            record["payload_bytes"]
            / bandwidth
            * 1e9
            + setup_ns
            + dispatch_ns
        )

        slowdown = response / baseline_ns

        response_ms.append(response / 1e6)

        queueing_ms.append(
            record["queueing_ns"] / 1e6
        )

        service_ms.append(
            record["service_ns"] / 1e6
        )

        initial_wait_ms.append(
            record["initial_wait_ns"] / 1e6
        )

        normalized_slowdowns.append(slowdown)

        # Higher score indicates performance closer
        # to the isolated transfer baseline.
        worker_scores[
            record["worker_id"]
        ].append(1.0 / slowdown)

        payload_mib = (
            record["payload_bytes"] / 1024 ** 2
        )

        if payload_mib <= 4:
            group = "small"
        elif payload_mib <= 16:
            group = "medium"
        else:
            group = "large"

        size_groups[group].append(response / 1e6)

    worker_performance = {
        str(worker): statistics.mean(scores)
        for worker, scores in sorted(
            worker_scores.items()
        )
    }

    response = describe(response_ms)

    return {
        "experiment_id": "E05",
        "measurement_type": "simulated",
        "policy": result["policy"],
        "request_count": len(records),
        "completed_requests": (
            result["completed_requests"]
        ),
        "active_worker_count": len(worker_scores),
        "response_latency_ms": response,
        "queueing_latency_ms": describe(
            queueing_ms
        ),
        "service_latency_ms": describe(
            service_ms
        ),
        "initial_wait_ms": describe(
            initial_wait_ms
        ),
        "normalized_slowdown": describe(
            normalized_slowdowns
        ),
        "tail_amplification_p99_p50": (
            response["p99"] / response["p50"]
        ),
        "worker_performance": worker_performance,
        "worker_fairness_index": jain_fairness(
            worker_performance.values()
        ),
        "payload_size_groups": {
            name: describe(values)
            if values else None
            for name, values in size_groups.items()
        },
        "payload_throughput_gib_s": (
            result["payload_throughput_gib_s"]
        ),
        "link_utilization_percent": (
            result["link_utilization_percent"]
        ),
        "peak_queue_depth": (
            result["peak_queue_depth"]
        ),
        "makespan_ms": (
            result["makespan_ns"] / 1e6
        ),
        "busy_ms": result["busy_ns"] / 1e6,
        "idle_ms": result["idle_ns"] / 1e6,
        "total_payload_bytes": (
            result["total_payload_bytes"]
        ),
        "total_chunks": result["total_chunks"],
        "mean_chunks_per_request": (
            result["total_chunks"] / len(records)
        ),
    }


def summarize_fabric(records):
    """Aggregate completed runs across random seeds."""

    groups = defaultdict(list)
    identifiers = set()

    for record in records:
        key = (
            record["policy"],
            record["worker_count"],
            record["offered_load"],
            record["precision"],
        )

        identifier = key + (record["seed"],)

        if identifier in identifiers:
            raise ValueError(
                "Duplicate experimental run."
            )

        identifiers.add(identifier)

        if record["status"] == "completed":
            groups[key].append(record)

    configurations = []

    for key, runs in sorted(groups.items()):
        policy, workers, load, precision = key

        metrics = [
            run["metrics"]
            for run in runs
        ]

        configurations.append({
            "policy": policy,
            "worker_count": workers,
            "offered_load": load,
            "precision": precision,
            "completed_runs": len(runs),
            "seeds": sorted(
                run["seed"] for run in runs
            ),
            "mean_response_ms": describe([
                item["response_latency_ms"]["mean"]
                for item in metrics
            ]),
            "p50_response_ms": describe([
                item["response_latency_ms"]["p50"]
                for item in metrics
            ]),
            "p95_response_ms": describe([
                item["response_latency_ms"]["p95"]
                for item in metrics
            ]),
            "p99_response_ms": describe([
                item["response_latency_ms"]["p99"]
                for item in metrics
            ]),
            "mean_queueing_ms": describe([
                item["queueing_latency_ms"]["mean"]
                for item in metrics
            ]),
            "mean_normalized_slowdown": describe([
                item["normalized_slowdown"]["mean"]
                for item in metrics
            ]),
            "payload_throughput_gib_s": describe([
                item["payload_throughput_gib_s"]
                for item in metrics
            ]),
            "link_utilization_percent": describe([
                item["link_utilization_percent"]
                for item in metrics
            ]),
            "peak_queue_depth": describe([
                item["peak_queue_depth"]
                for item in metrics
            ]),
            "worker_fairness_index": describe([
                item["worker_fairness_index"]
                for item in metrics
            ]),
            "makespan_ms": describe([
                item["makespan_ms"]
                for item in metrics
            ]),
        })

    completed = [
        record for record in records
        if record["status"] == "completed"
    ]

    return {
        "experiment_id": "E05",
        "measurement_type": "simulated",
        "total_runs": len(records),
        "completed_runs": len(completed),
        "failed_runs": len(records) - len(completed),
        "configuration_count": len(configurations),
        "total_requests": sum(
            record["metrics"]["request_count"]
            for record in completed
        ),
        "total_payload_bytes": sum(
            record["metrics"]["total_payload_bytes"]
            for record in completed
        ),
        "configurations": configurations,
        "limitations": [
            "Single shared unidirectional fabric.",
            "Synthetic open-loop arrivals.",
            "Worker count changes ownership, not load.",
            "No packet-level hardware behavior.",
            "Fairness uses normalized worker performance.",
            "Statistics are descriptive, not inferential.",
        ],
    }
