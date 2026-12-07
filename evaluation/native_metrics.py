"""E03 native memory benchmark validation and aggregation."""

import math
from collections import defaultdict
from statistics import mean, median, stdev


def describe(values):
    values = list(values)

    if not values:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "min": None,
            "max": None,
            "stdev": None,
        }

    if not all(math.isfinite(v) for v in values):
        raise ValueError("Nonfinite measurement.")

    return {
        "count": len(values),
        "mean": mean(values),
        "median": median(values),
        "min": min(values),
        "max": max(values),
        "stdev": (
            stdev(values)
            if len(values) > 1
            else None
        ),
    }


def validate_measurement(record):
    operation = record["operation"]
    size = record["working_set_bytes"]
    threads = record["threads"]
    iterations = record["iterations"]
    elapsed = record["elapsed_seconds"]

    if operation not in (
        "read",
        "write",
        "copy",
        "random_latency",
    ):
        raise ValueError("Unsupported operation.")

    if size <= 0 or threads <= 0 or iterations <= 0:
        raise ValueError("Invalid configuration.")

    if not math.isfinite(elapsed) or elapsed <= 0:
        raise ValueError("Invalid elapsed time.")

    bandwidth = record["bandwidth_gib_per_second"]
    latency = record["latency_ns"]

    if not all(
        math.isfinite(v)
        for v in (bandwidth, latency)
    ):
        raise ValueError("Nonfinite performance metric.")

    if operation == "random_latency":
        accesses = record["accesses"]

        if threads != 1 or accesses <= 0:
            raise ValueError("Invalid latency workload.")

        if record["bytes_processed"] != 0:
            raise ValueError("Invalid latency byte count.")

        expected = elapsed * 1e9 / accesses

        if bandwidth != 0 or latency <= 0:
            raise ValueError("Invalid latency metrics.")

        if not math.isclose(
            latency,
            expected,
            rel_tol=1e-6,
        ):
            raise ValueError("Latency calculation mismatch.")

    else:
        processed = size * iterations

        if record["bytes_processed"] != processed:
            raise ValueError("Byte accounting mismatch.")

        if record["accesses"] != 0:
            raise ValueError("Unexpected access count.")

        expected = processed / (
            elapsed * 1024 ** 3
        )

        if bandwidth <= 0 or latency != 0:
            raise ValueError("Invalid bandwidth metrics.")

        if not math.isclose(
            bandwidth,
            expected,
            rel_tol=1e-6,
        ):
            raise ValueError(
                "Bandwidth calculation mismatch."
            )

    return True


def summarize_native(records):
    groups = defaultdict(list)
    identifiers = set()

    for record in records:
        key = (
            record["operation"],
            record["working_set_bytes"],
            record["threads"],
        )

        identifier = (
            *key,
            record["repetition"],
        )

        if identifier in identifiers:
            raise ValueError(
                "Duplicate experimental record."
            )

        identifiers.add(identifier)
        groups[key].append(record)

    configurations = []

    for (operation, size, threads), group in sorted(
        groups.items()
    ):
        completed = [
            record
            for record in group
            if record["status"] == "completed"
        ]

        for record in completed:
            validate_measurement(record)

        metric = (
            "latency_ns"
            if operation == "random_latency"
            else "bandwidth_gib_per_second"
        )

        configurations.append({
            "operation": operation,
            "working_set_bytes": size,
            "threads": threads,
            "attempted_runs": len(group),
            "completed_runs": len(completed),
            "failed_runs": (
                len(group) - len(completed)
            ),
            "metric_name": metric,
            "performance": describe(
                record[metric]
                for record in completed
            ),
            "elapsed_seconds": describe(
                record["elapsed_seconds"]
                for record in completed
            ),
        })

    indexed = {
        (
            item["operation"],
            item["working_set_bytes"],
            item["threads"],
        ): item
        for item in configurations
    }

    scaling = []

    for item in configurations:
        operation = item["operation"]
        size = item["working_set_bytes"]
        threads = item["threads"]

        if operation == "random_latency" or threads == 1:
            continue

        baseline = indexed.get(
            (operation, size, 1)
        )

        if baseline is None:
            continue

        base = baseline["performance"]["median"]
        candidate = item["performance"]["median"]

        if not base or candidate is None:
            continue

        speedup = candidate / base

        scaling.append({
            "operation": operation,
            "working_set_bytes": size,
            "threads": threads,
            "single_thread_gib_per_second": base,
            "multithread_gib_per_second": candidate,
            "speedup": speedup,
            "parallel_efficiency_percent": (
                100 * speedup / threads
            ),
        })

    completed = [
        record
        for record in records
        if record["status"] == "completed"
    ]

    return {
        "experiment_id": "E03",
        "measurement_type": "measured",
        "total_runs": len(records),
        "completed_runs": len(completed),
        "failed_runs": (
            len(records) - len(completed)
        ),
        "configuration_count": len(configurations),
        "configurations": configurations,
        "thread_scaling": scaling,
        "limitations": [
            "Application-level effective bandwidth.",
            "Copy payload bytes counted once.",
            "Copy buffer footprint is twice payload size.",
            "No controlled CPU affinity.",
            "Shared virtualized execution environment.",
            "No hardware performance counters.",
            "Descriptive statistics only.",
        ],
    }
