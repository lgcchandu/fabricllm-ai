"""Statistical evaluation for E04 memory simulations."""

import math
from collections import defaultdict
from statistics import mean, median, stdev


METRICS = (
    "hit_rate_percent",
    "fast_tier_hit_rate_percent",
    "evictions",
    "promotions",
    "demotions",
    "migrations",
    "migration_bytes",
    "resident_bytes",
    "modeled_access_latency_ns",
    "modeled_migration_latency_ns",
    "modeled_recovery_latency_ns",
    "modeled_total_service_ns",
    "modeled_mean_request_latency_ns",
)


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
        raise ValueError("Nonfinite simulation metric.")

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


def validate_record(record):
    if record["measurement_type"] != "simulated":
        raise ValueError("Incorrect measurement type.")

    if record["status"] != "completed":
        raise ValueError("Incomplete simulation.")

    if not record["invariants_valid"]:
        raise ValueError("Memory invariant failure.")

    if record["accesses"] != (
        record["hits"] + record["misses"]
    ):
        raise ValueError("Access accounting mismatch.")

    if record["accesses"] != record["planned_accesses"]:
        raise ValueError("Unexpected access count.")

    if record["recovered_misses"] != record["misses"]:
        raise ValueError("Miss recovery mismatch.")

    if record["allocation_failures"] != 0:
        raise ValueError("Unexpected allocation failure.")

    if record["migrations"] != (
        record["promotions"] + record["demotions"]
    ):
        raise ValueError("Migration accounting mismatch.")

    if sum(record["tier_hits"].values()) != (
        record["hits"]
    ):
        raise ValueError("Tier hit accounting mismatch.")

    if not 0 <= record["hit_rate_percent"] <= 100:
        raise ValueError("Invalid hit rate.")

    expected_hit_rate = (
        100 * record["hits"] / record["accesses"]
    )

    if not math.isclose(
        expected_hit_rate,
        record["hit_rate_percent"],
        abs_tol=1e-9,
    ):
        raise ValueError("Hit rate mismatch.")

    for tier in record["tiers"]:
        if not (
            0 <= tier["used_bytes"]
            <= tier["peak_used_bytes"]
            <= tier["capacity_bytes"]
        ):
            raise ValueError("Tier capacity exceeded.")

    if sum(
        tier["used_bytes"]
        for tier in record["tiers"]
    ) != record["resident_bytes"]:
        raise ValueError("Resident byte mismatch.")

    expected_total = (
        record["modeled_access_latency_ns"]
        + record["modeled_migration_latency_ns"]
        + record["modeled_recovery_latency_ns"]
    )

    if not math.isclose(
        expected_total,
        record["modeled_total_service_ns"],
        rel_tol=1e-9,
    ):
        raise ValueError("Service cost mismatch.")

    expected_mean = (
        expected_total / record["accesses"]
    )

    if not math.isclose(
        expected_mean,
        record["modeled_mean_request_latency_ns"],
        rel_tol=1e-9,
    ):
        raise ValueError("Mean request cost mismatch.")

    for metric in METRICS:
        value = record[metric]

        if not math.isfinite(value) or value < 0:
            raise ValueError(
                f"Invalid metric: {metric}"
            )

    return True


def summarize_hierarchy(records):
    groups = defaultdict(list)
    identifiers = set()
    paired_traces = defaultdict(set)

    for record in records:
        key = (
            record["policy"],
            record["precision"],
            record["pressure"],
            record["distribution"],
        )

        identifier = (*key, record["seed"])

        if identifier in identifiers:
            raise ValueError("Duplicate simulation.")

        identifiers.add(identifier)
        groups[key].append(record)

        if record["status"] == "completed":
            validate_record(record)

            trace_key = (
                record["pressure"],
                record["distribution"],
                record["seed"],
            )

            paired_traces[trace_key].add(
                record["trace_sha256"]
            )

    if any(
        len(hashes) != 1
        for hashes in paired_traces.values()
    ):
        raise ValueError("Unmatched workload traces.")

    configurations = []

    for key, group in sorted(groups.items()):
        policy, precision, pressure, distribution = key

        completed = [
            record
            for record in group
            if record["status"] == "completed"
        ]

        configurations.append({
            "policy": policy,
            "precision": precision,
            "pressure": pressure,
            "distribution": distribution,
            "completed_runs": len(completed),
            "metrics": {
                metric: describe(
                    record[metric]
                    for record in completed
                )
                for metric in METRICS
            },
        })

    indexed = {
        (
            item["policy"],
            item["precision"],
            item["pressure"],
            item["distribution"],
        ): item
        for item in configurations
    }

    precision_comparisons = []

    for item in configurations:
        if item["precision"] != "float32":
            continue

        candidate = indexed.get((
            item["policy"],
            "float16",
            item["pressure"],
            item["distribution"],
        ))

        if candidate is None:
            continue

        base = item["metrics"][
            "modeled_total_service_ns"
        ]["median"]

        reduced = candidate["metrics"][
            "modeled_total_service_ns"
        ]["median"]

        if not base or reduced is None:
            continue

        precision_comparisons.append({
            "policy": item["policy"],
            "pressure": item["pressure"],
            "distribution": item["distribution"],
            "fp32_service_ns": base,
            "fp16_service_ns": reduced,
            "modeled_cost_reduction_percent": (
                100 * (base - reduced) / base
            ),
            "hit_rate_change_percentage_points": (
                candidate["metrics"][
                    "hit_rate_percent"
                ]["median"]
                - item["metrics"][
                    "hit_rate_percent"
                ]["median"]
            ),
        })

    completed = [
        record
        for record in records
        if record["status"] == "completed"
    ]

    return {
        "experiment_id": "E04",
        "measurement_type": "simulated",
        "total_runs": len(records),
        "completed_runs": len(completed),
        "failed_runs": len(records) - len(completed),
        "configuration_count": len(configurations),
        "total_accesses": sum(
            record["accesses"]
            for record in completed
        ),
        "matched_workload_traces": True,
        "configurations": configurations,
        "precision_comparisons": precision_comparisons,
        "limitations": [
            "Synthetic workload traces.",
            "Analytical memory and link parameters.",
            "Assumed backing-store recovery costs.",
            "No concurrent memory requests.",
            "No physical hardware transfers.",
            "Descriptive statistics only.",
        ],
    }
