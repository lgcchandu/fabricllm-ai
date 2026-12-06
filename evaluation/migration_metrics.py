"""Statistical aggregation for KV-cache migration experiments."""

from collections import defaultdict

from evaluation.metrics import describe


def summarize_migration(records):
    groups = defaultdict(list)

    for record in records:
        key = (
            record["prompt_tokens"],
            record["batch_size"],
            record["precision"],
        )

        groups[key].append(record)

    configurations = []

    for (prompt, batch, precision), group in sorted(
        groups.items()
    ):
        completed = [
            record
            for record in group
            if record["status"] == "completed"
        ]

        metrics = {}

        for name in (
            "original_logical_bytes",
            "converted_logical_bytes",
            "payload_bytes",
            "logical_storage_reduction_percent",
            "conversion_ms",
            "serialization_ms",
            "checksum_ms",
            "verification_ms",
            "deserialization_ms",
            "restoration_ms",
            "roundtrip_ms",
            "effective_payload_mib_per_second",
            "maximum_absolute_error",
            "mean_absolute_error",
            "root_mean_squared_error",
            "decode_continuation_ms",
            "token_agreement_percent",
        ):
            metrics[name] = describe(
                record["metrics"].get(name)
                for record in completed
            )

        exact_outputs = sum(
            record["metrics"]["output_equivalence"]
            for record in completed
        )

        exact_caches = sum(
            record["metrics"]["exact_cache_match"]
            for record in completed
        )

        configurations.append(
            {
                "prompt_tokens": prompt,
                "batch_size": batch,
                "precision": precision,
                "attempted_runs": len(group),
                "completed_runs": len(completed),
                "failed_runs": (
                    len(group) - len(completed)
                ),
                "exact_output_matches": exact_outputs,
                "exact_cache_matches": exact_caches,
                "output_equivalence_rate": (
                    exact_outputs / len(completed)
                    if completed
                    else None
                ),
                "metrics": metrics,
            }
        )

    completed = [
        record
        for record in records
        if record["status"] == "completed"
    ]

    fp32 = [
        record
        for record in completed
        if record["precision"] == "float32"
    ]

    fp16 = [
        record
        for record in completed
        if record["precision"] == "float16"
    ]

    comparisons = []

    indexed = {
        (
            group["prompt_tokens"],
            group["batch_size"],
            group["precision"],
        ): group
        for group in configurations
    }

    for (prompt, batch, precision), baseline in sorted(
        indexed.items()
    ):
        if precision != "float32":
            continue

        candidate = indexed.get(
            (prompt, batch, "float16")
        )

        if candidate is None:
            continue

        baseline_bytes = baseline["metrics"][
            "payload_bytes"
        ]["median"]

        candidate_bytes = candidate["metrics"][
            "payload_bytes"
        ]["median"]

        baseline_latency = baseline["metrics"][
            "roundtrip_ms"
        ]["median"]

        candidate_latency = candidate["metrics"][
            "roundtrip_ms"
        ]["median"]

        comparisons.append(
            {
                "prompt_tokens": prompt,
                "batch_size": batch,
                "fp32_payload_bytes": baseline_bytes,
                "fp16_payload_bytes": candidate_bytes,
                "payload_reduction_percent": (
                    100
                    * (baseline_bytes - candidate_bytes)
                    / baseline_bytes
                    if baseline_bytes
                    and candidate_bytes is not None
                    else None
                ),
                "fp32_roundtrip_ms": baseline_latency,
                "fp16_roundtrip_ms": candidate_latency,
                "roundtrip_improvement_percent": (
                    100
                    * (
                        baseline_latency
                        - candidate_latency
                    )
                    / baseline_latency
                    if baseline_latency
                    and candidate_latency is not None
                    else None
                ),
            }
        )

    return {
        "experiment_id": "E02",
        "measurement_type": "measured",
        "transport_type": "local_in_memory",
        "total_runs": len(records),
        "completed_runs": len(completed),
        "failed_runs": len(records) - len(completed),
        "configuration_count": len(configurations),
        "fp32_completed_runs": len(fp32),
        "fp16_completed_runs": len(fp16),
        "fp32_exact_output_matches": sum(
            record["metrics"]["output_equivalence"]
            for record in fp32
        ),
        "fp16_exact_output_matches": sum(
            record["metrics"]["output_equivalence"]
            for record in fp16
        ),
        "all_fp32_exact": (
            bool(fp32)
            and all(
                record["metrics"]["output_equivalence"]
                and record["metrics"]["exact_cache_match"]
                for record in fp32
            )
        ),
        "all_fp16_half_logical_storage": (
            bool(fp16)
            and all(
                record["metrics"][
                    "converted_logical_bytes"
                ] * 2
                == record["metrics"][
                    "original_logical_bytes"
                ]
                for record in fp16
            )
        ),
        "configurations": configurations,
        "precision_comparisons": comparisons,
        "limitations": [
            "Local serialization, not network transfer.",
            "Synthetic token workloads.",
            "FP16 cache restored to FP32 before decoding.",
            "Token agreement is not semantic quality.",
            "Descriptive statistics only.",
        ],
    }
