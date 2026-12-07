"""E04: Heterogeneous memory hierarchy experiments."""

import argparse
import itertools
import json
import platform
import random
from dataclasses import asdict
from pathlib import Path

from memory.tier_model import (
    GiB,
    default_tier_specs,
)
from memory.hierarchy import MemoryHierarchy
from memory.migration_cost import default_links
from workloads.memory_workload import (
    generate_memory_workload,
)
from evaluation.hierarchy_metrics import (
    summarize_hierarchy,
    validate_record,
)


RECOVERY_BANDWIDTH_GIB_S = 8.0
RECOVERY_FIXED_LATENCY_NS = 100_000.0


def write_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(
            data,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    temporary.replace(path)


def recovery_cost_ns(size_bytes):
    if type(size_bytes) is not int or size_bytes <= 0:
        raise ValueError("Invalid recovery size.")

    return (
        RECOVERY_FIXED_LATENCY_NS
        + size_bytes
        / (RECOVERY_BANDWIDTH_GIB_S * GiB)
        * 1e9
    )


def build_matrix(pilot=False):
    policies = ["fifo", "lru", "lfu"]
    precisions = ["float32", "float16"]

    if pilot:
        pressures = [0.5, 2.0]
        distributions = ["uniform", "zipf"]
        seeds = [42]
        accesses = 500

    else:
        pressures = [0.5, 1.0, 1.5, 2.0]
        distributions = [
            "uniform",
            "zipf",
            "bursty",
        ]
        seeds = [42, 43, 44, 45, 46]
        accesses = 2000

    matrix = list(itertools.product(
        policies,
        precisions,
        pressures,
        distributions,
        seeds,
    ))

    random.Random(42).shuffle(matrix)

    return matrix, accesses


def run_simulation(
    policy,
    precision,
    pressure,
    distribution,
    seed,
    access_count,
    tier_specs=None,
):
    specs = (
        default_tier_specs()
        if tier_specs is None
        else list(tier_specs)
    )

    # Pressure is relative to total hierarchy capacity.
    capacity = sum(
        spec.capacity_bytes
        for spec in specs
    )

    workload = generate_memory_workload(
        reference_capacity_bytes=capacity,
        pressure=pressure,
        precision=precision,
        distribution=distribution,
        access_count=access_count,
        seed=seed,
    )

    hierarchy = MemoryHierarchy(
        tier_specs=specs,
        policy=policy,
        promotion_threshold=3,
        enable_promotion=True,
    )

    catalog = {
        block.block_id: block
        for block in workload.blocks
    }

    recovered_misses = 0
    recovery_latency_ns = 0.0
    recovery_bytes = 0
    recovery_read_latency_ns = 0.0

    # Demand-driven loading:
    # start empty and load blocks on first reference.
    for block_id in workload.accesses:
        result = hierarchy.access(block_id)

        if not result["hit"]:
            block = catalog[block_id]

            tier_name = hierarchy.allocate(
                block_id=block.block_id,
                request_id=block.request_id,
                size_bytes=block.size_bytes,
                precision=block.precision,
            )

            if tier_name is None:
                raise MemoryError(
                    "Cache block cannot fit in hierarchy."
                )

            recovered_misses += 1
            recovery_bytes += block.size_bytes

            recovery_latency_ns += recovery_cost_ns(
                block.size_bytes
            )

            tier = hierarchy.tiers[
                hierarchy.locations[block_id]
            ]

            # Service the recovered request without
            # recording a second logical cache access.
            resident = tier.get(block_id)
            resident.touch(hierarchy.clock)

            recovery_read_latency_ns += (
                tier.spec.access_time_ns(
                    block.size_bytes
                )
            )

    result = hierarchy.summary()

    # Include the service cost of reading newly
    # recovered blocks in the access component.
    result["modeled_access_latency_ns"] += (
        recovery_read_latency_ns
    )

    result["modeled_recovery_latency_ns"] = (
        recovery_latency_ns
    )

    result["modeled_total_service_ns"] = (
        result["modeled_access_latency_ns"]
        + result["modeled_migration_latency_ns"]
        + recovery_latency_ns
    )

    result["modeled_mean_request_latency_ns"] = (
        result["modeled_total_service_ns"]
        / access_count
    )

    fast_hits = (
        result["tier_hits"].get("sram", 0)
        + result["tier_hits"].get("hbm", 0)
    )

    result.update({
        "status": "completed",
        "precision": precision,
        "pressure": pressure,
        "actual_pressure": workload.actual_pressure,
        "distribution": distribution,
        "seed": seed,
        "planned_accesses": access_count,
        "trace_sha256": workload.trace_sha256(),
        "workload_id": workload.workload_id,
        "workload_blocks": len(workload.blocks),
        "workload_logical_bytes": (
            workload.total_logical_bytes
        ),
        "reference_capacity_bytes": capacity,
        "recovered_misses": recovered_misses,
        "recovery_bytes": recovery_bytes,
        "modeled_recovery_read_latency_ns": (
            recovery_read_latency_ns
        ),
        "fast_tier_hit_rate_percent": (
            100 * fast_hits / access_count
        ),
    })

    validate_record(result)

    return result


def run_benchmark(output_dir, pilot=False):
    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    matrix, accesses = build_matrix(pilot)
    specs = default_tier_specs()

    write_json(
        output_dir / "configuration.json",
        {
            "experiment_id": "E04",
            "measurement_type": "simulated",
            "pilot": pilot,
            "planned_runs": len(matrix),
            "accesses_per_run": accesses,
            "initial_state": "empty",
            "loading_strategy": "demand_driven",
            "pressure_reference": (
                "total_hierarchy_capacity_fp32"
            ),
            "promotion_threshold": 3,
            "recovery_bandwidth_gib_s": (
                RECOVERY_BANDWIDTH_GIB_S
            ),
            "recovery_fixed_latency_ns": (
                RECOVERY_FIXED_LATENCY_NS
            ),
            "tiers": [
                asdict(spec)
                for spec in specs
            ],
            "links": [
                {
                    "source": source,
                    "destination": destination,
                    **asdict(link),
                }
                for (source, destination), link
                in default_links().items()
            ],
            "matrix": matrix,
        },
    )

    write_json(
        output_dir / "environment.json",
        {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
        },
    )

    records = []

    for index, configuration in enumerate(matrix, 1):
        policy, precision, pressure, distribution, seed = (
            configuration
        )

        record = {
            "experiment_id": "E04",
            "measurement_type": "simulated",
            "policy": policy,
            "precision": precision,
            "pressure": pressure,
            "distribution": distribution,
            "seed": seed,
            "status": "failed",
        }

        try:
            record.update(
                run_simulation(
                    policy=policy,
                    precision=precision,
                    pressure=pressure,
                    distribution=distribution,
                    seed=seed,
                    access_count=accesses,
                    tier_specs=specs,
                )
            )

        except Exception as exc:
            record["status"] = "failed"
            record["error"] = (
                f"{type(exc).__name__}: {exc}"
            )

        records.append(record)

        write_json(
            output_dir / "records.json",
            records,
        )

        print(
            f"[{index}/{len(matrix)}] "
            f"{policy} {precision} "
            f"pressure={pressure} "
            f"{distribution} seed={seed} "
            f"status={record['status']}",
            flush=True,
        )

        if record["status"] == "failed":
            print(record["error"], flush=True)

    summary = summarize_hierarchy(records)

    summary["planned_runs"] = len(matrix)
    summary["pilot"] = pilot

    write_json(
        output_dir / "summary.json",
        summary,
    )

    if summary["failed_runs"] != 0:
        raise RuntimeError(
            "Hierarchy simulation failed."
        )

    return summary


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--output-dir",
        default="results/simulated/hierarchy",
    )

    parser.add_argument(
        "--pilot",
        action="store_true",
    )

    args = parser.parse_args()

    run_benchmark(
        output_dir=args.output_dir,
        pilot=args.pilot,
    )


if __name__ == "__main__":
    main()
