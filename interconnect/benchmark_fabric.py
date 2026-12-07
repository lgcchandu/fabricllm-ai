"""E05: Reproducible interconnect research experiments."""

import argparse
import itertools
import json
import math
from pathlib import Path
import platform
import sys

from interconnect.pcie_model import (
    PCIeLinkSpec,
    estimate_transfer,
    MiB,
)

from interconnect.cxl_model import (
    CXLMemorySpec,
    compare_local_and_cxl,
)

from interconnect.fabric_scheduler import (
    FabricScheduler,
)

from workloads.fabric_workload import (
    generate_fabric_workload,
)

from evaluation.fabric_metrics import (
    evaluate_schedule,
    summarize_fabric,
)


def write_json(path, data):
    """Atomically write a JSON artifact."""

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    temporary.write_text(
        json.dumps(
            data,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    temporary.replace(path)


def build_analytical_matrix(pilot=False):
    """PCIe generation, width and payload sweep."""

    if pilot:
        generations = (3, 5)
        lanes = (8, 16)
        sizes = (1, 48)
        efficiencies = (0.85,)
    else:
        generations = (3, 4, 5)
        lanes = (4, 8, 16)
        sizes = (1, 4, 12, 24, 48, 96)
        efficiencies = (0.70, 0.85, 0.95)

    return list(itertools.product(
        generations,
        lanes,
        sizes,
        ("float32", "float16"),
        efficiencies,
    ))


def build_cxl_matrix(pilot=False):
    """CXL access-size and device sensitivity sweep."""

    if pilot:
        lanes = (8,)
        sizes = (64, 24 * MiB)
        bandwidths = (25.0,)
        efficiencies = (0.90,)
    else:
        lanes = (4, 8, 16)

        sizes = (
            64,
            4096,
            MiB,
            24 * MiB,
            48 * MiB,
        )

        bandwidths = (
            15.0,
            25.0,
            40.0,
        )

        efficiencies = (
            0.80,
            0.90,
        )

    return list(itertools.product(
        lanes,
        sizes,
        bandwidths,
        efficiencies,
    ))


def build_schedule_matrix(pilot=False):
    """Construct matched scheduling experiments."""

    if pilot:
        workers = (4,)
        loads = (0.5, 1.2)
        seeds = (42,)
    else:
        workers = (1, 4, 8, 16)
        loads = (0.5, 0.9, 1.2)
        seeds = (42, 43, 44, 45, 46)

    return list(itertools.product(
        ("fifo", "sjf", "rr"),
        workers,
        loads,
        ("float32", "float16"),
        seeds,
    ))


def run_analytical(pilot):
    records = []

    for (
        generation,
        lanes,
        original_mib,
        precision,
        efficiency,
    ) in build_analytical_matrix(pilot):

        link = PCIeLinkSpec(
            generation=generation,
            lanes=lanes,
            payload_efficiency=efficiency,
        )

        original_bytes = original_mib * MiB

        payload_bytes = (
            original_bytes // 2
            if precision == "float16"
            else original_bytes
        )

        estimate = estimate_transfer(
            link,
            payload_bytes,
        )

        records.append({
            "experiment_id": "E05-A",
            "measurement_type": "modeled",
            "generation": generation,
            "lanes": lanes,
            "original_payload_mib": original_mib,
            "precision": precision,
            "payload_efficiency": efficiency,
            "payload_bytes": payload_bytes,
            "estimate": estimate,
        })

    return records


def run_cxl(pilot):
    records = []

    for (
        lanes,
        size,
        bandwidth,
        efficiency,
    ) in build_cxl_matrix(pilot):

        device = CXLMemorySpec(
            link=PCIeLinkSpec(
                generation=5,
                lanes=lanes,
                payload_efficiency=0.85,
            ),
            device_bandwidth_gib_s=bandwidth,
            protocol_efficiency=efficiency,
        )

        comparison = compare_local_and_cxl(
            device,
            size,
        )

        records.append({
            "experiment_id": "E05-C",
            "measurement_type": "modeled",
            "lanes": lanes,
            "payload_bytes": size,
            "device_bandwidth_gib_s": bandwidth,
            "protocol_efficiency": efficiency,
            "comparison": comparison,
        })

    return records


def validate_matched_traces(records):
    """Check matched policies and precision variants."""

    groups = {}

    for record in records:
        if record["status"] != "completed":
            continue

        key = (
            record["worker_count"],
            record["offered_load"],
            record["seed"],
        )

        groups.setdefault(key, []).append(record)

    for key, group in groups.items():
        hashes = {
            record["trace_sha256"]
            for record in group
        }

        if len(hashes) != 1:
            raise RuntimeError(
                f"Unmatched workload trace: {key}"
            )

        if len(group) != 6:
            raise RuntimeError(
                f"Incomplete matched group: {key}"
            )

        combinations = {
            (
                record["policy"],
                record["precision"],
            )
            for record in group
        }

        if len(combinations) != 6:
            raise RuntimeError(
                f"Duplicate matched run: {key}"
            )

        fp32 = [
            record["metrics"]["total_payload_bytes"]
            for record in group
            if record["precision"] == "float32"
        ]

        fp16 = [
            record["metrics"]["total_payload_bytes"]
            for record in group
            if record["precision"] == "float16"
        ]

        if (
            len(set(fp32)) != 1
            or len(set(fp16)) != 1
            or fp32[0] != 2 * fp16[0]
        ):
            raise RuntimeError(
                f"Precision accounting mismatch: {key}"
            )

    return len(groups)


def run_scheduling(output_dir, pilot):
    link = PCIeLinkSpec(
        generation=5,
        lanes=16,
        payload_efficiency=0.85,
        fixed_latency_ns=250.0,
    )

    request_count = 50 if pilot else 200

    matrix = build_schedule_matrix(pilot)

    records = []

    for index, (
        policy,
        workers,
        load,
        precision,
        seed,
    ) in enumerate(matrix, start=1):

        record = {
            "experiment_id": "E05-B",
            "measurement_type": "simulated",
            "policy": policy,
            "worker_count": workers,
            "offered_load": load,
            "precision": precision,
            "seed": seed,
            "status": "failed",
        }

        try:
            workload = generate_fabric_workload(
                worker_count=workers,
                offered_load=load,
                precision=precision,
                request_count=request_count,
                seed=seed,
                reference_link=link,
            )

            scheduler = FabricScheduler(
                link=link,
                policy=policy,
                quantum_bytes=MiB,
                chunk_overhead_ns=100.0,
            )

            result = scheduler.simulate(
                workload.requests
            )

            metrics = evaluate_schedule(result)

            if (
                metrics["completed_requests"]
                != request_count
            ):
                raise RuntimeError(
                    "Incomplete transfer workload."
                )

            if (
                metrics["total_payload_bytes"]
                != workload.total_payload_bytes
            ):
                raise RuntimeError(
                    "Payload conservation failed."
                )

            record.update({
                "status": "completed",
                "workload_id": workload.workload_id,
                "trace_sha256": (
                    workload.trace_sha256()
                ),
                "metrics": metrics,
                "schedule": result,
            })

        except Exception as error:
            record["error"] = repr(error)

        records.append(record)

        print(
            f"[{index}/{len(matrix)}] "
            f"{policy} workers={workers} "
            f"load={load} {precision} "
            f"seed={seed}: {record['status']}",
            flush=True,
        )

        # Periodic checkpoint.
        if index % 12 == 0 or index == len(matrix):
            write_json(
                output_dir / "schedule_records.json",
                records,
            )

    return records


def run_benchmark(output_dir, pilot=False):
    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    configuration = {
        "experiment_id": "E05",
        "pilot": pilot,
        "analytical_configurations": len(
            build_analytical_matrix(pilot)
        ),
        "cxl_configurations": len(
            build_cxl_matrix(pilot)
        ),
        "scheduling_runs": len(
            build_schedule_matrix(pilot)
        ),
        "requests_per_simulation": (
            50 if pilot else 200
        ),
        "reference_link": {
            "generation": 5,
            "lanes": 16,
            "payload_efficiency": 0.85,
            "fixed_latency_ns": 250.0,
        },
        "round_robin_quantum_bytes": MiB,
        "chunk_overhead_ns": 100.0,
        "load_definition": (
            "Expected FP32 serialization plus "
            "fixed link setup; excludes dispatch."
        ),
        "worker_count_definition": (
            "Request ownership distribution; "
            "aggregate load is independently fixed."
        ),
    }

    write_json(
        output_dir / "configuration.json",
        configuration,
    )

    write_json(
        output_dir / "environment.json",
        {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "python": sys.version,
        },
    )

    analytical = run_analytical(pilot)

    write_json(
        output_dir / "analytical_records.json",
        analytical,
    )

    cxl = run_cxl(pilot)

    write_json(
        output_dir / "cxl_records.json",
        cxl,
    )

    schedules = run_scheduling(
        output_dir,
        pilot,
    )

    summary = summarize_fabric(schedules)

    summary.update({
        "pilot": pilot,
        "analytical_configurations": len(
            analytical
        ),
        "cxl_configurations": len(cxl),
        "combined_experimental_runs": (
            len(analytical)
            + len(cxl)
            + len(schedules)
        ),
    })

    write_json(
        output_dir / "summary.json",
        summary,
    )

    if summary["failed_runs"]:
        raise RuntimeError(
            "One or more simulations failed."
        )

    summary["matched_trace_groups"] = (
        validate_matched_traces(schedules)
    )

    expected_requests = (
        configuration["scheduling_runs"]
        * configuration["requests_per_simulation"]
    )

    if summary["total_requests"] != expected_requests:
        raise RuntimeError(
            "Request accounting mismatch."
        )

    write_json(
        output_dir / "summary.json",
        summary,
    )

    print(
        json.dumps(summary, indent=2),
        flush=True,
    )

    return summary


def main():
    parser = argparse.ArgumentParser(
        description="E05 interconnect experiments."
    )

    parser.add_argument(
        "--output-dir",
        default="results/simulated/interconnect",
    )

    parser.add_argument(
        "--pilot",
        action="store_true",
    )

    args = parser.parse_args()

    run_benchmark(
        args.output_dir,
        pilot=args.pilot,
    )


if __name__ == "__main__":
    main()
