"""E03: Reproducible native memory experiments."""

import argparse
import csv
import hashlib
import json
import platform
import random
import subprocess
from pathlib import Path

from evaluation.native_metrics import (
    summarize_native,
    validate_measurement,
)


KiB = 1024
MiB = 1024 * KiB

FIELDS = [
    "operation",
    "working_set_bytes",
    "threads",
    "iterations",
    "bytes_processed",
    "accesses",
    "elapsed_seconds",
    "bandwidth_gib_per_second",
    "latency_ns",
    "checksum",
]

INTEGER_FIELDS = {
    "working_set_bytes",
    "threads",
    "iterations",
    "bytes_processed",
    "accesses",
    "checksum",
}

FLOAT_FIELDS = {
    "elapsed_seconds",
    "bandwidth_gib_per_second",
    "latency_ns",
}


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


def parse_measurement(output):
    rows = list(
        csv.reader(output.strip().splitlines())
    )

    if len(rows) != 1:
        raise ValueError(
            "Expected one measurement row."
        )

    if len(rows[0]) != len(FIELDS):
        raise ValueError(
            "Unexpected measurement field count."
        )

    record = dict(zip(FIELDS, rows[0]))

    for field in INTEGER_FIELDS:
        record[field] = int(record[field])

    for field in FLOAT_FIELDS:
        record[field] = float(record[field])

    validate_measurement(record)

    return record


def run_native(
    executable,
    operation,
    size,
    threads,
    seed,
):
    result = subprocess.run(
        [
            str(executable),
            operation,
            str(size),
            str(threads),
            str(seed),
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    if result.returncode != 0:
        raise RuntimeError(
            result.stderr.strip()
            or "Native benchmark failed."
        )

    measurement = parse_measurement(
        result.stdout
    )

    expected = (
        operation,
        size,
        threads,
    )

    actual = (
        measurement["operation"],
        measurement["working_set_bytes"],
        measurement["threads"],
    )

    if actual != expected:
        raise ValueError(
            "Returned configuration mismatch."
        )

    return measurement


def build_matrix(pilot=False):
    if pilot:
        sizes = [
            16 * KiB,
            1 * MiB,
            24 * MiB,
        ]

        threads = [1, 2]
        repetitions = 2

    else:
        sizes = [
            16 * KiB,
            64 * KiB,
            256 * KiB,
            1 * MiB,
            4 * MiB,
            24 * MiB,
            48 * MiB,
            128 * MiB,
        ]

        threads = [1, 2, 4]
        repetitions = 5

    configurations = []

    for size in sizes:
        for operation in ("read", "write", "copy"):
            for count in threads:
                configurations.append(
                    (operation, size, count)
                )

        configurations.append(
            ("random_latency", size, 1)
        )

    return configurations, repetitions


def write_csv(path, records):
    columns = [
        "experiment_id",
        "measurement_type",
        "repetition",
        "seed",
        "status",
        *FIELDS,
        "error",
    ]

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8",
    ) as output:
        writer = csv.DictWriter(
            output,
            fieldnames=columns,
            extrasaction="ignore",
        )

        writer.writeheader()
        writer.writerows(records)


def run_benchmark(
    executable,
    output_dir,
    pilot=False,
):
    executable = Path(executable).resolve()
    output_dir = Path(output_dir)

    if not executable.is_file():
        raise FileNotFoundError(executable)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    configurations, repetitions = build_matrix(
        pilot
    )

    seed = 42
    rng = random.Random(seed)

    # Randomize configuration order reproducibly.
    rng.shuffle(configurations)

    planned = len(configurations) * repetitions

    write_json(
        output_dir / "configuration.json",
        {
            "experiment_id": "E03",
            "pilot": pilot,
            "seed": seed,
            "repetitions": repetitions,
            "warmup_runs_per_configuration": 1,
            "planned_runs": planned,
            "configuration_count": len(
                configurations
            ),
            "configuration_order": [
                {
                    "operation": op,
                    "working_set_bytes": size,
                    "threads": threads,
                }
                for op, size, threads
                in configurations
            ],
            "executable_sha256": hashlib.sha256(
                executable.read_bytes()
            ).hexdigest(),
        },
    )

    write_json(
        output_dir / "environment.json",
        {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "processor": platform.processor(),
        },
    )

    records = []
    warmups = []

    print(
        f"Planned measured runs: {planned}",
        flush=True,
    )

    for operation, size, threads in configurations:
        warmup = {
            "operation": operation,
            "working_set_bytes": size,
            "threads": threads,
            "seed": seed,
            "status": "failed",
        }

        try:
            warmup.update(
                run_native(
                    executable,
                    operation,
                    size,
                    threads,
                    seed,
                )
            )

            warmup["status"] = "completed"

        except Exception as exc:
            warmup["error"] = (
                f"{type(exc).__name__}: {exc}"
            )

        warmups.append(warmup)

        write_json(
            output_dir / "warmups.json",
            warmups,
        )

        for repetition in range(repetitions):
            run_seed = seed + repetition

            record = {
                "experiment_id": "E03",
                "measurement_type": "measured",
                "operation": operation,
                "working_set_bytes": size,
                "threads": threads,
                "repetition": repetition,
                "seed": run_seed,
                "status": "failed",
            }

            if warmup["status"] != "completed":
                record["status"] = "skipped"
                record["error"] = warmup.get(
                    "error",
                    "Warmup failed.",
                )

            else:
                try:
                    measurement = run_native(
                        executable,
                        operation,
                        size,
                        threads,
                        run_seed,
                    )

                    record.update(measurement)
                    record["status"] = "completed"

                except Exception as exc:
                    record["error"] = (
                        f"{type(exc).__name__}: {exc}"
                    )

            records.append(record)

            write_json(
                output_dir / "records.json",
                records,
            )

            print(
                f"[{len(records)}/{planned}] "
                f"{operation} "
                f"bytes={size} "
                f"threads={threads} "
                f"status={record['status']}",
                flush=True,
            )

            if record["status"] != "completed":
                print(
                    record.get("error", ""),
                    flush=True,
                )

    write_csv(
        output_dir / "records.csv",
        records,
    )

    summary = summarize_native(records)

    summary["planned_runs"] = planned
    summary["pilot"] = pilot

    write_json(
        output_dir / "summary.json",
        summary,
    )

    if (
        len(records) != planned
        or summary["failed_runs"] != 0
        or any(
            record["status"] != "completed"
            for record in warmups
        )
    ):
        raise RuntimeError(
            "Native experiment validation failed."
        )

    print(
        f"Validated {planned} native measurements.",
        flush=True,
    )

    return summary


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--executable",
        default="build/native/memory_benchmark",
    )

    parser.add_argument(
        "--output-dir",
        default="results/measured/native",
    )

    parser.add_argument(
        "--pilot",
        action="store_true",
    )

    args = parser.parse_args()

    run_benchmark(
        executable=args.executable,
        output_dir=args.output_dir,
        pilot=args.pilot,
    )


if __name__ == "__main__":
    main()
