"""E08 descriptive statistical analysis."""

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from experiments.run_e08 import (
    read_json,
    write_json,
)


METRICS = (
    "mean_latency_reduction_percent",
    "p50_latency_reduction_percent",
    "p95_latency_reduction_percent",
    "p99_latency_reduction_percent",
    "mean_queueing_reduction_percent",
    "cpu_service_reduction_percent",
    "host_copy_reduction_percent",
    "payload_throughput_improvement_percent",
    "completion_time_reduction_percent",
)


GROUP_KEYS = (
    "bandwidth_gbps",
    "mtu_bytes",
    "worker_count",
    "offered_load",
    "distribution",
    "precision",
    "candidate_protocol",
    "registration_mode",
)


def signed_statistics(values):
    values = list(values)

    valid = [
        value
        for value in values
        if value is not None
    ]

    tolerance = 1e-9

    return {
        "count": len(valid),
        "undefined_count": (
            len(values) - len(valid)
        ),
        "mean": (
            statistics.mean(valid)
            if valid else None
        ),
        "sample_std": (
            statistics.stdev(valid)
            if len(valid) > 1 else None
        ),
        "minimum": (
            min(valid) if valid else None
        ),
        "maximum": (
            max(valid) if valid else None
        ),
        "positive_count": sum(
            value > tolerance
            for value in valid
        ),
        "negative_count": sum(
            value < -tolerance
            for value in valid
        ),
        "tie_count": sum(
            abs(value) <= tolerance
            for value in valid
        ),
    }


def write_csv(path, rows):
    rows = list(rows)

    if not rows:
        raise ValueError(
            "Cannot write empty CSV"
        )

    with Path(path).open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(rows[0]),
        )

        writer.writeheader()
        writer.writerows(rows)


def flatten_analytical(record):
    transfer = record["transfer"]
    packet = record["packetization"]

    return {
        "record_id": record["record_id"],
        "protocol": record["protocol"],
        "bandwidth_gbps": (
            record["network"][
                "bandwidth_gbps"
            ]
        ),
        "mtu_bytes": packet["mtu_bytes"],
        "registration_mode": (
            transfer["registration_mode"]
        ),
        "payload_bytes": (
            transfer["payload_bytes"]
        ),
        "wire_bytes": transfer["wire_bytes"],
        "packet_count": (
            packet["total_packet_count"]
        ),
        "wire_efficiency_percent": (
            packet["wire_efficiency_percent"]
        ),
        "latency_us": (
            transfer["total_latency_us"]
        ),
        "cpu_service_us": (
            transfer["total_cpu_service_us"]
        ),
        "registration_us": (
            transfer["registration_us"]
        ),
        "payload_goodput_gbps": (
            transfer["payload_goodput_gbps"]
        ),
    }


def flatten_cache(record):
    return {
        **flatten_analytical(record),
        "sequence_length": (
            record["sequence_length"]
        ),
        "precision": record["precision"],
        "bytes_per_token": (
            record["bytes_per_token"]
        ),
    }


def analytical_protocol_comparisons(rows):
    baselines = {}

    def key(row):
        return (
            row["bandwidth_gbps"],
            row["mtu_bytes"],
            row["payload_bytes"],
        )

    for row in rows:
        if (
            row["protocol"] == "tcp"
            and row["registration_mode"]
            == "cached"
        ):
            baselines[key(row)] = row

    comparisons = []

    for row in rows:
        if row["protocol"] == "tcp":
            continue

        baseline = baselines[key(row)]

        comparisons.append({
            **row,
            "baseline_record_id": (
                baseline["record_id"]
            ),
            "latency_reduction_percent": (
                100 * (
                    1 - row["latency_us"]
                    / baseline["latency_us"]
                )
            ),
            "cpu_service_reduction_percent": (
                100 * (
                    1 - row["cpu_service_us"]
                    / baseline["cpu_service_us"]
                )
            ),
        })

    return comparisons


def aggregate_rows(rows):
    grouped = defaultdict(list)

    for row in rows:
        key = tuple(
            row[name]
            for name in GROUP_KEYS
        )

        grouped[key].append(row)

    results = []

    for key, members in sorted(
        grouped.items()
    ):
        seeds = sorted({
            member["seed"]
            for member in members
        })

        if len(seeds) != len(members):
            raise ValueError(
                "Duplicate seed within group"
            )

        results.append({
            "configuration": dict(
                zip(GROUP_KEYS, key)
            ),
            "seeds": seeds,
            "metrics": {
                metric: signed_statistics(
                    member[metric]
                    for member in members
                )
                for metric in METRICS
            },
        })

    return results


def save_figure(fig, directory, name):
    fig.tight_layout()

    for extension in ("png", "pdf"):
        fig.savefig(
            directory
            / f"{name}.{extension}",
            dpi=300,
            bbox_inches="tight",
        )

    plt.close(fig)


def generate_figures(
    analytical,
    cache,
    contention,
    output,
):
    directory = output / "figures"

    directory.mkdir(
        exist_ok=True
    )

    protocols = sorted({
        row["protocol"]
        for row in analytical
    })

    bandwidth = max({
        row["bandwidth_gbps"]
        for row in analytical
    })

    # Figure 1: payload and protocol latency.
    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    for protocol in protocols:
        rows = sorted(
            [
                row for row in analytical
                if row["protocol"] == protocol
                and row["bandwidth_gbps"]
                == bandwidth
                and row["mtu_bytes"] == 1500
                and row["registration_mode"]
                == "cached"
            ],
            key=lambda row: row[
                "payload_bytes"
            ],
        )

        ax.plot(
            [
                row["payload_bytes"] / 1024
                for row in rows
            ],
            [
                row["latency_us"]
                for row in rows
            ],
            marker="o",
            label=protocol,
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Payload (KiB)")
    ax.set_ylabel("Modeled latency (us)")
    ax.set_title(
        f"Protocol latency at {bandwidth} Gbps"
    )
    ax.legend()
    ax.grid(alpha=0.3)

    save_figure(
        fig,
        directory,
        "protocol_latency",
    )

    # Figure 2: registration sensitivity.
    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    for registration in (
        "cached",
        "per_transfer",
    ):
        rows = sorted(
            [
                row for row in analytical
                if row["protocol"] == "rdma_write"
                and row["bandwidth_gbps"]
                == bandwidth
                and row["mtu_bytes"] == 1500
                and row["registration_mode"]
                == registration
            ],
            key=lambda row: row[
                "payload_bytes"
            ],
        )

        ax.plot(
            [
                row["payload_bytes"] / 1024
                for row in rows
            ],
            [
                row["latency_us"]
                for row in rows
            ],
            marker="o",
            label=registration,
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Payload (KiB)")
    ax.set_ylabel("Modeled latency (us)")
    ax.set_title(
        "RDMA Write registration sensitivity"
    )
    ax.legend()
    ax.grid(alpha=0.3)

    save_figure(
        fig,
        directory,
        "registration_sensitivity",
    )

    # Figure 3: MTU and wire efficiency.
    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    for mtu in (1500, 9000):
        rows = sorted(
            [
                row for row in analytical
                if row["protocol"] == "rdma_write"
                and row["bandwidth_gbps"]
                == bandwidth
                and row["mtu_bytes"] == mtu
                and row["registration_mode"]
                == "cached"
            ],
            key=lambda row: row[
                "payload_bytes"
            ],
        )

        ax.plot(
            [
                row["payload_bytes"] / 1024
                for row in rows
            ],
            [
                row["wire_efficiency_percent"]
                for row in rows
            ],
            marker="o",
            label=f"MTU {mtu}",
        )

    ax.set_xscale("log")
    ax.set_xlabel("Payload (KiB)")
    ax.set_ylabel("Wire efficiency (%)")
    ax.set_title(
        "MTU sensitivity"
    )
    ax.legend()
    ax.grid(alpha=0.3)

    save_figure(
        fig,
        directory,
        "mtu_efficiency",
    )

    # Figure 4: precision-aware migration.
    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    for precision in (
        "float32",
        "float16",
    ):
        rows = sorted(
            [
                row for row in cache
                if row["protocol"] == "rdma_write"
                and row["bandwidth_gbps"]
                == bandwidth
                and row["mtu_bytes"] == 1500
                and row["registration_mode"]
                == "cached"
                and row["precision"]
                == precision
            ],
            key=lambda row: row[
                "sequence_length"
            ],
        )

        ax.plot(
            [
                row["sequence_length"]
                for row in rows
            ],
            [
                row["latency_us"]
                for row in rows
            ],
            marker="o",
            label=precision,
        )

    ax.set_xlabel("Sequence length")
    ax.set_ylabel("Modeled latency (us)")
    ax.set_title(
        "KV-cache migration precision"
    )
    ax.legend()
    ax.grid(alpha=0.3)

    save_figure(
        fig,
        directory,
        "cache_precision",
    )

    # Figure 5: contention tail latency.
    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    candidates = sorted({
        row["candidate_protocol"]
        for row in contention
    })

    loads = sorted({
        row["offered_load"]
        for row in contention
    })

    for protocol in candidates:
        means = []

        for load in loads:
            values = [
                row[
                    "p95_latency_reduction_percent"
                ]
                for row in contention
                if row["candidate_protocol"]
                == protocol
                and row["offered_load"] == load
            ]

            means.append(
                statistics.mean(values)
            )

        ax.plot(
            loads,
            means,
            marker="o",
            label=protocol,
        )

    ax.axhline(
        0,
        linestyle="--",
    )
    ax.set_xlabel(
        "Reference offered load"
    )
    ax.set_ylabel(
        "Mean p95 latency reduction (%)"
    )
    ax.set_title(
        "Pooled descriptive contention results"
    )
    ax.legend()
    ax.grid(alpha=0.3)

    save_figure(
        fig,
        directory,
        "contention_tail_latency",
    )

    # Figure 6: CPU service demand.
    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    values = [
        statistics.mean([
            row["cpu_service_reduction_percent"]
            for row in contention
            if row["candidate_protocol"]
            == protocol
        ])
        for protocol in candidates
    ]

    ax.bar(
        candidates,
        values,
    )
    ax.set_ylabel(
        "Mean CPU service reduction (%)"
    )
    ax.set_title(
        "Modeled endpoint CPU service demand"
    )
    ax.grid(
        axis="y",
        alpha=0.3,
    )

    save_figure(
        fig,
        directory,
        "cpu_service_demand",
    )


def analyze(output_dir):
    output = Path(output_dir)

    summary = read_json(
        output / "summary.json"
    )

    analytical = [
        flatten_analytical(record)
        for record in read_json(
            output / "analytical.json"
        )
    ]

    cache = [
        flatten_cache(record)
        for record in read_json(
            output / "cache_migration.json"
        )
    ]

    protocol_comparisons = (
        analytical_protocol_comparisons(
            analytical
        )
    )

    contention = []

    for metadata in summary[
        "comparison_index"
    ]:
        record = read_json(
            output / "comparisons"
            / f"{metadata['record_id']}.json"
        )

        comparison = record[
            "comparison"
        ]

        contention.append({
            **metadata,
            **comparison["metrics"],
            "baseline_mean_latency_us": (
                comparison["baseline_native"][
                    "response_latency_us"
                ]["mean"]
            ),
            "candidate_mean_latency_us": (
                comparison["candidate_native"][
                    "response_latency_us"
                ]["mean"]
            ),
            "baseline_payload_throughput_gbps": (
                comparison["baseline_native"][
                    "payload_throughput_gbps"
                ]
            ),
            "candidate_payload_throughput_gbps": (
                comparison["candidate_native"][
                    "payload_throughput_gbps"
                ]
            ),
        })

    write_csv(
        output / "analytical_metrics.csv",
        analytical,
    )

    write_csv(
        output / "cache_metrics.csv",
        cache,
    )

    write_csv(
        output / "protocol_comparisons.csv",
        protocol_comparisons,
    )

    write_csv(
        output / "contention_metrics.csv",
        contention,
    )

    groups = aggregate_rows(
        contention
    )

    report = {
        "experiment_id": "E08",
        "mode": summary["mode"],
        "analytical_comparison_count": (
            len(protocol_comparisons)
        ),
        "contention_comparison_count": (
            len(contention)
        ),
        "configuration_group_count": (
            len(groups)
        ),
        "analytical_latency_reduction": (
            signed_statistics(
                row["latency_reduction_percent"]
                for row in protocol_comparisons
            )
        ),
        "pooled_contention_statistics": {
            metric: signed_statistics(
                row[metric]
                for row in contention
            )
            for metric in METRICS
        },
        "groups": groups,
        "interpretation": [
            "Descriptive statistics only",
            "No statistical significance claims",
            "Shared baseline reuse",
            "Worker-count labels do not alter "
            "aggregate arrival rates",
            "Repeated configurations are not "
            "independent physical observations",
        ],
    }

    write_json(
        output / "statistical_report.json",
        report,
    )

    generate_figures(
        analytical,
        cache,
        contention,
        output,
    )

    print(
        json.dumps({
            "analytical_comparisons": (
                len(protocol_comparisons)
            ),
            "contention_comparisons": (
                len(contention)
            ),
            "configuration_groups": (
                len(groups)
            ),
            "figure_files": 12,
        }, indent=2)
    )

    return report


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--output-dir",
        required=True,
    )

    args = parser.parse_args()

    analyze(args.output_dir)


if __name__ == "__main__":
    main()
