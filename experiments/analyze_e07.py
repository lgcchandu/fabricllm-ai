"""Analyze E07 deterministic communication experiments."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from experiments.run_e06 import (
    read_json,
    write_json,
)


def write_csv(path, rows):

    if not rows:
        raise ValueError("No records")

    with Path(path).open(
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:

        writer = csv.DictWriter(
            handle,
            fieldnames=list(rows[0]),
        )

        writer.writeheader()
        writer.writerows(rows)


def save_figure(fig, directory, name):

    fig.tight_layout()

    fig.savefig(
        directory / f"{name}.png",
        dpi=300,
        bbox_inches="tight",
    )

    fig.savefig(
        directory / f"{name}.pdf",
        bbox_inches="tight",
    )

    plt.close(fig)


def collective_row(record):

    return {
        "record_id": record["record_id"],
        "operation": record["operation"],
        "algorithm": record["algorithm"],
        "workers": record["workers"],
        "bandwidth_gbps": record["network"][
            "bandwidth_gbps"
        ],
        "message_bytes": record["message_bytes"],
        "communication_steps": record[
            "communication_steps"
        ],
        "critical_path_bytes": record[
            "critical_path_bytes"
        ],
        "startup_seconds": record["startup_seconds"],
        "serialization_seconds": record[
            "serialization_seconds"
        ],
        "total_ms": record["total_ms"],
        "effective_payload_gbps": record[
            "effective_payload_gbps"
        ],
    }


def inference_row(record):

    return {
        "record_id": record["record_id"],
        "workers": record["workers"],
        "precision": record["precision"],
        "algorithm": record["algorithm"],
        "bandwidth_gbps": record["network"][
            "bandwidth_gbps"
        ],
        "overlap_fraction": record[
            "overlap_fraction"
        ],
        "activation_payload_bytes": record[
            "activation_payload_bytes"
        ],
        **record["timing"],
        "modeled_speedup": record[
            "modeled_speedup"
        ],
        "parallel_efficiency_percent": record[
            "parallel_efficiency_percent"
        ],
        "modeled_output_tokens_per_second": record[
            "modeled_output_tokens_per_second"
        ],
        "exposed_communication_share_percent": record[
            "exposed_communication_share_percent"
        ],
    }


def plot_collective_latency(rows, directory):

    workers = max(
        row["workers"] for row in rows
    )

    bandwidth = max(
        row["bandwidth_gbps"] for row in rows
    )

    fig, ax = plt.subplots(figsize=(8, 5))

    for algorithm in ("ring", "tree"):

        selected = sorted(
            [
                row for row in rows
                if row["operation"] == "allreduce"
                and row["algorithm"] == algorithm
                and row["workers"] == workers
                and row["bandwidth_gbps"] == bandwidth
            ],
            key=lambda row: row["message_bytes"],
        )

        ax.plot(
            [
                row["message_bytes"] / 1024
                for row in selected
            ],
            [
                row["total_ms"]
                for row in selected
            ],
            marker="o",
            label=algorithm,
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Message size (KiB)")
    ax.set_ylabel("Modeled latency (ms)")
    ax.set_title(
        f"AllReduce: {workers} workers, "
        f"{bandwidth} Gbps"
    )
    ax.legend()
    ax.grid(alpha=0.25)

    save_figure(
        fig,
        directory,
        "collective_latency",
    )


def plot_scaling(rows, directory, metric, ylabel, name):

    bandwidth = max(
        row["bandwidth_gbps"] for row in rows
    )

    fig, ax = plt.subplots(figsize=(8, 5))

    for algorithm in ("ring", "tree"):

        selected = sorted(
            [
                row for row in rows
                if row["algorithm"] == algorithm
                and row["precision"] == "float32"
                and row["bandwidth_gbps"] == bandwidth
                and row["overlap_fraction"] == 0
            ],
            key=lambda row: row["workers"],
        )

        ax.plot(
            [
                row["workers"]
                for row in selected
            ],
            [
                row[metric]
                for row in selected
            ],
            marker="o",
            label=algorithm,
        )

    ax.set_xlabel("Distributed workers")
    ax.set_ylabel(ylabel)
    ax.set_title(
        f"Analytical inference scaling at "
        f"{bandwidth} Gbps"
    )
    ax.legend()
    ax.grid(alpha=0.25)

    save_figure(
        fig,
        directory,
        name,
    )


def plot_overlap(rows, directory):

    workers = max(
        row["workers"] for row in rows
    )

    bandwidth = min(
        row["bandwidth_gbps"] for row in rows
    )

    fig, ax = plt.subplots(figsize=(8, 5))

    for precision in ("float32", "float16"):

        selected = sorted(
            [
                row for row in rows
                if row["workers"] == workers
                and row["bandwidth_gbps"] == bandwidth
                and row["algorithm"] == "ring"
                and row["precision"] == precision
            ],
            key=lambda row: row["overlap_fraction"],
        )

        ax.plot(
            [
                row["overlap_fraction"] * 100
                for row in selected
            ],
            [
                row["total_ms"]
                for row in selected
            ],
            marker="o",
            label=precision,
        )

    ax.set_xlabel("Assumed overlap (%)")
    ax.set_ylabel("Modeled decode step latency (ms)")
    ax.set_title(
        f"Overlap sensitivity: {workers} workers, "
        f"{bandwidth} Gbps"
    )
    ax.legend()
    ax.grid(alpha=0.25)

    save_figure(
        fig,
        directory,
        "communication_overlap",
    )


def analyze(output_dir):

    directory = Path(output_dir)

    collective = [
        collective_row(record)
        for record in read_json(
            directory / "collective_records.json"
        )
    ]

    inference = [
        inference_row(record)
        for record in read_json(
            directory / "inference_records.json"
        )
    ]

    ring = {}
    tree = {}

    for row in collective:

        if row["operation"] != "allreduce":
            continue

        key = (
            row["workers"],
            row["bandwidth_gbps"],
            row["message_bytes"],
        )

        target = (
            ring if row["algorithm"] == "ring"
            else tree
        )

        target[key] = row["total_ms"]

    if set(ring) != set(tree):
        raise ValueError("Unmatched AllReduce records")

    outcomes = {
        "ring": 0,
        "tree": 0,
        "tie": 0,
    }

    import math

    for key in ring:

        if math.isclose(
            ring[key],
            tree[key],
            rel_tol=1e-12,
            abs_tol=1e-12,
        ):
            outcomes["tie"] += 1

        elif ring[key] < tree[key]:
            outcomes["ring"] += 1

        else:
            outcomes["tree"] += 1

    report = {
        "experiment_id": "E07",
        "measurement_type": "analytical",
        "collective_count": len(collective),
        "inference_count": len(inference),
        "allreduce_algorithm_outcomes": outcomes,
        "maximum_modeled_speedup": max(
            inference,
            key=lambda row: row["modeled_speedup"],
        ),
        "minimum_modeled_speedup": min(
            inference,
            key=lambda row: row["modeled_speedup"],
        ),
        "interpretation": (
            "Deterministic analytical sensitivity "
            "analysis, not measured hardware results"
        ),
    }

    write_json(
        directory / "analysis.json",
        report,
    )

    write_csv(
        directory / "collective_metrics.csv",
        collective,
    )

    write_csv(
        directory / "inference_metrics.csv",
        inference,
    )

    figures = directory / "figures"

    figures.mkdir(exist_ok=True)

    plot_collective_latency(
        collective,
        figures,
    )

    plot_scaling(
        inference,
        figures,
        "modeled_speedup",
        "Modeled speedup",
        "inference_scaling",
    )

    plot_scaling(
        inference,
        figures,
        "parallel_efficiency_percent",
        "Parallel efficiency (%)",
        "parallel_efficiency",
    )

    plot_overlap(
        inference,
        figures,
    )

    print(report)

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
