"""E09 descriptive statistical analysis and visualization."""

import argparse
import csv
from pathlib import Path
import statistics

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from experiments.run_e09 import (
    read_json,
    write_json,
)


TIE_TOLERANCE = 1e-9


METRICS = (
    "mean_response_us",
    "p50_response_us",
    "p95_response_us",
    "p99_response_us",
    "mean_queueing_us",
    "host_service_us",
    "host_copied_bytes",
    "observation_us",
    "throughput_rps",
    "payload_throughput_gbps",
)


POLICIES = (
    "full_offload",
    "batched_offload",
    "adaptive_offload",
)


LABELS = {
    "full_offload": "Full offload",
    "batched_offload": "Batched offload",
    "adaptive_offload": "Adaptive offload",
}


def describe(values):

    valid = [
        float(value)
        for value in values
        if value is not None
    ]

    count = len(valid)

    return {
        "count": count,
        "undefined_count": (
            len(values) - count
        ),
        "mean": (
            statistics.fmean(valid)
            if valid else None
        ),
        "sample_std": (
            statistics.stdev(valid)
            if count > 1 else None
        ),
        "minimum": (
            min(valid)
            if valid else None
        ),
        "maximum": (
            max(valid)
            if valid else None
        ),
        "positive_count": sum(
            value > TIE_TOLERANCE
            for value in valid
        ),
        "negative_count": sum(
            value < -TIE_TOLERANCE
            for value in valid
        ),
        "tie_count": sum(
            abs(value) <= TIE_TOLERANCE
            for value in valid
        ),
    }


def write_csv(path, records):

    if not records:

        raise ValueError(
            "Cannot write empty CSV"
        )

    columns = list(
        records[0].keys()
    )

    with Path(path).open(
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:

        writer = csv.DictWriter(
            handle,
            fieldnames=columns,
        )

        writer.writeheader()

        writer.writerows(records)


def flatten_comparison(record):

    row = {
        "comparison_id": record[
            "comparison_id"
        ],
        "baseline_id": record[
            "baseline_id"
        ],
        "trace_id": record["trace_id"],
        "policy": record["policy"],
        **record["metadata"],
    }

    baseline = record["baseline_summary"]

    candidate = record["candidate_summary"]

    for metric in METRICS:

        row[f"baseline_{metric}"] = (
            baseline[metric]
        )

        row[f"candidate_{metric}"] = (
            candidate[metric]
        )

        row[f"improvement_{metric}_pct"] = (
            record["comparison"][
                "improvements_pct"
            ][metric]
        )

    row["candidate_offload_fraction"] = (
        candidate["offload_fraction"]
    )

    row["candidate_mean_batch_wait_us"] = (
        candidate["mean_batch_wait_us"]
    )

    row["candidate_dma_service_us"] = (
        candidate["dma_service_us"]
    )

    row["candidate_ipu_service_us"] = (
        candidate["ipu_service_us"]
    )

    for resource in (
        "host",
        "dma",
        "ipu",
        "network",
    ):

        row[f"baseline_{resource}_utilization"] = (
            baseline["resources"][
                resource
            ]["utilization"]
        )

        row[f"candidate_{resource}_utilization"] = (
            candidate["resources"][
                resource
            ]["utilization"]
        )

    return row


def summarize_rows(rows):

    return {
        "comparison_count": len(rows),
        "metrics": {
            metric: describe(
                [
                    row[
                        f"improvement_{metric}_pct"
                    ]
                    for row in rows
                ]
            )
            for metric in METRICS
        },
        "offload_fraction": describe(
            [
                row[
                    "candidate_offload_fraction"
                ]
                for row in rows
            ]
        ),
    }


def group_statistics(rows, factor):

    values = sorted(
        {
            row[factor]
            for row in rows
        },
        key=str,
    )

    return {
        str(value): summarize_rows(
            [
                row
                for row in rows
                if row[factor] == value
            ]
        )
        for value in values
    }


def save_figure(fig, directory, name):

    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.tight_layout()

    for extension in ("png", "pdf"):

        fig.savefig(
            directory
            / f"{name}.{extension}",
            dpi=180,
            bbox_inches="tight",
        )

    plt.close(fig)


def policy_bar(
    rows,
    metric,
    title,
    ylabel,
    directory,
    filename,
):

    values = []

    for policy in POLICIES:

        selected = [
            row[
                f"improvement_{metric}_pct"
            ]
            for row in rows
            if row["policy"] == policy
            and row[
                f"improvement_{metric}_pct"
            ] is not None
        ]

        values.append(
            statistics.fmean(selected)
            if selected else 0.0
        )

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    bars = ax.bar(
        [LABELS[p] for p in POLICIES],
        values,
    )

    ax.axhline(
        0,
        color="black",
        linewidth=0.8,
    )

    ax.bar_label(
        bars,
        fmt="%.2f",
        padding=3,
    )

    ax.set_title(title)

    ax.set_ylabel(ylabel)

    ax.grid(
        axis="y",
        alpha=0.25,
    )

    save_figure(
        fig,
        directory,
        filename,
    )


def create_figures(
    analytical,
    rows,
    directory,
):

    fig, ax = plt.subplots(
        figsize=(9, 5)
    )

    bandwidths = sorted(
        {
            row["dma_bandwidth_gbps"]
            for row in analytical
        }
    )

    for bandwidth in bandwidths:

        selected = sorted(
            [
                row
                for row in analytical
                if row["dma_bandwidth_gbps"]
                == bandwidth
                and row["batch_size"] == 1
            ],
            key=lambda row: row[
                "payload_bytes"
            ],
        )

        ax.plot(
            [
                row["payload_bytes"] / 1024
                for row in selected
            ],
            [
                row[
                    "amortized_cost_reduction_pct"
                ]
                for row in selected
            ],
            marker="o",
            label=f"{bandwidth} Gbps",
        )

    ax.set_xscale("log")

    ax.axhline(
        0,
        color="black",
        linewidth=0.8,
    )

    ax.set_xlabel("Payload size (KiB)")

    ax.set_ylabel(
        "Amortized cost reduction (%)"
    )

    ax.set_title(
        "Analytical DMA bandwidth sensitivity"
    )

    ax.legend()

    ax.grid(alpha=0.25)

    save_figure(
        fig,
        directory,
        "dma_bandwidth_sensitivity",
    )

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    batch_sizes = sorted(
        {
            row["batch_size"]
            for row in analytical
        }
    )

    values = [
        statistics.fmean(
            row[
                "host_service_reduction_pct"
            ]
            for row in analytical
            if row["batch_size"] == size
        )
        for size in batch_sizes
    ]

    ax.plot(
        batch_sizes,
        values,
        marker="o",
    )

    ax.set_xticks(batch_sizes)

    ax.set_xlabel("Batch size")

    ax.set_ylabel(
        "Mean host service reduction (%)"
    )

    ax.set_title(
        "Analytical submission amortization"
    )

    ax.grid(alpha=0.25)

    save_figure(
        fig,
        directory,
        "batch_amortization",
    )

    policy_bar(
        rows,
        "host_service_us",
        "Modeled host CPU service reduction",
        "Mean reduction (%)",
        directory,
        "host_service_reduction",
    )

    policy_bar(
        rows,
        "p95_response_us",
        "Modeled P95 response latency",
        "Mean reduction (%)",
        directory,
        "tail_latency_comparison",
    )

    policy_bar(
        rows,
        "throughput_rps",
        "Modeled request throughput",
        "Mean improvement (%)",
        directory,
        "throughput_comparison",
    )

    fig, ax = plt.subplots(
        figsize=(9, 5)
    )

    loads = sorted(
        {
            row["offered_load"]
            for row in rows
        }
    )

    for policy in POLICIES:

        values = []

        for load in loads:

            selected = [
                row[
                    "improvement_mean_response_us_pct"
                ]
                for row in rows
                if row["policy"] == policy
                and row["offered_load"] == load
            ]

            values.append(
                statistics.fmean(selected)
            )

        ax.plot(
            loads,
            values,
            marker="o",
            label=LABELS[policy],
        )

    ax.axhline(
        0,
        color="black",
        linewidth=0.8,
    )

    ax.set_xlabel(
        "Reference offered load"
    )

    ax.set_ylabel(
        "Mean response reduction (%)"
    )

    ax.set_title(
        "Offload sensitivity to offered load"
    )

    ax.legend()

    ax.grid(alpha=0.25)

    save_figure(
        fig,
        directory,
        "offered_load_sensitivity",
    )

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    resources = (
        "host",
        "dma",
        "ipu",
        "network",
    )

    width = 0.24

    for index, policy in enumerate(
        POLICIES
    ):

        values = [
            statistics.fmean(
                row[
                    f"candidate_{resource}_utilization"
                ]
                for row in rows
                if row["policy"] == policy
            ) * 100.0
            for resource in resources
        ]

        ax.bar(
            [
                position
                + (index - 1) * width
                for position in range(
                    len(resources)
                )
            ],
            values,
            width=width,
            label=LABELS[policy],
        )

    ax.set_xticks(
        range(len(resources)),
        resources,
    )

    ax.set_ylabel(
        "Mean modeled utilization (%)"
    )

    ax.set_title(
        "Resource utilization by policy"
    )

    ax.legend()

    ax.grid(
        axis="y",
        alpha=0.25,
    )

    save_figure(
        fig,
        directory,
        "resource_utilization",
    )

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    adaptive = [
        row
        for row in rows
        if row["policy"]
        == "adaptive_offload"
    ]

    ax.hist(
        [
            row["candidate_offload_fraction"]
            * 100.0
            for row in adaptive
        ],
        bins=20,
        range=(0, 100),
    )

    ax.set_xlabel(
        "Offloaded requests (%)"
    )

    ax.set_ylabel(
        "Configuration count"
    )

    ax.set_title(
        "Adaptive policy offload decisions"
    )

    save_figure(
        fig,
        directory,
        "adaptive_offload_fraction",
    )


def analyze(output_dir):

    output_dir = Path(output_dir)

    summary = read_json(
        output_dir / "summary.json"
    )

    analytical = read_json(
        output_dir / "analytical.json"
    )

    rows = [
        flatten_comparison(record)
        for record in summary[
            "comparison_index"
        ]
    ]

    write_csv(
        output_dir / "analytical_metrics.csv",
        analytical,
    )

    write_csv(
        output_dir / "contention_metrics.csv",
        rows,
    )

    report = {
        "experiment_id": "E09",
        "mode": summary["mode"],
        "counts": summary["counts"],
        "pooled": summarize_rows(rows),
        "analytical": {
            "host_service_reduction_pct": (
                describe(
                    [
                        row[
                            "host_service_reduction_pct"
                        ]
                        for row in analytical
                    ]
                )
            ),
            "amortized_cost_reduction_pct": (
                describe(
                    [
                        row[
                            "amortized_cost_reduction_pct"
                        ]
                        for row in analytical
                    ]
                )
            ),
        },
        "groups": {
            factor: group_statistics(
                rows,
                factor,
            )
            for factor in (
                "policy",
                "resource_profile",
                "dma_bandwidth_gbps",
                "network_bandwidth_gbps",
                "precision",
                "offered_load",
                "distribution",
            )
        },
        "best_mean_response": max(
            rows,
            key=lambda row: row[
                "improvement_mean_response_us_pct"
            ],
        ),
        "worst_mean_response": min(
            rows,
            key=lambda row: row[
                "improvement_mean_response_us_pct"
            ],
        ),
        "statistical_limitations": [
            "Descriptive statistics only.",
            "Pooled standard deviations span configurations.",
            "Baseline executions and traces are reused.",
            "No independent-observation assumption.",
            "No statistical significance claims.",
        ],
    }

    write_json(
        output_dir / "statistical_report.json",
        report,
    )

    create_figures(
        analytical,
        rows,
        output_dir / "figures",
    )

    print(
        f"Analyzed {len(rows)} comparisons"
    )

    print(
        "Generated 16 research figure files"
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
