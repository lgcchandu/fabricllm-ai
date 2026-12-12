"""Analyze and visualize E06 experimental results."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
import statistics

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from experiments.run_e06 import (
    read_json,
    write_json,
)


METRICS = (
    "mean_ttft_improvement_percent",
    "p95_ttft_improvement_percent",
    "mean_tpot_improvement_percent",
    "p95_e2e_improvement_percent",
    "request_throughput_improvement_percent",
    "modeled_standard_goodput_improvement_percent",
    "modeled_standard_attainment_difference_pp",
    "handoff_latency_ms",
)


GROUP_FIELDS = (
    "workers",
    "prefill_percentage",
    "precision",
    "offered_load",
    "distribution",
)


def extract_row(metadata, comparison):

    latency = comparison["latency"]

    native = comparison[
        "architecture_completion_windows"
    ]

    slo = native["slo"][
        "modeled_standard"
    ]["metrics"]

    def improvement(metric, statistic):
        return latency[metric]["statistics"][
            statistic
        ]["percentage_improvement"]

    return {
        **metadata,
        "mean_ttft_improvement_percent": improvement(
            "ttft_ms", "mean"
        ),
        "p95_ttft_improvement_percent": improvement(
            "ttft_ms", "p95"
        ),
        "mean_tpot_improvement_percent": improvement(
            "tpot_ms", "mean"
        ),
        "p95_e2e_improvement_percent": improvement(
            "e2e_latency_ms", "p95"
        ),
        "request_throughput_improvement_percent": (
            native["throughput"][
                "request_throughput_rps"
            ]["percentage_improvement"]
        ),
        "modeled_standard_goodput_improvement_percent": (
            slo["goodput_rps"][
                "percentage_improvement"
            ]
        ),
        "modeled_standard_attainment_difference_pp": (
            slo["joint_attainment_percent"][
                "absolute_difference"
            ]
        ),
        "handoff_latency_ms": (
            comparison["communication"][
                "total_handoff_latency_ms"
            ]["candidate"]
        ),
    }


def signed_statistics(values):

    valid = [
        value
        for value in values
        if value is not None
    ]

    return {
        "count": len(valid),
        "undefined_count": len(values) - len(valid),
        "mean": (
            statistics.fmean(valid)
            if valid else None
        ),
        "sample_std": (
            statistics.stdev(valid)
            if len(valid) > 1 else None
        ),
        "minimum": min(valid) if valid else None,
        "maximum": max(valid) if valid else None,
        "positive_count": sum(
            value > 1e-9 for value in valid
        ),
        "negative_count": sum(
            value < -1e-9 for value in valid
        ),
        "tie_count": sum(
            abs(value) <= 1e-9 for value in valid
        ),
    }


def aggregate_rows(rows):

    groups = defaultdict(list)

    for row in rows:

        key = tuple(
            row[field]
            for field in GROUP_FIELDS
        )

        groups[key].append(row)

    result = []

    for key, group in sorted(groups.items()):

        seeds = [
            row["seed"]
            for row in group
        ]

        if len(set(seeds)) != len(seeds):
            raise ValueError(
                "Duplicate seed within configuration"
            )

        result.append({
            "configuration": dict(
                zip(GROUP_FIELDS, key)
            ),
            "seeds": sorted(seeds),
            "replications": len(seeds),
            "metrics": {
                metric: signed_statistics([
                    row[metric]
                    for row in group
                ])
                for metric in METRICS
            },
        })

    return result


def write_csv(path, rows):

    if not rows:
        raise ValueError("No analysis rows")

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


def plot_allocation_effect(
    rows,
    directory,
    metric,
    ylabel,
    name,
):

    loads = sorted({
        row["offered_load"]
        for row in rows
    })

    allocations = sorted({
        row["prefill_percentage"]
        for row in rows
    })

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    for load in loads:

        means = []

        for allocation in allocations:

            values = [
                row[metric]
                for row in rows
                if row["offered_load"] == load
                and row["prefill_percentage"] == allocation
                and row[metric] is not None
            ]

            means.append(
                statistics.fmean(values)
                if values else float("nan")
            )

        ax.plot(
            allocations,
            means,
            marker="o",
            label=f"Offered load {load}",
        )

    ax.axhline(
        0,
        linestyle="--",
        linewidth=1,
    )

    ax.set_xlabel(
        "Prefill allocation (% of compute workers)"
    )

    ax.set_ylabel(ylabel)

    ax.set_title(
        "E06: descriptive pooled simulation results"
    )

    ax.set_xticks(allocations)
    ax.legend()
    ax.grid(alpha=0.25)

    save_figure(
        fig,
        directory,
        name,
    )


def plot_precision_overhead(rows, directory):

    precisions = sorted({
        row["precision"]
        for row in rows
    })

    values = [
        [
            row["handoff_latency_ms"]
            / row["request_count"]
            for row in rows
            if row["precision"] == precision
        ]
        for precision in precisions
    ]

    fig, ax = plt.subplots(
        figsize=(7, 5)
    )

    ax.boxplot(values)

    ax.set_xticks(
        range(1, len(precisions) + 1),
        precisions,
    )

    ax.set_ylabel(
        "Mean modeled handoff latency (ms/request)"
    )

    ax.set_title(
        "E06: communication overhead by precision"
    )

    ax.grid(
        axis="y",
        alpha=0.25,
    )

    save_figure(
        fig,
        directory,
        "precision_handoff",
    )


def analyze(output_dir):

    output_dir = Path(output_dir)

    summary = read_json(
        output_dir / "summary.json"
    )

    rows = []

    for metadata in summary["records"]:

        record = read_json(
            output_dir / metadata["path"]
        )

        rows.append(
            extract_row(
                metadata,
                record["comparison"],
            )
        )

    groups = aggregate_rows(rows)

    report = {
        "experiment_id": "E06",
        "measurement_type": "simulated",
        "mode": summary["mode"],
        "comparison_count": len(rows),
        "configuration_count": len(groups),
        "statistical_unit": "seed_within_configuration",
        "interpretation": (
            "Descriptive statistics; no hypothesis "
            "testing or significance claims"
        ),
        "groups": groups,
        "pooled_descriptive_statistics": {
            metric: signed_statistics([
                row[metric]
                for row in rows
            ])
            for metric in METRICS
        },
    }

    write_json(
        output_dir / "statistical_report.json",
        report,
    )

    write_csv(
        output_dir / "comparison_metrics.csv",
        rows,
    )

    figures = output_dir / "figures"
    figures.mkdir(exist_ok=True)

    plot_allocation_effect(
        rows,
        figures,
        "mean_ttft_improvement_percent",
        "Mean TTFT improvement (%)",
        "ttft_allocation",
    )

    plot_allocation_effect(
        rows,
        figures,
        "p95_e2e_improvement_percent",
        "P95 E2E latency improvement (%)",
        "tail_latency_allocation",
    )

    plot_allocation_effect(
        rows,
        figures,
        "request_throughput_improvement_percent",
        "Request throughput improvement (%)",
        "throughput_allocation",
    )

    plot_allocation_effect(
        rows,
        figures,
        "modeled_standard_attainment_difference_pp",
        "SLO attainment difference (percentage points)",
        "slo_allocation",
    )

    plot_precision_overhead(
        rows,
        figures,
    )

    print(
        f"Analyzed {len(rows)} comparisons "
        f"across {len(groups)} configurations"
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
