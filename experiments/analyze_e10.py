"""Statistical analysis and figures for E10."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
import statistics

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from experiments.run_e10 import (
    read_json,
    write_json,
)


TOLERANCE = 1e-9


def describe(values):

    values = list(values)

    defined = [
        float(value)
        for value in values
        if value is not None
    ]

    result = {
        "count": len(defined),
        "undefined": (
            len(values) - len(defined)
        ),
        "mean": None,
        "sample_std": None,
        "minimum": None,
        "maximum": None,
        "positive": 0,
        "negative": 0,
        "ties": 0,
    }

    if not defined:

        return result

    result.update({
        "mean": statistics.mean(defined),
        "sample_std": (
            statistics.stdev(defined)
            if len(defined) > 1
            else 0.0
        ),
        "minimum": min(defined),
        "maximum": max(defined),
        "positive": sum(
            value > TOLERANCE
            for value in defined
        ),
        "negative": sum(
            value < -TOLERANCE
            for value in defined
        ),
        "ties": sum(
            abs(value) <= TOLERANCE
            for value in defined
        ),
    })

    return result


def flatten(record):

    result = {
        "execution_id": record["execution_id"],
        "case_id": record["case_id"],
        "trace_id": record["trace_id"],
        "label": record["label"],
        **record["metadata"],
    }

    for key, value in record[
        "summary"
    ].items():

        if isinstance(
            value,
            (int, float),
        ):

            result[key] = value

    for key, value in record[
        "summary"
    ]["resource_utilization"].items():

        result[
            f"utilization_{key}"
        ] = value

    for key, value in record[
        "summary"
    ]["path_counts"].items():

        result[
            f"path_count_{key}"
        ] = value

    for reference in (
        "vs_static_host",
        "vs_earliest_completion",
    ):

        for key, value in record[
            reference
        ].items():

            result[
                f"{reference}_{key}"
            ] = value

    return result


def group_statistics(records):

    result = {
        "execution_count": len(records),
        "vs_static_host": {},
        "vs_earliest_completion": {},
        "absolute_metrics": {},
    }

    for reference in (
        "vs_static_host",
        "vs_earliest_completion",
    ):

        for metric in records[0][reference]:

            result[reference][metric] = (
                describe(
                    record[reference][metric]
                    for record in records
                )
            )

    for metric in (
        "mean_response_us",
        "p95_response_us",
        "p99_response_us",
        "throughput_rps",
        "deadline_attainment",
        "deadline_goodput_rps",
        "host_service_us",
        "offload_fraction",
        "mean_scheduler_overhead_ns",
    ):

        result["absolute_metrics"][metric] = (
            describe(
                record["summary"][metric]
                for record in records
            )
        )

    return result


def write_csv(path, rows):

    fields = sorted({
        key
        for row in rows
        for key in row
    })

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as stream:

        writer = csv.DictWriter(
            stream,
            fieldnames=fields,
        )

        writer.writeheader()

        writer.writerows(rows)


def save_figure(
    figure,
    directory,
    name,
):

    figure.tight_layout()

    for extension in (
        "png",
        "pdf",
    ):

        figure.savefig(
            directory
            / f"{name}.{extension}",
            dpi=180,
            bbox_inches="tight",
        )

    plt.close(figure)


def policy_figure(
    groups,
    directory,
    metric,
    reference,
    title,
    ylabel,
    name,
):

    labels = list(groups)

    values = [
        groups[label][reference][metric]["mean"]
        for label in labels
    ]

    figure, axis = plt.subplots(
        figsize=(10, 5)
    )

    axis.bar(
        labels,
        values,
    )

    axis.axhline(
        0,
        color="black",
        linewidth=0.8,
    )

    axis.set_title(title)

    axis.set_ylabel(ylabel)

    axis.tick_params(
        axis="x",
        rotation=30,
    )

    save_figure(
        figure,
        directory,
        name,
    )


def sensitivity_figure(
    records,
    factor,
    metric,
    directory,
    name,
):

    groups = defaultdict(list)

    for record in records:

        if record["label"].startswith(
            "ablation_"
        ):

            continue

        groups[
            (
                record["label"],
                record["metadata"][factor],
            )
        ].append(
            record["summary"][metric]
        )

    levels = sorted({
        key[1]
        for key in groups
    })

    labels = sorted({
        key[0]
        for key in groups
    })

    figure, axis = plt.subplots(
        figsize=(10, 5)
    )

    for label in labels:

        values = [
            statistics.mean(
                groups[(label, level)]
            )
            for level in levels
        ]

        axis.plot(
            [str(level) for level in levels],
            values,
            marker="o",
            label=label,
        )

    axis.set_xlabel(factor)

    axis.set_ylabel(metric)

    axis.legend(
        fontsize=8
    )

    save_figure(
        figure,
        directory,
        name,
    )


def analyze(output_dir):

    output_dir = Path(output_dir)

    summary = read_json(
        output_dir / "summary.json.gz"
    )

    records = summary[
        "execution_index"
    ]

    rows = [
        flatten(record)
        for record in records
    ]

    write_csv(
        output_dir / "fabric_metrics.csv",
        rows,
    )

    by_policy = defaultdict(list)

    for record in records:

        by_policy[
            record["label"]
        ].append(record)

    groups = {
        label: group_statistics(items)
        for label, items in by_policy.items()
    }

    sensitivity = {}

    for factor in (
        "host_cores",
        "dma_a_gbps",
        "network_gbps",
        "precisions",
        "offered_loads",
        "distributions",
        "conditions",
    ):

        factor_groups = defaultdict(list)

        for record in records:

            key = (
                record["label"]
                + "|"
                + str(
                    record["metadata"][factor]
                )
            )

            factor_groups[key].append(
                record
            )

        sensitivity[factor] = {
            key: group_statistics(items)
            for key, items in (
                factor_groups.items()
            )
        }

    primary = [
        record
        for record in records
        if not record["label"].startswith(
            "ablation_"
        )
    ]

    adaptive = by_policy["adaptive"]

    best = max(
        adaptive,
        key=lambda item: item[
            "vs_earliest_completion"
        ]["mean_response_us_improvement_pct"],
    )

    worst = min(
        adaptive,
        key=lambda item: item[
            "vs_earliest_completion"
        ]["mean_response_us_improvement_pct"],
    )

    # Match ablation variants to the complete
    # adaptive policy on identical case IDs.

    complete = {
        record["case_id"]: record
        for record in adaptive
    }

    ablation = {}

    for label, items in by_policy.items():

        if not label.startswith(
            "ablation_"
        ):

            continue

        latency_changes = []

        deadline_changes = []

        for item in items:

            reference = complete[
                item["case_id"]
            ]["summary"]

            candidate = item["summary"]

            latency_changes.append(
                100.0 * (
                    reference["mean_response_us"]
                    - candidate["mean_response_us"]
                )
                / reference["mean_response_us"]
            )

            deadline_changes.append(
                100.0 * (
                    candidate["deadline_attainment"]
                    - reference["deadline_attainment"]
                )
            )

        ablation[label] = {
            "matched_cases": len(items),
            "mean_response_improvement_pct": (
                describe(latency_changes)
            ),
            "deadline_attainment_change_pp": (
                describe(deadline_changes)
            ),
        }

    report = {
        "experiment_id": "E10",
        "mode": summary["mode"],
        "counts": summary["counts"],
        "unique_workload_traces": (
            summary["unique_workload_traces"]
        ),
        "policy_statistics": groups,
        "sensitivity": sensitivity,
        "ablation_statistics": ablation,
        "best_adaptive_vs_earliest": best,
        "worst_adaptive_vs_earliest": worst,
        "limitations": [
            "Reservation-based simulation",
            "Illustrative resource coefficients",
            "Repeated matched workload traces",
            "Descriptive statistics only",
            "Scheduler overhead excluded from simulated latency",
            "No physical accelerator measurements",
        ],
    }

    write_json(
        output_dir / "statistical_report.json",
        report,
    )

    figures = output_dir / "figures"

    figures.mkdir(exist_ok=True)

    primary_groups = {
        label: group
        for label, group in groups.items()
        if not label.startswith("ablation_")
    }

    policy_figure(
        primary_groups,
        figures,
        "mean_response_us_improvement_pct",
        "vs_static_host",
        "Mean response versus static host",
        "Improvement (%)",
        "mean_response_comparison",
    )

    policy_figure(
        primary_groups,
        figures,
        "p95_response_us_improvement_pct",
        "vs_static_host",
        "P95 response versus static host",
        "Improvement (%)",
        "tail_latency_comparison",
    )

    policy_figure(
        primary_groups,
        figures,
        "throughput_rps_improvement_pct",
        "vs_static_host",
        "Throughput versus static host",
        "Improvement (%)",
        "throughput_comparison",
    )

    policy_figure(
        primary_groups,
        figures,
        "deadline_attainment_change_pp",
        "vs_earliest_completion",
        "Deadline attainment versus earliest completion",
        "Change (percentage points)",
        "deadline_comparison",
    )

    sensitivity_figure(
        primary,
        "offered_loads",
        "mean_response_us",
        figures,
        "offered_load_sensitivity",
    )

    sensitivity_figure(
        primary,
        "dma_a_gbps",
        "p95_response_us",
        figures,
        "dma_sensitivity",
    )

    sensitivity_figure(
        primary,
        "conditions",
        "deadline_attainment",
        figures,
        "resource_condition_sensitivity",
    )

    figure, axis = plt.subplots(
        figsize=(10, 5)
    )

    axis.bar(
        list(ablation),
        [
            value[
                "mean_response_improvement_pct"
            ]["mean"]
            for value in ablation.values()
        ],
    )

    axis.axhline(
        0,
        color="black",
        linewidth=0.8,
    )

    axis.set_ylabel(
        "Improvement versus complete adaptive (%)"
    )

    axis.tick_params(
        axis="x",
        rotation=30,
    )

    save_figure(
        figure,
        figures,
        "cost_component_ablation",
    )

    figure, axis = plt.subplots(
        figsize=(10, 5)
    )

    axis.bar(
        list(primary_groups),
        [
            value["absolute_metrics"][
                "mean_scheduler_overhead_ns"
            ]["mean"] / 1000.0
            for value in primary_groups.values()
        ],
    )

    axis.set_ylabel(
        "Measured Python decision overhead (us)"
    )

    axis.tick_params(
        axis="x",
        rotation=30,
    )

    save_figure(
        figure,
        figures,
        "scheduler_overhead",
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
