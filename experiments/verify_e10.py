"""Independent consistency verification for E10."""

import argparse
import csv
import hashlib
import itertools
import math
from collections import defaultdict
from pathlib import Path
import statistics

from experiments.run_e10 import (
    read_json,
    write_json,
    canonical_hash,
)


FACTORS = (
    "host_cores",
    "dma_a_gbps",
    "network_gbps",
    "precisions",
    "offered_loads",
    "distributions",
    "conditions",
    "seeds",
)

ABS_TOL = 1e-7
REL_TOL = 1e-9


def require(condition, message):

    if not condition:

        raise AssertionError(message)


def close(actual, expected):

    require(
        math.isclose(
            actual,
            expected,
            abs_tol=ABS_TOL,
            rel_tol=REL_TOL,
        ),
        f"Mismatch: {actual} != {expected}",
    )


def percentile(values, probability):

    ordered = sorted(values)

    position = (
        len(ordered) - 1
    ) * probability

    lower = int(position)

    upper = min(
        lower + 1,
        len(ordered) - 1,
    )

    return (
        ordered[lower]
        + (position - lower)
        * (
            ordered[upper]
            - ordered[lower]
        )
    )


def verify_execution(
    record,
    trace,
):

    result = record["result"]

    summary = result["summary"]

    requests = trace["requests"]

    rows = result["results"]

    require(
        canonical_hash(requests)
        == trace["trace_sha256"],
        "Invalid trace fingerprint",
    )

    require(
        result["trace_sha256"]
        == trace["trace_sha256"],
        "Execution trace mismatch",
    )

    require(
        len(rows) == len(requests),
        "Request count mismatch",
    )

    require(
        summary["request_count"]
        == len(rows),
        "Summary request count mismatch",
    )

    capacities = {
        "host": record["spec"]["host_cores"],
        "dma_a": record["spec"]["dma_a_engines"],
        "dma_b": record["spec"]["dma_b_engines"],
        "ipu_a": record["spec"]["ipu_a_engines"],
        "ipu_b": record["spec"]["ipu_b_engines"],
        "network": 1,
    }

    resource_history = defaultdict(list)

    busy = defaultdict(float)

    responses = []

    host_services = []

    queueing = []

    deadline_met = 0

    path_counts = {
        "host": 0,
        "offload_a": 0,
        "offload_b": 0,
    }

    for request, row in zip(
        requests,
        rows,
    ):

        for field in (
            "request_id",
            "tenant_id",
            "arrival_us",
            "payload_bytes",
            "deadline_us",
            "priority",
        ):

            require(
                request[field] == row[field],
                f"Request mismatch: {field}",
            )

        path = row["path"]

        require(
            path in path_counts,
            "Unknown execution path",
        )

        path_counts[path] += 1

        if path == "host":

            expected_path = [
                "host",
                "network",
            ]

        else:

            suffix = path[-1]

            expected_path = [
                "host",
                f"dma_{suffix}",
                f"ipu_{suffix}",
                "network",
                "host",
            ]

        require(
            [
                item["resource"]
                for item in row["operations"]
            ] == expected_path,
            "Invalid operation sequence",
        )

        ready = request["arrival_us"]

        host_service = 0.0

        waiting = 0.0

        for operation in row["operations"]:

            name = operation["resource"]

            server = operation["server"]

            require(
                0 <= server < capacities[name],
                "Invalid resource server",
            )

            close(
                operation["ready_us"],
                ready,
            )

            start = operation["start_us"]

            end = operation["end_us"]

            require(
                start >= ready - ABS_TOL,
                "Operation starts before ready",
            )

            require(
                end >= start,
                "Negative operation duration",
            )

            service = end - start

            waiting += start - ready

            busy[name] += service

            if name == "host":

                host_service += service

            resource_history[
                (name, server)
            ].append(
                (start, end)
            )

            ready = end

        close(
            ready,
            row["completion_us"],
        )

        response = (
            ready - request["arrival_us"]
        )

        close(
            response,
            row["response_us"],
        )

        close(
            host_service,
            row["host_service_us"],
        )

        close(
            waiting,
            row["queueing_us"],
        )

        met = (
            response <= request["deadline_us"]
        )

        require(
            met == row["deadline_met"],
            "Incorrect deadline classification",
        )

        require(
            row["scheduler_overhead_ns"] >= 0,
            "Negative scheduler overhead",
        )

        deadline_met += int(met)

        responses.append(response)

        host_services.append(host_service)

        queueing.append(waiting)

    for intervals in resource_history.values():

        intervals.sort()

        previous_end = 0.0

        for start, end in intervals:

            require(
                start >= previous_end - ABS_TOL,
                "Overlapping resource operations",
            )

            previous_end = end

    close(
        summary["mean_response_us"],
        statistics.mean(responses),
    )

    for label, probability in (
        ("p50_response_us", 0.50),
        ("p95_response_us", 0.95),
        ("p99_response_us", 0.99),
    ):

        close(
            summary[label],
            percentile(
                responses,
                probability,
            ),
        )

    close(
        summary["max_response_us"],
        max(responses),
    )

    close(
        summary["host_service_us"],
        sum(host_services),
    )

    close(
        summary["mean_queueing_us"],
        statistics.mean(queueing),
    )

    last_completion = max(
        row["completion_us"]
        for row in rows
    )

    duration = (
        last_completion
        - min(
            row["arrival_us"]
            for row in rows
        )
    )

    close(
        summary["duration_us"],
        duration,
    )

    close(
        summary["throughput_rps"],
        len(rows) * 1e6 / duration,
    )

    require(
        summary["deadline_met_count"]
        == deadline_met,
        "Incorrect deadline count",
    )

    close(
        summary["deadline_attainment"],
        deadline_met / len(rows),
    )

    close(
        summary["deadline_goodput_rps"],
        deadline_met * 1e6 / duration,
    )

    require(
        summary["path_counts"] == path_counts,
        "Path count mismatch",
    )

    close(
        summary["offload_fraction"],
        (
            path_counts["offload_a"]
            + path_counts["offload_b"]
        ) / len(rows),
    )

    close(
        summary["mean_scheduler_overhead_ns"],
        statistics.mean(
            row["scheduler_overhead_ns"]
            for row in rows
        ),
    )

    for name, capacity in capacities.items():

        close(
            summary["resource_busy_us"][name],
            busy[name],
        )

        utilization = (
            busy[name]
            / (capacity * last_completion)
        )

        close(
            summary["resource_utilization"][name],
            utilization,
        )

        require(
            -ABS_TOL <= utilization
            <= 1.0 + ABS_TOL,
            "Invalid utilization",
        )

    if record["label"] == "static_host":

        require(
            path_counts["host"] == len(rows),
            "Static host policy violation",
        )

    if record["label"] == "static_offload":

        require(
            path_counts["offload_a"] == len(rows),
            "Static offload policy violation",
        )

    if record["label"] == "round_robin":

        paths = (
            "host",
            "offload_a",
            "offload_b",
        )

        require(
            all(
                row["path"] == paths[i % 3]
                for i, row in enumerate(rows)
            ),
            "Round-robin policy violation",
        )

    return len(rows)


def sha256_file(path):

    digest = hashlib.sha256()

    with path.open("rb") as stream:

        for chunk in iter(
            lambda: stream.read(1024 * 1024),
            b"",
        ):

            digest.update(chunk)

    return digest.hexdigest()


def verify(output_dir):

    output_dir = Path(output_dir)

    configuration = read_json(
        output_dir / "configuration.json"
    )

    config = configuration["configuration"]

    mode = configuration["mode"]

    require(
        canonical_hash(config)
        == configuration["configuration_sha256"],
        "Configuration hash mismatch",
    )

    summary = read_json(
        output_dir / "summary.json.gz"
    )

    mode_config = config[mode]

    expected_cases = set(
        itertools.product(
            *[
                mode_config[key]
                for key in FACTORS
            ]
        )
    )

    actual_cases = defaultdict(set)

    case_ids = {}

    case_summaries = defaultdict(dict)

    seen = set()

    verified_requests = 0

    traces = {}

    index = summary["execution_index"]

    for entry in index:

        execution_id = entry["execution_id"]

        require(
            execution_id not in seen,
            "Duplicate execution ID",
        )

        seen.add(execution_id)

        record = read_json(
            output_dir
            / "executions"
            / f"{execution_id}.json.gz"
        )

        for field in (
            "execution_id",
            "case_id",
            "trace_id",
            "label",
            "metadata",
        ):

            require(
                record[field] == entry[field],
                f"Index mismatch: {field}",
            )

        trace_id = record["trace_id"]

        if trace_id not in traces:

            traces[trace_id] = read_json(
                output_dir
                / "traces"
                / f"{trace_id}.json.gz"
            )

        verified_requests += verify_execution(
            record,
            traces[trace_id],
        )

        require(
            entry["summary"]
            == record["result"]["summary"],
            "Indexed summary mismatch",
        )

        metadata = record["metadata"]

        case = tuple(
            metadata[key]
            for key in FACTORS
        )

        label = record["label"]

        require(
            label not in actual_cases[case],
            "Duplicate policy execution",
        )

        actual_cases[case].add(label)

        case_id = record["case_id"]

        if case in case_ids:

            require(
                case_ids[case] == case_id,
                "Case ID mismatch",
            )

        else:

            case_ids[case] = case_id

        case_summaries[case_id][label] = (
            entry
        )

    require(
        set(actual_cases) == expected_cases,
        "Factorial coverage mismatch",
    )

    for case, labels in actual_cases.items():

        metadata = dict(
            zip(FACTORS, case)
        )

        expected_labels = set(
            config["policies"]
        )

        filters = mode_config[
            "ablation_filter"
        ]

        if all(
            metadata[key] in values
            for key, values in filters.items()
        ):

            expected_labels.update(
                f"ablation_{name}"
                for name in config[
                    "ablation_variants"
                ]
            )

        require(
            labels == expected_labels,
            "Policy coverage mismatch",
        )

    for entries in case_summaries.values():

        require(
            len({
                item["trace_id"]
                for item in entries.values()
            }) == 1,
            "Unmatched case workloads",
        )

        for label, entry in entries.items():

            for reference, baseline_label in (
                (
                    "vs_static_host",
                    config["baseline"],
                ),
                (
                    "vs_earliest_completion",
                    config["adaptive_reference"],
                ),
            ):

                baseline = entries[
                    baseline_label
                ]["summary"]

                candidate = entry["summary"]

                for metric, value in entry[
                    reference
                ].items():

                    if metric == (
                        "deadline_attainment_change_pp"
                    ):

                        close(
                            value,
                            100.0 * (
                                candidate[
                                    "deadline_attainment"
                                ]
                                - baseline[
                                    "deadline_attainment"
                                ]
                            ),
                        )

                        continue

                    field = metric.removesuffix(
                        "_improvement_pct"
                    )

                    base = baseline[field]

                    new = candidate[field]

                    if base == 0:

                        require(
                            value is None,
                            "Undefined metric mismatch",
                        )

                        continue

                    direction = (
                        1
                        if field in (
                            "throughput_rps",
                            "deadline_goodput_rps",
                        )
                        else -1
                    )

                    close(
                        value,
                        direction
                        * 100.0
                        * (new - base)
                        / base,
                    )

    expected = configuration[
        "expected_counts"
    ]

    require(
        len(index)
        == expected["total_executions"],
        "Execution inventory mismatch",
    )

    require(
        verified_requests
        == expected["request_instances"],
        "Request inventory mismatch",
    )

    require(
        len(traces)
        == summary["unique_workload_traces"],
        "Trace inventory mismatch",
    )

    require(
        len(list(
            (output_dir / "executions").glob(
                "*.json.gz"
            )
        )) == len(index),
        "Unexpected execution files",
    )

    require(
        len(list(
            (output_dir / "traces").glob(
                "*.json.gz"
            )
        )) == len(traces),
        "Unexpected trace files",
    )

    report = read_json(
        output_dir / "statistical_report.json"
    )

    csv_groups = defaultdict(list)

    csv_ids = set()

    with (
        output_dir / "fabric_metrics.csv"
    ).open(
        encoding="utf-8",
        newline="",
    ) as stream:

        for row in csv.DictReader(stream):

            require(
                row["execution_id"] not in csv_ids,
                "Duplicate CSV execution",
            )

            csv_ids.add(
                row["execution_id"]
            )

            csv_groups[row["label"]].append(
                float(
                    row[
                        "vs_earliest_completion_"
                        "mean_response_us_improvement_pct"
                    ]
                )
            )

    require(
        csv_ids == seen,
        "CSV execution inventory mismatch",
    )

    for label, values in csv_groups.items():

        close(
            statistics.mean(values),
            report["policy_statistics"][label][
                "vs_earliest_completion"
            ][
                "mean_response_us_improvement_pct"
            ]["mean"],
        )

    figures = list(
        (output_dir / "figures").glob("*")
    )

    require(
        len(figures) == 18,
        "Unexpected figure inventory",
    )

    require(
        all(
            item.stat().st_size > 0
            for item in figures
        ),
        "Empty research figure",
    )

    verification = {
        "experiment_id": "E10",
        "mode": mode,
        "passed": True,
        "verified_executions": len(index),
        "verified_requests": verified_requests,
        "verified_unique_traces": len(traces),
        "verified_primary_cases": len(
            expected_cases
        ),
        "verified_figure_files": len(figures),
        "limitations": [
            "Does not independently replay adaptive decisions",
            "Does not independently recompute all E09 service formulas",
            "Does not verify every grouped statistic",
            "Does not validate physical hardware accuracy",
            "Does not visually inspect figure contents",
        ],
    }

    write_json(
        output_dir / "verification.json",
        verification,
    )

    files = []

    for path in sorted(
        output_dir.rglob("*")
    ):

        if not path.is_file():

            continue

        if path.name == "artifact_manifest.json":

            continue

        files.append({
            "path": str(
                path.relative_to(output_dir)
            ),
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        })

    write_json(
        output_dir / "artifact_manifest.json",
        {
            "file_count": len(files),
            "files": files,
        },
    )

    print(
        "E10 verification passed:",
        len(index),
        "executions;",
        verified_requests,
        "requests",
    )

    return verification


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--output-dir",
        required=True,
    )

    args = parser.parse_args()

    verify(args.output_dir)


if __name__ == "__main__":

    main()
