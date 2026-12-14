"""Independent E09 software consistency verification."""

import argparse
from collections import defaultdict
import csv
import hashlib
import itertools
import math
from pathlib import Path
import statistics

from experiments.run_e09 import (
    read_json,
    write_json,
    canonical_hash,
)


ABS_TOL = 1e-8

REL_TOL = 1e-9


def require(condition, message):

    if not condition:
        raise AssertionError(message)


def close(actual, expected, message):

    require(
        math.isclose(
            actual,
            expected,
            rel_tol=REL_TOL,
            abs_tol=ABS_TOL,
        ),
        (
            f"{message}: "
            f"{actual} != {expected}"
        ),
    )


def verify_analytical(
    records,
    config,
    mode,
):

    matrix = config[mode]["analytical"]

    expected = set(
        itertools.product(
            matrix["payload_bytes"],
            matrix["dma_bandwidths_gbps"],
            matrix["batch_sizes"],
        )
    )

    observed = set()

    host = config["host"]

    dma = config["dma"]

    ipu = config["ipu"]

    for record in records:

        payload = record["payload_bytes"]

        bandwidth = record[
            "dma_bandwidth_gbps"
        ]

        batch = record["batch_size"]

        key = (
            payload,
            bandwidth,
            batch,
        )

        require(
            key not in observed,
            "Duplicate analytical configuration",
        )

        observed.add(key)

        host_cost = (
            host["setup_us"]
            + payload / 1024
            * host["processing_us_per_kib"]
            + payload
            * host["intermediate_copies"]
            * 8
            / (
                host["memory_bandwidth_gbps"]
                * 1000
            )
        )

        submission = (
            host["submission_us"] / batch
            + host["descriptor_us"]
        )

        completion = (
            host["completion_us"] / batch
            + host["descriptor_us"]
        )

        descriptors = (
            math.ceil(
                payload
                / dma["descriptor_bytes"]
            )
            * dma["traversals"]
        )

        dma_cost = (
            dma["setup_us"]
            * dma["traversals"]
            + payload
            * dma["traversals"]
            * 8
            / (
                bandwidth
                * dma["efficiency"]
                * 1000
            )
            + descriptors
            * dma["descriptor_overhead_us"]
        )

        ipu_cost = (
            ipu["setup_us"]
            + payload / 1024
            * ipu["processing_us_per_kib"]
            + ipu["batch_setup_us"] / batch
        )

        total = (
            submission
            + completion
            + dma_cost
            + ipu_cost
        )

        for field, value in (
            ("host_baseline_us", host_cost),
            ("host_submission_us", submission),
            ("host_completion_us", completion),
            ("dma_us", dma_cost),
            ("ipu_us", ipu_cost),
            ("amortized_service_us", total),
            (
                "host_service_us",
                submission + completion,
            ),
            (
                "host_service_reduction_pct",
                100 * (
                    1
                    - (submission + completion)
                    / host_cost
                ),
            ),
            (
                "amortized_cost_reduction_pct",
                100 * (
                    1 - total / host_cost
                ),
            ),
        ):

            close(
                record[field],
                value,
                field,
            )

    require(
        observed == expected,
        "Analytical factorial mismatch",
    )

    return len(records)


def independent_percentile(
    values,
    probability,
):

    ordered = sorted(values)

    position = (
        len(ordered) - 1
    ) * probability

    low = int(position)

    high = min(
        low + 1,
        len(ordered) - 1,
    )

    return (
        ordered[low]
        + (position - low)
        * (
            ordered[high]
            - ordered[low]
        )
    )


def operation_key(operation):

    return (
        operation["resource"],
        operation["server_id"],
        operation["ready_us"],
        operation["start_us"],
        operation["end_us"],
        operation["service_us"],
    )


def verify_simulation(
    result,
    trace,
    metadata,
    config,
):

    requests = result["requests"]

    summary = result["summary"]

    require(
        [
            row["request"]
            for row in requests
        ] == trace["requests"],
        "Simulation trace mismatch",
    )

    require(
        len(requests)
        == summary["request_count"],
        "Request count mismatch",
    )

    expected_capacities = {
        "host": metadata["host_cores"],
        "dma": metadata["dma_engines"],
        "ipu": metadata["ipu_engines"],
        "network": 1,
    }

    first_arrival = min(
        row["request"]["arrival_us"]
        for row in requests
    )

    last_completion = max(
        row["completion_us"]
        for row in requests
    )

    window = (
        last_completion - first_arrival
    )

    close(
        summary["observation_us"],
        window,
        "Observation window",
    )

    close(
        summary["first_arrival_us"],
        first_arrival,
        "First arrival",
    )

    close(
        summary["last_completion_us"],
        last_completion,
        "Last completion",
    )

    require(
        window > 0,
        "Invalid observation window",
    )

    history_counts = defaultdict(int)

    attributed_shares = defaultdict(float)

    for resource, history in result[
        "resource_history"
    ].items():

        resource_summary = summary[
            "resources"
        ][resource]

        capacity = expected_capacities[
            resource
        ]

        require(
            resource_summary["capacity"]
            == capacity,
            "Resource capacity mismatch",
        )

        previous_end = {}

        previous_ready = -1.0

        busy = 0.0

        for operation in history:

            require(
                operation["resource"]
                == resource,
                "Resource history mismatch",
            )

            server = operation["server_id"]

            require(
                0 <= server < capacity,
                "Invalid server identifier",
            )

            ready = operation["ready_us"]

            start = operation["start_us"]

            end = operation["end_us"]

            service = operation["service_us"]

            require(
                ready <= start + ABS_TOL,
                "Operation started before readiness",
            )

            require(
                service >= 0,
                "Negative resource service",
            )

            require(
                ready + ABS_TOL
                >= previous_ready,
                "FIFO readiness ordering violated",
            )

            require(
                start + ABS_TOL
                >= previous_end.get(
                    server,
                    first_arrival,
                ),
                "Overlapping server operations",
            )

            close(
                end - start,
                service,
                "Resource service duration",
            )

            close(
                operation["queueing_us"],
                start - ready,
                "Resource queueing",
            )

            previous_end[server] = end

            previous_ready = ready

            busy += service

            history_counts[
                operation_key(operation)
            ] += 1

        close(
            resource_summary["busy_us"],
            busy,
            "Resource busy time",
        )

        require(
            resource_summary["operation_count"]
            == len(history),
            "Operation count mismatch",
        )

        close(
            resource_summary["utilization"],
            busy / (capacity * window),
            "Resource utilization",
        )

        require(
            -ABS_TOL
            <= resource_summary["utilization"]
            <= 1 + ABS_TOL,
            "Invalid resource utilization",
        )

    responses = []

    queueing = []

    batches = defaultdict(list)

    offloaded_count = 0

    for row in requests:

        request = row["request"]

        payload = request["payload_bytes"]

        arrival = request["arrival_us"]

        operations = row["operations"]

        response = (
            row["completion_us"] - arrival
        )

        close(
            row["response_us"],
            response,
            "Request response time",
        )

        require(
            response >= 0,
            "Negative response time",
        )

        responses.append(response)

        path = row["execution_path"]

        require(
            path in ("host", "offload"),
            "Unknown execution path",
        )

        expected_stages = (
            [
                "host_processing",
                "network_transfer",
            ]
            if path == "host"
            else [
                "host_submission",
                "ipu_batch_setup",
                "dma_transfer",
                "ipu_processing",
                "network_transfer",
                "host_completion",
            ]
        )

        require(
            [
                operation["stage"]
                for operation in operations
            ] == expected_stages,
            "Invalid operation sequence",
        )

        service_totals = defaultdict(float)

        queue_total = 0.0

        previous_end = arrival

        for operation in operations:

            require(
                operation["ready_us"]
                + ABS_TOL
                >= previous_end,
                "Request dependency violation",
            )

            previous_end = operation["end_us"]

            key = operation_key(operation)

            require(
                key in history_counts,
                "Missing resource operation",
            )

            share = operation[
                "accounting_share"
            ]

            require(
                0 < share <= 1,
                "Invalid accounting share",
            )

            attributed_shares[key] += share

            service_totals[
                operation["resource"]
            ] += (
                operation["service_us"]
                * share
            )

            queue_total += (
                operation["queueing_us"]
            )

        for resource in (
            "host",
            "dma",
            "ipu",
            "network",
        ):

            close(
                row[f"{resource}_service_us"],
                service_totals[resource],
                "Attributed resource service",
            )

        close(
            row["queueing_us"],
            queue_total,
            "Request queueing",
        )

        queueing.append(queue_total)

        expected_network = (
            payload * 8
            / (
                metadata[
                    "network_bandwidth_gbps"
                ]
                * config["network"]["efficiency"]
                * 1000
            )
        )

        close(
            row["network_service_us"],
            expected_network,
            "Network serialization",
        )

        host = config["host"]

        dma = config["dma"]

        ipu = config["ipu"]

        if path == "host":

            expected_host = (
                host["setup_us"]
                + payload / 1024
                * host["processing_us_per_kib"]
                + payload
                * host["intermediate_copies"]
                * 8
                / (
                    host["memory_bandwidth_gbps"]
                    * 1000
                )
            )

            close(
                row["host_service_us"],
                expected_host,
                "Host baseline service",
            )

            require(
                row["host_copied_bytes"]
                == payload
                * host["intermediate_copies"],
                "Host copied-byte mismatch",
            )

            require(
                row["dma_transferred_bytes"]
                == 0,
                "Unexpected host-path DMA",
            )

            close(
                row["completion_us"],
                operations[-1]["end_us"]
                + config["network"][
                    "propagation_us"
                ],
                "Host completion",
            )

        else:

            offloaded_count += 1

            batch_size = row["batch_size"]

            require(
                batch_size >= 1,
                "Invalid batch size",
            )

            batches[row["batch_id"]].append(
                row
            )

            expected_host = (
                (
                    host["submission_us"]
                    + host["completion_us"]
                ) / batch_size
                + 2 * host["descriptor_us"]
            )

            expected_dma = (
                dma["setup_us"]
                * dma["traversals"]
                + payload
                * dma["traversals"]
                * 8
                / (
                    metadata[
                        "dma_bandwidth_gbps"
                    ]
                    * dma["efficiency"]
                    * 1000
                )
                + math.ceil(
                    payload
                    / dma["descriptor_bytes"]
                )
                * dma["traversals"]
                * dma["descriptor_overhead_us"]
            )

            expected_ipu = (
                ipu["setup_us"]
                + payload / 1024
                * ipu["processing_us_per_kib"]
                + ipu["batch_setup_us"]
                / batch_size
            )

            for field, value in (
                (
                    "host_service_us",
                    expected_host,
                ),
                (
                    "dma_service_us",
                    expected_dma,
                ),
                (
                    "ipu_service_us",
                    expected_ipu,
                ),
            ):

                close(
                    row[field],
                    value,
                    field,
                )

            require(
                row["host_copied_bytes"] == 0,
                "Unexpected offload host copy",
            )

            require(
                row["dma_transferred_bytes"]
                == payload * dma["traversals"],
                "DMA byte mismatch",
            )

            close(
                row["completion_us"],
                operations[-1]["end_us"],
                "Offload completion",
            )

    require(
        set(history_counts)
        == set(attributed_shares),
        "Unattributed resource operation",
    )

    for key, count in history_counts.items():

        close(
            attributed_shares[key],
            count,
            "Resource accounting conservation",
        )

    for batch_id, members in batches.items():

        require(
            batch_id is not None,
            "Missing batch identifier",
        )

        for row in members:

            require(
                row["batch_size"] == len(members),
                "Batch membership mismatch",
            )

            close(
                row["completion_us"],
                members[0]["completion_us"],
                "Batch completion barrier",
            )

            close(
                row["batch_wait_us"],
                row["operations"][0]["ready_us"]
                - row["request"]["arrival_us"],
                "Batch formation delay",
            )

            require(
                row["batch_wait_us"]
                <= result["policy"][
                    "batch_timeout_us"
                ] + ABS_TOL,
                "Batch timeout exceeded",
            )

        last_network_arrival = max(
            row["operations"][4]["end_us"]
            + config["network"][
                "propagation_us"
            ]
            for row in members
        )

        for row in members:

            close(
                row["operations"][-1]["ready_us"],
                last_network_arrival,
                "Batch completion readiness",
            )

    require(
        summary["offloaded_count"]
        == offloaded_count,
        "Offloaded request count mismatch",
    )

    require(
        summary["host_count"]
        == len(requests) - offloaded_count,
        "Host request count mismatch",
    )

    close(
        summary["offload_fraction"],
        offloaded_count / len(requests),
        "Offload fraction",
    )

    policy = result["policy"]["policy"]

    if policy == "host_only":

        require(
            offloaded_count == 0,
            "Host-only policy violated",
        )

    if policy in (
        "full_offload",
        "batched_offload",
    ):

        require(
            offloaded_count == len(requests),
            "Full offload policy violated",
        )

    if policy != "batched_offload":

        require(
            all(
                len(members) == 1
                for members in batches.values()
            ),
            "Unexpected batching",
        )

    else:

        require(
            all(
                len(members)
                <= result["policy"]["batch_size"]
                for members in batches.values()
            ),
            "Maximum batch size exceeded",
        )

    close(
        summary["mean_response_us"],
        statistics.fmean(responses),
        "Mean response latency",
    )

    for label, probability in (
        ("p50", 0.50),
        ("p95", 0.95),
        ("p99", 0.99),
    ):

        close(
            summary[f"{label}_response_us"],
            independent_percentile(
                responses,
                probability,
            ),
            f"{label} response latency",
        )

    close(
        summary["mean_queueing_us"],
        statistics.fmean(queueing),
        "Mean queueing",
    )

    close(
        summary["mean_batch_wait_us"],
        statistics.fmean(
            row["batch_wait_us"]
            for row in requests
        ),
        "Mean batch wait",
    )

    for metric in (
        "host_service_us",
        "dma_service_us",
        "ipu_service_us",
        "network_service_us",
        "host_copied_bytes",
        "dma_transferred_bytes",
    ):

        close(
            summary[metric],
            sum(
                row[metric]
                for row in requests
            ),
            "Aggregate " + metric,
        )

    payload_total = sum(
        row["request"]["payload_bytes"]
        for row in requests
    )

    require(
        summary["payload_bytes"]
        == payload_total,
        "Payload conservation failure",
    )

    close(
        summary["throughput_rps"],
        len(requests) * 1_000_000 / window,
        "Request throughput",
    )

    close(
        summary["payload_throughput_gbps"],
        payload_total * 8 / (window * 1000),
        "Payload throughput",
    )

    return len(requests)


def verify_comparison(
    baseline,
    candidate,
    comparison,
):

    require(
        len(baseline["requests"])
        == len(candidate["requests"]),
        "Comparison request count mismatch",
    )

    for left, right in zip(
        baseline["requests"],
        candidate["requests"],
    ):

        require(
            left["request"] == right["request"],
            "Matched request mismatch",
        )

    base = baseline["summary"]

    cand = candidate["summary"]

    for metric, actual in comparison[
        "improvements_pct"
    ].items():

        if base[metric] == 0:

            require(
                actual is None,
                "Undefined improvement mismatch",
            )

            continue

        direction = (
            1
            if metric in (
                "throughput_rps",
                "payload_throughput_gbps",
            )
            else -1
        )

        expected = (
            direction
            * 100
            * (cand[metric] - base[metric])
            / base[metric]
        )

        close(
            actual,
            expected,
            "Matched improvement " + metric,
        )

    count = len(baseline["requests"])

    require(
        comparison["matched_request_count"]
        == count,
        "Matched pair count mismatch",
    )

    common_window = max(
        base["observation_us"],
        cand["observation_us"],
    )

    close(
        comparison["common_window_us"],
        common_window,
        "Common observation window",
    )

    for key in (
        "baseline_common_throughput_rps",
        "candidate_common_throughput_rps",
    ):

        close(
            comparison[key],
            count * 1_000_000 / common_window,
            "Common-window throughput",
        )

    close(
        comparison[
            "mean_paired_response_delta_us"
        ],
        statistics.fmean(
            right["response_us"]
            - left["response_us"]
            for left, right in zip(
                baseline["requests"],
                candidate["requests"],
            )
        ),
        "Paired response difference",
    )

    return count


def metadata_key(metadata):

    return (
        metadata["resource_profile"],
        metadata["dma_bandwidth_gbps"],
        metadata["network_bandwidth_gbps"],
        metadata["precision"],
        metadata["offered_load"],
        metadata["distribution"],
        metadata["seed"],
    )


def create_manifest(directory):

    files = []

    for path in sorted(
        directory.rglob("*")
    ):

        if (
            not path.is_file()
            or path.name == "artifact_manifest.json"
        ):

            continue

        digest = hashlib.sha256()

        with path.open("rb") as handle:

            for block in iter(
                lambda: handle.read(1024 * 1024),
                b"",
            ):

                digest.update(block)

        files.append(
            {
                "path": str(
                    path.relative_to(directory)
                ),
                "size_bytes": path.stat().st_size,
                "sha256": digest.hexdigest(),
            }
        )

    manifest = {
        "file_count": len(files),
        "files": files,
    }

    write_json(
        directory / "artifact_manifest.json",
        manifest,
    )

    return manifest


def verify(output_dir):

    directory = Path(output_dir)

    snapshot = read_json(
        directory / "configuration.json"
    )

    config = snapshot["configuration"]

    mode = snapshot["mode"]

    require(
        canonical_hash(config)
        == snapshot["configuration_sha256"],
        "Configuration fingerprint mismatch",
    )

    summary = read_json(
        directory / "summary.json"
    )

    analytical_count = verify_analytical(
        read_json(
            directory / "analytical.json"
        ),
        config,
        mode,
    )

    matrix = config[mode]["contention"]

    expected_baselines = set(
        itertools.product(
            [
                profile["name"]
                for profile in matrix[
                    "resource_profiles"
                ]
            ],
            matrix["dma_bandwidths_gbps"],
            matrix["network_bandwidths_gbps"],
            matrix["precisions"],
            matrix["offered_loads"],
            matrix["distributions"],
            matrix["seeds"],
        )
    )

    expected_candidates = {
        (*key, policy)
        for key in expected_baselines
        for policy in config["policy"][
            "candidates"
        ]
    }

    baseline_index = summary[
        "baseline_index"
    ]

    comparison_index = summary[
        "comparison_index"
    ]

    observed_baselines = set()

    observed_candidates = set()

    trace_ids = set()

    comparisons_by_baseline = defaultdict(list)

    for item in comparison_index:

        comparisons_by_baseline[
            item["baseline_id"]
        ].append(item)

    matched_pairs = 0

    for index, item in enumerate(
        baseline_index,
        start=1,
    ):

        baseline_id = item["baseline_id"]

        trace_id = item["trace_id"]

        metadata = item["metadata"]

        key = metadata_key(metadata)

        require(
            key not in observed_baselines,
            "Duplicate baseline configuration",
        )

        observed_baselines.add(key)

        trace_ids.add(trace_id)

        trace = read_json(
            directory
            / "traces"
            / f"{trace_id}.json.gz"
        )

        require(
            canonical_hash(trace["requests"])
            == trace["requests_sha256"],
            "Trace fingerprint mismatch",
        )

        require(
            len(trace["requests"])
            == matrix["request_count"],
            "Trace request count mismatch",
        )

        baseline_record = read_json(
            directory
            / "baselines"
            / f"{baseline_id}.json.gz"
        )

        require(
            baseline_record["metadata"]
            == metadata,
            "Baseline metadata mismatch",
        )

        require(
            baseline_record["trace_id"]
            == trace_id,
            "Baseline trace identifier mismatch",
        )

        baseline = baseline_record["result"]

        verify_simulation(
            baseline,
            trace,
            metadata,
            config,
        )

        require(
            baseline["policy"]["policy"]
            == "host_only",
            "Invalid baseline policy",
        )

        for comparison_item in (
            comparisons_by_baseline[baseline_id]
        ):

            comparison_id = comparison_item[
                "comparison_id"
            ]

            record = read_json(
                directory
                / "comparisons"
                / f"{comparison_id}.json.gz"
            )

            policy = record["policy"]

            candidate_key = (*key, policy)

            require(
                candidate_key
                not in observed_candidates,
                "Duplicate candidate configuration",
            )

            observed_candidates.add(
                candidate_key
            )

            require(
                record["metadata"] == metadata
                and record["trace_id"] == trace_id
                and record["baseline_id"]
                == baseline_id,
                "Candidate metadata mismatch",
            )

            candidate = record["candidate"]

            require(
                candidate["policy"]["policy"]
                == policy,
                "Candidate policy mismatch",
            )

            verify_simulation(
                candidate,
                trace,
                metadata,
                config,
            )

            matched_pairs += verify_comparison(
                baseline,
                candidate,
                record["comparison"],
            )

            require(
                comparison_item["comparison"]
                == record["comparison"],
                "Comparison index mismatch",
            )

            require(
                comparison_item[
                    "baseline_summary"
                ] == baseline["summary"],
                "Baseline summary mismatch",
            )

            require(
                comparison_item[
                    "candidate_summary"
                ] == candidate["summary"],
                "Candidate summary mismatch",
            )

        if index % 100 == 0:

            print(
                f"Verified {index} baselines",
                flush=True,
            )

    require(
        observed_baselines
        == expected_baselines,
        "Baseline factorial mismatch",
    )

    require(
        observed_candidates
        == expected_candidates,
        "Candidate factorial mismatch",
    )

    baseline_count = len(
        observed_baselines
    )

    candidate_count = len(
        observed_candidates
    )

    actual_counts = {
        "analytical_configurations": (
            analytical_count
        ),
        "baseline_executions": baseline_count,
        "candidate_executions": candidate_count,
        "matched_comparisons": candidate_count,
        "matched_request_pairs": matched_pairs,
        "simulation_executions": (
            baseline_count + candidate_count
        ),
        "total_executions": (
            analytical_count
            + baseline_count
            + candidate_count
        ),
    }

    require(
        actual_counts == summary["counts"],
        "Summary count mismatch",
    )

    require(
        actual_counts
        == snapshot["expected_counts"],
        "Expected count mismatch",
    )

    require(
        len(trace_ids)
        == summary["unique_workload_traces"],
        "Unique trace count mismatch",
    )

    for folder, expected_names in (
        (
            "traces",
            {
                f"{value}.json.gz"
                for value in trace_ids
            },
        ),
        (
            "baselines",
            {
                f"{item['baseline_id']}.json.gz"
                for item in baseline_index
            },
        ),
        (
            "comparisons",
            {
                f"{item['comparison_id']}.json.gz"
                for item in comparison_index
            },
        ),
    ):

        observed_names = {
            path.name
            for path in (
                directory / folder
            ).glob("*.json.gz")
        }

        require(
            observed_names == expected_names,
            f"{folder} inventory mismatch",
        )

    report = read_json(
        directory / "statistical_report.json"
    )

    require(
        report["counts"] == actual_counts,
        "Statistical report count mismatch",
    )

    with (
        directory / "contention_metrics.csv"
    ).open(
        encoding="utf-8",
        newline="",
    ) as handle:

        csv_rows = list(
            csv.DictReader(handle)
        )

    require(
        len(csv_rows) == candidate_count,
        "CSV row count mismatch",
    )

    csv_index = {
        row["comparison_id"]: row
        for row in csv_rows
    }

    require(
        len(csv_index) == candidate_count,
        "Duplicate CSV identifiers",
    )

    metric_names = list(
        comparison_index[0]["comparison"][
            "improvements_pct"
        ]
    )

    for metric in metric_names:

        values = []

        undefined_count = 0

        for item in comparison_index:

            expected = item["comparison"][
                "improvements_pct"
            ][metric]

            actual = csv_index[
                item["comparison_id"]
            ][f"improvement_{metric}_pct"]

            if expected is None:

                require(
                    actual == "",
                    "CSV undefined value mismatch",
                )

                undefined_count += 1

            else:

                close(
                    float(actual),
                    expected,
                    "CSV improvement",
                )

                values.append(expected)

        stats = report["pooled"][
            "metrics"
        ][metric]

        require(
            stats["count"] == len(values),
            "Statistical count mismatch",
        )

        require(
            stats["undefined_count"]
            == undefined_count,
            "Undefined count mismatch",
        )

        if values:

            close(
                stats["mean"],
                statistics.fmean(values),
                "Pooled mean",
            )

            close(
                stats["minimum"],
                min(values),
                "Pooled minimum",
            )

            close(
                stats["maximum"],
                max(values),
                "Pooled maximum",
            )

        require(
            stats["positive_count"]
            == sum(
                value > 1e-9
                for value in values
            ),
            "Positive count mismatch",
        )

        require(
            stats["negative_count"]
            == sum(
                value < -1e-9
                for value in values
            ),
            "Negative count mismatch",
        )

        require(
            stats["tie_count"]
            == sum(
                abs(value) <= 1e-9
                for value in values
            ),
            "Tie count mismatch",
        )

    figures = list(
        (directory / "figures").glob("*")
    )

    require(
        len(figures) == 16,
        "Unexpected figure count",
    )

    require(
        all(
            path.is_file()
            and path.stat().st_size > 0
            for path in figures
        ),
        "Empty research figure",
    )

    verification = {
        "experiment_id": "E09",
        "mode": mode,
        "passed": True,
        "verified_counts": actual_counts,
        "verified_unique_traces": len(trace_ids),
        "verified_figure_files": len(figures),
        "limitations": [
            "Software consistency verification only.",
            "Workload fingerprints are checked.",
            "Workloads are not independently regenerated.",
            "Adaptive decisions are not independently replayed.",
            "Grouped statistics are not exhaustively recomputed.",
            "Figure content is not visually validated.",
            "No physical hardware validation.",
        ],
    }

    write_json(
        directory / "verification.json",
        verification,
    )

    manifest = create_manifest(directory)

    print(
        "E09 verification passed"
    )

    print(
        f"Manifest files: "
        f"{manifest['file_count']}"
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
