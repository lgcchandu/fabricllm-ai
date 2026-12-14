"""Independent E08 artifact verification."""

import argparse
import csv
import hashlib
import itertools
import math
import statistics
from pathlib import Path

from experiments.run_e08 import (
    read_json,
    write_json,
    canonical_hash,
    expected_counts,
    ANALYTICAL_KEYS,
    CACHE_KEYS,
    TRACE_KEYS,
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected, name):
    require(
        math.isclose(
            actual,
            expected,
            rel_tol=1e-9,
            abs_tol=1e-7,
        ),
        f"{name}: {actual} != {expected}",
    )


def verify_analytical(record):
    network = record["network"]

    spec = record[
        "packetization_specification"
    ]

    packet = record["packetization"]
    transfer = record["transfer"]

    protocol = record["protocol"]

    payload = transfer["payload_bytes"]

    require(
        payload > 0,
        "Invalid payload",
    )

    require(
        packet["payload_bytes"] == payload,
        "Packet payload mismatch",
    )

    ethernet = sum(
        spec[name]
        for name in (
            "ethernet_header_bytes",
            "ethernet_fcs_bytes",
            "preamble_bytes",
            "interframe_gap_bytes",
        )
    )

    if protocol == "tcp":
        header = (
            spec["ipv4_header_bytes"]
            + spec["tcp_header_bytes"]
        )

        alignment = 1
        control = 0

    else:
        header = (
            spec["ipv4_header_bytes"]
            + spec["udp_header_bytes"]
            + spec["roce_bth_bytes"]
            + spec["roce_icrc_bytes"]
        )

        alignment = 4
        control = 0

        if protocol == "rdma_write":
            header += spec[
                "roce_reth_bytes"
            ]

        elif protocol == "rdma_read":
            request_header = (
                header
                + spec["roce_reth_bytes"]
            )

            header += spec[
                "roce_aeth_bytes"
            ]

            request_frame = (
                request_header
                + spec["ethernet_header_bytes"]
                + spec["ethernet_fcs_bytes"]
            )

            control = (
                max(
                    request_frame,
                    spec[
                        "minimum_ethernet_frame_bytes"
                    ],
                )
                + spec["preamble_bytes"]
                + spec["interframe_gap_bytes"]
            )

    capacity = (
        (spec["mtu_bytes"] - header)
        // alignment
        * alignment
    )

    count = math.ceil(
        payload / capacity
    )

    full, remainder = divmod(
        payload,
        capacity,
    )

    def frame_cost(data):
        padded = (
            math.ceil(data / alignment)
            * alignment
        )

        frame = (
            padded
            + header
            + spec["ethernet_header_bytes"]
            + spec["ethernet_fcs_bytes"]
        )

        return (
            max(
                frame,
                spec[
                    "minimum_ethernet_frame_bytes"
                ],
            )
            + spec["preamble_bytes"]
            + spec["interframe_gap_bytes"]
        )

    wire = (
        full * frame_cost(capacity)
        + (
            frame_cost(remainder)
            if remainder else 0
        )
        + control
    )

    require(
        packet["data_packet_count"] == count,
        "Data packet count mismatch",
    )

    require(
        packet["control_wire_bytes"] == control,
        "Control wire mismatch",
    )

    require(
        packet["total_wire_bytes"] == wire,
        "Wire byte mismatch",
    )

    require(
        transfer["wire_bytes"] == wire,
        "Transfer wire byte mismatch",
    )

    require(
        packet["transport_header_bytes"]
        == count * header,
        "Header accounting mismatch",
    )

    require(
        packet["ethernet_overhead_bytes"]
        == count * ethernet,
        "Ethernet accounting mismatch",
    )

    close(
        packet["wire_efficiency_percent"],
        100 * payload / wire,
        "Wire efficiency",
    )

    serialization = (
        wire * 8
        / (
            network["bandwidth_gbps"]
            * 1000
            * network["link_efficiency"]
        )
    )

    copy_count = (
        2 if protocol == "tcp"
        else 0
    )

    copy_bytes = (
        payload * copy_count
    )

    copy_us = (
        copy_bytes * 8
        / (
            network[
                "memory_bandwidth_gbps"
            ] * 1000
        )
    )

    propagation = (
        network[
            "propagation_latency_us"
        ]
        * (
            2 if protocol == "rdma_read"
            else 1
        )
    )

    if protocol == "tcp":
        endpoint = (
            network["tcp_cpu_setup_us"]
            + payload / 1024
            * network["tcp_cpu_per_kib_us"]
        )

        cpu = 2 * endpoint
        pages = 0
        registration = 0

    else:
        endpoint = (
            network["rdma_cpu_setup_us"]
            + payload / 1024
            * network["rdma_cpu_per_kib_us"]
        )

        cpu = (
            endpoint
            * (
                2 if protocol == "rdma_send"
                else 1
            )
        )

        pages = (
            2 * math.ceil(
                payload
                / network["page_size_bytes"]
            )
        )

        registration = (
            0
            if transfer["registration_mode"]
            == "cached"
            else (
                2 * network[
                    "registration_fixed_us"
                ]
                + pages * network[
                    "registration_per_page_us"
                ]
            )
        )

    require(
        transfer["registered_pages"] == pages,
        "Registered page mismatch",
    )

    require(
        transfer["host_copy_bytes"]
        == copy_bytes,
        "Copy byte mismatch",
    )

    close(
        transfer["serialization_us"],
        serialization,
        "Serialization",
    )

    close(
        transfer["memory_copy_us"],
        copy_us,
        "Copy latency",
    )

    close(
        transfer["propagation_us"],
        propagation,
        "Propagation",
    )

    close(
        transfer["total_cpu_service_us"],
        cpu,
        "CPU service",
    )

    close(
        transfer["registration_us"],
        registration,
        "Registration",
    )

    total = (
        serialization
        + copy_us
        + propagation
        + cpu
        + registration
    )

    close(
        transfer["total_latency_us"],
        total,
        "Total analytical latency",
    )

    close(
        transfer["payload_goodput_gbps"],
        payload * 8 / total / 1000,
        "Payload goodput",
    )

    if "model" in record:
        model = record["model"]

        width = {
            "float32": 4,
            "float16": 2,
        }[record["precision"]]

        expected_payload = (
            2
            * model["layers"]
            * model["kv_heads"]
            * model["head_dimension"]
            * width
            * record["sequence_length"]
            * record["batch_size"]
        )

        require(
            expected_payload == payload,
            "KV-cache payload mismatch",
        )


def percentile(values, quantile):
    values = sorted(values)

    position = (
        (len(values) - 1)
        * quantile / 100
    )

    index = int(position)
    fraction = position - index

    return (
        values[index]
        + fraction * (
            values[
                min(index + 1, len(values) - 1)
            ] - values[index]
        )
    )


def verify_distribution(
    recorded,
    values,
):
    require(
        recorded["count"] == len(values),
        "Distribution count mismatch",
    )

    expected = {
        "minimum": min(values),
        "maximum": max(values),
        "mean": statistics.mean(values),
        "std": statistics.pstdev(values),
        "p50": percentile(values, 50),
        "p90": percentile(values, 90),
        "p95": percentile(values, 95),
        "p99": percentile(values, 99),
    }

    for key, value in expected.items():
        close(
            recorded[key],
            value,
            f"Distribution {key}",
        )


def verify_simulation(
    results,
    trace,
    summary,
):
    expected_requests = {
        request["request_id"]: request
        for request in trace
    }

    require(
        len(expected_requests) == len(trace),
        "Duplicate trace request ID",
    )

    require(
        len(results) == len(trace),
        "Simulation request count mismatch",
    )

    observed = set()

    previous_end = 0.0
    previous_key = None

    latencies = []
    queues = []

    for result in results:
        request = result["request"]

        request_id = request[
            "request_id"
        ]

        require(
            request_id not in observed,
            "Duplicate simulated request",
        )

        observed.add(request_id)

        require(
            request == expected_requests[
                request_id
            ],
            "Request content mismatch",
        )

        ready = (
            request["arrival_us"]
            + result["preparation_us"]
        )

        start = max(
            ready,
            previous_end,
        )

        end = (
            start
            + result["serialization_us"]
        )

        completion = (
            end
            + result[
                "completion_overhead_us"
            ]
        )

        queue = start - ready

        latency = (
            completion
            - request["arrival_us"]
        )

        key = (
            ready,
            request["arrival_us"],
            request_id,
        )

        if previous_key is not None:
            require(
                key >= previous_key,
                "FIFO readiness violation",
            )

        previous_key = key

        close(
            result["ready_us"],
            ready,
            "Ready timestamp",
        )

        close(
            result["network_start_us"],
            start,
            "Start timestamp",
        )

        close(
            result["network_end_us"],
            end,
            "End timestamp",
        )

        close(
            result["completion_us"],
            completion,
            "Completion timestamp",
        )

        close(
            result["queueing_us"],
            queue,
            "Queueing latency",
        )

        close(
            result["response_latency_us"],
            latency,
            "Response latency",
        )

        close(
            result["preparation_us"]
            + result[
                "completion_overhead_us"
            ],
            result["cpu_service_us"]
            + result["memory_copy_us"]
            + result["registration_us"]
            + summary["network"][
                "propagation_latency_us"
            ] * (
                2 if summary["protocol"]
                == "rdma_read" else 1
            ),
            "Non-network cost decomposition",
        )

        expected_serialization = (
            result["wire_bytes"] * 8
            / (
                summary["network"][
                    "bandwidth_gbps"
                ]
                * 1000
                * summary["network"][
                    "link_efficiency"
                ]
            )
        )

        close(
            result["serialization_us"],
            expected_serialization,
            "Simulation serialization",
        )

        require(
            result["wire_bytes"]
            >= request["payload_bytes"],
            "Invalid simulation wire size",
        )

        latencies.append(latency)
        queues.append(queue)

        previous_end = end

    require(
        observed == set(expected_requests),
        "Incomplete request inventory",
    )

    verify_distribution(
        summary["response_latency_us"],
        latencies,
    )

    verify_distribution(
        summary["queueing_latency_us"],
        queues,
    )

    payload = sum(
        request["payload_bytes"]
        for request in trace
    )

    wire = sum(
        result["wire_bytes"]
        for result in results
    )

    busy = sum(
        result["serialization_us"]
        for result in results
    )

    cpu = sum(
        result["cpu_service_us"]
        for result in results
    )

    completion = max(
        result["completion_us"]
        for result in results
    )

    duration = (
        summary["observation_end_us"]
    )

    require(
        duration >= completion,
        "Invalid observation window",
    )

    require(
        summary["total_payload_bytes"]
        == payload,
        "Payload conservation failure",
    )

    require(
        summary["total_wire_bytes"] == wire,
        "Wire conservation failure",
    )

    close(
        summary["network_busy_us"],
        busy,
        "Network busy time",
    )

    close(
        summary["total_cpu_service_us"],
        cpu,
        "CPU conservation",
    )

    close(
        summary["latest_completion_us"],
        completion,
        "Latest completion",
    )

    close(
        summary["network_utilization_percent"],
        busy / duration * 100,
        "Network utilization",
    )

    require(
        busy <= duration + 1e-7,
        "Network capacity violation",
    )

    close(
        summary["payload_throughput_gbps"],
        payload * 8 / duration / 1000,
        "Payload throughput",
    )

    close(
        summary["wire_throughput_gbps"],
        wire * 8 / duration / 1000,
        "Wire throughput",
    )

    return {
        result["request"]["request_id"]: result
        for result in results
    }


def verify_pairs(
    comparison,
    baseline,
    candidate,
):
    pairs = comparison[
        "paired_requests"
    ]

    require(
        len(pairs) == len(baseline),
        "Paired request count mismatch",
    )

    seen = set()

    for pair in pairs:
        request_id = pair["request_id"]

        require(
            request_id not in seen,
            "Duplicate paired request",
        )

        seen.add(request_id)

        first = baseline[request_id]
        second = candidate[request_id]

        require(
            pair["request"]
            == first["request"]
            == second["request"],
            "Pair request mismatch",
        )

        close(
            pair["baseline_latency_us"],
            first["response_latency_us"],
            "Paired baseline latency",
        )

        close(
            pair["candidate_latency_us"],
            second["response_latency_us"],
            "Paired candidate latency",
        )

        close(
            pair["latency_reduction_percent"],
            100 * (
                1
                - second["response_latency_us"]
                / first["response_latency_us"]
            ),
            "Paired latency reduction",
        )

    require(
        seen == set(baseline) == set(candidate),
        "Paired inventory mismatch",
    )

    first = comparison["baseline_native"]
    second = comparison["candidate_native"]

    metrics = comparison["metrics"]

    for metric in (
        "mean",
        "p50",
        "p95",
        "p99",
    ):
        baseline_value = first[
            "response_latency_us"
        ][metric]

        candidate_value = second[
            "response_latency_us"
        ][metric]

        close(
            metrics[
                f"{metric}_latency_reduction_percent"
            ],
            100 * (
                1
                - candidate_value
                / baseline_value
            ),
            "Aggregate latency reduction",
        )

    common = comparison[
        "common_observation_window"
    ]

    close(
        common["baseline"][
            "payload_throughput_gbps"
        ],
        common["candidate"][
            "payload_throughput_gbps"
        ],
        "Common-window throughput",
    )

    return len(pairs)


def verify_factorial(
    records,
    expected,
    key_function,
):
    observed = [
        key_function(record)
        for record in records
    ]

    require(
        len(observed) == len(set(observed)),
        "Duplicate factorial configuration",
    )

    require(
        set(observed) == set(expected),
        "Factorial inventory mismatch",
    )


def verify(output_dir):
    output = Path(output_dir)

    config = read_json(
        output / "configuration.json"
    )

    summary = read_json(
        output / "summary.json"
    )

    original = config["configuration"]

    mode = config["mode"]

    require(
        canonical_hash(original)
        == config["configuration_sha256"],
        "Configuration hash mismatch",
    )

    selected = original[mode]

    expected = expected_counts(selected)

    require(
        expected == summary["counts"],
        "Experimental count mismatch",
    )

    analytical = read_json(
        output / "analytical.json"
    )

    cache = read_json(
        output / "cache_migration.json"
    )

    for record in analytical + cache:
        verify_analytical(record)

    def analytical_key(record):
        return (
            record["protocol"],
            record["network"][
                "bandwidth_gbps"
            ],
            record["transfer"][
                "payload_bytes"
            ],
            record["packetization"][
                "mtu_bytes"
            ],
            record["transfer"][
                "registration_mode"
            ],
        )

    verify_factorial(
        analytical,
        itertools.product(*[
            selected["analytical"][key]
            for key in ANALYTICAL_KEYS
        ]),
        analytical_key,
    )

    def cache_key(record):
        return (
            record["protocol"],
            record["network"][
                "bandwidth_gbps"
            ],
            record["sequence_length"],
            record["precision"],
            record["packetization"][
                "mtu_bytes"
            ],
            record["transfer"][
                "registration_mode"
            ],
        )

    verify_factorial(
        cache,
        itertools.product(*[
            selected["cache_migration"][key]
            for key in CACHE_KEYS
        ]),
        cache_key,
    )

    trace_files = sorted(
        (output / "traces").glob("*.json")
    )

    baseline_files = sorted(
        (output / "baselines").glob("*.json")
    )

    comparison_files = sorted(
        (output / "comparisons").glob("*.json")
    )

    require(
        len(trace_files)
        == expected["trace_count"],
        "Trace count mismatch",
    )

    require(
        len(baseline_files)
        == expected["baseline_executions"],
        "Baseline count mismatch",
    )

    require(
        len(comparison_files)
        == expected["matched_comparisons"],
        "Comparison count mismatch",
    )

    index = summary["comparison_index"]

    require(
        len(index)
        == expected["matched_comparisons"],
        "Comparison index count mismatch",
    )

    require(
        len({
            item["record_id"]
            for item in index
        }) == len(index),
        "Duplicate comparison ID",
    )

    require(
        {
            path.stem
            for path in comparison_files
        }
        == {
            item["record_id"]
            for item in index
        },
        "Comparison file inventory mismatch",
    )

    grouped = {}

    for metadata in index:
        grouped.setdefault(
            metadata["trace_id"],
            [],
        ).append(metadata)

    trace_metadata = []
    verified_pairs = 0

    for trace_path in trace_files:
        trace = read_json(trace_path)

        metadata = trace["metadata"]

        trace_metadata.append(metadata)

        trace_id = metadata["trace_id"]

        requests = trace["requests"]

        require(
            trace_id == trace_path.stem,
            "Trace filename mismatch",
        )

        require(
            canonical_hash(requests)
            == metadata["trace_sha256"],
            "Trace hash mismatch",
        )

        require(
            len(requests)
            == selected["contention"][
                "request_count"
            ],
            "Trace request count mismatch",
        )

        baseline = read_json(
            output / "baselines"
            / f"{trace_id}.json"
        )

        require(
            baseline["metadata"] == metadata,
            "Baseline metadata mismatch",
        )

        baseline_map = verify_simulation(
            baseline["results"],
            requests,
            baseline["summary"],
        )

        records = grouped[trace_id]

        expected_candidates = set(
            itertools.product(
                selected["contention"][
                    "candidate_protocols"
                ],
                selected["contention"][
                    "registration_modes"
                ],
            )
        )

        actual_candidates = [
            (
                item["candidate_protocol"],
                item["registration_mode"],
            )
            for item in records
        ]

        require(
            len(actual_candidates)
            == len(expected_candidates)
            and set(actual_candidates)
            == expected_candidates,
            "Candidate factorial mismatch",
        )

        for item in records:
            record = read_json(
                output / "comparisons"
                / f"{item['record_id']}.json"
            )

            require(
                record["metadata"] == item,
                "Comparison metadata mismatch",
            )

            for key, value in metadata.items():
                require(
                    item[key] == value,
                    "Trace metadata mismatch",
                )

            comparison = record["comparison"]

            require(
                comparison["baseline_native"]
                == baseline["summary"],
                "Reused baseline mismatch",
            )

            require(
                comparison["candidate_protocol"]
                == item["candidate_protocol"],
                "Candidate protocol mismatch",
            )

            candidate_map = verify_simulation(
                record["candidate_results"],
                requests,
                comparison["candidate_native"],
            )

            verified_pairs += verify_pairs(
                comparison,
                baseline_map,
                candidate_map,
            )

    verify_factorial(
        trace_metadata,
        itertools.product(*[
            selected["contention"][key]
            for key in TRACE_KEYS
        ]),
        lambda item: (
            item["bandwidth_gbps"],
            item["mtu_bytes"],
            item["worker_count"],
            item["offered_load"],
            item["distribution"],
            item["precision"],
            item["seed"],
        ),
    )

    require(
        verified_pairs
        == expected["matched_request_pairs"],
        "Total matched pair count mismatch",
    )

    statistics_report = read_json(
        output / "statistical_report.json"
    )

    require(
        statistics_report[
            "contention_comparison_count"
        ] == expected["matched_comparisons"],
        "Statistical report count mismatch",
    )

    with (
        output / "contention_metrics.csv"
    ).open(
        encoding="utf-8",
        newline="",
    ) as handle:
        rows = list(
            csv.DictReader(handle)
        )

    require(
        len(rows)
        == expected["matched_comparisons"],
        "Contention CSV count mismatch",
    )

    for metric, recorded in (
        statistics_report[
            "pooled_contention_statistics"
        ].items()
    ):
        values = [
            float(row[metric])
            for row in rows
            if row[metric] != ""
        ]

        require(
            len(values) == recorded["count"],
            "Statistical count mismatch",
        )

        if values:
            close(
                recorded["mean"],
                statistics.mean(values),
                "Pooled mean",
            )

    figures = list(
        (output / "figures").glob("*")
    )

    require(
        len(figures) == 12,
        "Figure inventory mismatch",
    )

    for figure in figures:
        require(
            figure.is_file()
            and figure.stat().st_size > 0,
            "Empty research figure",
        )

    report = {
        "experiment_id": "E08",
        "mode": mode,
        "measurement_type": (
            "software_verification"
        ),
        "verified_analytical_records": (
            len(analytical)
        ),
        "verified_cache_records": len(cache),
        "verified_traces": len(trace_files),
        "verified_baselines": len(
            baseline_files
        ),
        "verified_comparisons": len(
            comparison_files
        ),
        "verified_request_pairs": (
            verified_pairs
        ),
        "verified_figure_files": len(figures),
        "verification_passed": True,
        "verification_scope": [
            "Configuration hash",
            "Factorial inventories",
            "Analytical packet and latency costs",
            "KV-cache payload calculations",
            "Trace fingerprints",
            "FIFO timing and conservation",
            "Latency distributions",
            "Matched request pairs",
            "Selected pooled statistical means",
            "Figure file inventory",
        ],
    }

    write_json(
        output / "verification.json",
        report,
    )

    manifest = []

    for path in sorted(
        output.rglob("*")
    ):
        if not path.is_file():
            continue

        if path.name == "artifact_manifest.json":
            continue

        digest = hashlib.sha256()

        with path.open("rb") as handle:
            for chunk in iter(
                lambda: handle.read(1024**2),
                b"",
            ):
                digest.update(chunk)

        manifest.append({
            "path": path.relative_to(
                output
            ).as_posix(),
            "size_bytes": path.stat().st_size,
            "sha256": digest.hexdigest(),
        })

    write_json(
        output / "artifact_manifest.json",
        {
            "experiment_id": "E08",
            "file_count": len(manifest),
            "files": manifest,
        },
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

    verify(args.output_dir)


if __name__ == "__main__":
    main()
