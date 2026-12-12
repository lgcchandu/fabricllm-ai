"""Verify E06 experiment artifacts and reported metrics."""

import argparse
import hashlib
import itertools
import math
from pathlib import Path
import statistics

from experiments.run_e06 import (
    read_json,
    write_json,
    canonical_hash,
)


def require(condition, message):

    if not condition:
        raise ValueError(message)


def close(actual, expected):

    return math.isclose(
        actual,
        expected,
        rel_tol=1e-10,
        abs_tol=1e-8,
    )


def independent_percentile(values, percentile):

    ordered = sorted(values)

    if not ordered:
        return None

    position = (
        percentile / 100
        * (len(ordered) - 1)
    )

    lower = int(position)
    upper = min(
        lower + 1,
        len(ordered) - 1,
    )

    fraction = position - lower

    return (
        ordered[lower] * (1 - fraction)
        + ordered[upper] * fraction
    )


def verify_distribution(values, reported):

    require(
        reported["count"] == len(values),
        "Distribution count mismatch",
    )

    if not values:

        require(
            all(
                value is None
                for key, value in reported.items()
                if key != "count"
            ),
            "Invalid empty distribution",
        )

        return

    expected = {
        "minimum": min(values),
        "maximum": max(values),
        "mean": statistics.mean(values),
        "std": statistics.pstdev(values),
        "p50": independent_percentile(values, 50),
        "p90": independent_percentile(values, 90),
        "p95": independent_percentile(values, 95),
        "p99": independent_percentile(values, 99),
    }

    for field, value in expected.items():

        require(
            close(reported[field], value),
            f"Distribution mismatch: {field}",
        )


def verify_comparison(record, trace):

    metadata = record["metadata"]
    report = record["comparison"]

    require(
        report["matched_configuration"]["validated"],
        "Unvalidated comparison",
    )

    pairs = report["paired_requests"]

    requests = {
        request["request_id"]: request
        for request in trace["requests"]
    }

    require(
        len(pairs) == len(requests),
        "Request count mismatch",
    )

    seen = set()

    for pair in pairs:

        request_id = pair["request_id"]

        require(
            request_id not in seen,
            "Duplicate paired request",
        )

        require(
            request_id in requests,
            "Unknown paired request",
        )

        seen.add(request_id)

        request = requests[request_id]

        for field in (
            "arrival_ns",
            "prompt_tokens",
            "output_tokens",
        ):

            require(
                pair[field] == request[field],
                f"Request mismatch: {field}",
            )

    native = report[
        "architecture_completion_windows"
    ]

    common = report[
        "common_observation_window"
    ]

    for architecture in (
        "baseline",
        "candidate",
    ):

        evaluation = native[architecture]

        for metric in (
            "ttft_ms",
            "tpot_ms",
            "e2e_latency_ms",
        ):

            values = [
                pair["metrics"][metric][architecture]
                for pair in pairs
                if pair["metrics"][metric][architecture]
                is not None
            ]

            verify_distribution(
                values,
                evaluation["latency"][metric],
            )

        workload = evaluation["workload"]

        require(
            workload["completed_requests"] == len(pairs),
            "Completed request mismatch",
        )

        require(
            workload["output_tokens"] == sum(
                request["output_tokens"]
                for request in requests.values()
            ),
            "Output token mismatch",
        )

        duration = evaluation[
            "observation_window"
        ]["duration_seconds"]

        require(
            close(
                evaluation["throughput"][
                    "request_throughput_rps"
                ],
                len(pairs) / duration,
            ),
            "Native throughput mismatch",
        )

        for name, slo in evaluation["slo"].items():

            profile = slo["profile"]

            compliant = 0

            for pair in pairs:

                ttft = pair["metrics"][
                    "ttft_ms"
                ][architecture]

                tpot = pair["metrics"][
                    "tpot_ms"
                ][architecture]

                if (
                    ttft <= profile["ttft_ms"]
                    and (
                        tpot is None
                        or tpot <= profile["tpot_ms"]
                    )
                ):
                    compliant += 1

            require(
                compliant == slo["joint_met_requests"],
                f"SLO count mismatch: {name}",
            )

            require(
                close(
                    slo["goodput_rps"],
                    compliant / duration,
                ),
                f"Goodput mismatch: {name}",
            )

    for field in (
        "request_throughput_rps",
        "output_token_throughput_tps",
    ):

        require(
            close(
                common["baseline"]["throughput"][field],
                common["candidate"]["throughput"][field],
            ),
            "Common-window throughput mismatch",
        )

    require(
        metadata["request_count"] == len(pairs),
        "Metadata request count mismatch",
    )

    return len(pairs)


def create_manifest(directory):

    files = []

    for path in sorted(directory.rglob("*")):

        if not path.is_file():
            continue

        if path.name == "artifact_manifest.json":
            continue

        files.append({
            "path": path.relative_to(
                directory
            ).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(
                path.read_bytes()
            ).hexdigest(),
        })

    return {
        "algorithm": "SHA-256",
        "file_count": len(files),
        "files": files,
    }


def verify(directory):

    directory = Path(directory)

    configuration = read_json(
        directory / "configuration.json"
    )

    summary = read_json(
        directory / "summary.json"
    )

    config = configuration[
        "configuration"
    ][summary["mode"]]

    require(
        canonical_hash(
            configuration["configuration"]
        ) == configuration["configuration_sha256"],
        "Configuration fingerprint mismatch",
    )

    fields = (
        "workers",
        "prefill_percentage",
        "precision",
        "offered_load",
        "distribution",
        "seed",
    )

    expected = set(itertools.product(
        config["worker_counts"],
        config["prefill_percentages"],
        config["precisions"],
        config["offered_loads"],
        config["distributions"],
        config["seeds"],
    ))

    observed = set()
    traces = {}
    pair_count = 0
    comparison_paths = set()

    for metadata in summary["records"]:

        key = tuple(
            metadata[field]
            for field in fields
        )

        require(
            key not in observed,
            "Duplicate experimental configuration",
        )

        observed.add(key)

        trace_id = metadata["trace_id"]

        if trace_id not in traces:

            traces[trace_id] = read_json(
                directory
                / "traces"
                / f"{trace_id}.json"
            )

        trace = traces[trace_id]

        require(
            canonical_hash(trace["requests"])
            == metadata["trace_sha256"]
            == trace["trace_sha256"],
            "Trace fingerprint mismatch",
        )

        for field, trace_field in (
            ("workers", "worker_count"),
            ("offered_load", "offered_load"),
            ("distribution", "distribution"),
            ("seed", "seed"),
        ):

            require(
                metadata[field] == trace[trace_field],
                f"Trace metadata mismatch: {field}",
            )

        require(
            metadata["request_count"]
            == config["request_count"],
            "Unexpected trace size",
        )

        require(
            metadata["prefill_workers"]
            + metadata["decode_workers"]
            == metadata["workers"],
            "Worker conservation failure",
        )

        require(
            metadata["prefill_workers"] * 100
            == metadata["workers"]
            * metadata["prefill_percentage"],
            "Allocation mismatch",
        )

        require(
            metadata["path"] not in comparison_paths,
            "Duplicate comparison file",
        )

        comparison_paths.add(metadata["path"])

        record = read_json(
            directory / metadata["path"]
        )

        require(
            record["metadata"] == metadata,
            "Comparison metadata mismatch",
        )

        pair_count += verify_comparison(
            record,
            trace,
        )

    require(
        observed == expected,
        "Incomplete factorial experiment",
    )

    require(
        len(observed)
        == summary["matched_comparisons"]
        == configuration["expected_comparisons"],
        "Comparison count mismatch",
    )

    require(
        pair_count == summary["matched_request_pairs"],
        "Matched request pair count mismatch",
    )

    actual_paths = {
        path.relative_to(directory).as_posix()
        for path in (
            directory / "comparisons"
        ).glob("*.json")
    }

    require(
        actual_paths == comparison_paths,
        "Unexpected comparison file inventory",
    )

    statistics_report = read_json(
        directory / "statistical_report.json"
    )

    require(
        statistics_report["comparison_count"]
        == len(expected),
        "Statistical report count mismatch",
    )

    for group in statistics_report["groups"]:

        require(
            group["seeds"] == sorted(config["seeds"]),
            "Incomplete statistical replications",
        )

    figures = list(
        (directory / "figures").glob("*.png")
    ) + list(
        (directory / "figures").glob("*.pdf")
    )

    require(
        len(figures) == 10,
        "Unexpected figure count",
    )

    require(
        all(
            figure.stat().st_size > 0
            for figure in figures
        ),
        "Empty figure file",
    )

    result = {
        "experiment_id": "E06",
        "mode": summary["mode"],
        "measurement_type": "software_verification",
        "verified_comparisons": len(observed),
        "verified_request_pairs": pair_count,
        "verified_trace_count": len(traces),
        "verified_figures": len(figures),
        "verification_passed": True,
        "verification_scope": [
            "Factorial inventory",
            "Trace fingerprints",
            "Request matching",
            "TTFT TPOT and E2E distributions",
            "Native request throughput",
            "SLO attainment and goodput",
            "Common-window throughput conservation",
            "Statistical replication inventory",
            "Figure file presence",
        ],
    }

    write_json(
        directory / "verification.json",
        result,
    )

    write_json(
        directory / "artifact_manifest.json",
        create_manifest(directory),
    )

    print(result)

    return result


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
