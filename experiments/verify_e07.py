"""Independently verify E07 analytical experiment records."""

import argparse
import itertools
import math
from pathlib import Path

from experiments.run_e06 import (
    read_json,
    write_json,
    canonical_hash,
)

from experiments.verify_e06 import create_manifest


def require(condition, message):

    if not condition:
        raise ValueError(message)


def check(actual, expected, name):

    require(
        math.isclose(
            actual,
            expected,
            rel_tol=1e-10,
            abs_tol=1e-12,
        ),
        f"Verification failed: {name}",
    )


def verify_collective(record):

    p = record["workers"]
    m = record["message_bytes"]

    network = record["network"]

    bandwidth = (
        network["bandwidth_gbps"]
        * 125_000_000
        * network["efficiency"]
    )

    alpha = (
        network["startup_latency_us"] * 1e-6
    )

    operation = record["operation"]
    algorithm = record["algorithm"]

    if operation == "point_to_point":

        steps = 1
        transferred = m

    elif algorithm == "tree":

        depth = (p - 1).bit_length()

        steps = 2 * depth
        transferred = 2 * depth * m

    elif operation == "allreduce":

        steps = 2 * p - 2
        transferred = 2 * m - 2 * m / p

    else:

        steps = p - 1
        transferred = m - m / p

    startup = steps * alpha
    serialization = transferred / bandwidth

    require(
        record["communication_steps"] == steps,
        "Incorrect communication steps",
    )

    check(
        record["critical_path_bytes"],
        transferred,
        "Critical-path bytes",
    )

    check(
        record["startup_seconds"],
        startup,
        "Startup latency",
    )

    check(
        record["serialization_seconds"],
        serialization,
        "Serialization latency",
    )

    check(
        record["total_seconds"],
        startup + serialization,
        "Collective latency",
    )

    check(
        record["total_ms"],
        (startup + serialization) * 1000,
        "Collective milliseconds",
    )

    if startup + serialization > 0:

        check(
            record["effective_payload_gbps"],
            m * 8 / (startup + serialization) / 1e9,
            "Effective payload throughput",
        )


def verify_inference(record):

    spec = record["specification"]

    precision_bytes = (
        4 if record["precision"] == "float32"
        else 2
    )

    payload = (
        spec["batch_size"]
        * spec["hidden_size"]
        * precision_bytes
    )

    require(
        record["activation_payload_bytes"] == payload,
        "Activation payload mismatch",
    )

    collective = record["collective"]

    require(
        collective["message_bytes"] == payload,
        "Collective payload mismatch",
    )

    require(
        collective["workers"] == record["workers"],
        "Collective worker mismatch",
    )

    require(
        collective["algorithm"] == record["algorithm"],
        "Collective algorithm mismatch",
    )

    require(
        collective["operation"] == "allreduce",
        "Incorrect inference collective",
    )

    verify_collective({
        **collective,
        "network": record["network"],
    })

    count = (
        spec["layers"]
        * spec["collectives_per_layer"]
    )

    require(
        record["collectives_per_decode_step"] == count,
        "Collective count mismatch",
    )

    compute = (
        spec["single_worker_compute_ms"]
        / record["workers"]
    )

    communication = (
        collective["total_seconds"]
        * 1000
        * count
    )

    hidden = (
        min(compute, communication)
        * record["overlap_fraction"]
    )

    total = compute + communication - hidden

    timing = record["timing"]

    for field, expected in (
        ("compute_ms", compute),
        ("communication_ms", communication),
        ("hidden_communication_ms", hidden),
        (
            "exposed_communication_ms",
            communication - hidden,
        ),
        ("total_ms", total),
    ):

        check(
            timing[field],
            expected,
            field,
        )

    speedup = (
        spec["single_worker_compute_ms"]
        / total
    )

    check(
        record["modeled_speedup"],
        speedup,
        "Speedup",
    )

    check(
        record["parallel_efficiency_percent"],
        speedup / record["workers"] * 100,
        "Parallel efficiency",
    )

    check(
        record["modeled_output_tokens_per_second"],
        spec["batch_size"] * 1000 / total,
        "Output token throughput",
    )

    require(
        speedup <= record["workers"] + 1e-10,
        "Speedup exceeds ideal compute scaling",
    )


def verify(output_dir):

    directory = Path(output_dir)

    configuration = read_json(
        directory / "configuration.json"
    )

    full_config = configuration["configuration"]

    config = full_config[configuration["mode"]]

    require(
        canonical_hash(full_config)
        == configuration["configuration_sha256"],
        "Configuration fingerprint mismatch",
    )

    collective = read_json(
        directory / "collective_records.json"
    )

    inference = read_json(
        directory / "inference_records.json"
    )

    expected_collective = {
        (p, b, m, op, alg)
        for p, b, m in itertools.product(
            config["workers"],
            config["bandwidth_gbps"],
            config["message_bytes"],
        )
        for op, alg in full_config["collectives"]
    }

    expected_collective.update({
        (2, b, m, "point_to_point", "direct")
        for b, m in itertools.product(
            config["bandwidth_gbps"],
            config["message_bytes"],
        )
    })

    expected_inference = set(itertools.product(
        config["workers"],
        config["bandwidth_gbps"],
        config["precisions"],
        full_config["inference_algorithms"],
        config["overlap_fractions"],
    ))

    observed_collective = set()
    observed_inference = set()

    for record in collective:

        key = (
            record["workers"],
            record["network"]["bandwidth_gbps"],
            record["message_bytes"],
            record["operation"],
            record["algorithm"],
        )

        require(
            key not in observed_collective,
            "Duplicate collective configuration",
        )

        observed_collective.add(key)

        for field, expected in (
            full_config["network"].items()
        ):

            check(
                record["network"][field],
                expected,
                field,
            )

        verify_collective(record)

    for record in inference:

        key = (
            record["workers"],
            record["network"]["bandwidth_gbps"],
            record["precision"],
            record["algorithm"],
            record["overlap_fraction"],
        )

        require(
            key not in observed_inference,
            "Duplicate inference configuration",
        )

        observed_inference.add(key)

        require(
            record["specification"]
            == full_config["inference"],
            "Inference specification mismatch",
        )

        for field, expected in (
            full_config["network"].items()
        ):

            check(
                record["network"][field],
                expected,
                field,
            )

        verify_inference(record)

    require(
        observed_collective == expected_collective,
        "Incomplete collective matrix",
    )

    require(
        observed_inference == expected_inference,
        "Incomplete inference matrix",
    )

    summary = read_json(
        directory / "summary.json"
    )

    require(
        summary["total_configurations"]
        == len(collective) + len(inference),
        "Summary count mismatch",
    )

    analysis = read_json(
        directory / "analysis.json"
    )

    require(
        analysis["collective_count"] == len(collective),
        "Analysis collective count mismatch",
    )

    require(
        analysis["inference_count"] == len(inference),
        "Analysis inference count mismatch",
    )

    figure_names = (
        "collective_latency",
        "inference_scaling",
        "parallel_efficiency",
        "communication_overlap",
    )

    for name in figure_names:

        for extension in ("png", "pdf"):

            path = (
                directory / "figures"
                / f"{name}.{extension}"
            )

            require(
                path.is_file()
                and path.stat().st_size > 0,
                f"Missing figure: {path}",
            )

    result = {
        "experiment_id": "E07",
        "mode": configuration["mode"],
        "measurement_type": "software_verification",
        "verified_collective_configurations": len(
            collective
        ),
        "verified_inference_configurations": len(
            inference
        ),
        "verified_total_configurations": (
            len(collective) + len(inference)
        ),
        "verified_figure_files": 8,
        "verification_passed": True,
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
