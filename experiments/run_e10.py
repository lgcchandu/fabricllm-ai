"""Execute E10 adaptive fabric scheduling experiments."""

import argparse
import gzip
import hashlib
import itertools
import json
from dataclasses import asdict
from pathlib import Path

from fabric.resource_model import FabricSpec
from fabric.workload_model import generate_workload
from fabric.workload_model import trace_sha256
from fabric.fabric_simulator import FabricSimulator
from fabric.adaptive_scheduler import (
    SchedulerWeights,
    ablation_weights,
)


DEFAULT_CONFIG = Path("configs/e10_experiment.json")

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

LOWER_BETTER = (
    "mean_response_us",
    "p50_response_us",
    "p95_response_us",
    "p99_response_us",
    "host_service_us",
    "mean_queueing_us",
    "duration_us",
)

HIGHER_BETTER = (
    "throughput_rps",
    "deadline_goodput_rps",
)


def canonical_hash(value):

    content = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )

    return hashlib.sha256(
        content.encode("utf-8")
    ).hexdigest()


def read_json(path):

    path = Path(path)

    if path.suffix == ".gz":

        with gzip.open(
            path,
            "rt",
            encoding="utf-8",
        ) as stream:

            return json.load(stream)

    with path.open(
        encoding="utf-8"
    ) as stream:

        return json.load(stream)


def write_json(path, value):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if path.suffix == ".gz":

        content = json.dumps(
            value,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")

        path.write_bytes(
            gzip.compress(
                content,
                compresslevel=3,
                mtime=0,
            )
        )

    else:

        path.write_text(
            json.dumps(
                value,
                indent=2,
                allow_nan=False,
            ) + "\n",
            encoding="utf-8",
        )


def configurations(mode_config):

    combinations = itertools.product(
        *[
            mode_config[name]
            for name in FACTORS
        ]
    )

    for values in combinations:

        yield dict(
            zip(FACTORS, values)
        )


def is_ablation_case(
    metadata,
    mode_config,
):

    filters = mode_config[
        "ablation_filter"
    ]

    return all(
        metadata[key] in values
        for key, values in filters.items()
    )


def expected_counts(config, mode):

    mode_config = config[mode]

    primary = 0
    ablation = 0

    for metadata in configurations(
        mode_config
    ):

        primary += 1

        if is_ablation_case(
            metadata,
            mode_config,
        ):

            ablation += 1

    primary_runs = (
        primary * len(config["policies"])
    )

    ablation_runs = (
        ablation
        * len(config["ablation_variants"])
    )

    total = primary_runs + ablation_runs

    return {
        "primary_configurations": primary,
        "ablation_configurations": ablation,
        "primary_executions": primary_runs,
        "ablation_executions": ablation_runs,
        "total_executions": total,
        "request_instances": (
            total * mode_config["request_count"]
        ),
    }


def improvement(
    baseline,
    candidate,
    lower_better=True,
):

    if baseline == 0:

        return None

    difference = (
        baseline - candidate
        if lower_better
        else candidate - baseline
    )

    return (
        100.0 * difference / baseline
    )


def compare_summaries(
    baseline,
    candidate,
):

    result = {}

    for metric in LOWER_BETTER:

        result[metric + "_improvement_pct"] = (
            improvement(
                baseline[metric],
                candidate[metric],
                True,
            )
        )

    for metric in HIGHER_BETTER:

        result[metric + "_improvement_pct"] = (
            improvement(
                baseline[metric],
                candidate[metric],
                False,
            )
        )

    result[
        "deadline_attainment_change_pp"
    ] = 100.0 * (
        candidate["deadline_attainment"]
        - baseline["deadline_attainment"]
    )

    return result


def make_spec(
    config,
    metadata,
    requests,
):

    # Schedule degradation and recovery
    # relative to the workload arrival span.
    # The environment knows these boundaries;
    # the scheduler only samples current state.

    arrival_span = max(
        requests[-1].arrival_us
        - requests[0].arrival_us,
        1.0,
    )

    return FabricSpec(
        **config["resource_defaults"],
        host_cores=metadata["host_cores"],
        dma_a_gbps=metadata["dma_a_gbps"],
        network_gbps=metadata["network_gbps"],
        condition=metadata["conditions"],
        degradation_start_us=(
            arrival_span / 3.0
        ),
        recovery_start_us=(
            2.0 * arrival_span / 3.0
        ),
    )


def trace_key(metadata):

    return tuple(
        metadata[key]
        for key in (
            "host_cores",
            "precisions",
            "offered_loads",
            "distributions",
            "seeds",
        )
    )


def execute(
    config_path,
    mode,
    output_dir,
):

    config = read_json(config_path)

    mode_config = config[mode]

    output_dir = Path(output_dir)

    if (
        output_dir.exists()
        and any(output_dir.iterdir())
    ):

        raise ValueError(
            "Output directory must be empty"
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    counts = expected_counts(
        config,
        mode,
    )

    write_json(
        output_dir / "configuration.json",
        {
            "mode": mode,
            "configuration": config,
            "configuration_sha256": (
                canonical_hash(config)
            ),
            "expected_counts": counts,
        },
    )

    weights = SchedulerWeights(
        **config["scheduler_weights"]
    )

    variants = ablation_weights()

    trace_cache = {}

    execution_count = 0

    index = []

    for case_number, metadata in enumerate(
        configurations(mode_config),
        start=1,
    ):

        case_id = f"F{case_number:06d}"

        key = trace_key(metadata)

        if key not in trace_cache:

            requests = generate_workload(
                request_count=(
                    mode_config["request_count"]
                ),
                offered_load=(
                    metadata["offered_loads"]
                ),
                distribution=(
                    metadata["distributions"]
                ),
                precision=metadata["precisions"],
                seed=metadata["seeds"],
                reference_cores=(
                    metadata["host_cores"]
                ),
                burst_size=(
                    mode_config["burst_size"]
                ),
            )

            trace_id = (
                f"T{len(trace_cache) + 1:06d}"
            )

            fingerprint = trace_sha256(
                requests
            )

            trace_cache[key] = (
                trace_id,
                fingerprint,
                requests,
            )

            write_json(
                output_dir
                / "traces"
                / f"{trace_id}.json.gz",
                {
                    "trace_id": trace_id,
                    "trace_sha256": fingerprint,
                    "requests": [
                        item.snapshot()
                        for item in requests
                    ],
                },
            )

        trace_id, fingerprint, requests = (
            trace_cache[key]
        )

        spec = make_spec(
            config,
            metadata,
            requests,
        )

        summaries = {}

        case_records = []

        executions = [
            (policy, policy, weights)
            for policy in config["policies"]
        ]

        if is_ablation_case(
            metadata,
            mode_config,
        ):

            executions.extend(
                (
                    f"ablation_{name}",
                    "adaptive",
                    variants[name],
                )
                for name in config[
                    "ablation_variants"
                ]
            )

        for label, policy, selected_weights in (
            executions
        ):

            simulator = FabricSimulator(
                spec=spec,
                policy=policy,
                weights=selected_weights,
            )

            result = simulator.run(
                requests
            )

            execution_count += 1

            execution_id = (
                f"E{execution_count:07d}"
            )

            if (
                result["trace_sha256"]
                != fingerprint
            ):

                raise RuntimeError(
                    "Workload fingerprint mismatch"
                )

            record = {
                "execution_id": execution_id,
                "case_id": case_id,
                "trace_id": trace_id,
                "label": label,
                "metadata": metadata,
                "spec": asdict(spec),
                "weights": asdict(
                    selected_weights
                ),
                "result": result,
            }

            write_json(
                output_dir
                / "executions"
                / f"{execution_id}.json.gz",
                record,
            )

            summaries[label] = (
                result["summary"]
            )

            case_records.append({
                "execution_id": execution_id,
                "case_id": case_id,
                "trace_id": trace_id,
                "label": label,
                "metadata": metadata,
                "summary": result["summary"],
            })

        baseline = summaries[
            config["baseline"]
        ]

        reference = summaries[
            config["adaptive_reference"]
        ]

        for record in case_records:

            record["vs_static_host"] = (
                compare_summaries(
                    baseline,
                    record["summary"],
                )
            )

            record["vs_earliest_completion"] = (
                compare_summaries(
                    reference,
                    record["summary"],
                )
            )

            index.append(record)

        if case_number % 100 == 0:

            print(
                f"Completed {case_number} cases",
                flush=True,
            )

    if execution_count != counts[
        "total_executions"
    ]:

        raise RuntimeError(
            "Unexpected execution count"
        )

    summary = {
        "experiment_id": "E10",
        "mode": mode,
        "counts": counts,
        "unique_workload_traces": (
            len(trace_cache)
        ),
        "execution_index": index,
    }

    write_json(
        output_dir / "summary.json.gz",
        summary,
    )

    print(
        json.dumps(
            {
                "counts": counts,
                "unique_workload_traces": (
                    len(trace_cache)
                ),
            },
            indent=2,
        )
    )

    return summary


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG),
    )

    parser.add_argument(
        "--mode",
        choices=["pilot", "full"],
        default="pilot",
    )

    parser.add_argument(
        "--output-dir",
        required=True,
    )

    args = parser.parse_args()

    execute(
        args.config,
        args.mode,
        args.output_dir,
    )


if __name__ == "__main__":

    main()
