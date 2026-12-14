"""E09 infrastructure processor offloading experiment runner."""

import argparse
from dataclasses import replace
import gzip
import hashlib
import itertools
import json
from pathlib import Path
import random
import statistics

from offload.host_model import (
    HostSpec,
    model_host_execution,
)

from offload.dma_model import DMASpec

from offload.ipu_model import (
    IPUSpec,
    model_offload_execution,
)

from offload.offload_policy import PolicySpec

from offload.offload_scheduler import (
    OffloadRequest,
    OffloadSimulator,
)


ROOT = Path(__file__).resolve().parents[1]

DEFAULT_CONFIG = (
    ROOT / "configs" / "e09_experiment.json"
)


def canonical_hash(value):

    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")

    return hashlib.sha256(encoded).hexdigest()


def read_json(path):

    path = Path(path)

    if path.suffix == ".gz":
        with gzip.open(
            path, "rt", encoding="utf-8"
        ) as handle:
            return json.load(handle)

    with path.open(
        "r", encoding="utf-8"
    ) as handle:
        return json.load(handle)


def write_json(path, value):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if path.suffix == ".gz":

        encoded = json.dumps(
            value,
            separators=(",", ":"),
            sort_keys=True,
            allow_nan=False,
        ).encode("utf-8")

        path.write_bytes(
            gzip.compress(
                encoded,
                compresslevel=3,
                mtime=0,
            )
        )

    else:

        path.write_text(
            json.dumps(
                value,
                indent=2,
                sort_keys=True,
                allow_nan=False,
            ) + "\n",
            encoding="utf-8",
        )


def kv_payload_bytes(
    sequence_length,
    precision,
    config,
):

    spec = config["kv_cache"]

    return (
        2
        * spec["layers"]
        * spec["kv_heads"]
        * spec["head_dimension"]
        * spec["batch_size"]
        * sequence_length
        * spec["precision_bytes"][precision]
    )


def sequence_distribution(
    distribution,
    lengths,
    config,
):

    if distribution in (
        "uniform",
        "bursty",
    ):

        return [
            (length, 1.0 / len(lengths))
            for length in lengths
        ]

    if distribution == "mixed":

        workload = config["workload"]

        probability = workload[
            "mixed_short_probability"
        ]

        short = workload[
            "mixed_short_sequence_lengths"
        ]

        long = workload[
            "mixed_long_sequence_lengths"
        ]

        return (
            [
                (
                    length,
                    probability / len(short),
                )
                for length in short
            ]
            + [
                (
                    length,
                    (1.0 - probability)
                    / len(long),
                )
                for length in long
            ]
        )

    raise ValueError(
        f"Unsupported distribution: {distribution}"
    )


def reference_capacity(
    config,
    host_spec,
    network_bandwidth,
    distribution,
    lengths,
):

    probabilities = sequence_distribution(
        distribution,
        lengths,
        config,
    )

    expected_host_us = 0.0

    expected_network_us = 0.0

    efficiency = config["network"][
        "efficiency"
    ]

    for length, probability in probabilities:

        payload = kv_payload_bytes(
            length,
            "float32",
            config,
        )

        expected_host_us += (
            probability
            * model_host_execution(
                payload,
                host_spec,
            ).cpu_service_us
        )

        expected_network_us += (
            probability
            * payload
            * 8.0
            / (
                network_bandwidth
                * efficiency
                * 1000.0
            )
        )

    host_capacity = (
        host_spec.cores
        * 1_000_000.0
        / expected_host_us
    )

    network_capacity = (
        1_000_000.0
        / expected_network_us
    )

    return min(
        host_capacity,
        network_capacity,
    )


def generate_workload(
    config,
    contention,
    host_spec,
    network_bandwidth,
    precision,
    offered_load,
    distribution,
    seed,
):

    lengths = contention[
        "sequence_lengths"
    ]

    probabilities = sequence_distribution(
        distribution,
        lengths,
        config,
    )

    population = [
        item[0]
        for item in probabilities
    ]

    weights = [
        item[1]
        for item in probabilities
    ]

    length_rng = random.Random(seed)

    arrival_rng = random.Random(
        seed + 1_000_003
    )

    capacity = reference_capacity(
        config,
        host_spec,
        network_bandwidth,
        distribution,
        lengths,
    )

    target_rate = (
        capacity * offered_load
    )

    requests = []

    arrival_us = 0.0

    for index in range(
        contention["request_count"]
    ):

        if index > 0:

            multiplier = 1.0

            if distribution == "bursty":

                phase = (
                    (index - 1)
                    // contention["burst_length"]
                ) % 2

                multiplier = (
                    config["workload"][
                        "burst_high_rate_multiplier"
                    ]
                    if phase == 0
                    else config["workload"][
                        "burst_low_rate_multiplier"
                    ]
                )

            arrival_us += (
                arrival_rng.expovariate(
                    target_rate
                    * multiplier
                    / 1_000_000.0
                )
            )

        length = length_rng.choices(
            population,
            weights=weights,
            k=1,
        )[0]

        requests.append(
            OffloadRequest(
                request_id=f"R{index + 1:06d}",
                arrival_us=arrival_us,
                payload_bytes=kv_payload_bytes(
                    length,
                    precision,
                    config,
                ),
                worker_id=0,
            )
        )

    return {
        "reference_capacity_rps": capacity,
        "target_arrival_rate_rps": target_rate,
        "requests": [
            request.snapshot()
            for request in requests
        ],
    }


def expected_counts(config, mode):

    analytical = config[mode]["analytical"]

    contention = config[mode]["contention"]

    analytical_count = (
        len(analytical["payload_bytes"])
        * len(analytical["dma_bandwidths_gbps"])
        * len(analytical["batch_sizes"])
    )

    baseline_count = 1

    for name in (
        "resource_profiles",
        "dma_bandwidths_gbps",
        "network_bandwidths_gbps",
        "precisions",
        "offered_loads",
        "distributions",
        "seeds",
    ):

        baseline_count *= len(
            contention[name]
        )

    candidate_count = (
        baseline_count
        * len(
            config["policy"]["candidates"]
        )
    )

    return {
        "analytical_configurations": (
            analytical_count
        ),
        "baseline_executions": baseline_count,
        "candidate_executions": candidate_count,
        "matched_comparisons": candidate_count,
        "matched_request_pairs": (
            candidate_count
            * contention["request_count"]
        ),
        "simulation_executions": (
            baseline_count
            + candidate_count
        ),
        "total_executions": (
            analytical_count
            + baseline_count
            + candidate_count
        ),
    }


def percentage(
    baseline,
    candidate,
    higher_is_better=False,
):

    if baseline == 0:
        return None

    if higher_is_better:

        return (
            100.0
            * (candidate - baseline)
            / baseline
        )

    return (
        100.0
        * (baseline - candidate)
        / baseline
    )


def compare_results(
    baseline,
    candidate,
):

    base_requests = baseline["requests"]

    candidate_requests = candidate["requests"]

    if len(base_requests) != len(
        candidate_requests
    ):

        raise ValueError(
            "Request counts differ"
        )

    for left, right in zip(
        base_requests,
        candidate_requests,
    ):

        if left["request"] != right["request"]:

            raise ValueError(
                "Matched request mismatch"
            )

    base = baseline["summary"]

    cand = candidate["summary"]

    improvements = {}

    for metric in (
        "mean_response_us",
        "p50_response_us",
        "p95_response_us",
        "p99_response_us",
        "mean_queueing_us",
        "host_service_us",
        "host_copied_bytes",
        "observation_us",
    ):

        improvements[metric] = percentage(
            base[metric],
            cand[metric],
        )

    for metric in (
        "throughput_rps",
        "payload_throughput_gbps",
    ):

        improvements[metric] = percentage(
            base[metric],
            cand[metric],
            higher_is_better=True,
        )

    common_window = max(
        base["observation_us"],
        cand["observation_us"],
    )

    return {
        "matched_request_count": len(
            base_requests
        ),
        "improvements_pct": improvements,
        "candidate_offload_fraction": (
            cand["offload_fraction"]
        ),
        "common_window_us": common_window,
        "baseline_common_throughput_rps": (
            len(base_requests)
            * 1_000_000.0
            / common_window
        ),
        "candidate_common_throughput_rps": (
            len(candidate_requests)
            * 1_000_000.0
            / common_window
        ),
        "mean_paired_response_delta_us": (
            statistics.fmean(
                right["response_us"]
                - left["response_us"]
                for left, right in zip(
                    base_requests,
                    candidate_requests,
                )
            )
        ),
    }


def execute(
    config_path,
    mode,
    output_dir,
):

    config = read_json(config_path)

    if mode not in ("pilot", "full"):

        raise ValueError(
            "Unsupported experiment mode"
        )

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    if any(output_dir.iterdir()):

        raise ValueError(
            "Output directory must be empty"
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

    host_default = HostSpec(
        **config["host"]
    )

    dma_default = DMASpec(
        **config["dma"]
    )

    ipu_default = IPUSpec(
        **config["ipu"]
    )

    analytical = config[mode]["analytical"]

    analytical_records = []

    for index, (
        payload,
        bandwidth,
        batch_size,
    ) in enumerate(
        itertools.product(
            analytical["payload_bytes"],
            analytical["dma_bandwidths_gbps"],
            analytical["batch_sizes"],
        ),
        start=1,
    ):

        dma_spec = replace(
            dma_default,
            bandwidth_gbps=bandwidth,
        )

        cost = model_offload_execution(
            payload_bytes=payload,
            batch_size=batch_size,
            host_spec=host_default,
            dma_spec=dma_spec,
            ipu_spec=ipu_default,
        )

        analytical_records.append(
            {
                "record_id": f"A{index:06d}",
                "dma_bandwidth_gbps": bandwidth,
                **cost.snapshot(),
            }
        )

    write_json(
        output_dir / "analytical.json",
        analytical_records,
    )

    contention = config[mode]["contention"]

    factors = itertools.product(
        contention["resource_profiles"],
        contention["dma_bandwidths_gbps"],
        contention["network_bandwidths_gbps"],
        contention["precisions"],
        contention["offered_loads"],
        contention["distributions"],
        contention["seeds"],
    )

    trace_index = {}

    baseline_index = []

    comparison_index = []

    comparison_number = 0

    for index, (
        profile,
        dma_bandwidth,
        network_bandwidth,
        precision,
        load,
        distribution,
        seed,
    ) in enumerate(
        factors,
        start=1,
    ):

        baseline_id = f"B{index:06d}"

        host_spec = replace(
            host_default,
            cores=profile["host_cores"],
        )

        dma_spec = replace(
            dma_default,
            bandwidth_gbps=dma_bandwidth,
            engines=profile["dma_engines"],
        )

        ipu_spec = replace(
            ipu_default,
            engines=profile["ipu_engines"],
        )

        metadata = {
            "resource_profile": profile["name"],
            "host_cores": profile["host_cores"],
            "dma_engines": profile["dma_engines"],
            "ipu_engines": profile["ipu_engines"],
            "dma_bandwidth_gbps": dma_bandwidth,
            "network_bandwidth_gbps": (
                network_bandwidth
            ),
            "precision": precision,
            "offered_load": load,
            "distribution": distribution,
            "seed": seed,
        }

        trace_key = canonical_hash(
            {
                "host_cores": host_spec.cores,
                "network_bandwidth_gbps": (
                    network_bandwidth
                ),
                "precision": precision,
                "offered_load": load,
                "distribution": distribution,
                "seed": seed,
            }
        )

        if trace_key not in trace_index:

            trace_id = (
                f"T{len(trace_index) + 1:06d}"
            )

            trace = generate_workload(
                config,
                contention,
                host_spec,
                network_bandwidth,
                precision,
                load,
                distribution,
                seed,
            )

            trace["trace_id"] = trace_id

            trace["requests_sha256"] = (
                canonical_hash(
                    trace["requests"]
                )
            )

            trace_index[trace_key] = trace_id

            write_json(
                output_dir
                / "traces"
                / f"{trace_id}.json.gz",
                trace,
            )

        else:

            trace_id = trace_index[trace_key]

            trace = read_json(
                output_dir
                / "traces"
                / f"{trace_id}.json.gz"
            )

        requests = [
            OffloadRequest(**record)
            for record in trace["requests"]
        ]

        def simulate(policy):

            policy_spec = PolicySpec(
                policy=policy,
                batch_size=(
                    contention["batch_size"]
                    if policy == "batched_offload"
                    else 1
                ),
                batch_timeout_us=config["policy"][
                    "batch_timeout_us"
                ],
                adaptive_margin_us=config["policy"][
                    "adaptive_margin_us"
                ],
            )

            return OffloadSimulator(
                host_spec=host_spec,
                dma_spec=dma_spec,
                ipu_spec=ipu_spec,
                policy_spec=policy_spec,
                network_bandwidth_gbps=(
                    network_bandwidth
                ),
                network_efficiency=config["network"][
                    "efficiency"
                ],
                propagation_us=config["network"][
                    "propagation_us"
                ],
            ).run(requests)

        baseline = simulate(
            config["policy"]["baseline"]
        )

        baseline_record = {
            "baseline_id": baseline_id,
            "trace_id": trace_id,
            "metadata": metadata,
            "result": baseline,
        }

        write_json(
            output_dir
            / "baselines"
            / f"{baseline_id}.json.gz",
            baseline_record,
        )

        baseline_index.append(
            {
                "baseline_id": baseline_id,
                "trace_id": trace_id,
                "metadata": metadata,
            }
        )

        for policy in config["policy"][
            "candidates"
        ]:

            comparison_number += 1

            comparison_id = (
                f"C{comparison_number:06d}"
            )

            candidate = simulate(policy)

            comparison = compare_results(
                baseline,
                candidate,
            )

            record = {
                "comparison_id": comparison_id,
                "baseline_id": baseline_id,
                "trace_id": trace_id,
                "metadata": metadata,
                "policy": policy,
                "comparison": comparison,
                "candidate": candidate,
            }

            write_json(
                output_dir
                / "comparisons"
                / f"{comparison_id}.json.gz",
                record,
            )

            comparison_index.append(
                {
                    "comparison_id": comparison_id,
                    "baseline_id": baseline_id,
                    "trace_id": trace_id,
                    "metadata": metadata,
                    "policy": policy,
                    "baseline_summary": (
                        baseline["summary"]
                    ),
                    "candidate_summary": (
                        candidate["summary"]
                    ),
                    "comparison": comparison,
                }
            )

        if index % 100 == 0:

            print(
                f"Completed {index}/"
                f"{counts['baseline_executions']}"
                " baseline configurations",
                flush=True,
            )

    summary = {
        "experiment_id": "E09",
        "mode": mode,
        "counts": counts,
        "unique_workload_traces": len(
            trace_index
        ),
        "baseline_index": baseline_index,
        "comparison_index": comparison_index,
    }

    write_json(
        output_dir / "summary.json",
        summary,
    )

    print(
        json.dumps(
            {
                **counts,
                "unique_workload_traces": len(
                    trace_index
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
        required=True,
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
