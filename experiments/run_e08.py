"""Reproducible E08 experiment runner."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

from interconnect.rdma_model import (
    RDMANetworkSpec,
)

from interconnect.roce_model import (
    PacketizationSpec,
    evaluate_packetized_transfer,
)

from interconnect.network_cache_migration import (
    KVCacheNetworkSpec,
    evaluate_cache_migration,
)

from interconnect.network_scheduler import (
    FIFONetworkScheduler,
    generate_network_workload,
    reference_network_service_us,
    compare_network_schedulers,
)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(
            value,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )


def read_json(path):
    return json.loads(
        Path(path).read_text(
            encoding="utf-8",
        )
    )


def canonical_hash(value):
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")

    return hashlib.sha256(
        encoded
    ).hexdigest()


def factorial(configuration, keys):
    return itertools.product(
        *(configuration[key] for key in keys)
    )


ANALYTICAL_KEYS = (
    "protocols",
    "bandwidths_gbps",
    "payload_sizes_bytes",
    "mtu_bytes",
    "registration_modes",
)

CACHE_KEYS = (
    "protocols",
    "bandwidths_gbps",
    "sequence_lengths",
    "precisions",
    "mtu_bytes",
    "registration_modes",
)

TRACE_KEYS = (
    "bandwidths_gbps",
    "mtu_bytes",
    "worker_counts",
    "offered_loads",
    "distributions",
    "precisions",
    "seeds",
)


def expected_counts(configuration):
    analytical = sum(
        1 for _ in factorial(
            configuration["analytical"],
            ANALYTICAL_KEYS,
        )
    )

    cache = sum(
        1 for _ in factorial(
            configuration["cache_migration"],
            CACHE_KEYS,
        )
    )

    contention = configuration[
        "contention"
    ]

    traces = sum(
        1 for _ in factorial(
            contention,
            TRACE_KEYS,
        )
    )

    comparisons = (
        traces
        * len(contention["candidate_protocols"])
        * len(contention["registration_modes"])
    )

    return {
        "analytical_configurations": analytical,
        "cache_configurations": cache,
        "trace_count": traces,
        "baseline_executions": traces,
        "candidate_executions": comparisons,
        "matched_comparisons": comparisons,
        "matched_request_pairs": (
            comparisons
            * contention["request_count"]
        ),
        "total_executions": (
            analytical
            + cache
            + traces
            + comparisons
        ),
    }


def run_experiment(
    config_path,
    mode,
    output_dir,
):
    configuration = read_json(config_path)

    if configuration["experiment_id"] != "E08":
        raise ValueError(
            "Unexpected experiment ID"
        )

    if mode not in ("pilot", "full"):
        raise ValueError(
            "Unsupported experiment mode"
        )

    selected = configuration[mode]

    output = Path(output_dir)

    if output.exists() and any(
        output.iterdir()
    ):
        raise ValueError(
            "Output directory must be empty"
        )

    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    expected = expected_counts(selected)

    model = KVCacheNetworkSpec(
        **configuration["model"]
    )

    def network_for(bandwidth):
        return RDMANetworkSpec(
            bandwidth_gbps=bandwidth,
            **configuration["network_defaults"],
        )

    write_json(
        output / "configuration.json",
        {
            "mode": mode,
            "configuration": configuration,
            "configuration_sha256": (
                canonical_hash(configuration)
            ),
            "expected_counts": expected,
        },
    )

    analytical_records = []

    for index, values in enumerate(
        factorial(
            selected["analytical"],
            ANALYTICAL_KEYS,
        ),
        start=1,
    ):
        (
            protocol,
            bandwidth,
            payload,
            mtu,
            registration,
        ) = values

        report = evaluate_packetized_transfer(
            protocol=protocol,
            payload_bytes=payload,
            network=network_for(bandwidth),
            packetization=PacketizationSpec(
                mtu_bytes=mtu,
            ),
            registration_mode=registration,
        )

        analytical_records.append({
            "record_id": f"A{index:05d}",
            **report,
        })

    write_json(
        output / "analytical.json",
        analytical_records,
    )

    cache_records = []

    for index, values in enumerate(
        factorial(
            selected["cache_migration"],
            CACHE_KEYS,
        ),
        start=1,
    ):
        (
            protocol,
            bandwidth,
            length,
            precision,
            mtu,
            registration,
        ) = values

        report = evaluate_cache_migration(
            sequence_length=length,
            precision=precision,
            protocol=protocol,
            network=network_for(bandwidth),
            packetization=PacketizationSpec(
                mtu_bytes=mtu,
            ),
            registration_mode=registration,
            model=model,
        )

        cache_records.append({
            "record_id": f"K{index:05d}",
            **report,
        })

    write_json(
        output / "cache_migration.json",
        cache_records,
    )

    contention = selected["contention"]

    trace_count = 0
    comparison_count = 0
    request_pairs = 0
    index_records = []

    for values in factorial(
        contention,
        TRACE_KEYS,
    ):
        (
            bandwidth,
            mtu,
            workers,
            load,
            distribution,
            precision,
            seed,
        ) = values

        trace_count += 1

        trace_id = (
            f"T{trace_count:05d}"
        )

        network = network_for(
            bandwidth
        )

        packets = PacketizationSpec(
            mtu_bytes=mtu,
        )

        payload_sizes = tuple(
            model.payload_bytes(
                length,
                precision,
            )
            for length in contention[
                "sequence_lengths"
            ]
        )

        # FP32 reference is shared by both
        # precision variants to retain the
        # same arrival process.
        reference_payloads = tuple(
            model.payload_bytes(
                length,
                "float32",
            )
            for length in contention[
                "sequence_lengths"
            ]
        )

        reference = (
            reference_network_service_us(
                reference_payloads,
                network,
                packets,
                protocol="tcp",
            )
        )

        requests = generate_network_workload(
            worker_count=workers,
            request_count=contention[
                "request_count"
            ],
            offered_load=load,
            payload_sizes=payload_sizes,
            reference_service_us=reference,
            seed=seed,
            distribution=distribution,
            burst_length=contention[
                "burst_length"
            ],
        )

        snapshots = [
            request.snapshot()
            for request in requests
        ]

        trace_hash = canonical_hash(
            snapshots
        )

        metadata = {
            "trace_id": trace_id,
            "trace_sha256": trace_hash,
            "bandwidth_gbps": bandwidth,
            "mtu_bytes": mtu,
            "worker_count": workers,
            "offered_load": load,
            "distribution": distribution,
            "precision": precision,
            "seed": seed,
            "reference_service_us": reference,
            "request_count": len(requests),
        }

        write_json(
            output / "traces"
            / f"{trace_id}.json",
            {
                "metadata": metadata,
                "requests": snapshots,
            },
        )

        baseline = FIFONetworkScheduler(
            protocol="tcp",
            network=network,
            packetization=packets,
            registration_mode="cached",
        )

        baseline.process_all(requests)

        write_json(
            output / "baselines"
            / f"{trace_id}.json",
            {
                "metadata": metadata,
                "summary": baseline.summary(),
                "results": [
                    result.snapshot()
                    for result in baseline.results
                ],
            },
        )

        for protocol, registration in (
            itertools.product(
                contention[
                    "candidate_protocols"
                ],
                contention[
                    "registration_modes"
                ],
            )
        ):
            candidate = FIFONetworkScheduler(
                protocol=protocol,
                network=network,
                packetization=packets,
                registration_mode=registration,
            )

            candidate.process_all(requests)

            comparison = (
                compare_network_schedulers(
                    baseline,
                    candidate,
                )
            )

            comparison_count += 1

            record_id = (
                f"C{comparison_count:05d}"
            )

            record_metadata = {
                **metadata,
                "record_id": record_id,
                "candidate_protocol": protocol,
                "registration_mode": registration,
            }

            write_json(
                output / "comparisons"
                / f"{record_id}.json",
                {
                    "metadata": record_metadata,
                    "comparison": comparison,
                    "candidate_results": [
                        result.snapshot()
                        for result
                        in candidate.results
                    ],
                },
            )

            request_pairs += len(requests)

            index_records.append(
                record_metadata
            )

        if trace_count % 100 == 0:
            print(
                f"Completed {trace_count}/"
                f"{expected['trace_count']} traces",
                flush=True,
            )

    actual = {
        "analytical_configurations": (
            len(analytical_records)
        ),
        "cache_configurations": (
            len(cache_records)
        ),
        "trace_count": trace_count,
        "baseline_executions": trace_count,
        "candidate_executions": (
            comparison_count
        ),
        "matched_comparisons": (
            comparison_count
        ),
        "matched_request_pairs": (
            request_pairs
        ),
        "total_executions": (
            len(analytical_records)
            + len(cache_records)
            + trace_count
            + comparison_count
        ),
    }

    if actual != expected:
        raise RuntimeError(
            "Experimental count mismatch"
        )

    summary = {
        "experiment_id": "E08",
        "mode": mode,
        "counts": actual,
        "comparison_index": index_records,
    }

    write_json(
        output / "summary.json",
        summary,
    )

    print(
        json.dumps(actual, indent=2),
        flush=True,
    )

    return summary


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        default="configs/e08_experiment.json",
    )

    parser.add_argument(
        "--mode",
        choices=("pilot", "full"),
        required=True,
    )

    parser.add_argument(
        "--output-dir",
        required=True,
    )

    args = parser.parse_args()

    run_experiment(
        args.config,
        args.mode,
        args.output_dir,
    )


if __name__ == "__main__":
    main()
