"""Execute deterministic E07 analytical experiments."""

import argparse
import itertools
import json
from pathlib import Path

from interconnect.collective_model import (
    NetworkSpec,
    model_collective,
)

from interconnect.distributed_inference import (
    DistributedInferenceSpec,
    evaluate_distributed_inference,
)

from experiments.run_e06 import (
    read_json,
    write_json,
    canonical_hash,
)


def execute(config_path, mode, output_dir):

    configuration = read_json(config_path)

    if mode not in ("pilot", "full"):
        raise ValueError("Invalid experiment mode")

    config = configuration[mode]

    directory = Path(output_dir)

    if directory.exists() and any(directory.iterdir()):
        raise ValueError(
            "Output directory must be empty"
        )

    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    collective_records = []
    inference_records = []

    specification = DistributedInferenceSpec(
        **configuration["inference"]
    )

    def network_for(bandwidth):

        return NetworkSpec(
            bandwidth_gbps=bandwidth,
            **configuration["network"],
        )

    for workers, bandwidth, payload in (
        itertools.product(
            config["workers"],
            config["bandwidth_gbps"],
            config["message_bytes"],
        )
    ):

        network = network_for(bandwidth)

        for operation, algorithm in (
            configuration["collectives"]
        ):

            result = model_collective(
                operation,
                algorithm,
                workers,
                payload,
                network,
            )

            collective_records.append({
                "record_id": (
                    f"C{len(collective_records) + 1:05d}"
                ),
                "network": network.snapshot(),
                **result.snapshot(),
            })

    for bandwidth, payload in itertools.product(
        config["bandwidth_gbps"],
        config["message_bytes"],
    ):

        network = network_for(bandwidth)

        result = model_collective(
            "point_to_point",
            "direct",
            2,
            payload,
            network,
        )

        collective_records.append({
            "record_id": (
                f"C{len(collective_records) + 1:05d}"
            ),
            "network": network.snapshot(),
            **result.snapshot(),
        })

    for workers, bandwidth, precision, algorithm, overlap in (
        itertools.product(
            config["workers"],
            config["bandwidth_gbps"],
            config["precisions"],
            configuration["inference_algorithms"],
            config["overlap_fractions"],
        )
    ):

        result = evaluate_distributed_inference(
            workers=workers,
            precision=precision,
            algorithm=algorithm,
            network=network_for(bandwidth),
            overlap_fraction=overlap,
            specification=specification,
        )

        inference_records.append({
            "record_id": (
                f"I{len(inference_records) + 1:05d}"
            ),
            **result,
        })

    write_json(
        directory / "configuration.json",
        {
            "mode": mode,
            "configuration": configuration,
            "configuration_sha256": canonical_hash(
                configuration
            ),
        },
    )

    write_json(
        directory / "collective_records.json",
        collective_records,
    )

    write_json(
        directory / "inference_records.json",
        inference_records,
    )

    summary = {
        "experiment_id": "E07",
        "measurement_type": "analytical",
        "mode": mode,
        "collective_configurations": len(
            collective_records
        ),
        "inference_configurations": len(
            inference_records
        ),
        "total_configurations": (
            len(collective_records)
            + len(inference_records)
        ),
    }

    write_json(
        directory / "summary.json",
        summary,
    )

    print(
        json.dumps(summary, indent=2),
        flush=True,
    )

    return summary


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        default="configs/e07_experiment.json",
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

    execute(
        args.config,
        args.mode,
        args.output_dir,
    )


if __name__ == "__main__":
    main()
