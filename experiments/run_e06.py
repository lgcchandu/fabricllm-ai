"""Execute the E06 matched inference experiment."""

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

from disaggregated.request import InferenceRequest
from disaggregated.compute_model import ComputeTimingModel
from disaggregated.colocated_engine import ColocatedEngine
from disaggregated.disaggregated_engine import DisaggregatedEngine

from workloads.disaggregated_workload import (
    PROMPT_LENGTHS,
    OUTPUT_LENGTHS,
    generate_disaggregated_workload,
)

from evaluation.disaggregated_metrics import SLOProfile

from evaluation.disaggregated_comparison import (
    compare_architectures,
)


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    path.write_text(
        json.dumps(
            data,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        ),
        encoding="utf-8",
    )


def read_json(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8")
    )


def canonical_hash(data):
    payload = json.dumps(
        data,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")

    return hashlib.sha256(payload).hexdigest()


def expected_reference_service_ms(
    distribution,
    timing_model,
):
    """Calculate expected service demand analytically."""

    if distribution in ("uniform", "bursty"):
        groups = [
            (
                1.0,
                PROMPT_LENGTHS,
                OUTPUT_LENGTHS,
            )
        ]

    elif distribution == "mixed":
        groups = [
            (0.4, (32, 64), (16, 32)),
            (0.4, (256, 512), (16, 32)),
            (0.2, (32, 64, 128), (64, 128)),
        ]

    else:
        raise ValueError(
            f"Unknown distribution: {distribution}"
        )

    weighted = []

    for probability, prompts, outputs in groups:

        services = [
            timing_model.request_service_time_ns(
                InferenceRequest(
                    "reference",
                    0,
                    prompt,
                    output,
                )
            )
            for prompt, output in itertools.product(
                prompts,
                outputs,
            )
        ]

        weighted.append(
            probability
            * math.fsum(services)
            / len(services)
        )

    return math.fsum(weighted) / 1_000_000


def configuration_groups(config):
    return itertools.product(
        config["worker_counts"],
        config["offered_loads"],
        config["distributions"],
        config["seeds"],
    )


def expected_comparisons(config):
    return math.prod(
        len(config[field])
        for field in (
            "worker_counts",
            "offered_loads",
            "distributions",
            "seeds",
            "precisions",
            "prefill_percentages",
        )
    )


def run_experiment(config_path, mode, output_dir):

    configuration = read_json(config_path)

    if mode not in ("pilot", "full"):
        raise ValueError("Invalid experiment mode")

    config = configuration[mode]

    output_dir = Path(output_dir)

    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(
            "Output directory must be empty"
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    timing = ComputeTimingModel()

    profiles = tuple(
        SLOProfile(**profile)
        for profile in configuration["slo_profiles"]
    )

    expected = expected_comparisons(config)

    references = {
        distribution: expected_reference_service_ms(
            distribution,
            timing,
        )
        for distribution in config["distributions"]
    }

    write_json(
        output_dir / "configuration.json",
        {
            "mode": mode,
            "configuration": configuration,
            "configuration_sha256": canonical_hash(
                configuration
            ),
            "timing_model": timing.snapshot(),
            "reference_service_ms": references,
            "expected_comparisons": expected,
        },
    )

    records = []
    baseline_executions = 0
    candidate_executions = 0
    trace_count = 0

    for workers, load, distribution, seed in (
        configuration_groups(config)
    ):

        workload = generate_disaggregated_workload(
            worker_count=workers,
            offered_load=load,
            distribution=distribution,
            request_count=config["request_count"],
            seed=seed,
            reference_service_ms=references[
                distribution
            ],
            burst_length=config["burst_length"],
        )

        trace_count += 1

        trace_id = f"trace_{trace_count:05d}"

        write_json(
            output_dir / "traces" / f"{trace_id}.json",
            workload.snapshot(),
        )

        for precision in config["precisions"]:

            baseline = ColocatedEngine(
                workers,
                timing_model=timing,
                precision=precision,
            )

            baseline.process_all(workload.requests)

            baseline_executions += 1

            for percentage in config[
                "prefill_percentages"
            ]:

                if workers * percentage % 100:
                    raise ValueError(
                        "Nonintegral worker allocation"
                    )

                prefill = workers * percentage // 100
                decode = workers - prefill

                if min(prefill, decode) <= 0:
                    raise ValueError(
                        "Empty worker pool"
                    )

                candidate = DisaggregatedEngine(
                    prefill,
                    decode,
                    timing_model=timing,
                    precision=precision,
                )

                candidate.process_all(
                    workload.requests
                )

                candidate_executions += 1

                comparison = compare_architectures(
                    baseline,
                    candidate,
                    slo_profiles=profiles,
                )

                run_id = (
                    f"comparison_"
                    f"{candidate_executions:05d}"
                )

                relative_path = (
                    f"comparisons/{run_id}.json"
                )

                metadata = {
                    "run_id": run_id,
                    "trace_id": trace_id,
                    "trace_sha256": workload.trace_sha256,
                    "workers": workers,
                    "prefill_workers": prefill,
                    "decode_workers": decode,
                    "prefill_percentage": percentage,
                    "precision": precision,
                    "offered_load": load,
                    "distribution": distribution,
                    "seed": seed,
                    "request_count": workload.request_count,
                    "path": relative_path,
                }

                write_json(
                    output_dir / relative_path,
                    {
                        "metadata": metadata,
                        "comparison": comparison,
                        "raw_results": {
                            "baseline": [
                                result.snapshot()
                                for result in baseline.results
                            ],
                            "candidate": [
                                result.snapshot()
                                for result in candidate.results
                            ],
                        },
                    },
                )

                records.append(metadata)

                print(
                    f"[{candidate_executions}/{expected}] "
                    f"{workers} workers | "
                    f"{prefill}/{decode} | "
                    f"{precision} | "
                    f"load={load} | "
                    f"{distribution} | seed={seed}",
                    flush=True,
                )

    if candidate_executions != expected:
        raise RuntimeError(
            "Experiment count mismatch"
        )

    summary = {
        "experiment_id": "E06",
        "measurement_type": "simulated",
        "mode": mode,
        "trace_count": trace_count,
        "baseline_executions": baseline_executions,
        "candidate_executions": candidate_executions,
        "total_engine_executions": (
            baseline_executions
            + candidate_executions
        ),
        "matched_comparisons": len(records),
        "matched_request_pairs": sum(
            record["request_count"]
            for record in records
        ),
        "records": records,
    }

    write_json(
        output_dir / "summary.json",
        summary,
    )

    print(
        json.dumps(
            {
                key: value
                for key, value in summary.items()
                if key != "records"
            },
            indent=2,
        )
    )

    return summary


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        default="configs/e06_experiment.json",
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
