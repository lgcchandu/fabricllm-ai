"""E01: Controlled LLM prefill and decode profiling."""

import argparse
import gc
import hashlib
import json
from pathlib import Path

import torch

from evaluation.metrics import summarize_profiling
from models.llm_engine import LLMEngine
from profiling.memory_monitor import MemoryMonitor
from utils.config import DEFAULT_CONFIG, load_config
from utils.reproducibility import (
    collect_environment,
    sha256_file,
    write_json,
)
from workloads.generator import generate_workload


def run_benchmark(
    config_path,
    output_dir,
    pilot=False,
):
    config = load_config(config_path)

    settings = config["profiling"]

    prompt_lengths = settings["prompt_lengths"]
    output_lengths = settings["output_lengths"]
    repetitions = settings["repetitions"]
    warmup_runs = settings["warmup_runs"]

    if pilot:
        prompt_lengths = [32, 128]
        output_lengths = [8, 16]
        repetitions = 2
        warmup_runs = 1

    output_dir = Path(output_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    write_json(
        output_dir / "environment.json",
        collect_environment(),
    )

    write_json(
        output_dir / "configuration.json",
        {
            "source_config_sha256": sha256_file(
                config_path
            ),
            "pilot": pilot,
            "prompt_lengths": prompt_lengths,
            "output_lengths": output_lengths,
            "repetitions": repetitions,
            "warmup_runs": warmup_runs,
            "configuration": config,
        },
    )

    engine = LLMEngine(config)
    engine.load()

    write_json(
        output_dir / "model_information.json",
        engine.model_information(),
    )

    records = []
    warmup_records = []

    planned_runs = (
        len(prompt_lengths)
        * len(output_lengths)
        * repetitions
    )

    print(
        f"Planned measured runs: {planned_runs}",
        flush=True,
    )

    for prompt_tokens in prompt_lengths:
        for output_tokens in output_lengths:

            workload = generate_workload(
                tokenizer=engine.tokenizer,
                prompt_tokens=prompt_tokens,
                batch_size=1,
                seed=config["project"]["seed"],
            )

            input_hash = hashlib.sha256(
                workload.input_ids.numpy().tobytes()
            ).hexdigest()

            configuration_id = (
                f"p{prompt_tokens}_o{output_tokens}"
            )

            warmup_error = None

            for warmup in range(warmup_runs):
                try:
                    result = engine.generate(
                        workload.input_ids,
                        workload.attention_mask,
                        output_tokens,
                    )

                    warmup_records.append(
                        {
                            "configuration_id": (
                                configuration_id
                            ),
                            "warmup_index": warmup,
                            "status": "completed",
                            "generation_ms": result[
                                "generation_ms"
                            ],
                        }
                    )

                    del result

                except Exception as exc:
                    warmup_error = (
                        f"{type(exc).__name__}: {exc}"
                    )

                    warmup_records.append(
                        {
                            "configuration_id": (
                                configuration_id
                            ),
                            "warmup_index": warmup,
                            "status": "failed",
                            "error": warmup_error,
                        }
                    )

                    break

            write_json(
                output_dir / "warmups.json",
                warmup_records,
            )

            for repetition in range(repetitions):

                record = {
                    "experiment_id": "E01",
                    "measurement_type": "measured",
                    "configuration_id": configuration_id,
                    "workload_id": workload.workload_id,
                    "input_sha256": input_hash,
                    "prompt_tokens": prompt_tokens,
                    "output_tokens": output_tokens,
                    "batch_size": 1,
                    "repetition": repetition,
                    "status": "failed",
                }

                if warmup_error is not None:
                    record["status"] = "skipped"
                    record["error"] = (
                        "Configuration warm-up failed: "
                        + warmup_error
                    )

                else:
                    try:
                        gc.collect()

                        monitor = MemoryMonitor(
                            settings[
                                "memory_sampling_interval_ms"
                            ]
                        )

                        monitor.start()

                        try:
                            result = engine.generate(
                                workload.input_ids,
                                workload.attention_mask,
                                output_tokens,
                            )
                        finally:
                            memory = monitor.stop()

                        expected_length = (
                            prompt_tokens
                            + output_tokens
                            - 1
                        )

                        if result["final_cache"][
                            "sequence_length"
                        ] != expected_length:
                            raise RuntimeError(
                                "Unexpected cache length."
                            )

                        if result[
                            "total_output_tokens"
                        ] != output_tokens:
                            raise RuntimeError(
                                "Output token count mismatch."
                            )

                        if not result[
                            "cache_size_matches_theory"
                        ]:
                            raise RuntimeError(
                                "Cache accounting mismatch."
                            )

                        record.update(
                            {
                                "status": "completed",
                                "metrics": result,
                                "memory": memory,
                            }
                        )

                    except Exception as exc:
                        record["error"] = (
                            f"{type(exc).__name__}: {exc}"
                        )

                records.append(record)

                write_json(
                    output_dir / "records.json",
                    records,
                )

                print(
                    f"[{len(records)}/{planned_runs}] "
                    f"{configuration_id} "
                    f"rep={repetition + 1} "
                    f"status={record['status']}",
                    flush=True,
                )

                if record["status"] != "completed":
                    print(
                        record.get("error", ""),
                        flush=True,
                    )

    summary = summarize_profiling(records)

    summary["planned_runs"] = planned_runs
    summary["pilot"] = pilot

    summary["all_repeated_outputs_identical"] = (
        bool(summary["configurations"])
        and all(
            group["identical_repeated_outputs"] is True
            for group in summary["configurations"]
        )
    )

    summary["all_cache_sizes_match_theory"] = (
        bool(records)
        and all(
            record["status"] == "completed"
            and record["metrics"][
                "cache_size_matches_theory"
            ]
            for record in records
        )
    )

    write_json(
        output_dir / "summary.json",
        summary,
    )

    print(
        json.dumps(
            {
                "planned_runs": planned_runs,
                "completed_runs": summary[
                    "completed_runs"
                ],
                "failed_runs": summary["failed_runs"],
                "configurations": summary[
                    "configuration_count"
                ],
                "all_cache_sizes_match_theory": summary[
                    "all_cache_sizes_match_theory"
                ],
                "all_repeated_outputs_identical": summary[
                    "all_repeated_outputs_identical"
                ],
            },
            indent=2,
        ),
        flush=True,
    )

    if (
        summary["total_runs"] != planned_runs
        or not summary["all_runs_completed"]
        or not summary["all_cache_sizes_match_theory"]
        or not summary["all_repeated_outputs_identical"]
    ):
        raise RuntimeError(
            "Experiment validation failed. "
            "Inspect the preserved research records."
        )

    return summary


def main():
    parser = argparse.ArgumentParser(
        description="FabricLLM AI inference profiling"
    )

    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG),
    )

    parser.add_argument(
        "--output-dir",
        default="results/measured/inference",
    )

    parser.add_argument(
        "--pilot",
        action="store_true",
        help="Run a reduced eight-measurement smoke test.",
    )

    args = parser.parse_args()

    run_benchmark(
        config_path=args.config,
        output_dir=args.output_dir,
        pilot=args.pilot,
    )


if __name__ == "__main__":
    main()
