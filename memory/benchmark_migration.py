"""E02: Model-based KV-cache migration experiments."""

import argparse
import gc
import hashlib
from pathlib import Path
from time import perf_counter_ns

import torch

from evaluation.migration_metrics import summarize_migration
from memory.cache_migration import (
    compare_caches,
    restore_cache,
    serialize_cache,
)
from memory.kv_cache import cache_layers, inspect_cache
from models.llm_engine import LLMEngine, InferenceState
from utils.config import DEFAULT_CONFIG, load_config
from utils.reproducibility import (
    collect_environment,
    sha256_file,
    write_json,
)
from workloads.generator import generate_workload


def elapsed_ms(start):
    return (perf_counter_ns() - start) / 1_000_000


def clone_cache(cache):
    """Create independent tensors for each continuation."""

    return tuple(
        (key.clone(), value.clone())
        for key, value in cache_layers(cache)
    )


def make_state(prefill_state, cache):
    """Restore cache representation expected by the model."""

    original = prefill_state.past_key_values

    if isinstance(original, (tuple, list)):
        restored_cache = cache
    else:
        cache_class = type(original)

        if not hasattr(
            cache_class, "from_legacy_cache"
        ):
            raise TypeError(
                "Unsupported model cache representation."
            )

        restored_cache = (
            cache_class.from_legacy_cache(cache)
        )

    return InferenceState(
        past_key_values=restored_cache,
        attention_mask=(
            prefill_state.attention_mask.clone()
        ),
        next_token=prefill_state.next_token.clone(),
        cached_tokens=prefill_state.cached_tokens,
    )


@torch.inference_mode()
def continue_decode(engine, state, steps=8):
    """Generate tokens after the original prefill token."""

    tokens = []

    start = perf_counter_ns()

    for _ in range(steps):
        result = engine.decode(state)
        state = result.state
        tokens.append(state.next_token.clone())

    latency = elapsed_ms(start)

    generated = torch.cat(tokens, dim=1)

    return generated, latency


def token_agreement(reference, candidate):
    if reference.shape != candidate.shape:
        raise ValueError(
            "Generated token shapes differ."
        )

    return (
        100.0
        * (reference == candidate).sum().item()
        / reference.numel()
    )


def measure_migration(
    engine,
    prefill_state,
    original_cache,
    reference_tokens,
    precision,
    decode_steps,
):
    start = perf_counter_ns()

    packet = serialize_cache(
        original_cache,
        precision=precision,
    )

    restored, restore_metadata = restore_cache(
        packet,
        restore_dtype=torch.float32,
    )

    roundtrip_ms = elapsed_ms(start)

    comparison = compare_caches(
        original_cache,
        restored,
    )

    state = make_state(
        prefill_state,
        restored,
    )

    generated, decode_ms = continue_decode(
        engine,
        state,
        steps=decode_steps,
    )

    output_equivalence = torch.equal(
        reference_tokens,
        generated,
    )

    metrics = {
        **packet.metadata,
        "verification_ms": restore_metadata[
            "verification_ms"
        ],
        "deserialization_ms": restore_metadata[
            "deserialization_ms"
        ],
        "restoration_ms": restore_metadata[
            "restoration_ms"
        ],
        "checksum_verified": restore_metadata[
            "checksum_verified"
        ],
        "roundtrip_ms": roundtrip_ms,
        "effective_payload_mib_per_second": (
            packet.metadata["payload_bytes"]
            / (1024 ** 2)
            / (roundtrip_ms / 1000)
            if roundtrip_ms > 0
            else None
        ),
        "exact_cache_match": comparison[
            "exact_match"
        ],
        "maximum_absolute_error": comparison[
            "maximum_absolute_error"
        ],
        "mean_absolute_error": comparison[
            "mean_absolute_error"
        ],
        "root_mean_squared_error": comparison[
            "root_mean_squared_error"
        ],
        "compared_cache_elements": comparison[
            "element_count"
        ],
        "decode_continuation_ms": decode_ms,
        "output_equivalence": output_equivalence,
        "token_agreement_percent": token_agreement(
            reference_tokens,
            generated,
        ),
        "reference_token_ids": (
            reference_tokens.tolist()
        ),
        "restored_token_ids": generated.tolist(),
        "payload_sha256": packet.sha256,
        "restored_logical_bytes": restore_metadata[
            "restored_cache"
        ]["logical_bytes"],
    }

    if not metrics["checksum_verified"]:
        raise RuntimeError(
            "Checksum validation failed."
        )

    if precision == "float32":
        if not comparison["exact_match"]:
            raise RuntimeError(
                "FP32 cache restoration changed values."
            )

        if not output_equivalence:
            raise RuntimeError(
                "FP32 migration changed generated tokens."
            )

    if precision == "float16":
        if (
            metrics["converted_logical_bytes"] * 2
            != metrics["original_logical_bytes"]
        ):
            raise RuntimeError(
                "Unexpected FP16 storage size."
            )

    return metrics


def run_benchmark(config_path, output_dir, pilot=False):
    config = load_config(config_path)

    prompt_lengths = (
        [32, 128] if pilot
        else [32, 64, 128, 256, 512]
    )

    batch_sizes = (
        [1] if pilot else [1, 2, 4]
    )

    precisions = ["float32", "float16"]

    repetitions = 2 if pilot else 3

    decode_steps = 8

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
            "batch_sizes": batch_sizes,
            "precisions": precisions,
            "repetitions": repetitions,
            "decode_steps": decode_steps,
            "warmup_runs_per_precision": 1,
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
    warmups = []
    baselines = []

    planned_runs = (
        len(prompt_lengths)
        * len(batch_sizes)
        * len(precisions)
        * repetitions
    )

    print(
        f"Planned measured runs: {planned_runs}",
        flush=True,
    )

    for prompt_tokens in prompt_lengths:
        for batch_size in batch_sizes:

            print(
                f"Preparing prompt={prompt_tokens}, "
                f"batch={batch_size}",
                flush=True,
            )

            workload = generate_workload(
                engine.tokenizer,
                prompt_tokens=prompt_tokens,
                batch_size=batch_size,
                seed=config["project"]["seed"],
            )

            input_hash = hashlib.sha256(
                workload.input_ids.numpy().tobytes()
            ).hexdigest()

            prefill = engine.prefill(
                workload.input_ids,
                workload.attention_mask,
            )

            original_cache = clone_cache(
                prefill.state.past_key_values
            )

            # Uninterrupted continuation reference.
            reference_tokens, baseline_ms = (
                continue_decode(
                    engine,
                    prefill.state,
                    steps=decode_steps,
                )
            )

            # Obtain a fresh prefill state because some
            # cache implementations mutate during decode.
            prefill = engine.prefill(
                workload.input_ids,
                workload.attention_mask,
            )

            fresh_cache = clone_cache(
                prefill.state.past_key_values
            )

            if not compare_caches(
                original_cache,
                fresh_cache,
            )["exact_match"]:
                raise RuntimeError(
                    "Repeated prefill cache mismatch."
                )

            baselines.append(
                {
                    "prompt_tokens": prompt_tokens,
                    "batch_size": batch_size,
                    "input_sha256": input_hash,
                    "prefill_ms": prefill.forward_ms,
                    "reference_decode_ms": baseline_ms,
                    "reference_token_ids": (
                        reference_tokens.tolist()
                    ),
                    "cache": inspect_cache(
                        original_cache
                    ),
                }
            )

            write_json(
                output_dir / "baselines.json",
                baselines,
            )

            for precision in precisions:
                print(
                    f"Warming up {precision}",
                    flush=True,
                )

                warmup_error = None

                try:
                    warmup = measure_migration(
                        engine,
                        prefill.state,
                        original_cache,
                        reference_tokens,
                        precision,
                        decode_steps,
                    )

                    warmups.append(
                        {
                            "prompt_tokens": (
                                prompt_tokens
                            ),
                            "batch_size": batch_size,
                            "precision": precision,
                            "status": "completed",
                            "roundtrip_ms": warmup[
                                "roundtrip_ms"
                            ],
                        }
                    )

                except Exception as exc:
                    warmup_error = (
                        f"{type(exc).__name__}: {exc}"
                    )

                    warmups.append(
                        {
                            "prompt_tokens": (
                                prompt_tokens
                            ),
                            "batch_size": batch_size,
                            "precision": precision,
                            "status": "failed",
                            "error": warmup_error,
                        }
                    )

                write_json(
                    output_dir / "warmups.json",
                    warmups,
                )

                for repetition in range(repetitions):
                    record = {
                        "experiment_id": "E02",
                        "measurement_type": "measured",
                        "transport_type": (
                            "local_in_memory"
                        ),
                        "prompt_tokens": prompt_tokens,
                        "batch_size": batch_size,
                        "precision": precision,
                        "repetition": repetition,
                        "input_sha256": input_hash,
                        "decode_steps": decode_steps,
                        "model_revision": (
                            engine.resolved_revision
                        ),
                        "status": "failed",
                    }

                    if warmup_error is not None:
                        record["status"] = "skipped"
                        record["error"] = warmup_error

                    else:
                        try:
                            gc.collect()

                            metrics = measure_migration(
                                engine,
                                prefill.state,
                                original_cache,
                                reference_tokens,
                                precision,
                                decode_steps,
                            )

                            record["metrics"] = metrics
                            record["status"] = "completed"

                        except Exception as exc:
                            record["error"] = (
                                f"{type(exc).__name__}: "
                                f"{exc}"
                            )

                    records.append(record)

                    write_json(
                        output_dir / "records.json",
                        records,
                    )

                    print(
                        f"[{len(records)}/{planned_runs}] "
                        f"prompt={prompt_tokens} "
                        f"batch={batch_size} "
                        f"precision={precision} "
                        f"status={record['status']}",
                        flush=True,
                    )

                    if record["status"] != "completed":
                        print(
                            record.get("error", ""),
                            flush=True,
                        )

    summary = summarize_migration(records)

    summary["planned_runs"] = planned_runs
    summary["pilot"] = pilot

    write_json(
        output_dir / "summary.json",
        summary,
    )

    if (
        len(records) != planned_runs
        or summary["failed_runs"] != 0
        or not summary["all_fp32_exact"]
        or not summary[
            "all_fp16_half_logical_storage"
        ]
    ):
        raise RuntimeError(
            "Migration experiment validation failed."
        )

    print(
        f"Validated {planned_runs} migration runs.",
        flush=True,
    )

    return summary


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG),
    )

    parser.add_argument(
        "--output-dir",
        default="results/measured/migration",
    )

    parser.add_argument(
        "--pilot",
        action="store_true",
    )

    args = parser.parse_args()

    run_benchmark(
        config_path=args.config,
        output_dir=args.output_dir,
        pilot=args.pilot,
    )


if __name__ == "__main__":
    main()
