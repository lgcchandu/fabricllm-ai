"""Diagnose inference runtime and profiling components."""

import faulthandler
import gc
from pathlib import Path
from time import perf_counter

import torch

from models.llm_engine import LLMEngine
from memory.kv_cache import inspect_cache
from profiling.memory_monitor import MemoryMonitor
from workloads.generator import generate_workload
from utils.config import load_config
from utils.reproducibility import (
    collect_environment,
    write_json,
)


def log(message):
    print(message, flush=True)


def main():
    faulthandler.enable()
    faulthandler.dump_traceback_later(
        60, repeat=True
    )

    Path("results/diagnostics").mkdir(
        parents=True,
        exist_ok=True,
    )

    try:
        config = load_config()

        log("Collecting environment information")

        environment = collect_environment()

        write_json(
            "results/diagnostics/environment.json",
            environment,
        )

        log(f"PyTorch: {torch.__version__}")
        log("Initializing inference engine")

        engine = LLMEngine(config)

        start = perf_counter()

        log("Loading model and tokenizer")
        engine.load()

        load_seconds = perf_counter() - start

        log(
            f"Model loaded in "
            f"{load_seconds:.3f} seconds"
        )

        log(
            f"PyTorch threads: "
            f"{torch.get_num_threads()}"
        )

        log(
            f"Interop threads: "
            f"{torch.get_num_interop_threads()}"
        )

        # Basic inference diagnostics

        log("Preparing synthetic input")

        token_ids = engine.tokenizer.encode(
            "The quick brown fox jumps over the lazy dog.",
            add_special_tokens=False,
        )

        token_ids = (token_ids * 16)[:16]

        input_ids = torch.tensor(
            [token_ids],
            dtype=torch.long,
        )

        attention_mask = torch.ones_like(input_ids)

        log(f"Input shape: {input_ids.shape}")
        log("Starting prefill")

        start = perf_counter()

        prefill = engine.prefill(
            input_ids,
            attention_mask,
        )

        prefill_seconds = perf_counter() - start

        log(
            f"Prefill completed in "
            f"{prefill_seconds:.3f} seconds"
        )

        log("Inspecting prefill KV cache")

        cache = inspect_cache(
            prefill.state.past_key_values
        )

        log(f"Cache bytes: {cache['logical_bytes']}")

        log("Starting one decode operation")

        start = perf_counter()

        decode = engine.decode(prefill.state)

        decode_seconds = perf_counter() - start

        log(
            f"Decode completed in "
            f"{decode_seconds:.3f} seconds"
        )

        log("Starting integrated generation")

        result = engine.generate(
            input_ids,
            attention_mask,
            output_tokens=2,
        )

        expected_tokens = torch.cat(
            [
                prefill.state.next_token,
                decode.state.next_token,
            ],
            dim=1,
        ).tolist()

        assert (
            result["generated_token_ids"]
            == expected_tokens
        )

        assert result["total_output_tokens"] == 2
        assert result["cache_size_matches_theory"]

        assert (
            result["final_cache"]["sequence_length"]
            == 17
        )

        report = {
            "status": "completed",
            "measurement_type": "measured",
            "model_load_seconds": load_seconds,
            "prefill_seconds": prefill_seconds,
            "decode_seconds": decode_seconds,
            "initial_cache_bytes": cache[
                "logical_bytes"
            ],
            "output_equivalence": True,
            "generation": result,
            "model_information": (
                engine.model_information()
            ),
        }

        write_json(
            "results/diagnostics/report.json",
            report,
        )

        log("Basic diagnostic checks passed")

        # Extended profiling diagnostics

        log("Starting extended profiling diagnostics")
        log("Testing synthetic workload generator")

        start = perf_counter()

        workload = generate_workload(
            tokenizer=engine.tokenizer,
            prompt_tokens=32,
            batch_size=1,
            seed=42,
        )

        workload_seconds = perf_counter() - start

        log(
            f"Workload generated in "
            f"{workload_seconds:.3f} seconds"
        )

        log("Starting 32-token warm-up")

        start = perf_counter()

        warmup = engine.generate(
            workload.input_ids,
            workload.attention_mask,
            output_tokens=8,
        )

        warmup_seconds = perf_counter() - start

        log(
            f"Warm-up completed in "
            f"{warmup_seconds:.3f} seconds"
        )

        log("Testing garbage collection")

        start = perf_counter()
        gc.collect()
        gc_seconds = perf_counter() - start

        log(
            f"Garbage collection completed in "
            f"{gc_seconds:.3f} seconds"
        )

        log("Starting memory monitor")

        monitor = MemoryMonitor(interval_ms=10)
        monitor.start()

        log("Memory monitor started")
        log("Starting monitored inference")

        start = perf_counter()

        try:
            monitored_result = engine.generate(
                workload.input_ids,
                workload.attention_mask,
                output_tokens=8,
            )

            monitored_seconds = (
                perf_counter() - start
            )

            log(
                f"Monitored inference completed in "
                f"{monitored_seconds:.3f} seconds"
            )

        finally:
            log("Stopping memory monitor")
            memory = monitor.stop()
            log("Memory monitor stopped")

        assert (
            warmup["generated_token_ids"]
            == monitored_result["generated_token_ids"]
        )

        assert (
            monitored_result["total_output_tokens"]
            == 8
        )

        assert (
            monitored_result["final_cache"][
                "sequence_length"
            ] == 39
        )

        assert monitored_result[
            "cache_size_matches_theory"
        ]

        assert memory["sample_count"] >= 2

        extended_report = {
            "status": "completed",
            "measurement_type": "measured",
            "workload_generation_seconds": (
                workload_seconds
            ),
            "warmup_seconds": warmup_seconds,
            "garbage_collection_seconds": gc_seconds,
            "monitored_inference_seconds": (
                monitored_seconds
            ),
            "output_equivalence": True,
            "warmup": warmup,
            "monitored_generation": monitored_result,
            "memory": memory,
        }

        write_json(
            "results/diagnostics/extended_report.json",
            extended_report,
        )

        log("All extended diagnostic checks passed")
        log("All diagnostic checks passed")

    finally:
        faulthandler.cancel_dump_traceback_later()


if __name__ == "__main__":
    main()
