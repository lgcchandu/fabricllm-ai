"""CPU-based LLM engine with explicit prefill and decode."""

from dataclasses import dataclass
from time import perf_counter_ns
from typing import Any

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
)

from memory.kv_cache import (
    estimate_model_cache_bytes,
    inspect_cache,
)
from utils.config import load_config
from utils.reproducibility import (
    configure_torch_runtime,
    set_random_seed,
)


def elapsed_ms(start_ns: int) -> float:
    return (perf_counter_ns() - start_ns) / 1_000_000


@dataclass
class InferenceState:
    past_key_values: Any
    attention_mask: torch.Tensor
    next_token: torch.Tensor
    cached_tokens: int


@dataclass
class PrefillResult:
    state: InferenceState
    forward_ms: float
    first_token_ms: float


@dataclass
class DecodeResult:
    state: InferenceState
    forward_ms: float
    step_ms: float


class LLMEngine:
    """Research engine for deterministic CPU inference."""

    def __init__(self, config=None):
        self.config = (
            config if config is not None else load_config()
        )

        self.model_config = self.config["model"]
        self.runtime_config = self.config["runtime"]
        self.generation_config = self.config["generation"]

        self.model = None
        self.tokenizer = None
        self.resolved_revision = None
        self.load_time_ms = None

    def load(self) -> None:
        """Load the configured model and tokenizer."""

        if self.model is not None:
            return

        configure_torch_runtime(
            cpu_threads=self.runtime_config["cpu_threads"],
            interop_threads=self.runtime_config[
                "interop_threads"
            ],
            deterministic=self.runtime_config.get(
                "deterministic", True
            ),
        )

        set_random_seed(self.config["project"]["seed"])

        start = perf_counter_ns()

        model_name = self.model_config["name"]
        revision = self.model_config["revision"]

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            revision=revision,
            trust_remote_code=False,
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            revision=revision,
            torch_dtype=torch.float32,
            trust_remote_code=False,
            low_cpu_mem_usage=True,
            attn_implementation="eager",
            use_safetensors=True,
        )

        self.model.to("cpu")
        self.model.eval()

        self.resolved_revision = getattr(
            self.model.config,
            "_commit_hash",
            None,
        )

        if self.resolved_revision != revision:
            self.model = None
            raise RuntimeError(
                "Loaded model revision could not be verified."
            )

        self.load_time_ms = elapsed_ms(start)

    def require_loaded(self) -> None:
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Call load() before inference.")

    def validate_inputs(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> None:
        self.require_loaded()

        if input_ids.ndim != 2:
            raise ValueError(
                "input_ids must have shape [batch, sequence]."
            )

        if input_ids.dtype != torch.long:
            raise ValueError("input_ids must use torch.long.")

        if input_ids.shape != attention_mask.shape:
            raise ValueError("Attention mask shape mismatch.")

        if input_ids.device.type != "cpu":
            raise ValueError("Initial engine requires CPU tensors.")

        if attention_mask.device.type != "cpu":
            raise ValueError("Attention mask must be on CPU.")

        if input_ids.shape[0] < 1 or input_ids.shape[1] < 1:
            raise ValueError("Input workload cannot be empty.")

        if input_ids.shape[1] > self.model_config[
            "max_input_tokens"
        ]:
            raise ValueError("Input token limit exceeded.")

        if not torch.all(attention_mask == 1):
            raise ValueError(
                "Initial engine supports unpadded inputs only."
            )

        if (
            input_ids.min().item() < 0
            or input_ids.max().item()
            >= self.model.config.vocab_size
        ):
            raise ValueError("Input token ID is out of range.")

    @torch.inference_mode()
    def prefill(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> PrefillResult:
        """Process the full prompt and select the first token."""

        self.validate_inputs(input_ids, attention_mask)

        start = perf_counter_ns()
        forward_start = perf_counter_ns()

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=True,
            return_dict=True,
        )

        forward_ms = elapsed_ms(forward_start)

        next_token = torch.argmax(
            outputs.logits[:, -1, :],
            dim=-1,
            keepdim=True,
        )

        first_token_ms = elapsed_ms(start)

        state = InferenceState(
            past_key_values=outputs.past_key_values,
            attention_mask=attention_mask,
            next_token=next_token,
            cached_tokens=input_ids.shape[1],
        )

        if state.past_key_values is None:
            raise RuntimeError("Model did not return a KV cache.")

        return PrefillResult(
            state=state,
            forward_ms=forward_ms,
            first_token_ms=first_token_ms,
        )

    @torch.inference_mode()
    def decode(
        self,
        state: InferenceState,
    ) -> DecodeResult:
        """Consume one token and select the following token."""

        self.require_loaded()

        if state.next_token.ndim != 2:
            raise ValueError("Invalid decode token dimensions.")

        if state.next_token.shape[1] != 1:
            raise ValueError("Decode requires one token per batch.")

        start = perf_counter_ns()

        next_mask = torch.cat(
            [
                state.attention_mask,
                torch.ones(
                    (state.attention_mask.shape[0], 1),
                    dtype=state.attention_mask.dtype,
                    device=state.attention_mask.device,
                ),
            ],
            dim=1,
        )

        forward_start = perf_counter_ns()

        outputs = self.model(
            input_ids=state.next_token,
            attention_mask=next_mask,
            past_key_values=state.past_key_values,
            use_cache=True,
            return_dict=True,
        )

        forward_ms = elapsed_ms(forward_start)

        next_token = torch.argmax(
            outputs.logits[:, -1, :],
            dim=-1,
            keepdim=True,
        )

        step_ms = elapsed_ms(start)

        next_state = InferenceState(
            past_key_values=outputs.past_key_values,
            attention_mask=next_mask,
            next_token=next_token,
            cached_tokens=state.cached_tokens + 1,
        )

        if next_state.past_key_values is None:
            raise RuntimeError("Decode returned no KV cache.")

        return DecodeResult(
            state=next_state,
            forward_ms=forward_ms,
            step_ms=step_ms,
        )

    @torch.inference_mode()
    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        output_tokens: int,
    ) -> dict[str, Any]:
        """Generate a fixed number of tokens and record timings."""

        self.validate_inputs(input_ids, attention_mask)

        if type(output_tokens) is not int or output_tokens < 1:
            raise ValueError("output_tokens must be positive.")

        if output_tokens > self.generation_config[
            "max_new_tokens"
        ]:
            raise ValueError("Output token budget exceeded.")

        context_limit = getattr(
            self.model.config,
            "max_position_embeddings",
            None,
        )

        if (
            context_limit is not None
            and input_ids.shape[1] + output_tokens
            > context_limit
        ):
            raise ValueError("Model context limit exceeded.")

        if self.generation_config.get("stop_on_eos", False):
            raise ValueError(
                "Initial benchmarks require fixed-length generation."
            )

        request_start = perf_counter_ns()

        prefill_result = self.prefill(
            input_ids,
            attention_mask,
        )

        first_token_timestamp = perf_counter_ns()

        ttft_ms = (
            first_token_timestamp - request_start
        ) / 1_000_000

        state = prefill_result.state

        generated = [state.next_token]
        decode_step_ms = []
        decode_forward_ms = []

        for _ in range(output_tokens - 1):
            result = self.decode(state)
            state = result.state

            generated.append(state.next_token)
            decode_step_ms.append(result.step_ms)
            decode_forward_ms.append(result.forward_ms)

        last_token_timestamp = perf_counter_ns()

        generation_ms = (
            last_token_timestamp - request_start
        ) / 1_000_000

        decode_window_ms = (
            last_token_timestamp - first_token_timestamp
        ) / 1_000_000

        generated_ids = torch.cat(generated, dim=1)

        # Cache inspection is intentionally outside timed generation.
        cache_info = inspect_cache(state.past_key_values)

        expected_cache_bytes = estimate_model_cache_bytes(
            self.model.config,
            batch_size=input_ids.shape[0],
            sequence_length=state.cached_tokens,
            dtype=torch.float32,
        )

        if cache_info["sequence_length"] != state.cached_tokens:
            raise RuntimeError("Unexpected final cache length.")

        if cache_info["logical_bytes"] != expected_cache_bytes:
            raise RuntimeError(
                "Observed cache bytes differ from analytical estimate."
            )

        total_output_tokens = generated_ids.numel()

        return {
            "measurement_type": "measured",
            "status": "completed",
            "model_name": self.model_config["name"],
            "model_revision": self.resolved_revision,
            "device": "cpu",
            "dtype": "float32",
            "batch_size": input_ids.shape[0],
            "prompt_tokens_per_sequence": input_ids.shape[1],
            "output_tokens_per_sequence": output_tokens,
            "total_output_tokens": total_output_tokens,
            "generated_token_ids": generated_ids.tolist(),
            "prefill_forward_ms": prefill_result.forward_ms,
            "prefill_first_token_ms": (
                prefill_result.first_token_ms
            ),
            "ttft_ms": ttft_ms,
            "decode_step_ms": decode_step_ms,
            "decode_forward_ms": decode_forward_ms,
            "generation_ms": generation_ms,
            "tpot_ms": (
                decode_window_ms / (output_tokens - 1)
                if output_tokens > 1
                else None
            ),
            "output_tokens_per_second": (
                total_output_tokens / (generation_ms / 1000)
                if generation_ms > 0
                else None
            ),
            "decode_tokens_per_second": (
                input_ids.shape[0]
                * (output_tokens - 1)
                / (decode_window_ms / 1000)
                if output_tokens > 1 and decode_window_ms > 0
                else None
            ),
            "final_cache": cache_info,
            "expected_cache_bytes": expected_cache_bytes,
            "cache_size_matches_theory": True,
            "model_load_ms": self.load_time_ms,
        }

    def model_information(self) -> dict[str, Any]:
        """Return model architecture and runtime metadata."""

        self.require_loaded()

        config = self.model.config

        return {
            "model_name": self.model_config["name"],
            "requested_revision": self.model_config["revision"],
            "resolved_revision": self.resolved_revision,
            "model_type": config.model_type,
            "num_layers": config.num_hidden_layers,
            "hidden_size": config.hidden_size,
            "num_attention_heads": config.num_attention_heads,
            "num_kv_heads": getattr(
                config,
                "num_key_value_heads",
                config.num_attention_heads,
            ),
            "parameter_count": sum(
                parameter.numel()
                for parameter in self.model.parameters()
            ),
            "parameter_bytes": sum(
                parameter.numel() * parameter.element_size()
                for parameter in self.model.parameters()
            ),
            "device": "cpu",
            "dtype": "float32",
            "cpu_threads": torch.get_num_threads(),
            "interop_threads": torch.get_num_interop_threads(),
            "torch_version": str(torch.__version__),
            "model_load_ms": self.load_time_ms,
        }
