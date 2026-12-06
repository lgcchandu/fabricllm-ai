"""Deterministic synthetic token workloads for LLM research."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Workload:
    workload_id: str
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    prompt_tokens: int
    batch_size: int
    seed: int


def generate_workload(
    tokenizer,
    prompt_tokens: int,
    batch_size: int = 1,
    seed: int = 42,
) -> Workload:
    """Generate reproducible workloads with exact token counts."""

    if type(prompt_tokens) is not int or prompt_tokens <= 0:
        raise ValueError("prompt_tokens must be positive.")

    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer.")

    # Retrieve tokenizer metadata only once.
    vocab_size = len(tokenizer)
    vocabulary = tokenizer.get_vocab()
    special_ids = set(tokenizer.all_special_ids)

    # Avoid repeated tokenizer length queries.
    valid_ids = sorted(
        {
            token_id
            for token_id in vocabulary.values()
            if token_id not in special_ids
            and 0 <= token_id < vocab_size
        }
    )

    if not valid_ids:
        raise ValueError("Tokenizer has no usable tokens.")

    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)

    token_pool = torch.tensor(
        valid_ids,
        dtype=torch.long,
    )

    indices = torch.randint(
        low=0,
        high=len(token_pool),
        size=(batch_size, prompt_tokens),
        generator=generator,
    )

    input_ids = token_pool[indices]
    attention_mask = torch.ones_like(input_ids)

    return Workload(
        workload_id=(
            f"p{prompt_tokens}_b{batch_size}_s{seed}"
        ),
        input_ids=input_ids,
        attention_mask=attention_mask,
        prompt_tokens=prompt_tokens,
        batch_size=batch_size,
        seed=seed,
    )
