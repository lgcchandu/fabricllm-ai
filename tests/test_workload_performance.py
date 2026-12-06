"""Regression tests for workload generation efficiency."""

import torch

from workloads.generator import generate_workload


class CountingTokenizer:
    all_special_ids = [0, 1]

    def __init__(self):
        self.length_calls = 0
        self.vocabulary_calls = 0

    def __len__(self):
        self.length_calls += 1
        return 10000

    def get_vocab(self):
        self.vocabulary_calls += 1

        return {
            f"token_{index}": index
            for index in range(10000)
        }


def test_tokenizer_length_queried_once():
    tokenizer = CountingTokenizer()

    workload = generate_workload(
        tokenizer,
        prompt_tokens=32,
        seed=42,
    )

    assert tokenizer.length_calls == 1
    assert tokenizer.vocabulary_calls == 1
    assert workload.input_ids.shape == (1, 32)


def test_optimized_workload_is_deterministic():
    first = generate_workload(
        CountingTokenizer(),
        prompt_tokens=128,
        seed=42,
    )

    second = generate_workload(
        CountingTokenizer(),
        prompt_tokens=128,
        seed=42,
    )

    assert torch.equal(
        first.input_ids,
        second.input_ids,
    )


def test_optimized_workload_excludes_special_tokens():
    workload = generate_workload(
        CountingTokenizer(),
        prompt_tokens=512,
        seed=42,
    )

    assert not torch.any(workload.input_ids == 0)
    assert not torch.any(workload.input_ids == 1)

    assert torch.all(workload.input_ids >= 2)
    assert torch.all(workload.input_ids < 10000)
