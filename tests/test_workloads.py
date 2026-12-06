"""Tests for deterministic synthetic inference workloads."""

import pytest
import torch

from workloads.generator import generate_workload


class FakeTokenizer:
    all_special_ids = [0, 1]

    def __len__(self):
        return 100

    def get_vocab(self):
        return {
            f"token_{index}": index
            for index in range(100)
        }


@pytest.mark.parametrize("length", [32, 64, 128, 256, 512])
def test_exact_prompt_length(length):
    workload = generate_workload(
        FakeTokenizer(),
        prompt_tokens=length,
    )

    assert workload.input_ids.shape == (1, length)
    assert workload.attention_mask.shape == (1, length)
    assert workload.prompt_tokens == length


@pytest.mark.parametrize("batch_size", [1, 2, 4])
def test_batch_size(batch_size):
    workload = generate_workload(
        FakeTokenizer(),
        prompt_tokens=32,
        batch_size=batch_size,
    )

    assert workload.input_ids.shape == (
        batch_size, 32
    )


def test_deterministic_workloads():
    first = generate_workload(
        FakeTokenizer(), 64, seed=42
    )

    second = generate_workload(
        FakeTokenizer(), 64, seed=42
    )

    assert torch.equal(
        first.input_ids,
        second.input_ids,
    )


def test_different_seeds():
    first = generate_workload(
        FakeTokenizer(), 64, seed=42
    )

    second = generate_workload(
        FakeTokenizer(), 64, seed=43
    )

    assert not torch.equal(
        first.input_ids,
        second.input_ids,
    )


def test_special_tokens_excluded():
    workload = generate_workload(
        FakeTokenizer(), 512
    )

    assert not torch.any(workload.input_ids == 0)
    assert not torch.any(workload.input_ids == 1)


def test_attention_mask():
    workload = generate_workload(
        FakeTokenizer(), 32
    )

    assert torch.all(workload.attention_mask == 1)


@pytest.mark.parametrize("length", [0, -1, True, 1.5])
def test_invalid_prompt_length(length):
    with pytest.raises(ValueError):
        generate_workload(
            FakeTokenizer(),
            prompt_tokens=length,
        )


@pytest.mark.parametrize("batch_size", [0, -1, True])
def test_invalid_batch_size(batch_size):
    with pytest.raises(ValueError):
        generate_workload(
            FakeTokenizer(),
            prompt_tokens=32,
            batch_size=batch_size,
        )


def test_invalid_seed():
    with pytest.raises(ValueError):
        generate_workload(
            FakeTokenizer(),
            prompt_tokens=32,
            seed=-1,
        )
