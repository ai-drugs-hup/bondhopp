"""Chunking the policy update must not change the gradient it produces.

The rollout samples `batch` molecules under no_grad and fits easily; the UPDATE re-forwards them with
gradients and OOMs past 16 on an all-atom pocket (measured, job 50290935). So the update is split
into micro-batches -- but a split that quietly rescales the gradient would make the learning rate
mean something different from every run in the project's history, and nothing in a progress.csv
would show it.

The whole correctness question is the WEIGHT each chunk carries. `pg` is a MEAN over the molecules
in the chunk, so backward-ing each chunk's mean sums to n_chunks x the true mean. Each chunk must be
scaled by its share of the batch instead.
"""
import sys
from pathlib import Path

import pytest
import torch

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))
# rl_training_utils imports pretrain_consistency, which sits on the pipelines path, not the package root
sys.path.insert(0, str(_ROOT / "pipelines" / "consistency"))

from utils.rl_training_utils import micro_batches


def test_the_chunks_partition_the_batch_exactly(
):
    """Every molecule is updated on, and none twice -- a dropped molecule is a silently smaller batch."""
    seen = [i for idx, _ in micro_batches(10, 4) for i in idx]
    assert sorted(seen) == list(range(10))


def test_the_last_chunk_is_short_rather_than_padded(
):
    assert [idx for idx, _ in micro_batches(10, 4)] == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]]


def test_the_weights_sum_to_one(
):
    """Not 1.0 means the effective learning rate changed with the chunk size."""
    for n, size in ((10, 4), (64, 16), (7, 3), (5, 5), (5, 9)):
        total = sum(w for _, w in micro_batches(n, size))
        assert total == pytest.approx(1.0), f"n={n} size={size} weights sum to {total}"


def test_a_weighted_sum_of_chunk_means_reconstructs_the_full_mean():
    """THE invariant. If this holds, the chunked backward gives the same gradient as the full one.

    The uneven case (7 into 3) is the one that catches a naive 1/n_chunks weight: chunks of 3, 3 and
    1 are not equal shares, so averaging the chunk means over-weights the straggler.
    """
    torch.manual_seed(0)
    for n, size in ((10, 4), (64, 16), (7, 3)):
        x = torch.randn(n)
        chunked = float(sum(w * x[idx].mean() for idx, w in micro_batches(n, size)))
        assert chunked == pytest.approx(float(x.mean()), abs=1e-6), f"n={n} size={size}"


def test_no_chunking_is_a_single_full_weight_chunk():
    """`update_batch: null` must process the full batch in a single chunk."""
    for size in (None, 64, 128):
        out = micro_batches(64, size)
        assert len(out) == 1
        assert out[0][0] == list(range(64))
        assert out[0][1] == 1.0


def test_the_gradient_matches_the_unchunked_one_on_a_real_parameter():
    """End-to-end on autograd, not just arithmetic: the thing we actually rely on is that
    `.grad` after the chunked backward equals `.grad` after the single backward."""
    torch.manual_seed(0)
    n = 12
    data = torch.randn(n, 3)
    target = torch.randn(n)

    def grad_with(size):
        w = torch.zeros(3, requires_grad=True)
        for idx, weight in micro_batches(n, size):
            pg = ((data[idx] @ w) - target[idx]).pow(2).mean()
            (pg * weight).backward()
        return w.grad.clone()

    assert torch.allclose(grad_with(4), grad_with(None), atol=1e-6)


def test_a_non_positive_chunk_size_is_refused():
    """0 would loop forever and a negative size would silently produce no chunks at all."""
    for bad in (0, -1):
        with pytest.raises(ValueError):
            micro_batches(10, bad)
