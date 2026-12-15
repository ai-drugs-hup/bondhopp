"""The command line of the evaluator: merging shards needs no dataset, sampling does.

scripts/run_benchmark.sh merges the shards of a run on several GPUs with `--merge --ckpt .. --out_base .. --exp ..` and no
--dataset. When --dataset was a required argument, that call failed with a usage error after the sampling had finished, so every
run on more than one GPU lost its output at the last step.
"""
import shlex
import sys
from pathlib import Path

import pytest

from pipelines.consistency import evaluate_pretrain_testset as evaluator

REPO = Path(__file__).resolve().parents[1]


def _parse(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["evaluate_pretrain_testset.py", *argv])
    return evaluator.parse_args()


def test_merge_runs_without_a_dataset(monkeypatch):
    args = _parse(monkeypatch, "--merge", "--ckpt", "weight.pt", "--out_base", "out", "--exp", "tag")
    assert args.merge
    assert args.dataset is None


def test_sampling_without_a_dataset_is_refused(monkeypatch, capsys):
    with pytest.raises(SystemExit) as refused:
        _parse(monkeypatch, "--ckpt", "weight.pt")
    assert refused.value.code == 2
    assert "--dataset is required" in capsys.readouterr().err


def test_sampling_takes_the_named_dataset(monkeypatch):
    args = _parse(monkeypatch, "--ckpt", "weight.pt", "--dataset", "crossdocked_allatom8")
    assert args.dataset == "crossdocked_allatom8"
    assert not args.merge


def test_the_merge_call_in_the_benchmark_script_parses(monkeypatch):
    """The call in scripts/run_benchmark.sh, with the shell variables replaced by placeholders."""
    script = (REPO / "scripts" / "run_benchmark.sh").read_text(encoding="utf-8")
    call = next(line for line in script.splitlines() if '"$EVALUATOR" --merge' in line)
    argv = ["x" if "$" in token else token for token in shlex.split(call.split('"$EVALUATOR"', 1)[1])]
    args = _parse(monkeypatch, *argv)
    assert args.merge
