"""Resume keeps metric history; SLURM has one writer; test data stays held out."""

import ast
import csv
from pathlib import Path
from types import SimpleNamespace

import pytest
from torch.utils.data import ConcatDataset

from pipelines.consistency.pretrain_consistency import (
    EvaluationMetricsCSVCallback, TrainingMetricsCSVCallback, TrainingConfig,
)


@pytest.mark.parametrize("callback", [TrainingMetricsCSVCallback, EvaluationMetricsCSVCallback])
def test_metric_history_survives_resume(tmp_path, monkeypatch, callback):
    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.setenv("SLURM_PROCID", "0")
    path = tmp_path / "metrics.csv"
    first = callback(str(path))
    trainer = SimpleNamespace(is_global_zero=True, callback_metrics={}, current_epoch=0, global_step=779)
    first._append_row(trainer)
    resumed = callback(str(path))
    trainer.current_epoch, trainer.global_step = 1, 1558
    resumed._append_row(trainer)
    rows = list(csv.DictReader(path.open()))
    assert [row["global_step"] for row in rows] == ["779", "1558"]


def test_slurm_worker_does_not_initialize_csv(tmp_path, monkeypatch):
    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    monkeypatch.setenv("SLURM_PROCID", "1")
    path = tmp_path / "metrics.csv"
    TrainingMetricsCSVCallback(str(path))
    assert not path.exists()


def test_resume_refuses_different_csv_schema(tmp_path, monkeypatch):
    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.setenv("SLURM_PROCID", "0")
    path = tmp_path / "metrics.csv"
    path.write_text("unrelated,schema\n1,2\n")
    with pytest.raises(ValueError, match="schema differs"):
        TrainingMetricsCSVCallback(str(path))
    assert path.read_text() == "unrelated,schema\n1,2\n"


@pytest.mark.parametrize("merge,expected", [(False, 300), (True, 400)])
def test_real_validation_split_block(merge, expected):
    source = Path("pipelines/consistency/pretrain_consistency.py").read_text()
    function = next(node for node in ast.parse(source).body
                    if isinstance(node, ast.FunctionDef) and node.name == "run_training")
    condition = next(node for node in function.body if isinstance(node, ast.If)
                     and "config.merge_test_into_val" in ast.unparse(node.test))
    dm = SimpleNamespace(val_dataset=list(range(300)), test_dataset=list(range(100)))
    code = compile(ast.Module(body=[condition], type_ignores=[]), "<actual-validation-block>", "exec")
    exec(code, {"config": SimpleNamespace(merge_test_into_val=merge), "data_module": dm,
                "ConcatDataset": ConcatDataset})
    assert len(dm.val_dataset) == expected


def test_canonical_experiment_layout(tmp_path):
    config = TrainingConfig(model_config=None, consistency_training=None, consistency_sampling=None,
                            lit_cm_config=None, seed=44, report_dir=str(tmp_path / "consistency_model_training"),
                            tmp_dir=str(tmp_path / "tmp/exp_58"), devices=4, num_workers=8,
                            check_val_every_n_epoch=1, source_config_path="config.yaml", raw_yaml_config={},
                            experiment_id=58, merge_test_into_val=False)
    run = tmp_path / "consistency_model_training/exp_58_consistency_model"
    assert Path(config.checkpoints_dir) == run / "checkpoints"
    assert Path(config.evaluation_csv_path) == run / "evaluation/evaluation_metrics.csv"
    assert Path(config.training_csv_path) == run / "training_metrics.csv"
