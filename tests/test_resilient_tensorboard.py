"""TensorBoard I/O failures must not abort a training run.

Verifies that an OSError from the TensorBoard event writer is logged once and then ignored while
training and CSV logging continue, whereas non-I/O exceptions still propagate.
"""
import errno
import logging
import re
import sys
from pathlib import Path

import pytest

pytest.importorskip("tensorboard")
pytest.importorskip("torch")
pl = pytest.importorskip("pytorch_lightning")
import torch  # noqa: E402
from pytorch_lightning.loggers import CSVLogger, TensorBoardLogger  # noqa: E402

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))
from utils.resilient_tensorboard import ResilientTensorBoardLogger  # noqa: E402


def _eio(*args, **kwargs):
    raise OSError(errno.EIO, "Input/output error")


def _logger(tmp_path, cls=ResilientTensorBoardLogger):
    return cls(save_dir=str(tmp_path), name="", version="")


def test_a_healthy_logger_writes_event_files_like_the_stock_one(tmp_path):
    logger = _logger(tmp_path)
    logger.log_metrics({"loss": 0.5}, step=3)
    logger.finalize("success")
    events = list(Path(logger.log_dir).glob("events.out.tfevents.*"))
    assert events and events[0].stat().st_size > 0
    assert logger.disabled is False


def test_an_io_error_while_logging_scalars_is_survived_and_reported_once(tmp_path, caplog):
    logger = _logger(tmp_path)
    logger.experiment.add_scalar = _eio                       # the event file becomes unwritable
    with caplog.at_level(logging.WARNING):
        logger.log_metrics({"loss": 1.0}, step=1)             # the stock logger raises ValueError here
    errors = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert logger.disabled is True
    assert len(errors) == 1 and "Input/output error" in errors[0].getMessage()


def test_an_io_error_when_the_writer_is_flushed_at_finalize_is_survived(tmp_path):
    logger = _logger(tmp_path)
    logger.log_metrics({"loss": 1.0}, step=1)
    logger.experiment.flush = _eio                            # finalize -> flush -> OSError
    logger.finalize("failed")
    assert logger.disabled is True


def test_an_io_error_when_the_writer_is_flushed_by_save_is_survived(tmp_path):
    """Trainer calls logger.save() after logging, which flushes the writer."""
    logger = _logger(tmp_path)
    logger.log_metrics({"loss": 1.0}, step=1)
    logger.experiment.flush = _eio
    logger.save()
    assert logger.disabled is True


def test_after_an_io_error_the_writer_is_not_touched_again(tmp_path, caplog):
    logger = _logger(tmp_path)
    calls = []

    def counting_eio(*args, **kwargs):
        calls.append(1)
        _eio()

    logger.experiment.add_scalar = counting_eio
    with caplog.at_level(logging.WARNING):
        for step in range(5):
            logger.log_metrics({"loss": float(step)}, step=step)
        logger.save()
        logger.finalize("success")
    assert len(calls) == 1
    assert len([r for r in caplog.records if r.levelno >= logging.ERROR]) == 1


def test_a_failure_that_is_not_an_io_error_still_stops_the_run(tmp_path):
    logger = _logger(tmp_path)

    def broken(*args, **kwargs):
        raise RuntimeError("a genuine bug in the metric value")

    logger.experiment.add_scalar = broken
    with pytest.raises(ValueError) as caught:                 # Lightning's wrapper around the RuntimeError
        logger.log_metrics({"loss": 1.0}, step=1)
    assert isinstance(caught.value.__cause__, RuntimeError)
    assert logger.disabled is False


def test_control_the_stock_logger_dies_on_the_same_fault(tmp_path):
    """If this stops raising, Lightning changed the failure shape and the guard needs re-reading."""
    logger = _logger(tmp_path, cls=TensorBoardLogger)
    logger.experiment.add_scalar = _eio
    with pytest.raises(ValueError) as caught:
        logger.log_metrics({"loss": 1.0}, step=1)
    assert isinstance(caught.value.__cause__, OSError)


class _Tiny(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Linear(2, 1)

    def training_step(self, batch, batch_idx):
        loss = self.layer(batch[0]).pow(2).mean()
        self.log("train_loss", loss, on_step=True)
        return loss

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.01)


def _fit(tmp_path, tb_cls, broken="add_scalar"):
    data = torch.utils.data.DataLoader([(torch.randn(2),) for _ in range(8)], batch_size=2)
    tb = tb_cls(save_dir=str(tmp_path / "tb"), name="", version="")
    setattr(tb.experiment, broken, _eio)                      # unwritable from the first step
    csv = CSVLogger(save_dir=str(tmp_path / "csv"), name="", version="")
    trainer = pl.Trainer(max_steps=6, accelerator="cpu", devices=1, logger=[tb, csv], log_every_n_steps=1,
                         enable_checkpointing=False, enable_progress_bar=False, enable_model_summary=False)
    trainer.fit(_Tiny(), data)
    return trainer, csv


@pytest.mark.parametrize("broken", ["add_scalar", "flush"])
def test_a_training_run_completes_when_the_event_file_becomes_unwritable(tmp_path, broken):
    trainer, csv = _fit(tmp_path, ResilientTensorBoardLogger, broken)
    assert trainer.global_step == 6
    rows = (Path(csv.log_dir) / "metrics.csv").read_text().strip().splitlines()
    assert len(rows) > 1 and "train_loss" in rows[0]         # the CSV side channel kept recording


@pytest.mark.parametrize("broken,error", [("add_scalar", ValueError), ("flush", OSError)])
def test_control_the_same_training_run_dies_with_the_stock_logger(tmp_path, broken, error):
    with pytest.raises(error):
        _fit(tmp_path, TensorBoardLogger, broken)


@pytest.mark.parametrize("script", ["pipelines/consistency/pretrain_consistency.py",
                                    "pipelines/consistency/finetune_consistency.py"])
def test_the_training_scripts_use_the_resilient_logger(script):
    text = (_ROOT / script).read_text()
    assert re.search(r"ResilientTensorBoardLogger\(", text), f"{script} does not construct the resilient logger"
    assert not re.search(r"(?<!Resilient)TensorBoardLogger\(", text), f"{script} still builds a stock TensorBoardLogger"
