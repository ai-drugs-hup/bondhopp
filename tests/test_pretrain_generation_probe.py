"""Cadence, executable chemistry parity, and real distributed metric reduction."""

import csv
import os
import shutil
import socket
from types import SimpleNamespace

import pytest
import torch
from rdkit import Chem
from pytorch_lightning import LightningModule, Trainer
from pytorch_lightning.plugins.environments import TorchElasticEnvironment
from pytorch_lightning.strategies import DDPStrategy
from torch_geometric.data import HeteroData, Batch
from torch_geometric.loader import DataLoader

from diffusion_hopping.analysis.build import MoleculeBuilder
from pipelines.consistency.pretrain_consistency import (
    LitConsistencyModel, LitConsistencyModelConfig, EvaluationMetricsCSVCallback,
)


class TinyModel(LightningModule):
    def __init__(self, label="student"):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))
        self.label = label
        self.lr = .01


def sample_clean_fixture(model, batch, sigmas, return_bonds):
    # The real analyse_samples must select EMA weights and the full NFE schedule.
    assert model.label == "ema"
    assert len(list(sigmas)) == 100
    assert not return_bonds
    return [batch.clone()]


def make_probe(config):
    model = LitConsistencyModel(
        SimpleNamespace(initial_timesteps=2, final_timesteps=100), sample_clean_fixture,
        TinyModel(), TinyModel("teacher"), config, TinyModel("ema"),
    )
    model.setup_metrics([])
    return model


def fixture_graph(disconnected=False):
    graph = HeteroData()
    graph["ligand"].x = torch.zeros(3, 10)
    graph["ligand"].x[:, 0] = 1
    graph["ligand"].pos = torch.tensor([[0., 0., 0.], [1.5, 0., 0.],
                                          [100. if disconnected else 3., 0., 0.]])
    graph["protein"].x = torch.zeros(1, 10)
    graph["protein"].pos = torch.zeros(1, 3)
    return graph


@pytest.mark.parametrize("resumed_epoch,next_epoch", [(0, 19), (18, 19), (19, 19),
                                                        (20, 39), (39, 39), (55, 59)])
def test_twentieth_epoch_cadence_survives_resume(resumed_epoch, next_epoch):
    config = LitConsistencyModelConfig(analyse_every_n_epochs=20, analyse_start_epoch=19)
    model = make_probe(config)
    trainer = SimpleNamespace(current_epoch=resumed_epoch, global_step=0, sanity_checking=False)
    model.trainer = trainer
    model.on_train_start()
    assert model.next_analyse_samples == next_epoch
    model.on_validation_epoch_start()
    assert model._run_validation == (resumed_epoch == next_epoch)
    if resumed_epoch != next_epoch:
        trainer.current_epoch = next_epoch
        model.on_validation_epoch_start()
    assert model._run_validation
    assert model.next_analyse_samples == next_epoch + 20
    trainer.sanity_checking = True
    model.on_validation_epoch_start()
    assert not model._run_validation


def test_cli_builder_matches_python_bindings(tmp_path, monkeypatch):
    executable = shutil.which("obabel")
    assert executable is not None
    monkeypatch.setenv("BONDHOPP_TMP", str(tmp_path))
    batch = Batch.from_data_list([fixture_graph(), fixture_graph(True)])
    cli = MoleculeBuilder(include_invalid=True, obabel_executable=executable)(batch)
    bindings = MoleculeBuilder(include_invalid=True)(batch)
    assert [Chem.MolToSmiles(m) for m in cli] == [Chem.MolToSmiles(m) for m in bindings]
    assert [len(Chem.GetMolFrags(m)) for m in cli] == [1, 2]
    assert not list((tmp_path / "obabel").glob("*_obabel.sdf"))


def test_missing_cli_fails_before_training():
    config = LitConsistencyModelConfig(analyse_every_n_epochs=20,
                                      eval_obabel_executable="/missing/bondhopp-obabel")
    model = make_probe(config)
    model.trainer = SimpleNamespace(current_epoch=0, global_step=0)
    with pytest.raises(FileNotFoundError, match="OpenBabel executable"):
        model.on_train_start()


class DistributedProbe(LitConsistencyModel):
    def validation_step(self, batch, batch_idx):
        self.log("test_total_loss", torch.tensor(0.0), batch_size=batch.num_graphs,
                 sync_dist=True)
        if self._run_validation and batch_idx < self.config.eval_max_batches:
            self.analyse_samples(batch, batch_idx)


class FixtureDataset(torch.utils.data.Dataset):
    def __len__(self):
        return 300

    def __getitem__(self, index):
        return fixture_graph(index % 2 == 1)


def distributed_probe_worker(rank, directory, port):
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE="2",
                      MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), BONDHOPP_TMP=directory)
    executable = shutil.which("obabel")
    assert executable is not None
    config = LitConsistencyModelConfig(
        use_ict=True, eval_use_ema=True, eval_sampling_steps=100,
        eval_max_batches=16, analyse_every_n_epochs=1, eval_obabel_executable=executable,
    )
    model = DistributedProbe(SimpleNamespace(initial_timesteps=2, final_timesteps=100), sample_clean_fixture,
                             TinyModel(), TinyModel("teacher"), config, TinyModel("ema"))
    model.setup_metrics([])
    # Two ranks x sixteen batches x eight graphs = 256 attempts, with bounded memory.
    loader = DataLoader(FixtureDataset(), batch_size=8)
    csv_path = os.path.join(directory, "evaluation_metrics.csv")
    # External launch mirrors Slurm; avoid Lightning spawn's numpy result serialization.
    strategy = DDPStrategy(process_group_backend="gloo", cluster_environment=TorchElasticEnvironment())
    trainer = Trainer(accelerator="cpu", devices=2, strategy=strategy, logger=False,
                      enable_checkpointing=False, enable_progress_bar=False,
                      callbacks=[EvaluationMetricsCSVCallback(csv_path)])
    trainer.validate(model, dataloaders=loader, verbose=False)


def test_distributed_probe_counts_and_csv(tmp_path):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    torch.multiprocessing.spawn(distributed_probe_worker, args=(str(tmp_path), port), nprocs=2)
    csv_path = tmp_path / "evaluation_metrics.csv"
    rows = list(csv.DictReader(csv_path.open()))
    assert len(rows) == 1
    row = rows[0]
    assert float(row["num_generated_molecules"]) == 256
    assert float(row["num_valid_molecules"]) == 256
    assert float(row["val_validity"]) == 1
    assert float(row["val_connectivity"]) == .5
    assert float(row["val_num_fragments"]) == 1.5
    assert 0 < float(row["qed_val"]) < 1
    assert 0 < float(row["sascore_val"]) < 1


class AccumulationProbe(LitConsistencyModel):
    def training_step(self, batch, batch_idx):
        loss = self.student_model.weight.square().mean()
        self.log("train_total_loss", loss, on_epoch=True)
        return loss

    def _log_gpu_memory_stats(self):
        return  # This test trains a scalar on CPU.


def test_accumulation_preserves_optimizer_step_ema():
    final_weights = []
    for accumulation in (1, 4):
        config = LitConsistencyModelConfig(use_ict=True, student_model_ema_decay_rate=.5,
                                          analyse_every_n_epochs=0)
        model = AccumulationProbe(SimpleNamespace(initial_timesteps=2, final_timesteps=100),
                                  sample_clean_fixture, TinyModel(), TinyModel("teacher"),
                                  config, TinyModel("ema"))
        trainer = Trainer(accelerator="cpu", devices=1, max_steps=2, logger=False,
                          accumulate_grad_batches=accumulation, enable_checkpointing=False,
                          enable_progress_bar=False, enable_model_summary=False,
                          num_sanity_val_steps=0)
        loader = torch.utils.data.DataLoader(torch.ones(8), batch_size=1)
        trainer.fit(model, train_dataloaders=loader)
        assert trainer.global_step == 2
        final_weights.append((model.student_model.weight.detach().clone(),
                              model.ema_student_model.weight.detach().clone()))
    assert torch.equal(final_weights[0][0], final_weights[1][0])
    assert torch.equal(final_weights[0][1], final_weights[1][1])
