import os
from pathlib import Path
import csv
import yaml
import argparse
from enum import Enum
from rdkit import Chem
from rdkit.Chem import Draw, Descriptors
from datetime import datetime
from types import SimpleNamespace

# Pytorch Lightning imports
from pytorch_lightning.callbacks import Callback, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger
from pytorch_lightning import LightningModule, Trainer, seed_everything
from pytorch_lightning.plugins.environments import LightningEnvironment

# Pytorch
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torchvision.utils import make_grid
from torchvision.transforms import ToTensor

# Other imports
from typing import List
from typing import Any, Tuple, Union, Iterator, Dict, Optional
from dataclasses import dataclass, asdict
from torch.utils.data import ConcatDataset
from utils._util_consistency import get_datamodule, get_consistency_models, ema_decay_rate_schedule
from utils.resilient_tensorboard import ResilientTensorBoardLogger

# Diffusion Hopping models
from diffusion_hopping.analysis.build import MoleculeBuilder
from diffusion_hopping.analysis.metrics import (
    MolecularConnectivity,
    MolecularLargestFragmentFraction,
    MolecularLipinski,
    MolecularLogP,
    MolecularMeanNNDistance,
    MolecularNovelty,
    MolecularNumFragments,
    MolecularQEDValue,
    MolecularSAScore,
    MolecularValidity,
)
from diffusion_hopping.model.consistency_lightning import ConsistencyDiffusionHoppingModel
from diffusion_hopping.model.enum import Architecture
from diffusion_hopping.model import util as util
from consistency.models_consistency import *

image_to_tensor = ToTensor()

def _initialise_metrics_csv(csv_path, columns):
    if not _is_rank_zero():
        return
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    if os.path.isfile(csv_path) and os.path.getsize(csv_path):
        with open(csv_path, newline="", encoding="utf-8") as f:
            if next(csv.reader(f)) != columns:
                raise ValueError(f"Metric CSV schema differs from this trainer: {csv_path}")
        return
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(columns)

class TrainingMetricsCSVCallback(Callback):
    columns = [
        "epoch",
        "global_step",
        "train_total_loss",
        "train_x_loss",
        "train_pos_loss",
        "train_dist_loss",
        "train_bond_loss",
        "train_bond_recall",
        "train_bond_precision",
        "test_total_loss",
        "test_x_loss",
        "test_pos_loss",
        "test_dist_loss",
    ]

    def __init__(self, csv_path: str) -> None:
        self.csv_path = csv_path
        _initialise_metrics_csv(self.csv_path, self.columns)

    @staticmethod
    def _metric_value(metrics: Dict[str, Any], key: str) -> Any:
        value = metrics.get(key)
        if isinstance(value, torch.Tensor):
            return float(value.detach().cpu().item())
        return value

    def _append_row(self, trainer: Trainer) -> None:
        if not trainer.is_global_zero:
            return
        metrics = trainer.callback_metrics
        row = {
            "epoch": int(trainer.current_epoch),
            "global_step": int(trainer.global_step),
            "train_total_loss": self._metric_value(metrics, "train_total_loss"),
            "train_x_loss": self._metric_value(metrics, "train_x_loss"),
            "train_pos_loss": self._metric_value(metrics, "train_pos_loss"),
            "train_dist_loss": self._metric_value(metrics, "train_dist_loss"),
            "train_bond_loss": self._metric_value(metrics, "train_bond_loss"),
            "train_bond_recall": self._metric_value(metrics, "train_bond_recall"),
            "train_bond_precision": self._metric_value(metrics, "train_bond_precision"),
            "test_total_loss": self._metric_value(metrics, "test_total_loss"),
            "test_x_loss": self._metric_value(metrics, "test_x_loss"),
            "test_pos_loss": self._metric_value(metrics, "test_pos_loss"),
            "test_dist_loss": self._metric_value(metrics, "test_dist_loss"),
        }
        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.columns)
            writer.writerow(row)

    def on_train_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        self._append_row(trainer)

class EvaluationMetricsCSVCallback(Callback):
    columns = [
        "epoch",
        "global_step",
        "train_total_loss",
        "train_x_loss",
        "train_pos_loss",
        "train_dist_loss",
        "train_bond_loss",
        "train_bond_recall",
        "train_bond_precision",
        "test_total_loss",
        "test_x_loss",
        "test_pos_loss",
        "test_dist_loss",
        "test_bond_loss",
        "test_bond_recall",
        "test_bond_precision",
        "test_bond_recall_single",
        "test_bond_recall_double",
        "test_bond_recall_triple",
        "test_bond_recall_aromatic",
        "num_generated_molecules",
        "num_valid_molecules",
        "val_novelty",
        "val_validity",
        "val_connectivity",
        "val_connected_fraction",
        "val_num_fragments",
        "val_mean_nn_distance",
        "val_connectivity_bonds",
        "val_conn_frac_bonds",
        "val_bonds_per_atom",
        "val_bond_length_mae",
        "val_bond_length_in_tol",
        "val_lipinski",
        "logp_val",
        "qed_val",
        "sascore_val",
    ]
    # FINETUNE-only chemotype columns, inserted only when include_chemotype=True (kept out of pretrain CSVs).
    chemotype_columns = ["val_fused_aromatic_frac", "val_num_aromatic_rings", "val_num_rotatable_bonds"]

    def __init__(self, csv_path: str, include_chemotype: bool = False) -> None:
        self.csv_path = csv_path
        # Append the chemotype columns (before the drug-likeness block) only for fine-tune runs.
        self.columns = list(self.columns)
        if include_chemotype:
            i = self.columns.index("val_lipinski")
            self.columns[i:i] = self.chemotype_columns
        _initialise_metrics_csv(self.csv_path, self.columns)

    @staticmethod
    def _metric_value(metrics: Dict[str, Any], key: str) -> Any:
        value = metrics.get(key)
        if isinstance(value, torch.Tensor):
            return float(value.detach().cpu().item())
        return value

    def _append_row(self, trainer: Trainer, generated: bool = True) -> None:
        if not trainer.is_global_zero:
            return
        metrics = trainer.callback_metrics
        # Generation-derived metrics (Connectivity, NumFragments, nn-distance, QED, ...) only
        # refresh on the epochs where analyse_samples actually ran (every analyse_every_n_epochs).
        # On other epochs Lightning still holds the previous values in callback_metrics, so we
        # would otherwise forward-fill stale numbers. Write a blank instead when nothing was
        # generated, so the CSV only shows evaluation metrics on rows with a real evaluation.
        def gen(key: str) -> Any:
            return self._metric_value(metrics, key) if generated else None
        row = {
            "epoch": int(trainer.current_epoch),
            "global_step": int(trainer.global_step),
            "train_total_loss": self._metric_value(metrics, "train_total_loss"),
            "train_x_loss": self._metric_value(metrics, "train_x_loss"),
            "train_pos_loss": self._metric_value(metrics, "train_pos_loss"),
            "train_dist_loss": self._metric_value(metrics, "train_dist_loss"),
            "train_bond_loss": self._metric_value(metrics, "train_bond_loss"),
            "train_bond_recall": self._metric_value(metrics, "train_bond_recall"),
            "train_bond_precision": self._metric_value(metrics, "train_bond_precision"),
            "test_total_loss": self._metric_value(metrics, "test_total_loss"),
            "test_x_loss": self._metric_value(metrics, "test_x_loss"),
            "test_pos_loss": self._metric_value(metrics, "test_pos_loss"),
            "test_dist_loss": self._metric_value(metrics, "test_dist_loss"),
            "test_bond_loss": self._metric_value(metrics, "test_bond_loss"),
            "test_bond_recall": self._metric_value(metrics, "test_bond_recall"),
            "test_bond_recall_single": self._metric_value(metrics, "test_bond_recall_single"),
            "test_bond_recall_double": self._metric_value(metrics, "test_bond_recall_double"),
            "test_bond_recall_triple": self._metric_value(metrics, "test_bond_recall_triple"),
            "test_bond_recall_aromatic": self._metric_value(metrics, "test_bond_recall_aromatic"),
            "test_bond_precision": self._metric_value(metrics, "test_bond_precision"),
            "num_generated_molecules": gen("num_generated_molecules"),
            "num_valid_molecules": gen("num_valid_molecules"),
            "val_novelty": gen("Novelty/val"),
            "val_validity": gen("Validity/val"),
            "val_connectivity": gen("Connectivity/val"),
            "val_connected_fraction": gen("LargestFragment/val"),
            "val_num_fragments": gen("NumFragments/val"),
            "val_mean_nn_distance": gen("MeanNNDistance/val"),
            "val_connectivity_bonds": gen("val_connectivity_bonds"),
            "val_conn_frac_bonds": gen("val_conn_frac_bonds"),
            "val_bonds_per_atom": gen("val_bonds_per_atom"),
            "val_bond_length_mae": gen("val_bond_length_mae"),
            "val_bond_length_in_tol": gen("val_bond_length_in_tol"),
            "val_fused_aromatic_frac": gen("val_fused_aromatic_frac"),
            "val_num_aromatic_rings": gen("val_num_aromatic_rings"),
            "val_num_rotatable_bonds": gen("val_num_rotatable_bonds"),
            "val_lipinski": gen("Lipinski/val"),
            "logp_val": gen("LogP/val"),
            "qed_val": gen("QED/val"),
            "sascore_val": gen("SAScore/val"),
        }
        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            # extrasaction='ignore' drops the chemotype keys for pretrain runs (include_chemotype=False),
            # where those columns are absent from self.columns.
            writer = csv.DictWriter(f, fieldnames=self.columns, extrasaction="ignore")
            writer.writerow(row)

    def on_validation_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        # Only treat the generation columns as valid when analyse_samples ran this epoch.
        generated = bool(getattr(pl_module, "_run_validation", False))
        self._append_row(trainer, generated=generated)

    def on_test_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        self._append_row(trainer, generated=True)

class PlainTextProgressLogger(Callback):
    """Plain-text training/validation logging mirrored to a file
    (`training_progress.log` in the run dir) for easy monitoring, alongside the Lightning
    progress bar on stdout. Emits heartbeat lines around the initial sanity check and each
    validation pass so long (molecule-generation) validations never look hung. Rank-zero only."""

    def __init__(self, log_every_n_steps: int = 50, log_file: str = None) -> None:
        self.log_every_n_steps = max(1, int(log_every_n_steps))
        self.log_file = log_file

    def _emit(self, trainer, line: str) -> None:
        if not trainer.is_global_zero:
            return
        print(line, flush=True)
        if self.log_file:
            try:
                with open(self.log_file, "a", encoding="utf-8") as f:
                    f.write(line + "\n")
            except Exception:
                pass

    @staticmethod
    def _val(metrics, *keys):
        for key in keys:
            if key in metrics:
                value = metrics[key]
                if isinstance(value, torch.Tensor):
                    return float(value.detach().cpu().item())
                return value
        return None

    @staticmethod
    def _fmt(value, nd: int = 4):
        if value is None:
            return "n/a"
        if isinstance(value, float):
            return f"{value:.{nd}f}"
        return str(value)

    def _lr(self, trainer):
        try:
            return trainer.optimizers[0].param_groups[0]["lr"]
        except Exception:
            return None

    def on_fit_start(self, trainer, pl_module):
        if not trainer.is_global_zero:
            return
        total = sum(p.numel() for p in pl_module.parameters())
        trainable = sum(p.numel() for p in pl_module.parameters() if p.requires_grad)
        if self.log_file:
            print(f"[INFO] Streaming training progress to: {self.log_file}", flush=True)
        self._emit(trainer,
                   f"[FIT] start | max_steps={trainer.max_steps} devices={trainer.num_devices} "
                   f"params total={total / 1e6:.2f}M trainable={trainable / 1e6:.2f}M")

    def on_sanity_check_start(self, trainer, pl_module):
        self._emit(trainer, "[sanity] running initial validation check "
                            "(may include slow molecule generation at epoch 0)...")

    def on_sanity_check_end(self, trainer, pl_module):
        self._emit(trainer, "[sanity] done -- starting training")

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if trainer.global_step % self.log_every_n_steps != 0:
            return
        m = trainer.callback_metrics
        self._emit(trainer,
                   f"[train] step={trainer.global_step} epoch={trainer.current_epoch} "
                   f"loss={self._fmt(self._val(m, 'train_total_loss', 'train_total_loss_step'))} "
                   f"x={self._fmt(self._val(m, 'train_x_loss', 'train_x_loss_step'))} "
                   f"pos={self._fmt(self._val(m, 'train_pos_loss', 'train_pos_loss_step'))} "
                   f"dist={self._fmt(self._val(m, 'train_dist_loss', 'train_dist_loss_step'))} "
                   f"bond={self._fmt(self._val(m, 'train_bond_loss', 'train_bond_loss_step'))} "
                   f"brec={self._fmt(self._val(m, 'train_bond_recall', 'train_bond_recall_step'))} "
                   f"N={self._fmt(self._val(m, 'num_timesteps', 'num_timesteps_step'), 0)} "
                   f"lr={self._fmt(self._lr(trainer), 6)}")

    def on_train_epoch_end(self, trainer, pl_module):
        m = trainer.callback_metrics
        self._emit(trainer,
                   f"[train/epoch {trainer.current_epoch}] step={trainer.global_step} "
                   f"loss={self._fmt(self._val(m, 'train_total_loss_epoch', 'train_total_loss'))} "
                   f"x={self._fmt(self._val(m, 'train_x_loss_epoch', 'train_x_loss'))} "
                   f"pos={self._fmt(self._val(m, 'train_pos_loss_epoch', 'train_pos_loss'))} "
                   f"dist={self._fmt(self._val(m, 'train_dist_loss_epoch', 'train_dist_loss'))} "
                   f"bond={self._fmt(self._val(m, 'train_bond_loss_epoch', 'train_bond_loss'))} "
                   f"brec={self._fmt(self._val(m, 'train_bond_recall_epoch', 'train_bond_recall'))} "
                   f"lr={self._fmt(self._lr(trainer), 6)}")

    def on_validation_epoch_start(self, trainer, pl_module):
        if trainer.sanity_checking:
            return
        self._emit(trainer, f"[val] start epoch={trainer.current_epoch} "
                            f"step={trainer.global_step} (validating...)")

    def on_validation_epoch_end(self, trainer, pl_module):
        if trainer.sanity_checking:
            return
        m = trainer.callback_metrics
        line = (f"[val/epoch {trainer.current_epoch}] step={trainer.global_step} "
                f"loss={self._fmt(self._val(m, 'test_total_loss', 'test_total_loss_epoch'))} "
                f"x={self._fmt(self._val(m, 'test_x_loss', 'test_x_loss_epoch'))} "
                f"pos={self._fmt(self._val(m, 'test_pos_loss', 'test_pos_loss_epoch'))} "
                f"dist={self._fmt(self._val(m, 'test_dist_loss', 'test_dist_loss_epoch'))}")
        gen = self._val(m, "num_generated_molecules")
        if gen is not None and getattr(pl_module, "_run_validation", False):
            line += (f" | gen={self._fmt(gen, 0)} valid={self._fmt(self._val(m, 'num_valid_molecules'), 0)} "
                     f"validity={self._fmt(self._val(m, 'Validity/val'))} "
                     f"QED={self._fmt(self._val(m, 'QED/val'))} "
                     f"SA={self._fmt(self._val(m, 'SAScore/val'))}")
        self._emit(trainer, line)

def get_train_smiles_consistency(train_dataset):
    return [Chem.MolToSmiles(item["ligand"].ref) for item in train_dataset]

def _update_ema_weights(ema_weight_iter: Iterator[Tensor], online_weight_iter: Iterator[Tensor], ema_decay_rate: float) -> None:
    for ema_weight, online_weight in zip(ema_weight_iter, online_weight_iter):
        if ema_weight.data is None:
            ema_weight.data.copy_(online_weight.data)
        else:
            ema_weight.data.lerp_(online_weight.data, 1.0 - ema_decay_rate)

def update_ema_model_(
    ema_model: nn.Module, online_model: nn.Module, ema_decay_rate: float
) -> nn.Module:
    """Updates weights of a moving average model with an online/source model.

    Parameters
    ----------
    ema_model : nn.Module
        Moving average model.
    online_model : nn.Module
        Online or source model.
    ema_decay_rate : float
        Parameter that controls by how much the moving average weights are changed.

    Returns
    -------
    nn.Module
        Updated moving average model.
    """
    # Update parameters
    _update_ema_weights(
        ema_model.parameters(), online_model.parameters(), ema_decay_rate
    )
    # Update buffers
    _update_ema_weights(ema_model.buffers(), online_model.buffers(), ema_decay_rate)

    return ema_model

def model_forward_wrapper_difsigma(
    model: nn.Module,
    x: Tensor,
    mask: Tensor,
    sigma: Tensor,
    sigma_data: float = 0.5,
    sigma_min: float = 0.002,
    **kwargs: Any,
) -> Tensor:
    """Wrapper for the model call to ensure that the residual connection and scaling
    for the residual and output values are applied.

    Parameters
    ----------
    model : nn.Module
        Model to call.
    x : Tensor
        Input to the model, e.g: the noisy samples.
    sigma : Tensor
        Standard deviation of the noise. Normally referred to as t.
    sigma_data : float, default=0.5
        Standard deviation of the data.
    sigma_min : float, default=0.002
        Minimum standard deviation of the noise.
    **kwargs : Any
        Extra arguments to be passed during the model call.

    Returns
    -------
    Tensor
        Scaled output from the model with the residual connection applied.
    """
    c_skip = skip_scaling(sigma, sigma_data, sigma_min)
    c_out = output_scaling(sigma, sigma_data, sigma_min)
    c_skip_expanded = c_skip[x['ligand'].batch[mask]]
    c_out_expanded = c_out[x['ligand'].batch[mask]]
    _est_out = model.consistency_model.estimator(x, sigma, mask)
    # estimator returns (x, pos), or (x, pos, bond_out) when predict_bonds=True. Sampling uses only
    # x/pos, so ignore any bond output here -> this wrapper works whether or not the bond head is loaded.
    x_final_ligand, pos_out_ligand = _est_out[0], _est_out[1]
    ligand_features = x['ligand'].x[mask]
    ligand_positions = x['ligand'].pos[mask]
    x_final_ligand_ligand_mask = c_skip_expanded * ligand_features + c_out_expanded * x_final_ligand
    pos_out_ligand_ligand_mask = c_skip_expanded * ligand_positions + c_out_expanded * pos_out_ligand
    return x_final_ligand_ligand_mask, pos_out_ligand_ligand_mask

def model_forward_wrapper(
    model: nn.Module,
    x: Tensor,
    mask: Tensor,
    sigma: Tensor,
    sigma_data: float = 0.5,
    sigma_min: float = 0.002,
    **kwargs: Any,
) -> Tensor:
    """Wrapper for the model call to ensure that the residual connection and scaling
    for the residual and output values are applied.

    Parameters
    ----------
    model : nn.Module
        Model to call.
    x : Tensor
        Input to the model, e.g: the noisy samples.
    sigma : Tensor
        Standard deviation of the noise. Normally referred to as t.
    sigma_data : float, default=0.5
        Standard deviation of the data.
    sigma_min : float, default=0.002
        Minimum standard deviation of the noise.
    **kwargs : Any
        Extra arguments to be passed during the model call.

    Returns
    -------
    Tensor
        Scaled output from the model with the residual connection applied.
    """
    c_skip = skip_scaling(sigma, sigma_data, sigma_min)
    c_out = output_scaling(sigma, sigma_data, sigma_min)
    _est_out = model.consistency_model.estimator(x, sigma, mask)
    # estimator returns (x, pos), or (x, pos, bond_out) when predict_bonds=True. Sampling uses only
    # x/pos, so ignore any bond output here -> this wrapper works whether or not the bond head is loaded.
    x_final_ligand, pos_out_ligand = _est_out[0], _est_out[1]
    ligand_features = x['ligand'].x[mask]
    ligand_positions = x['ligand'].pos[mask]
    x_final_ligand_ligand_mask = c_skip * ligand_features + c_out * x_final_ligand
    pos_out_ligand_ligand_mask = c_skip * ligand_positions + c_out * pos_out_ligand
    return x_final_ligand_ligand_mask, pos_out_ligand_ligand_mask

@dataclass
class LitConsistencyModelConfig:
    # NB: the LR lives in model_config.lr (single source of truth, threaded to student_model.lr and
    # the optimizer). num_samples was dead and removed. betas/lr_patience/lr_cooldown stay here.
    initial_ema_decay_rate: float = 0.95
    student_model_ema_decay_rate: float = 0.999943
    betas: Tuple[float, float] = (0.9, 0.995)
    sigma_min: float = 0.002
    sigma_max: float = 80.0
    rho: float = 7.0
    sigma_data: float = 0.5
    initial_timesteps: int = 2
    final_timesteps: int = 150
    # Denominator of the discretisation curriculum. TurboHopp's released code hardcodes 1,000,000
    # (train_consistency.py:449), so its pace is a constant of the code and a short run just stops
    # early in the curriculum. Feeding the run's own budget instead COMPRESSES the whole curriculum
    # into the run -- at 47,600 steps that reaches N=98 where TurboHopp sits at 22, which is what
    # collapsed the standard-CT ablation cells to 0% connectivity. ZERO KEEPS THE BUDGET-COUPLED
    # BEHAVIOUR, which is what every checkpoint reported so far was trained under; set it to
    # 1,000,000 to reproduce TurboHopp's pacing at any budget.
    curriculum_total_steps: int = 0
    lr_patience: int = 100
    lr_cooldown: int = 100
    # Use the reporting NFE for the quality probe; eval_max_batches is PER RANK.
    # Two batches x 32 complexes x 4 ranks = 256 generated attempts.
    eval_sampling_steps: int = 10
    eval_max_batches: int = 2
    eval_obabel_executable: str = ""
    eval_use_ema: bool = False
    analyse_start_epoch: int = 0  # zero-based; 19 starts after 20 completed epochs
    # Generation analysis frequency in epochs (<= 0 disables generation analysis).
    analyse_every_n_epochs: int = 10
    # Auxiliary distance loss (0 disables it); dist_tau (A) selects intra-molecule pairs; mode: "symmetric" or "hinge".
    dist_loss_weight: float = 0.2
    dist_tau: float = 2.0
    dist_loss_mode: str = "symmetric"
    # iCT (improved Consistency Training, Song & Dhariwal 2023). use_ict=true switches on the
    # whole bundle: teacher EMA -> 0 (teacher = stopgrad student, Prop 1) + EMA student for eval,
    # Pseudo-Huber loss (c=huber_c), lambda(sigma)=1/(sigma_{i+1}-sigma_i) weighting, lognormal
    # noise sampling (p_mean/p_std), exponential discretization curriculum. legacy CT when false.
    use_ict: bool = False
    huber_c: float = 0.1
    p_mean: float = -1.1
    p_std: float = 2.0
    # Joint atom+bond prediction head (bond_none_weight down-weights the 'none' class).
    predict_bonds: bool = False
    num_bond_classes: int = 5
    bond_loss_weight: float = 0.5
    bond_none_weight: float = 0.1
    # Optional bond-input conditioning (noised bond one-hot on GVP edges) and lagging bond schedule.
    bond_input: bool = False
    bond_sigma_beta: float = 1.0
    bond_consistency_weight: float = 1.0
    # FINETUNE-only: log the EGFR/kinase chemotype metrics (fused-aromatic-bicyclic %, aromatic-ring
    # count, rotatable bonds) on the generated mols. Off for pretrain (those runs don't need it).
    track_chemotype: bool = False
    # Clash loss: a one-sided hinge on predicted-ligand / all-atom-pocket overlap, supervision only
    # (model inputs unchanged). 0 disables it and the store is never loaded. clash_scale is the
    # fraction of (r_i + r_j) below which overlap is penalised, matching how PoseBusters defines its
    # protein-ligand overlap test -- specifically PoseBusters' "Minimum distance to protein" module,
    # whose configured parameters are radius_scale=1.0 and clash_cutoff=0.75, so a clash is
    # d < 0.75*(r_i+r_j): carbon-carbon 2.55 A. (The 0.8 that also appears in PoseBusters is
    # vdw_scale on the separate "Volume overlap with protein" module, a volume test a pairwise
    # distance hinge does not reproduce -- do not copy it across.) Raising clash_scale above 0.75
    # trains with margin above the criterion; that is a deliberate choice, not the criterion itself.
    # allatom_pocket_store is the .pt built by build_allatom_pocket_store.py.
    clash_loss_weight: float = 0.0
    clash_scale: float = 0.75
    allatom_pocket_store: str = ""

class LitConsistencyModel(LightningModule):
    def __init__(
        self,
        consistency_training: ConsistencyTraining_DiffHopp,
        consistency_sampling: ConsistencySamplingAndEditing_DiffHopp,
        student_model: ConsistencyDiffusionHoppingModel,
        teacher_model: ConsistencyDiffusionHoppingModel,
        config: LitConsistencyModelConfig,
        ema_student_model: ConsistencyDiffusionHoppingModel = None,
    ) -> None:
        super().__init__()

        self.consistency_training = consistency_training
        if _is_rank_zero():
            print("[+] Final timesteps for training are: ", consistency_training.final_timesteps)
        self.consistency_sampling = consistency_sampling
        self.student_model = student_model
        self.teacher_model = teacher_model
        self.config = config
        self.num_timesteps = self.consistency_training.initial_timesteps

        self.validation_metrics = None
        self.molecule_builder = MoleculeBuilder(
            include_invalid=True, obabel_executable=config.eval_obabel_executable or None,
        )
        self._load_allatom_store()
        # Generation cadence as an incrementing threshold (NOT current_epoch % N): validations may not
        # land on exact multiples of N when check_val_every_n_epoch > 1 (e.g. check_val=5 lands on epochs
        # 4,9,14,... which are never % 10 == 0), which would silently disable generation analysis.
        self.analyse_every_n_epochs = int(getattr(config, "analyse_every_n_epochs", 10))
        # <= 0 is the explicit off switch, for hosts with no openbabel bindings. Kept
        # separate from the cadence so a large cadence keeps its old meaning: generate now, then
        # wait. Checkpoint selection then has to happen elsewhere, on the saved checkpoints.
        self.analyse_enabled = self.analyse_every_n_epochs > 0
        self.next_analyse_samples = config.analyse_start_epoch
        self._run_validation = False
        self._last_ema_step = 0

        # iCT (mu=0): teacher = stopgrad(student) at every step. get_consistency_models inits the
        # three models independently, so without this the step-0 target would be the teacher's own
        # random init. Initialise teacher = student so mu=0 is exact from step 0.
        if getattr(config, "use_ict", False):
            self.teacher_model.load_state_dict(student_model.state_dict())

        # Freeze teacher and EMA student models and set to eval mode
        for param in self.teacher_model.parameters():
            param.requires_grad = False

        self.teacher_model = self.teacher_model.eval()

        # iCT: maintain an EMA of the student for inference-time sampling (Song & Dhariwal 2023,
        # Sec 3.2 "we also maintain EMA parameters for the student network ... at inference time").
        # SEPARATE from the teacher EMA (which iCT sets to 0). analyse_samples reads it. We reuse
        # the third model that get_consistency_models already builds (can't deepcopy the student:
        # its molecule_builder holds non-picklable OpenBabel objects). None disables it.
        self.ema_student_model = ema_student_model if getattr(config, "use_ict", False) else None
        if self.ema_student_model is not None:
            self.ema_student_model.load_state_dict(student_model.state_dict())  # init = student
            for param in self.ema_student_model.parameters():
                param.requires_grad = False
            self.ema_student_model = self.ema_student_model.eval()

    def _log_gpu_memory_stats(self) -> None:
        if not torch.cuda.is_available():
            return

        device = torch.cuda.current_device()
        gib = 1024 ** 3
        metrics = {
            "gpu_mem_peak_allocated_gib": torch.cuda.max_memory_allocated(device) / gib,
        }

        self.log_dict(
            metrics,
            on_step=True,
            on_epoch=False,
            logger=True,
            prog_bar=False,
            sync_dist=False,
        )

    def on_train_epoch_start(self) -> None:
        return

    def on_train_start(self) -> None:
        self._last_ema_step = self.global_step
        # Reconstruct the cadence from the resumed epoch, rather than probing immediately
        # because an in-memory threshold was lost when the process restarted.
        if self.analyse_enabled:
            if self.config.eval_obabel_executable:
                # Fail before training if the explicitly requested executable is missing.
                self.molecule_builder.xyz_to_sdf
            start = self.config.analyse_start_epoch
            interval = self.analyse_every_n_epochs
            elapsed = max(0, self.current_epoch - start)
            self.next_analyse_samples = start + ((elapsed + interval - 1) // interval) * interval
    
    def setup_metrics(self, train_smiles):
        self.validation_metrics = torch.nn.ModuleDict(
            {
                "Novelty": MolecularNovelty(train_smiles),
                "Validity": MolecularValidity(),
                "Connectivity": MolecularConnectivity(),
                "LargestFragment": MolecularLargestFragmentFraction(),
                "NumFragments": MolecularNumFragments(),
                "MeanNNDistance": MolecularMeanNNDistance(),
                "Lipinski": MolecularLipinski(),
                "LogP": MolecularLogP(),
                "QED": MolecularQEDValue(),
                "SAScore": MolecularSAScore(),
            }
        )

    def _consistency_term(self, pred, target, weights):
        """Per-modality consistency loss. iCT: per-node Pseudo-Huber d=sqrt(||pred-target||^2+c^2)-c
        (Song & Dhariwal 2023 Eq 8, outlier-robust -> lower gradient variance), weighted by
        lambda(sigma) (normalised to mean 1 so the overall loss magnitude stays stable). Legacy:
        plain squared-L2 mean (== F.mse_loss). pred/target are (masked_nodes, feat)."""
        if not self.config.use_ict:
            return F.mse_loss(pred, target)
        c = self.config.huber_c
        d = torch.sqrt(((pred - target) ** 2).sum(dim=-1, keepdim=True) + c * c) - c  # (nodes,1)
        if weights is not None:
            w = weights / weights.mean().clamp(min=1e-8)  # relative weighting, mean ~1
            return (w * d).mean()
        return d.mean()

    def _bond_loss(self, bond_out, batch, mask):
        """Cross-entropy of predicted bond classes vs ground-truth bonds (with class-0 down-weighting).

        Returns (loss, accuracy, bond_recall, bond_precision, per_class_recall), or (None,) * 5 if no pairs.
        """
        if bond_out is None or bond_out[0] is None:
            return None, None, None, None, None
        logits, pairs = bond_out
        targets = self._bond_targets(batch, mask, pairs)            # [P] in {0..C-1}
        w = torch.ones(self.config.num_bond_classes, device=logits.device)
        w[0] = self.config.bond_none_weight                        # down-weight 'none'
        loss = F.cross_entropy(logits, targets, weight=w)
        with torch.no_grad():
            pred = logits.argmax(dim=-1)
            acc = (pred == targets).float().mean()
            bm = targets > 0                              # true bonds
            recall = (pred[bm] == targets[bm]).float().mean() if bool(bm.any()) else acc.new_zeros(())
            pm = pred > 0                                 # predicted bonds
            # precision: of pairs PREDICTED as a bond, fraction that are TRULY a bond. Catches the
            # over-prediction the none-down-weighting + naive connectivity_bonds could otherwise hide.
            precision = (targets[pm] > 0).float().mean() if bool(pm.any()) else acc.new_zeros(())
            # per-class recall: of TRUE bonds of class c, fraction classified as c. NaN if absent.
            recall_pc = acc.new_full((self.config.num_bond_classes,), float("nan"))
            for c in range(1, self.config.num_bond_classes):
                cm = targets == c
                if bool(cm.any()):
                    recall_pc[c] = (pred[cm] == c).float().mean()
        return loss, acc, recall, precision, recall_pc

    def _connectivity_from_bonds(self, bond_out, mol_idx):
        """Connectivity from the model's GENERATED bonds (not OpenBabel). bond_out=(logits[P,C],
        pairs[2,P]); mol_idx[M]=molecule per masked atom. Builds the graph from predicted bonds
        (argmax class>0), finds components per molecule. Returns (connectivity, conn_frac):
        connectivity = fraction of molecules that are a single component; conn_frac = mean
        largest-component fraction. THE Phase-2a payoff metric (vs the OpenBabel-derived ones)."""
        import numpy as np
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import connected_components
        logits, pairs = bond_out
        has_bond = (logits.argmax(dim=-1) > 0)
        M = mol_idx.shape[0]
        bonds_per_atom = float(has_bond.sum()) / max(M, 1)   # real mols ~1.1; >>1.5 = over-predicting
        ei = pairs[0][has_bond].cpu().numpy()
        ej = pairs[1][has_bond].cpu().numpy()
        mol = mol_idx.cpu().numpy()
        rows = np.concatenate([ei, ej]); cols = np.concatenate([ej, ei])
        g = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(M, M))
        _, labels = connected_components(g, directed=False)  # intra-mol edges -> comps within mols
        conns, fracs = [], []
        for gid in np.unique(mol):
            labs = labels[mol == gid]
            _, counts = np.unique(labs, return_counts=True)
            fracs.append(counts.max() / labs.shape[0])
            conns.append(1.0 if counts.shape[0] == 1 else 0.0)
        dev = logits.device
        return (torch.tensor(float(np.mean(conns)), device=dev),
                torch.tensor(float(np.mean(fracs)), device=dev),
                torch.tensor(bonds_per_atom, device=dev))

    def _bond_length_fidelity(self, bond_out, pos, tol=0.2):
        """Compare predicted-bond distances against ideal class lengths (single 1.53, double 1.34,
        triple 1.20, aromatic 1.39 Å). Returns (mae, fraction_within_tol), or (None, None) if none predicted.
        """
        if bond_out is None or bond_out[0] is None:
            return None, None
        logits, pairs = bond_out
        # class index -> ideal length; index 0 (none) unused. Matches the BT map in _bond_targets.
        ideal = torch.tensor([0.0, 1.53, 1.34, 1.20, 1.39], device=logits.device)
        pred = logits.argmax(dim=-1)
        hb = pred > 0
        if not bool(hb.any()):
            return None, None
        i, j = pairs[0][hb], pairs[1][hb]
        err = ((pos[i] - pos[j]).norm(dim=-1) - ideal[pred[hb]]).abs()
        return err.mean(), (err <= tol).float().mean()

    def _bond_targets(self, batch, mask, pairs):
        """True bond class per pair (0=none,1=single,2=double,3=triple,4=aromatic) from
        batch['ligand'].ref, aligned to the masked-ligand pair indices. Assumes mask is all-True
        per molecule (condition_on_fg=false) so masked-local index == RDKit mol atom index."""
        mol_idx = batch["ligand"].batch[mask]                      # [M]
        refs = batch["ligand"].ref
        n_mol = len(refs)
        counts = torch.bincount(mol_idx, minlength=n_mol)
        offsets = torch.zeros(n_mol, dtype=torch.long, device=mol_idx.device)
        offsets[1:] = torch.cumsum(counts, 0)[:-1]
        M = mol_idx.shape[0]
        A = torch.zeros(M, M, dtype=torch.long, device=mol_idx.device)  # block-diagonal bond matrix
        BT = {Chem.BondType.SINGLE: 1, Chem.BondType.DOUBLE: 2,
              Chem.BondType.TRIPLE: 3, Chem.BondType.AROMATIC: 4}
        off = offsets.tolist()
        for g, m in enumerate(refs):
            if m is None:
                continue
            base = off[g]
            for b in m.GetBonds():
                a, bb = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
                c = BT.get(b.GetBondType(), 1)
                ga, gb = base + a, base + bb
                A[ga, gb] = c
                A[gb, ga] = c
        return A[pairs[0], pairs[1]]                                # [P]

    def _distance_loss(self, pred_pos, true_pos, mol_idx, tau, mode="symmetric"):
        """Ground-truth-anchored, short-range distance loss on intra-molecule bonding pairs
        (true distance < `tau`), anchored to each pair's OWN true distance:
          - mode="symmetric": MSE (pred_d - true_d)^2 — two-sided spring to the true length.
            Penalises over-spread AND over-tightening; fixes the hinge's collapse overshoot.
          - mode="hinge": penalise ONLY over-spread (clamp the deviation at 0). No low-side
            counter-pressure, so the free-running sampler can compound into collapse.

        pred_pos is centered/normalized while true_pos is raw, but pairwise distances are
        translation-invariant and pos_norm=1.0, so the two are directly comparable.
        """
        def pdist(p):
            # epsilon-safe so sqrt'(0) stays finite (avoids cdist self-pair NaNs in backward)
            diff = p[:, None, :] - p[None, :, :]
            return torch.sqrt((diff ** 2).sum(-1) + 1e-8)

        true_d = pdist(true_pos)
        pred_d = pdist(pred_pos)
        same_mol = mol_idx[:, None] == mol_idx[None, :]
        bond_pairs = same_mol & (true_d < tau) & (true_d > 1e-3)  # >1e-3 drops self-pairs
        if not bool(bond_pairs.any()):
            return pred_pos.sum() * 0.0  # keep a grad path, contribute nothing
        diff = pred_d - true_d
        if mode == "hinge":
            diff = diff.clamp(min=0.0)  # over-spread direction only
        return (diff[bond_pairs] ** 2).mean()

    def _load_allatom_store(self):
        """Load the all-atom pocket store and build van der Waals radius lookups."""
        from diffusion_hopping.data.featurization.allatom_pocket import vdw_radius_table
        from diffusion_hopping.data.featurization.util import atom_names
        from rdkit.Chem import GetPeriodicTable
        from utils._util_consistency import _rank_zero_print

        self._vdw_table = vdw_radius_table()
        table = GetPeriodicTable()
        self._ligand_atomic_numbers = torch.tensor(
            [table.GetAtomicNumber(a) for a in atom_names], dtype=torch.long)

        if self.config.clash_loss_weight <= 0:
            self._allatom_store = None
            return
        path = Path(self.config.allatom_pocket_store)
        if not self.config.allatom_pocket_store or not path.exists():
            raise FileNotFoundError(
                f"clash_loss_weight={self.config.clash_loss_weight} but the all-atom pocket store "
                f"is missing: {self.config.allatom_pocket_store!r}. Build it with "
                "pipelines/consistency/build_allatom_pocket_store.py, or set clash_loss_weight=0.")
        blob = torch.load(path, map_location="cpu", weights_only=False)
        self._allatom_store = blob["store"]
        meta = blob.get("meta", {})
        _rank_zero_print(f"[+] all-atom pocket store: {len(self._allatom_store)} pockets, "
                         f"{meta.get('n_atoms', '?')} heavy atoms, "
                         f"{meta.get('n_failures', '?')} excluded by the C-alpha self-check")

    def _clash_loss(self, pred_pos, batch, mask):
        """Differentiable steric penalty: predicted ligand atoms against the ALL-ATOM pocket.

        The model is conditioned on C-alpha positions only, so it has never seen a side chain and
        cannot avoid one — measured at 91.1 % of PDBBind molecules clashing below 2.2 A against a
        crystal control of 25.4 %. This term supplies the missing supervision without changing any
        All-atom coordinates are transformed from the raw PDB frame into the centred/normalised
        training frame (`centered_complex` + `pos_norm`) before computing the one-sided hinge
        overlap penalty against `clash_scale * (r_i + r_j)` using Bondi van der Waals radii.
        """
        store = getattr(self, "_allatom_store", None)
        if not store:
            return pred_pos.sum() * 0.0

        paths = batch["protein"].path
        if not isinstance(paths, (list, tuple)):
            paths = [paths]

        lig_batch = batch["ligand"].batch[mask]
        # The same centroid centered_complex used: masked ligand positions, per graph.
        mean = util.scatter_mean(
            batch["ligand"].pos[mask].float(), lig_batch, dim=0, dim_size=batch.num_graphs,
        )

        pos_norm = self.student_model.consistency_model.pos_norm
        device, dtype = pred_pos.device, pred_pos.dtype
        radii = self._vdw_table.to(device)
        # Ligand element from the one-hot input features; falls back to carbon for anything unseen.
        lig_z = self._ligand_atomic_numbers.to(device)[batch["ligand"].x[mask].argmax(dim=-1)]
        lig_r = radii[lig_z]

        total = pred_pos.sum() * 0.0
        n_graphs = 0
        for g, key in enumerate(paths):
            entry = store.get(str(key))
            if entry is None:
                continue
            sel = lig_batch == g
            if not bool(sel.any()):
                continue
            # The store now carries (pos, z, res, backbone). The clash term needs only the
            # first two -- a van der Waals radius per atom -- so it ignores the rest rather
            # than forcing every consumer to care about the richer featurisation.
            prot_pos, prot_z = entry[0], entry[1]
            # raw -> centred by THIS graph's ligand centroid -> normalised: the transform the
            # model's own coordinates went through.
            prot = (prot_pos.to(device=device, dtype=dtype) - mean[g]) / pos_norm
            prot_r = radii[prot_z.to(device).long()]

            lig = pred_pos[sel]
            diff = lig[:, None, :] - prot[None, :, :]
            d = torch.sqrt((diff ** 2).sum(-1) + 1e-8) * pos_norm      # back to angstrom
            floor = self.config.clash_scale * (lig_r[sel][:, None] + prot_r[None, :])
            overlap = (floor - d).clamp(min=0.0)                       # one-sided: overlap only
            # Normalise by LIGAND atoms, not by the pair count. Averaging over all ligand x pocket
            # pairs would divide a handful of real clashes by the ~400 pocket atoms in the crop, so
            # the same clash would cost less in a larger pocket purely because more distant atoms
            # contributed zeros. Per-ligand-atom overlap is independent of how big the crop is.
            total = total + (overlap ** 2).sum() / lig.shape[0]
            n_graphs += 1

        # A zero clash loss means one of two very different things: the predictions genuinely do
        # not overlap, or the store matched no pocket in this batch. Record the hit count so the
        # caller can tell them apart -- a silent zero is how this term would fail unnoticed.
        self._clash_graphs_hit = n_graphs
        self._clash_graphs_total = len(paths)
        return total / max(n_graphs, 1)

    def _curriculum_total_steps(self) -> int:
        """Denominator handed to timesteps_schedule -- it sets how fast N climbs, not how long we train.

        Zero (the default) follows the run's own budget, which is what every reported checkpoint was
        trained under. A positive config value decouples the two, so a short run stops early in the
        curriculum instead of racing through it the way TurboHopp's hardcoded 1,000,000 does.
        """
        configured = int(getattr(self.config, "curriculum_total_steps", 0) or 0)
        if configured > 0:
            return configured
        return self.trainer.max_steps

    def training_step(self, batch , batch_idx: int) -> None:

        batch_size = batch[0].size(0) if isinstance(batch, (list, tuple)) else batch.size(0)
        mask = self.student_model.consistency_model.get_mask(batch)
        x_output, pos_output, bond_out = self.consistency_training(
            self.student_model,
            self.teacher_model,
            batch,
            self.global_step,
            self._curriculum_total_steps(),
        )
        self.num_timesteps = x_output.num_timesteps

        # batch_temp_pos_pred = batch['ligand'].pos.clone()
        # batch_temp_pos_target = batch['ligand'].pos.clone()
        # batch_temp_pos_pred[mask] = pos_output.predicted
        # batch_temp_pos_target[mask] = pos_output.target

        # pred_dismat = torch.cdist(
        #     batch_temp_pos_pred,
        #     batch_temp_pos_pred,
        #     compute_mode='donot_use_mm_for_euclid_dist',
        # )
        # target_dismat = torch.cdist(
        #     batch_temp_pos_target,
        #     batch_temp_pos_target,
        #     compute_mode='donot_use_mm_for_euclid_dist',
        # )

        x_loss = self._consistency_term(x_output.predicted, x_output.target, x_output.loss_weights)
        pos_loss = self._consistency_term(pos_output.predicted, pos_output.target, pos_output.loss_weights)
        if self.config.dist_loss_weight > 0:
            dist_loss = self._distance_loss(
                pos_output.predicted,
                batch["ligand"].pos[mask].float(),
                batch["ligand"].batch[mask],
                self.config.dist_tau,
                self.config.dist_loss_mode,
            )
        else:
            dist_loss = pos_loss.new_zeros(())
        # Bond-class cross-entropy loss against ground-truth bond classes.
        if self.config.predict_bonds and self.config.bond_loss_weight > 0:
            bond_loss, bond_acc, bond_recall, bond_prec, _ = self._bond_loss(bond_out, batch, mask)
        else:
            bond_loss = bond_acc = bond_recall = bond_prec = None
        if bond_loss is None:
            z = pos_loss.new_zeros(())
            bond_loss = bond_acc = bond_recall = bond_prec = z
        if self.config.clash_loss_weight > 0:
            clash_loss = self._clash_loss(pos_output.predicted, batch, mask)
        else:
            clash_loss = pos_loss.new_zeros(())
        total_loss = (x_loss + pos_loss + self.config.dist_loss_weight * dist_loss
                      + self.config.bond_loss_weight * bond_loss
                      + self.config.clash_loss_weight * clash_loss)

        self.log_dict(
            {
                "train_total_loss": total_loss,
                "train_x_loss": x_loss,
                "train_pos_loss":pos_loss,
                "train_clash_loss": clash_loss,
                "train_dist_loss": dist_loss,
                "train_bond_loss": bond_loss,
                "train_bond_acc": bond_acc,
                "train_bond_recall": bond_recall,
                "train_bond_precision": bond_prec,
                "num_timesteps": x_output.num_timesteps,
            },
            on_epoch=True,
            logger=True,
            prog_bar=True,
            batch_size= batch_size,
            sync_dist = True
        )
        return total_loss

    def on_train_batch_end(
        self, outputs: Any, batch: Union[Tensor, List[Tensor]], batch_idx: int
    ) -> None:
        # Accumulation adds microbatches without optimizer updates. Keep the teacher
        # and inference EMA on the optimizer-step clock, including after resume.
        if self.global_step == self._last_ema_step:
            self._log_gpu_memory_stats()
            return
        self._last_ema_step = self.global_step
        # Update teacher model
        if self.config.use_ict:
            # iCT (Prop 1): teacher = stopgrad(student), i.e. EMA decay 0 -> hard-copy each step.
            ema_decay_rate = 0.0
        else:
            ema_decay_rate = ema_decay_rate_schedule(
                self.num_timesteps,
                self.config.initial_ema_decay_rate,
                self.consistency_training.initial_timesteps,
            )
        update_ema_model_(self.teacher_model, self.student_model, ema_decay_rate)
        self.log_dict({"ema_decay_rate": ema_decay_rate}, sync_dist = True)
        self._log_gpu_memory_stats()

        # iCT: maintain a slow EMA of the student for inference-time sampling (analyse_samples).
        if self.ema_student_model is not None:
            update_ema_model_(
                self.ema_student_model,
                self.student_model,
                self.config.student_model_ema_decay_rate,
            )
        
    def configure_optimizers(self):
        lr = float(self.student_model.lr)   # single source of truth (model_config.lr)
        if _is_rank_zero():
            print(f"[+] Optimizer LR (from model_config.lr) = {lr}")
        opt = torch.optim.Adam(
            self.student_model.parameters(), lr=lr, betas=self.config.betas
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt,
            mode='min',
            factor=0.9, patience=self.config.lr_patience,
            threshold=0.0001, threshold_mode='rel',
            cooldown=self.config.lr_cooldown,
            min_lr=1e-06, eps=1e-06
        )
        # The outer key MUST be "lr_scheduler" (not "scheduler"); otherwise Lightning silently
        # ignores the scheduler ("Found unsupported keys: {'scheduler'}") and the LR stays constant.
        # `monitor` must be a metric logged every epoch (train_total_loss is, via training_step).
        return {
            "optimizer": opt,
            "lr_scheduler": {"scheduler": scheduler, "monitor": "train_total_loss"},
        }
    
    def on_validation_epoch_start(self) -> None:
        # Skip the slow molecule generation during the initial sanity check so training starts
        # quickly; otherwise run generation on the first validation at/after each threshold and then
        # advance the threshold. Robust to check_val_every_n_epoch (validations needn't be % N == 0).
        self._run_validation = (not self.trainer.sanity_checking) and \
                               self.analyse_enabled and \
                               (self.current_epoch >= self.next_analyse_samples)
        if self._run_validation:
            self.next_analyse_samples = self.current_epoch + self.analyse_every_n_epochs
     
    def validation_step(self, batch, batch_idx: int):
        # Depending on your data loading, you may need to adjust this line as done in training_step
        batch_size = batch[0].size(0) if isinstance(batch, (list, tuple)) else batch.size(0)
        
        # Run the forward pass without consistency training logic if that's specific to training
        x_output, pos_output, bond_out = self.consistency_training(
            self.student_model,
            self.teacher_model,
            batch,
            self.global_step,
            self._curriculum_total_steps(),
        )
        # batch_temp_pos_pred = batch['ligand'].pos.clone()
        # batch_temp_pos_target = batch['ligand'].pos.clone()
        # batch_temp_pos_pred[batch['ligand'].scaffold_mask] = pos_output.predicted
        # batch_temp_pos_target[batch['ligand'].scaffold_mask] = pos_output.target

        # pred_dismat=torch.cdist(batch_temp_pos_pred,batch_temp_pos_pred,compute_mode='donot_use_mm_for_euclid_dist')
        # target_dismat=torch.cdist(batch_temp_pos_target,batch_temp_pos_target,compute_mode='donot_use_mm_for_euclid_dist')
        
        # Calculate the losses similarly to the training_step
        mask = self.student_model.consistency_model.get_mask(batch)
        x_loss = self._consistency_term(x_output.predicted, x_output.target, x_output.loss_weights)
        pos_loss = self._consistency_term(pos_output.predicted, pos_output.target, pos_output.loss_weights)
        if self.config.dist_loss_weight > 0:
            dist_loss = self._distance_loss(
                pos_output.predicted,
                batch["ligand"].pos[mask].float(),
                batch["ligand"].batch[mask],
                self.config.dist_tau,
                self.config.dist_loss_mode,
            )
        else:
            dist_loss = pos_loss.new_zeros(())
        # Validation bond-class metrics.
        if self.config.predict_bonds and self.config.bond_loss_weight > 0:
            bond_loss, bond_acc, bond_recall, bond_prec, bond_recall_pc = self._bond_loss(bond_out, batch, mask)
        else:
            bond_loss = bond_acc = bond_recall = bond_prec = bond_recall_pc = None
        if bond_loss is None:
            z = pos_loss.new_zeros(())
            bond_loss = bond_acc = bond_recall = bond_prec = z
        total_loss = x_loss + pos_loss + self.config.dist_loss_weight * dist_loss

        self.log_dict({
            "test_total_loss": total_loss,
            "test_x_loss": x_loss,
            "test_pos_loss": pos_loss,
            "test_dist_loss": dist_loss,
            "test_bond_loss": bond_loss,
            "test_bond_recall": bond_recall,
            "test_bond_precision": bond_prec,
            # Optionally include num_timesteps if it's relevant for validation
            "num_timesteps": x_output.num_timesteps,
        }, on_epoch=True, logger=True, prog_bar=True, batch_size=batch_size, sync_dist = True)

        # Per-class bond recall (single/double/triple/aromatic) — exposes the single-collapse bias:
        # double->single, aromatic->single. The two to watch in 2b are double + aromatic (NaN-skipped
        # when a class is absent in the batch; triple is data-rare ~0.1% so noisy).
        if bond_recall_pc is not None:
            names = ["none", "single", "double", "triple", "aromatic"]
            self.log_dict(
                {f"test_bond_recall_{names[c]}": bond_recall_pc[c]
                 for c in range(1, min(self.config.num_bond_classes, len(names)))},
                on_epoch=True, logger=True, batch_size=batch_size, sync_dist=True)

        # Only generate from the first `eval_max_batches` validation batches: a few hundred
        # molecules is plenty for the trend metrics, and 99-step sampling on every batch is
        # the dominant validation cost.
        if self._run_validation and batch_idx < self.config.eval_max_batches:
            self.analyse_samples(batch, batch_idx)
        # Optionally return whatever you might need for validation_epoch_end hooks
        return total_loss
    
    @torch.no_grad()
    def analyse_samples(self, batch, batch_idx) -> None:
        with torch.no_grad():
            # Probe at the configured reporting NFE, without relaxation or redocking.
            sampling_sigmas = karras_schedule(
                self.config.eval_sampling_steps, self.config.sigma_min, self.config.sigma_max, self.config.rho, self.student_model.device
            )
            # if self.final_timesteps == 1:
            #     sampling_sigmas= reversed(sampling_sigmas)
            #     sampling_sigmas[-1] = 80
            # else:
            sampling_sigmas= reversed(sampling_sigmas)
            # sampling_sigmas[-1] += 1e-8  

            # Keep legacy raw-student probes by default. New CrossDocked runs explicitly
            # probe the EMA student used by offline evaluation, so the trend measures the
            # weights that will actually be selected for the paper.
            sampling_model = self.student_model
            if self.config.eval_use_ema:
                if self.ema_student_model is None:
                    raise ValueError("eval_use_ema requires an EMA student model")
                sampling_model = self.ema_student_model
            sample_results = self.consistency_sampling(
                sampling_model, batch, sampling_sigmas, return_bonds=self.config.predict_bonds
            )
            if self.config.predict_bonds:
                sample_results, bond_out = sample_results
            else:
                bond_out = None
            final_output = sample_results[-1]
            molecules = self.molecule_builder(final_output)
            num_generated = len(molecules)
            num_valid = sum(1 for mol in molecules if mol is not None)
            # Connectivity from the model's predicted bond graph.
            if bond_out is not None and bond_out[0] is not None:
                bmask = self.student_model.consistency_model.get_mask(batch)
                conn_b, frac_b, bpa = self._connectivity_from_bonds(bond_out, batch["ligand"].batch[bmask])
                self.log("val_connectivity_bonds", conn_b, batch_size=batch.num_graphs, sync_dist=True)
                self.log("val_conn_frac_bonds", frac_b, batch_size=batch.num_graphs, sync_dist=True)
                self.log("val_bonds_per_atom", bpa, batch_size=batch.num_graphs, sync_dist=True)
                # Bond-length fidelity of generated geometry against class-ideal lengths.
                bl_mae, bl_tol = self._bond_length_fidelity(bond_out, final_output["ligand"].pos[bmask])
                if bl_mae is not None:
                    self.log("val_bond_length_mae", bl_mae, batch_size=batch.num_graphs, sync_dist=True)
                    self.log("val_bond_length_in_tol", bl_tol, batch_size=batch.num_graphs, sync_dist=True)
            self.log(
                "num_generated_molecules",
                float(num_generated),
                batch_size=batch.num_graphs,
                sync_dist=True,
                on_step=False, on_epoch=True, reduce_fx="sum",
            )
            self.log(
                "num_valid_molecules",
                float(num_valid),
                batch_size=batch.num_graphs,
                sync_dist=True,
                on_step=False, on_epoch=True, reduce_fx="sum",
            )
            
            for k, metric in self.validation_metrics.items():
                metric(molecules)
                self.log(
                    f"{k}/val",
                    metric,
                    batch_size=batch.num_graphs,
                    sync_dist=True,
                )
            # Chemotype metrics: quantify the EGFR/kinase-scaffold shift the fine-tune is FOR
            # (fused heteroaromatic hinge cores vs floppy chains). Tracked toward the EGFR-active
            # distribution (fused% ~69%, aromatic rings ~3.4). FINETUNE-ONLY (track_chemotype) — pretrain
            # runs don't need it.
            fused_frac, arom_rings, rot_bonds = (None, None, None)
            if getattr(self.config, "track_chemotype", False):
                fused_frac, arom_rings, rot_bonds = self._chemotype_metrics(molecules)
            if fused_frac is not None:
                self.log("val_fused_aromatic_frac", fused_frac, batch_size=batch.num_graphs, sync_dist=True)
                self.log("val_num_aromatic_rings", arom_rings, batch_size=batch.num_graphs, sync_dist=True)
                self.log("val_num_rotatable_bonds", rot_bonds, batch_size=batch.num_graphs, sync_dist=True)
            # self.log_molecule_visualizations(molecules, batch_idx)
            return

    @staticmethod
    def _chemotype_metrics(molecules):
        """Mean fused-aromatic-bicyclic fraction, aromatic-ring count, rotatable-bond count over the
        valid generated mols. Captures the kinase-scaffold shift (fused heteroaromatic cores + rigidity)
        that Tanimoto-to-actives (AD) misses on NOVEL scaffolds. Returns (None,)*3 if no valid mols."""
        def fused_aromatic_bicyclic(mol):
            ri = mol.GetRingInfo()
            arom = [set(r) for r in ri.AtomRings() if all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in r)]
            return any(len(arom[i] & arom[j]) >= 2 for i in range(len(arom)) for j in range(i + 1, len(arom)))
        fused, rings, rot = [], [], []
        for mol in molecules:
            if mol is None:
                continue
            try:
                fused.append(1.0 if fused_aromatic_bicyclic(mol) else 0.0)
                rings.append(float(Descriptors.NumAromaticRings(mol)))
                rot.append(float(Descriptors.NumRotatableBonds(mol)))
            except Exception:
                continue
        if not fused:
            return None, None, None
        return sum(fused) / len(fused), sum(rings) / len(rings), sum(rot) / len(rot)

@dataclass
class TrainingConfig:
    model_config: Any
    consistency_training: ConsistencyTraining_DiffHopp
    consistency_sampling: ConsistencySamplingAndEditing_DiffHopp
    lit_cm_config: LitConsistencyModelConfig
    seed: int
    report_dir: str
    tmp_dir: str
    devices: List[int]
    num_workers: int
    check_val_every_n_epoch: int
    source_config_path: str
    raw_yaml_config: Dict[str, Any]
    max_steps: int = 1_000_000
    max_epochs: int = -1
    experiment_id: Optional[int] = None
    checkpoint_every_n_epochs: int = 50  # how often (epochs) to save a checkpoint
    # Micro-batches per optimizer step. The effective batch is
    # batch_size * accumulate_grad_batches, so this is how a card that can only hold 32 per
    # rank still reproduces a recipe tuned at a larger effective batch. Changing the effective
    # batch is a recipe change, not a scheduling one -- it alters the optimisation, so a
    # retrain meant to be comparable to an earlier run must keep the product identical.
    accumulate_grad_batches: int = 1
    # Resume a truncated run. "auto" picks up <checkpoints_dir>/last.ckpt when it exists and starts
    # fresh when it does not, so the SAME sbatch line can be resubmitted after a walltime kill
    # without editing anything. An explicit path resumes from that file. None/"" disables resume.
    # Lightning restores optimizer, LR schedule, EMA and global_step -- this is a continuation, not
    # a warm start, so the recipe is unchanged and the run stays comparable to an uninterrupted one.
    resume_from: Optional[str] = "auto"
    # Legacy runs merged the test split into reconstruction validation. New runs
    # can keep the test split held out without changing historical configs.
    merge_test_into_val: bool = True

    def __post_init__(self):
        if self.experiment_id is None:
            raise ValueError("experiment_id is required for run naming: exp_{id}_consistency_model")
        self.run_id = f"exp_{self.experiment_id}_consistency_model"
        self.run_dir = os.path.join(self.report_dir, self.run_id)
        self.checkpoints_dir = os.path.join(self.run_dir, "checkpoints")
        self.evaluation_dir = os.path.join(self.run_dir, "evaluation")
        self.configs_dir = os.path.join(self.run_dir, "configs")
        self.tensorboard_dir = os.path.join(self.run_dir, "tensorboard")
        self.csv_dir = os.path.join(self.run_dir, "csv")
        self.training_csv_path = os.path.join(self.run_dir, "training_metrics.csv")
        self.evaluation_csv_path = os.path.join(
            self.evaluation_dir, "evaluation_metrics.csv"
        )

def get_callbacks(checkpoints_dir, every_n_epochs=50):
    latest_checkpoint = ModelCheckpoint(
        dirpath=checkpoints_dir,
        filename="latest-{epoch}-{step}",
        every_n_epochs=every_n_epochs,
        save_top_k=-1,
        # save_last writes last.ckpt on EVERY validation, not every `every_n_epochs`. It is the
        # resume point: gpu-highmem caps at 48 h and a 100k-step run needs ~41 h, so a slow node
        # truncates the run. Without this the newest resumable state could be up to
        # `every_n_epochs` epochs old. last.ckpt is a symlink-like duplicate, so it costs one
        # checkpoint of space, not one per validation.
        save_last=True,
    )
    return [latest_checkpoint]

def _ddp_strategy():
    """DDP strategy with a selectable process-group backend.

    NCCL is the default and is what a normal multi-GPU machine should use. It failed on one of our
    two-GPU workstations: with P2P disabled between the cards and a bundled NCCL built against an
    older CUDA than the torch wheel (cu128 on sm_120), every 2-GPU run died with
    "CUDA error: an illegal memory access was encountered" from the NCCL watchdog before the first
    training step, with the C-alpha dataset as well as the all-atom one, so it was the backend and
    not the data.

    gloo avoids that. It is slower per allreduce, but this model has 3.36M trainable
    parameters, so gradient exchange is not the bottleneck -- the graph forward pass is.

        BONDHOPP_DDP_BACKEND=gloo   # or nccl, the default
    """
    from pytorch_lightning.strategies import DDPStrategy
    backend = os.environ.get("BONDHOPP_DDP_BACKEND", "nccl").strip().lower()
    print(f"[INFO] DDP process-group backend: {backend}")
    return DDPStrategy(find_unused_parameters=True, process_group_backend=backend)


def _resolve_trainer_devices(requested_devices):
    available_gpu_count = torch.cuda.device_count()
    if available_gpu_count <= 0:
        raise RuntimeError("No CUDA devices available for accelerator='gpu'.")

    available_ids = list(range(available_gpu_count))

    # Accept either an integer (N gpus) or an explicit device list from config.
    if isinstance(requested_devices, int):
        if requested_devices <= 0:
            raise ValueError(f"Invalid devices value: {requested_devices}")
        return min(requested_devices, available_gpu_count)

    if isinstance(requested_devices, (list, tuple)):
        filtered = [int(d) for d in requested_devices if int(d) in available_ids]
        if not filtered:
            print(
                f"[WARN] Requested devices {list(requested_devices)} are not available on this node. "
                f"Falling back to [0]."
            )
            return [0]
        if len(filtered) != len(requested_devices):
            print(
                f"[WARN] Requested devices {list(requested_devices)} but only {available_ids} are visible. "
                f"Using {filtered}."
            )
        return filtered

    raise TypeError(f"Unsupported devices type: {type(requested_devices)}")

def _resolve_config_template_path(value, yaml_config):
    if value is None:
        return None
    resolved = str(value)
    for key, raw in yaml_config.items():
        if isinstance(raw, (str, int, float, bool)):
            resolved = resolved.replace(f"$({key})", str(raw))
    return os.path.expanduser(os.path.expandvars(resolved))

def _consistency_cfg_to_dict(obj: Any) -> Dict[str, Any]:
    if not hasattr(obj, "__dict__"):
        return {}

    result = {}
    for key, value in vars(obj).items():
        if isinstance(value, (str, int, float, bool)) or value is None:
            result[key] = value
        elif isinstance(value, (list, tuple)):
            result[key] = list(value)
    return result

def _to_yaml_safe(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        return {str(k): _to_yaml_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_to_yaml_safe(v) for v in value]
    if hasattr(value, "__dict__"):
        return {k: _to_yaml_safe(v) for k, v in vars(value).items()}
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)

def _is_rank_zero() -> bool:
    return os.environ.get("RANK", os.environ.get("SLURM_PROCID", os.environ.get("LOCAL_RANK", "0"))) == "0"

def save_training_config_snapshot(config: "TrainingConfig") -> None:
    if not _is_rank_zero():
        return
    os.makedirs(config.configs_dir, exist_ok=True)

    snapshot = {
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "run_id": config.run_id,
        "run_dir": config.run_dir,
        "source_config_path": config.source_config_path,
        "experiment_id": config.experiment_id,
        "seed": config.seed,
        "report_dir": config.report_dir,
        "tmp_dir": config.tmp_dir,
        "devices": config.devices,
        "num_workers": config.num_workers,
        "check_val_every_n_epoch": config.check_val_every_n_epoch,
        "max_steps": config.max_steps,
        "accumulate_grad_batches": config.accumulate_grad_batches,
        "merge_test_into_val": config.merge_test_into_val,
        "model_config": vars(config.model_config),
        "lit_cm_config": asdict(config.lit_cm_config),
        "consistency_training": _consistency_cfg_to_dict(config.consistency_training),
        "consistency_sampling": _consistency_cfg_to_dict(config.consistency_sampling),
        "raw_yaml_config": config.raw_yaml_config,
    }

    full_snapshot_path = os.path.join(config.configs_dir, "train_config_snapshot.yaml")
    model_cfg_path = os.path.join(config.configs_dir, "model_config.yaml")
    lit_cfg_path = os.path.join(config.configs_dir, "lit_cm_config.yaml")
    source_cfg_path = os.path.join(config.configs_dir, "source_config.yaml")

    with open(full_snapshot_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(_to_yaml_safe(snapshot), f, sort_keys=False)
    with open(model_cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(_to_yaml_safe(vars(config.model_config)), f, sort_keys=False)
    with open(lit_cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(_to_yaml_safe(asdict(config.lit_cm_config)), f, sort_keys=False)
    with open(source_cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(_to_yaml_safe(config.raw_yaml_config), f, sort_keys=False)

    if _is_rank_zero():
        print(f"[INFO] Saved config snapshots to: {config.configs_dir}")

def _config_model_hparams(config: "TrainingConfig") -> Dict[str, Any]:
    return {
        "T": int(config.model_config.T),
        "architecture": config.model_config.architecture,
        "attention": bool(config.model_config.attention),
        "condition_on_fg": bool(config.model_config.condition_on_fg),
        "edge_cutoff": tuple(config.model_config.edge_cutoff),
        "hidden_features": int(config.model_config.hidden_features),
        "joint_features": int(config.model_config.joint_features),
        "ligand_features": int(getattr(config.model_config, "ligand_features", 10)),
        "lr": float(config.model_config.lr),
        "num_layers": int(config.model_config.num_layers),
        "protein_features": int(getattr(config.model_config, "protein_features", 20)),
    }


def _config_lit_hparams(config: "TrainingConfig") -> Dict[str, Any]:
    return asdict(config.lit_cm_config)


def _config_top_level(config: "TrainingConfig") -> Dict[str, Any]:
    return {
        "run_id": config.run_id,
        "source_config_path": config.source_config_path,
        "seed": int(config.seed),
        "devices": list(config.devices) if isinstance(config.devices, (list, tuple)) else config.devices,
        "num_workers": int(config.num_workers),
        "check_val_every_n_epoch": int(config.check_val_every_n_epoch),
        "max_steps": int(config.max_steps),
        "accumulate_grad_batches": int(config.accumulate_grad_batches),
        "merge_test_into_val": bool(config.merge_test_into_val),
        "report_dir": config.report_dir,
        "tmp_dir": config.tmp_dir,
        "run_dir": config.run_dir,
    }


def _log_hparam_block(title: str, values: Dict[str, Any]) -> None:
    if not _is_rank_zero():
        return
    print(f"[INFO] {title}:")
    for key in sorted(values):
        print(f"[INFO]   {key} = {values[key]}")


def _check_hparams(expected: Dict[str, Any], actual: Dict[str, Any], label: str) -> None:
    mismatches = {
        key: {"expected": expected[key], "actual": actual.get(key)}
        for key in expected
        if actual.get(key) != expected[key]
    }
    if mismatches:
        raise RuntimeError(f"{label} hyperparameters do not match config: {mismatches}")

    if _is_rank_zero():
        print(f"[INFO] {label} hyperparameters match config")

def run_training(config):
    # pytorch_lightning >= 2.0 dropped `verbose` from seed_everything; passing it raises TypeError
    # and takes the trainer down before the first step.
    seed_everything(config.seed)
    os.makedirs(config.run_dir, exist_ok=True)
    os.makedirs(config.checkpoints_dir, exist_ok=True)
    os.makedirs(config.evaluation_dir, exist_ok=True)
    os.makedirs(config.tensorboard_dir, exist_ok=True)
    os.makedirs(config.csv_dir, exist_ok=True)
    save_training_config_snapshot(config)
    _log_hparam_block("Resolved top-level training config", _config_top_level(config))
    _log_hparam_block("Resolved model_config", vars(config.model_config))
    _log_hparam_block("Resolved lit_cm_config", asdict(config.lit_cm_config))
    _log_hparam_block(
        "Resolved consistency_training",
        _consistency_cfg_to_dict(config.consistency_training),
    )
    _log_hparam_block(
        "Resolved consistency_sampling",
        _consistency_cfg_to_dict(config.consistency_sampling),
    )

    student_model, ema_model, teacher_model = get_consistency_models(
        hidden_features=int(config.model_config.hidden_features),
        num_layers=int(config.model_config.num_layers),
        joint_features=int(config.model_config.joint_features),
        condition_on_fg=bool(config.model_config.condition_on_fg),
        architecture=config.model_config.architecture,
        lr=float(config.model_config.lr),
        T=int(config.model_config.T),
        edge_cutoff=tuple(config.model_config.edge_cutoff),
        ligand_features=int(getattr(config.model_config, "ligand_features", 10)),
        protein_features=int(getattr(config.model_config, "protein_features", 20)),
        attention=bool(config.model_config.attention),
        predict_bonds=bool(config.lit_cm_config.predict_bonds),
        num_bond_classes=int(config.lit_cm_config.num_bond_classes),
        bond_input=bool(getattr(config.lit_cm_config, "bond_input", False)),
    )
    expected_model_hparams = _config_model_hparams(config)
    _log_hparam_block("Requested model hyperparameters", expected_model_hparams)
    _log_hparam_block("student_model.hparams", dict(student_model.hparams))
    _log_hparam_block("ema_model.hparams", dict(ema_model.hparams))
    _log_hparam_block("teacher_model.hparams", dict(teacher_model.hparams))
    _check_hparams(expected_model_hparams, dict(student_model.hparams), "student_model")
    _check_hparams(expected_model_hparams, dict(ema_model.hparams), "ema_model")
    _check_hparams(expected_model_hparams, dict(teacher_model.hparams), "teacher_model")

    expected_lit_hparams = _config_lit_hparams(config)
    _log_hparam_block("Requested consistency training hyperparameters", expected_lit_hparams)

    lit_cm = LitConsistencyModel(
        config.consistency_training,
        config.consistency_sampling,
        student_model,
        teacher_model,
        config.lit_cm_config,
        ema_student_model=ema_model,
    )
    _log_hparam_block("lit_cm.config", asdict(lit_cm.config))
    _check_hparams(expected_lit_hparams, asdict(lit_cm.config), "lit_cm.config")

    tensorboard_logger = ResilientTensorBoardLogger(
        save_dir=config.tensorboard_dir,
        name="",
        version="",
    )
    
    csv_logger = CSVLogger(
        save_dir=config.csv_dir,
        name="",
        version="",
    )
    if _is_rank_zero():
        print("[INFO] Run directory is:", config.run_dir)

    trainer_devices = _resolve_trainer_devices(config.devices)
    n_devices = len(trainer_devices) if isinstance(trainer_devices, list) else trainer_devices
    slurm_tasks = int(os.environ.get("SLURM_NTASKS", "1"))
    use_ddp = (n_devices > 1) or (slurm_tasks > 1)
    # When running as a single SLURM task with multiple GPUs, Lightning's SLURM environment plugin would reject devices != ntasks-per-node. Override it so
    # Lightning spawns DDP workers internally instead of relying on SLURM tasks.
    trainer_plugins = [LightningEnvironment()] if slurm_tasks <= 1 and n_devices > 1 else []

    trainer = Trainer(
        max_steps=config.max_steps,
        max_epochs=config.max_epochs,
        accumulate_grad_batches=config.accumulate_grad_batches,
        precision="32-true",
        log_every_n_steps=1,
        logger=[tensorboard_logger, csv_logger],
        accelerator="gpu",
        enable_progress_bar=True,
        enable_model_summary=False,
        callbacks=get_callbacks(config.checkpoints_dir, config.checkpoint_every_n_epochs)
        + [
            TrainingMetricsCSVCallback(config.training_csv_path),
            EvaluationMetricsCSVCallback(config.evaluation_csv_path),
            PlainTextProgressLogger(
                log_every_n_steps=100,
                log_file=os.path.join(config.run_dir, "training_progress.log"),
            ),
        ],
        devices=trainer_devices,
        strategy=_ddp_strategy() if use_ddp else 'auto',
        plugins=trainer_plugins,
        check_val_every_n_epoch=config.check_val_every_n_epoch,
        default_root_dir=config.run_dir
    )

    data_parallel_size = slurm_tasks if slurm_tasks > 1 else trainer.num_devices
    per_rank_batch_size = max(1, config.model_config.batch_size // max(1, data_parallel_size))

    data_module = get_datamodule(
        config.model_config.dataset_name, 
        batch_size=per_rank_batch_size,
        data_dir=config.model_config.data_dir,
        num_workers=config.num_workers,
        tmp_dir=config.tmp_dir,
    )
    data_module.setup(stage="fit")
    
    # The metric names retain the legacy test_* prefix even when only val is used.
    if config.merge_test_into_val and (data_module.val_dataset is not None) and (data_module.test_dataset is not None):
        data_module.val_dataset = ConcatDataset([data_module.val_dataset, data_module.test_dataset])
    lit_cm.setup_metrics(get_train_smiles_consistency(data_module.train_dataset))

    # Resume from last.ckpt ("auto"), an explicit checkpoint path, or start fresh (None/"").
    resume_path = None
    _resume = getattr(config, "resume_from", "auto")
    if _resume == "auto":
        _last = os.path.join(config.checkpoints_dir, "last.ckpt")
        if os.path.isfile(_last):
            resume_path = _last
            print(f"[RESUME] continuing from {resume_path}", flush=True)
        else:
            print(f"[RESUME] no last.ckpt under {config.checkpoints_dir} -- starting fresh",
                  flush=True)
    elif _resume:
        if not os.path.isfile(_resume):
            raise FileNotFoundError(
                f"resume_from points at a file that does not exist: {_resume}. "
                "Use resume_from: auto to start fresh when there is nothing to resume.")
        resume_path = _resume
        print(f"[RESUME] continuing from {resume_path}", flush=True)

    trainer.fit(lit_cm, data_module.train_dataloader(), data_module.val_dataloader(),
                ckpt_path=resume_path)


    # Same trap as the fine-tune path: a run that stops on max_steps can end mid-epoch, the
    # epoch-based ModelCheckpoint never fires, and the run completes successfully having written
    # no weights. Always leave a final checkpoint.
    final_ckpt = os.path.join(config.checkpoints_dir, "final.ckpt")
    trainer.save_checkpoint(final_ckpt)
    _rank_zero_print_local = print
    _rank_zero_print_local(f"[+] final checkpoint written: {final_ckpt}")
if __name__ == "__main__":
    disable_obabel_and_rdkit_logging()
    torch.set_float32_matmul_precision('medium')    
    
    parser = argparse.ArgumentParser(description='Training script for consistency models.')
    parser.add_argument('--config', type=str, default='configs/pretrain_pdbbind.yaml', help='Path to config file (configs/pretrain_pdbbind.yaml or configs/pretrain_crossdocked.yaml)')
    parser.add_argument('--experiment_id', type=int, required=True, help='Experiment id used in run name: exp_{id}_consistency_model.')
    parser.add_argument(
        '--max_steps',
        type=int,
        default=None,
        help='Maximum optimization steps for training. Overrides YAML max_steps when provided.',
    )
    args = parser.parse_args()

    # Load config from YAML
    with open(args.config, 'r') as f:
        yaml_config = yaml.safe_load(f)
    
    # Create model config with explicit float conversion for numeric values
    model_config = SimpleNamespace(
        architecture=Architecture.GVP,
        seed=int(yaml_config['seed']),
        data_dir = yaml_config['model_config']['data_dir'],
        dataset_name=yaml_config['model_config']['dataset_name'],
        condition_on_fg=yaml_config['model_config']['condition_on_fg'],
        batch_size=int(yaml_config['batch_size']),
        T=int(yaml_config['final_timesteps']),
        lr=float(yaml_config['model_config']['lr']),  
        num_layers=int(yaml_config['model_config']['num_layers']),
        joint_features=int(yaml_config['model_config']['joint_features']),
        hidden_features=int(yaml_config['model_config']['hidden_features']),
        edge_cutoff=tuple(yaml_config['model_config']['edge_cutoff']),
        attention=yaml_config['model_config']['attention'],
        ligand_features=int(yaml_config['model_config'].get('ligand_features', 10)),
        protein_features=int(yaml_config['model_config'].get('protein_features', 20)),
    )

    # Create LitConsistencyModelConfig with explicit float conversion
    lit_cm_config = LitConsistencyModelConfig(
        initial_ema_decay_rate=float(yaml_config['lit_cm_config']['initial_ema_decay_rate']),
        student_model_ema_decay_rate=float(yaml_config['lit_cm_config']['student_model_ema_decay_rate']),
        betas=tuple(float(x) for x in yaml_config['lit_cm_config']['betas']),
        sigma_min=float(yaml_config['lit_cm_config']['sigma_min']),
        sigma_max=float(yaml_config['lit_cm_config']['sigma_max']),
        rho=float(yaml_config['lit_cm_config']['rho']),
        sigma_data=float(yaml_config['lit_cm_config']['sigma_data']),
        initial_timesteps=int(yaml_config['lit_cm_config']['initial_timesteps']),
        final_timesteps=int(yaml_config['final_timesteps']),
        curriculum_total_steps=int(yaml_config['lit_cm_config'].get('curriculum_total_steps', 0)),
        lr_patience=int(yaml_config['lit_cm_config']['lr_patience']),
        lr_cooldown=int(yaml_config['lit_cm_config']['lr_cooldown']),
        eval_sampling_steps=int(yaml_config['lit_cm_config'].get('eval_sampling_steps', 10)),
        eval_max_batches=int(yaml_config['lit_cm_config'].get('eval_max_batches', 2)),
        eval_obabel_executable=str(yaml_config['lit_cm_config'].get('eval_obabel_executable', '')),
        eval_use_ema=bool(yaml_config['lit_cm_config'].get('eval_use_ema', False)),
        analyse_start_epoch=int(yaml_config['lit_cm_config'].get('analyse_start_epoch', 0)),
        analyse_every_n_epochs=int(yaml_config['lit_cm_config'].get('analyse_every_n_epochs', 10)),
        dist_loss_weight=float(yaml_config['lit_cm_config'].get('dist_loss_weight', 0.2)),
        dist_tau=float(yaml_config['lit_cm_config'].get('dist_tau', 2.0)),
        dist_loss_mode=str(yaml_config['lit_cm_config'].get('dist_loss_mode', 'symmetric')),
        use_ict=bool(yaml_config['lit_cm_config'].get('use_ict', False)),
        huber_c=float(yaml_config['lit_cm_config'].get('huber_c', 0.1)),
        p_mean=float(yaml_config['lit_cm_config'].get('p_mean', -1.1)),
        p_std=float(yaml_config['lit_cm_config'].get('p_std', 2.0)),
        predict_bonds=bool(yaml_config['lit_cm_config'].get('predict_bonds', False)),
        num_bond_classes=int(yaml_config['lit_cm_config'].get('num_bond_classes', 5)),
        bond_loss_weight=float(yaml_config['lit_cm_config'].get('bond_loss_weight', 0.5)),
        clash_loss_weight=float(yaml_config['lit_cm_config'].get('clash_loss_weight', 0.0)),
        clash_scale=float(yaml_config['lit_cm_config'].get('clash_scale', 0.75)),
        allatom_pocket_store=str(yaml_config['lit_cm_config'].get('allatom_pocket_store', '')),
        bond_none_weight=float(yaml_config['lit_cm_config'].get('bond_none_weight', 0.1)),
        bond_input=bool(yaml_config['lit_cm_config'].get('bond_input', False)),
        bond_sigma_beta=float(yaml_config['lit_cm_config'].get('bond_sigma_beta', 1.0)),
        bond_consistency_weight=float(yaml_config['lit_cm_config'].get('bond_consistency_weight', 1.0)),
    )

    # Create final config
    resolved_report_dir = _resolve_config_template_path(
        yaml_config.get("report_dir", "$(result_dir)/consistency_model_training"),
        yaml_config,
    )
    resolved_tmp_dir = _resolve_config_template_path(
        yaml_config.get("tmp_dir", "$(result_dir)/tmp"),
        yaml_config,
    )

    # Resolve the training budget: set EITHER max_steps or max_epochs in the YAML.
    # Precedence for steps: --max_steps CLI > yaml max_steps > (-1 = unbounded) when
    # max_epochs is set, otherwise the legacy 1,000,000-step default. The timestep
    # curriculum's denominator is resolved separately in _curriculum_total_steps: it
    # follows max_steps unless lit_cm_config.curriculum_total_steps overrides it, so the
    # pace can be held fixed while the budget changes.
    resolved_max_epochs = int(yaml_config.get('max_epochs', -1))
    if args.max_steps is not None:
        resolved_max_steps = int(args.max_steps)
    elif 'max_steps' in yaml_config:
        resolved_max_steps = int(yaml_config['max_steps'])
    elif resolved_max_epochs > 0:
        resolved_max_steps = -1
    else:
        resolved_max_steps = 1_000_000

    config = TrainingConfig(
        model_config=model_config,
        report_dir=resolved_report_dir,
        tmp_dir=resolved_tmp_dir,
        consistency_training=ConsistencyTraining_DiffHopp(
            final_timesteps=int(yaml_config['final_timesteps']),
            initial_timesteps=int(yaml_config['lit_cm_config'].get('initial_timesteps', 2)),
            sigma_min=float(yaml_config['lit_cm_config'].get('sigma_min', 0.002)),
            sigma_max=float(yaml_config['lit_cm_config'].get('sigma_max', 80.0)),
            rho=float(yaml_config['lit_cm_config'].get('rho', 7.0)),
            sigma_data=float(yaml_config['lit_cm_config'].get('sigma_data', 0.5)),
            use_ict=bool(yaml_config['lit_cm_config'].get('use_ict', False)),
            p_mean=float(yaml_config['lit_cm_config'].get('p_mean', -1.1)),
            p_std=float(yaml_config['lit_cm_config'].get('p_std', 2.0)),
            bond_input=bool(yaml_config['lit_cm_config'].get('bond_input', False)),
            bond_sigma_beta=float(yaml_config['lit_cm_config'].get('bond_sigma_beta', 1.0)),
        ),
        consistency_sampling=ConsistencySamplingAndEditing_DiffHopp(
            final_timesteps=int(yaml_config['final_timesteps']),
            sigma_min=float(yaml_config['lit_cm_config'].get('sigma_min', 0.002)),
            sigma_max=float(yaml_config['lit_cm_config'].get('sigma_max', 80.0)),
            rho=float(yaml_config['lit_cm_config'].get('rho', 7.0)),
            sigma_data=float(yaml_config['lit_cm_config'].get('sigma_data', 0.5)),
        ),
        lit_cm_config=lit_cm_config,
        seed=int(yaml_config['seed']),
        devices=yaml_config['devices'],
        num_workers=int(yaml_config.get('num_workers', 1)),
        check_val_every_n_epoch=int(yaml_config['check_val_every_n_epoch']),
        checkpoint_every_n_epochs=int(yaml_config.get('checkpoint_every_n_epochs', 50)),
        accumulate_grad_batches=int(yaml_config.get('accumulate_grad_batches', 1)),
        resume_from=yaml_config.get('resume_from', 'auto'),
        merge_test_into_val=bool(yaml_config.get('merge_test_into_val', True)),
        max_steps=resolved_max_steps,
        max_epochs=resolved_max_epochs,
        source_config_path=os.path.abspath(args.config),
        raw_yaml_config=yaml_config,
        experiment_id=args.experiment_id,
    )

    run_training(config)
