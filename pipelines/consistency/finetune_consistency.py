"""Supervised EGFR fine-tuning for the consistency model.

Warm-starts a consistency model from a pretrained checkpoint (produced by
`pretrain_consistency.py` on `pdbbind_full`) and continues consistency training on the
`pdbbind_egfr_finetune` dataset.

This is a STANDALONE entry point: it does not modify `pretrain_consistency.py`, it only
reuses its stable building blocks (model classes, callbacks, helpers). The warm-start
loads the pretrained student+teacher weights into a freshly-built model and then trains
with a FRESH optimizer and a FRESH timestep curriculum (N restarts at `initial_timesteps`
and re-anneals over this run's own budget) -- which is the correct behaviour for a
domain fine-tune on a new, smaller dataset.

Run (from the repository root, see scripts/train_finetune_egfr5cav.sh):
    python pipelines/consistency/finetune_consistency.py \
        --config configs/finetune_egfr5cav.yaml \
        --pretrained_ckpt weights/pretrain_pdbbind/bondhopp_pretrain_pdbbind.pt \
        --experiment_id 4

IMPORTANT: the architecture in the fine-tune config (num_layers / hidden_features /
joint_features / attention / condition_on_fg) MUST match the pretrain, or the warm-start
will only load a fraction of the weights (a loud warning is printed if coverage < 50%).
"""
import os
import argparse
from types import SimpleNamespace

import yaml
import torch

from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.loggers import CSVLogger
from pytorch_lightning.plugins.environments import LightningEnvironment
from torch.utils.data import ConcatDataset

from diffusion_hopping.model.enum import Architecture
from consistency.models_consistency import disable_obabel_and_rdkit_logging
from utils._util_consistency import get_datamodule, get_consistency_models
from utils.resilient_tensorboard import ResilientTensorBoardLogger

# Reuse stable building blocks from the pretraining script (no modification to it).
from pretrain_consistency import (
    LitConsistencyModel,
    LitConsistencyModelConfig,
    TrainingConfig,
    ConsistencyTraining_DiffHopp,
    ConsistencySamplingAndEditing_DiffHopp,
    PlainTextProgressLogger,
    TrainingMetricsCSVCallback,
    EvaluationMetricsCSVCallback,
    get_callbacks,
    get_train_smiles_consistency,
    save_training_config_snapshot,
    _log_hparam_block,
    _config_top_level,
    _resolve_trainer_devices,
    _resolve_config_template_path,
    _is_rank_zero,
)


def load_pretrained_weights(lit_cm: LitConsistencyModel, ckpt_path: str) -> LitConsistencyModel:
    """Warm-start: copy pretrained weights into the LitConsistencyModel.

    Accepts a Lightning checkpoint ({'state_dict': {'student_model.*', 'teacher_model.*'}})
    or a raw state_dict. Matches by key + shape and loads non-strict, so any module that is
    not present in the checkpoint (e.g. validation metrics) is left at its fresh init and a
    brand-new optimizer is used for fine-tuning.
    """
    if not ckpt_path or not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"--pretrained_ckpt not found: {ckpt_path}")

    obj = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    src = obj["state_dict"] if isinstance(obj, dict) and "state_dict" in obj else obj
    if not isinstance(src, dict):
        raise ValueError(f"Unsupported checkpoint format at {ckpt_path}: expected a dict / state_dict")

    target = lit_cm.state_dict()
    filtered = {}
    skipped = 0
    for key, value in src.items():
        if key in target and isinstance(value, torch.Tensor) and value.shape == target[key].shape:
            filtered[key] = value
        else:
            # The coverage warning below cannot catch a pocket-featurisation mismatch: it drops
            # only ~4 tensors out of hundreds, so coverage stays ~99% and the fine-tune proceeds
            # with a randomly initialised protein encoder warm-started from nothing.
            if (key in target and isinstance(value, torch.Tensor)
                    and ("residue_encoder" in key or "protein" in key)):
                raise ValueError(
                    f"refusing to warm-start {key}: checkpoint {tuple(value.shape)} vs model "
                    f"{tuple(target[key].shape)} -- pocket-featurisation mismatch "
                    "(protein_features 20 = C-alpha, 10 = all-atom). Fix the fine-tune config.")
            skipped += 1

    lit_cm.load_state_dict(filtered, strict=False)

    if _is_rank_zero():
        coverage = len(filtered) / max(1, len(target))
        print(f"[WARMSTART] loaded {len(filtered)}/{len(target)} tensors "
              f"({coverage:.0%}) from {ckpt_path} (src-skipped={skipped})")
        if coverage < 0.5:
            print("[WARMSTART][WARN] <50% of weights loaded -- check that the fine-tune config "
                  "architecture (num_layers/hidden_features/joint_features/attention/"
                  "condition_on_fg) matches the pretrained checkpoint.")
    return lit_cm


def run_finetuning(config: TrainingConfig, pretrained_ckpt: str) -> None:
    # pytorch_lightning >= 2.0 dropped `verbose` from seed_everything; passing it raises TypeError
    # and takes the trainer down before the first step.
    seed_everything(config.seed)
    for directory in (
        config.run_dir,
        config.checkpoints_dir,
        config.evaluation_dir,
        config.tensorboard_dir,
        config.csv_dir,
    ):
        os.makedirs(directory, exist_ok=True)
    save_training_config_snapshot(config)
    _log_hparam_block("Resolved top-level finetune config", _config_top_level(config))
    _log_hparam_block("Resolved model_config", vars(config.model_config))

    student_model, _, teacher_model = get_consistency_models(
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
        # Build the SAME bond machinery as the pretrain, or the bond_head weights won't warm-start
        # (and the finetuned model loses the bond predictor). Read from lit_cm_config.
        predict_bonds=bool(config.lit_cm_config.predict_bonds),
        num_bond_classes=int(config.lit_cm_config.num_bond_classes),
        bond_input=bool(config.lit_cm_config.bond_input),
    )

    lit_cm = LitConsistencyModel(
        config.consistency_training,
        config.consistency_sampling,
        student_model,
        teacher_model,
        config.lit_cm_config,
    )
    load_pretrained_weights(lit_cm, pretrained_ckpt)

    tensorboard_logger = ResilientTensorBoardLogger(save_dir=config.tensorboard_dir, name="", version="")
    csv_logger = CSVLogger(save_dir=config.csv_dir, name="", version="")
    if _is_rank_zero():
        print("[INFO] Finetune run directory is:", config.run_dir)

    trainer_devices = _resolve_trainer_devices(config.devices)
    n_devices = len(trainer_devices) if isinstance(trainer_devices, list) else trainer_devices
    slurm_tasks = int(os.environ.get("SLURM_NTASKS", "1"))
    use_ddp = (n_devices > 1) or (slurm_tasks > 1)
    trainer_plugins = [LightningEnvironment()] if slurm_tasks <= 1 and n_devices > 1 else []

    trainer = Trainer(
        max_steps=config.max_steps,
        max_epochs=config.max_epochs,
        precision="32-true",
        log_every_n_steps=1,
        logger=[tensorboard_logger, csv_logger],
        accelerator="gpu",
        enable_progress_bar=True,
        enable_model_summary=False,
        # checkpoint_every_n_epochs is a documented config key; without passing it here
        # get_callbacks falls back to its default of 50 and the key silently does nothing.
        callbacks=get_callbacks(config.checkpoints_dir,
                                every_n_epochs=int(config.checkpoint_every_n_epochs))
        + [
            TrainingMetricsCSVCallback(config.training_csv_path),
            EvaluationMetricsCSVCallback(config.evaluation_csv_path, include_chemotype=True),
            PlainTextProgressLogger(
                log_every_n_steps=100,
                log_file=os.path.join(config.run_dir, "training_progress.log"),
            ),
        ],
        devices=trainer_devices,
        strategy='ddp_find_unused_parameters_true' if use_ddp else 'auto',
        plugins=trainer_plugins,
        check_val_every_n_epoch=config.check_val_every_n_epoch,
        default_root_dir=config.run_dir,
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

    # Merge validation and test splits; the merged split is evaluated/logged as test_*.
    if (data_module.val_dataset is not None) and (data_module.test_dataset is not None):
        data_module.val_dataset = ConcatDataset([data_module.val_dataset, data_module.test_dataset])
    lit_cm.setup_metrics(get_train_smiles_consistency(data_module.train_dataset))
    trainer.fit(lit_cm, data_module.train_dataloader(), data_module.val_dataloader())



    # A run that stops on max_steps can end mid-epoch, and the epoch-based ModelCheckpoint then
    # never fires -- the run completes successfully and writes no weights at all. Always leave a
    # final checkpoint behind so a step-bounded run produces a usable artifact.
    final_ckpt = os.path.join(config.checkpoints_dir, "final.ckpt")
    trainer.save_checkpoint(final_ckpt)
    print(f"[+] final checkpoint written: {final_ckpt}")
if __name__ == "__main__":
    disable_obabel_and_rdkit_logging()
    torch.set_float32_matmul_precision('medium')

    parser = argparse.ArgumentParser(description='EGFR fine-tuning for consistency models.')
    parser.add_argument('--config', type=str, required=True, help='Path to the fine-tune config file.')
    parser.add_argument('--pretrained_ckpt', type=str, required=True,
                        help='Path to the pretrained consistency checkpoint (.ckpt) to warm-start from.')
    parser.add_argument('--experiment_id', type=int, required=True,
                        help='Experiment id used in run name: exp_{id}_consistency_model.')
    parser.add_argument('--max_steps', type=int, default=None,
                        help='Optional optimization-step cap. Overrides YAML max_steps; handy for smoke tests.')
    args = parser.parse_args()

    with open(args.config, 'r') as f:
        yaml_config = yaml.safe_load(f)

    model_config = SimpleNamespace(
        architecture=Architecture.GVP,
        seed=int(yaml_config['seed']),
        data_dir=yaml_config['model_config']['data_dir'],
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

    lit_cm_config = LitConsistencyModelConfig(
        initial_ema_decay_rate=float(yaml_config['lit_cm_config']['initial_ema_decay_rate']),
        student_model_ema_decay_rate=float(yaml_config['lit_cm_config']['student_model_ema_decay_rate']),
        clash_loss_weight=float(yaml_config['lit_cm_config'].get('clash_loss_weight', 0.0)),
        clash_scale=float(yaml_config['lit_cm_config'].get('clash_scale', 0.75)),
        allatom_pocket_store=str(yaml_config['lit_cm_config'].get('allatom_pocket_store', '')),
        # lr lives in model_config.lr now (single source); num_samples was dead — both removed.
        betas=tuple(float(x) for x in yaml_config['lit_cm_config']['betas']),
        sigma_min=float(yaml_config['lit_cm_config']['sigma_min']),
        sigma_max=float(yaml_config['lit_cm_config']['sigma_max']),
        rho=float(yaml_config['lit_cm_config']['rho']),
        sigma_data=float(yaml_config['lit_cm_config']['sigma_data']),
        initial_timesteps=int(yaml_config['lit_cm_config']['initial_timesteps']),
        final_timesteps=int(yaml_config['final_timesteps']),
        lr_patience=int(yaml_config['lit_cm_config']['lr_patience']),
        lr_cooldown=int(yaml_config['lit_cm_config']['lr_cooldown']),
        # iCT + Phase-2a bond head — MUST mirror the pretrain so the finetune trains the same model.
        eval_sampling_steps=int(yaml_config['lit_cm_config'].get('eval_sampling_steps', 10)),
        eval_max_batches=int(yaml_config['lit_cm_config'].get('eval_max_batches', 2)),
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
        bond_none_weight=float(yaml_config['lit_cm_config'].get('bond_none_weight', 0.1)),
        bond_input=bool(yaml_config['lit_cm_config'].get('bond_input', False)),
        bond_sigma_beta=float(yaml_config['lit_cm_config'].get('bond_sigma_beta', 1.0)),
        bond_consistency_weight=float(yaml_config['lit_cm_config'].get('bond_consistency_weight', 1.0)),
        # FINETUNE-only: log the EGFR/kinase chemotype metrics on generated mols (default true for finetune).
        track_chemotype=bool(yaml_config['lit_cm_config'].get('track_chemotype', True)),
    )

    resolved_report_dir = _resolve_config_template_path(
        yaml_config.get("report_dir", "$(result_dir)/consistency_model_egfr_finetune"),
        yaml_config,
    )
    resolved_tmp_dir = _resolve_config_template_path(
        yaml_config.get("tmp_dir", "$(result_dir)/tmp"),
        yaml_config,
    )

    # Budget: set EITHER max_steps or max_epochs in the YAML (same rules as pretrain_consistency.py).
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
        max_steps=resolved_max_steps,
        max_epochs=resolved_max_epochs,
        source_config_path=os.path.abspath(args.config),
        raw_yaml_config=yaml_config,
        experiment_id=args.experiment_id,
    )

    run_finetuning(config, args.pretrained_ckpt)
