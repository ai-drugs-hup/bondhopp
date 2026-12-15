import os
import sys
import glob
import shutil
import random
import pandas as pd
import torch
# Fix "RuntimeError: received 0 items of ancdata" — the default 'file_descriptor' sharing strategy exhausts the
# open-FD limit with many DataLoader workers on an in-memory PyG dataset. 'file_system' is robust.
torch.multiprocessing.set_sharing_strategy("file_system")
from rdkit import Chem
import pytorch_lightning as pl
import yaml
import matplotlib.pyplot as plt
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from pytorch_lightning.loggers import CSVLogger
from torch_geometric.loader import DataLoader

from reward_model.utils.data_utils import build_graph_dataset
from reward_model.model.gvp_reward_regressor import GVPRewardRegressor
from reward_model.utils.training import RewardLightningModule

class PrintMetricsCallback(pl.Callback):
    def on_validation_epoch_end(self, trainer, pl_module):
        if trainer.sanity_checking:
            return
            
        metrics = trainer.callback_metrics
        epoch = trainer.current_epoch
        train_mse = metrics.get('train_mse', 0.0)
        val_mse = metrics.get('val_mse', 0.0)
        train_r2 = metrics.get('train_r2', 0.0)
        val_r2 = metrics.get('val_r2', 0.0)
        print(f"\nEpoch {epoch:03d} | Train MSE: {train_mse:.4f} | Val MSE: {val_mse:.4f} | Train R2: {train_r2:.4f} | Val R2: {val_r2:.4f}")

import argparse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True, help='Path to config yaml (see configs/pic50_regressor.yaml)')
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    # The split is fixed in advance: train.csv and test.csv are written by the label-cleaning sweep.
    train_csv, test_csv = config["train_csv"], config["test_csv"]
    if not os.path.exists(train_csv) or not os.path.exists(test_csv):
        raise FileNotFoundError(f"Could not find train/test split at {train_csv} / {test_csv}")

    RAW_DIR = config['sdf_dir']
    out_dir = config['out_dir']
    
    # Auto-increment experiment ID
    os.makedirs(out_dir, exist_ok=True)
    existing_exps = glob.glob(os.path.join(out_dir, "exp_*"))
    exp_ids = []
    for exp in existing_exps:
        try:
            exp_ids.append(int(os.path.basename(exp).split("_")[1]))
        except (ValueError, IndexError):
            pass
    next_id = max(exp_ids) + 1 if exp_ids else 1
    
    exp_dir = os.path.join(out_dir, f"exp_{next_id}")
    plots_dir = os.path.join(exp_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)
    
    print(f"\n==============================================")
    print(f"[INFO] Initializing Experiment: {exp_dir}")
    print(f"==============================================\n")
    
    # Redirect stdout and stderr to a log file
    log_file = open(os.path.join(exp_dir, "training.log"), "w")
    class Tee:
        def __init__(self, *files):
            self.files = files
        def write(self, obj):
            for f in self.files:
                f.write(obj)
                f.flush()
        def flush(self):
            for f in self.files:
                f.flush()
    sys.stdout = Tee(sys.stdout, log_file)
    sys.stderr = Tee(sys.stderr, log_file)
    
    # Save Immutable Snapshots
    shutil.copy(args.config, os.path.join(exp_dir, "config_snapshot.yaml"))
    print("[INFO] Config snapshot saved.")

    # pocket-aware if config sets protein_pdb -> ligand + receptor pocket atoms + interaction edges
    prot_pdb = config.get("protein_pdb")
    r_include = float(config.get("r_include", 8.0)); r_edge = float(config.get("r_edge", 5.0))
    if prot_pdb:
        print(f"[INFO] POCKET-AWARE: protein={prot_pdb}  r_include={r_include}  r_edge={r_edge}")

    print(f"[INFO] Loading fixed train dataset from {train_csv}")
    train_graphs, train_summary = build_graph_dataset(
        labels_csv=train_csv, sdf_dir=RAW_DIR, mol2_dir=RAW_DIR,
        protein_pdb=prot_pdb, r_include=r_include, r_edge=r_edge,
    )

    print(f"[INFO] Loading fixed test dataset from {test_csv}")
    val_graphs, val_summary = build_graph_dataset(
        labels_csv=test_csv, sdf_dir=RAW_DIR, mol2_dir=RAW_DIR,
        protein_pdb=prot_pdb, r_include=r_include, r_edge=r_edge,
    )
    
    print(f"[INFO] Dataset Split -> Train: {len(train_graphs)}, Validation: {len(val_graphs)}")

    train_loader = DataLoader(train_graphs, batch_size=config['training']['batch_size'], shuffle=True, num_workers=config['training']['num_workers'])
    val_loader = DataLoader(val_graphs, batch_size=config['training']['batch_size'], shuffle=False, num_workers=config['training']['num_workers'])
    
    print("[INFO] Initializing GVPRewardRegressor...")
    model = GVPRewardRegressor(
        num_atom_types=config['model']['num_atom_types'],
        atom_embed_dim=config['model']['atom_embed_dim'],
        hidden_scalar=config['model']['hidden_scalar'],
        hidden_vector=config['model']['hidden_vector'],
        num_layers=config['model']['num_layers'],
        attention=config['model']['attention'],
        dropout=config['model']['dropout'],
        use_ecfp=config['model'].get('use_ecfp', True),   # False -> pose-only (no-ECFP) model
    )
    print(f"[INFO] use_ecfp={model.use_ecfp}  (pose-only no-ECFP model)" if not model.use_ecfp
          else "[INFO] use_ecfp=True (ECFP4 + 3D model)")
    
    lightning_module = RewardLightningModule(
        model=model, 
        lr=config['training']['lr'], 
        weight_decay=config['training']['weight_decay']
    )
    
    checkpoint_callback = ModelCheckpoint(
        dirpath=exp_dir,
        monitor="val_mse",
        mode="min",
        save_top_k=1,
        filename="best_model",
        save_last=True
    )
    
    early_stop_callback = EarlyStopping(
        monitor="val_mse",
        patience=config['training']['early_stop_patience'],
        mode="min"
    )
    
    logger = CSVLogger(
        save_dir=out_dir,
        name=f"exp_{next_id}",
        version=""
    )

    trainer = pl.Trainer(
        max_epochs=config['training']['epochs'],
        callbacks=[checkpoint_callback, early_stop_callback, PrintMetricsCallback()],
        logger=logger,
        accelerator="auto",
        devices=1
    )
    
    print("[INFO] Starting PyTorch Lightning Training Loop...")
    trainer.fit(lightning_module, train_dataloaders=train_loader, val_dataloaders=val_loader)
    
    # Rename last.ckpt to last_model.ckpt for standardization
    last_ckpt_path = os.path.join(exp_dir, "last.ckpt")
    if os.path.exists(last_ckpt_path):
        os.rename(last_ckpt_path, os.path.join(exp_dir, "last_model.ckpt"))

    print("\n[INFO] Generating Post-Training Plots...")
    metrics_path = os.path.join(exp_dir, "metrics.csv")
    if os.path.exists(metrics_path):
        df_metrics = pd.read_csv(metrics_path)
        
        if 'epoch' in df_metrics.columns:
            df_epoch = df_metrics.groupby('epoch').mean().reset_index()
            
            # Plot Loss
            plt.figure(figsize=(10, 6))
            if 'train_mse' in df_epoch.columns:
                plt.plot(df_epoch['epoch'], df_epoch['train_mse'], label='Train MSE', marker='o')
            if 'val_mse' in df_epoch.columns:
                plt.plot(df_epoch['epoch'], df_epoch['val_mse'], label='Val MSE', marker='x')
            plt.xlabel('Epoch')
            plt.ylabel('MSE Loss')
            plt.title('Training and Validation Loss')
            plt.grid(True)
            plt.legend()
            plt.savefig(os.path.join(plots_dir, 'mse_curve.png'))
            plt.close()
            
            # Plot R2
            plt.figure(figsize=(10, 6))
            if 'train_r2' in df_epoch.columns:
                plt.plot(df_epoch['epoch'], df_epoch['train_r2'], label='Train R²', marker='o')
            if 'val_r2' in df_epoch.columns:
                plt.plot(df_epoch['epoch'], df_epoch['val_r2'], label='Val R²', marker='x')
            plt.xlabel('Epoch')
            plt.ylabel('R² Score')
            plt.title('Training and Validation R²')
            plt.grid(True)
            plt.legend()
            plt.savefig(os.path.join(plots_dir, 'r2_curve.png'))
            plt.close()
            
            print(f"[INFO] Plots successfully saved to {plots_dir}")


if __name__ == "__main__":
    main()
