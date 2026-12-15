from typing import Dict, List

import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.metrics import mean_squared_error, r2_score
from torch import nn


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    if y_true.size == 0:
        return {
            "mse": float("nan"),
            "rmse": float("nan"),
            "r2": float("nan"),
            "spearman_r": float("nan"),
            "spearman_p": float("nan"),
        }

    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))
    if y_true.size < 2:
        spearman_r = float("nan")
        spearman_p = float("nan")
    else:
        spearman_res = spearmanr(y_true, y_pred)
        spearman_r = float(spearman_res.correlation)
        spearman_p = float(spearman_res.pvalue)
    return {
        "mse": mse,
        "rmse": rmse,
        "r2": r2,
        "spearman_r": spearman_r,
        "spearman_p": spearman_p,
    }


class RewardLightningModule(pl.LightningModule):
    def __init__(
        self,
        model: nn.Module,
        lr: float = 1e-3,
        weight_decay: float = 1e-5,
    ) -> None:
        super().__init__()
        self.model = model
        self.lr = lr
        self.weight_decay = weight_decay

        self._train_preds: List[torch.Tensor] = []
        self._train_targets: List[torch.Tensor] = []
        self._val_preds: List[torch.Tensor] = []
        self._val_targets: List[torch.Tensor] = []
        self._test_preds: List[torch.Tensor] = []
        self._test_targets: List[torch.Tensor] = []

    def forward(self, batch, return_noise=False):
        return self.model(batch, return_noise=return_noise)

    def _shared_step(self, batch, stage: str):
        pred = self(batch)
        target = batch.y.view(-1)
        loss = F.mse_loss(pred, target)
        self.log(
            f"{stage}_mse",
            loss,
            prog_bar=(stage != "train"),
            on_step=False,
            on_epoch=True,
            batch_size=target.shape[0],
            sync_dist=False,
        )
        return loss, pred, target

    def training_step(self, batch, batch_idx):
        # 1. Generate and apply noise (scale 0.1A)
        noise = torch.randn_like(batch.pos) * 0.1
        batch.pos = batch.pos + noise

        # 2. Forward pass
        reward_pred, noise_pred = self(batch, return_noise=True)
        target = batch.y.view(-1)
        
        # 3. Compute auxiliary loss
        loss_main = F.mse_loss(reward_pred, target)
        loss_noise = F.mse_loss(noise_pred, noise)
        loss = loss_main + 1.0 * loss_noise
        
        self.log("train_mse", loss_main, prog_bar=False, on_step=False, on_epoch=True, batch_size=target.shape[0], sync_dist=False)
        self.log("train_noise_loss", loss_noise, prog_bar=False, on_step=False, on_epoch=True, batch_size=target.shape[0], sync_dist=False)
        
        self._train_preds.append(reward_pred.detach().cpu())
        self._train_targets.append(target.detach().cpu())
        return loss

    def on_train_epoch_end(self) -> None:
        if not self._train_preds:
            return
        y_pred_train = torch.cat(self._train_preds).numpy()
        y_true_train = torch.cat(self._train_targets).numpy()
        train_metrics = compute_regression_metrics(y_true_train, y_pred_train)
        self.log("train_mse", train_metrics["mse"], prog_bar=True, on_step=False, on_epoch=True)
        self.log("train_rmse", train_metrics["rmse"], prog_bar=True, on_step=False, on_epoch=True)
        self.log("train_r2", train_metrics["r2"], prog_bar=True, on_step=False, on_epoch=True)
        self.log("train_spearman_r", train_metrics["spearman_r"], prog_bar=True, on_step=False, on_epoch=True)
        self.log("train_spearman_p", train_metrics["spearman_p"], prog_bar=False, on_step=False, on_epoch=True)
        self._train_preds.clear()
        self._train_targets.clear()

    def validation_step(self, batch, batch_idx):
        loss, pred, target = self._shared_step(batch, "val")
        self._val_preds.append(pred.detach().cpu())
        self._val_targets.append(target.detach().cpu())
        return loss

    def on_validation_epoch_end(self) -> None:
        if not self._val_preds:
            return

        y_pred = torch.cat(self._val_preds).numpy()
        y_true = torch.cat(self._val_targets).numpy()
        metrics = compute_regression_metrics(y_true, y_pred)
        self.log("val_mse", metrics["mse"], prog_bar=True, on_step=False, on_epoch=True)
        self.log("val_rmse", metrics["rmse"], prog_bar=True, on_step=False, on_epoch=True)
        self.log("val_r2", metrics["r2"], prog_bar=True, on_step=False, on_epoch=True)
        self.log("val_spearman_r", metrics["spearman_r"], prog_bar=True, on_step=False, on_epoch=True)
        self.log("val_spearman_p", metrics["spearman_p"], prog_bar=False, on_step=False, on_epoch=True)
        self._val_preds.clear()
        self._val_targets.clear()

    def test_step(self, batch, batch_idx):
        loss, pred, target = self._shared_step(batch, "test")
        self._test_preds.append(pred.detach().cpu())
        self._test_targets.append(target.detach().cpu())
        return loss

    def on_test_epoch_end(self) -> None:
        if not self._test_preds:
            return
        y_pred = torch.cat(self._test_preds).numpy()
        y_true = torch.cat(self._test_targets).numpy()
        metrics = compute_regression_metrics(y_true, y_pred)
        self.log("test_mse", metrics["mse"], prog_bar=True, on_step=False, on_epoch=True)
        self.log("test_rmse", metrics["rmse"], prog_bar=True, on_step=False, on_epoch=True)
        self.log("test_r2", metrics["r2"], prog_bar=True, on_step=False, on_epoch=True)
        self.log("test_spearman_r", metrics["spearman_r"], prog_bar=True, on_step=False, on_epoch=True)
        self.log("test_spearman_p", metrics["spearman_p"], prog_bar=False, on_step=False, on_epoch=True)
        self._test_preds.clear()
        self._test_targets.clear()

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=15,
            min_lr=1e-5,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val_mse",
                "interval": "epoch",
                "frequency": 1,
            },
        }
