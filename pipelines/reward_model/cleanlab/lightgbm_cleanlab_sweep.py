"""Label cleaning of the EGFR regression set, and the split that the regressor is trained on.

A compound is kept when its out-of-fold residual on pIC50 is at most a threshold. The out-of-fold predictions come from a
LightGBM regressor of 150 trees on 2,048-bit ECFP4 fingerprints (Morgan, radius 2), with five shuffled folds and seed 42, so
the filter acts on the whole set before any split. The kept compounds are then split 80/20 with seed 42 into the training file
and the held-out file that the regressor trainer reads (`train.csv`, `test.csv`).

    python pipelines/reward_model/cleanlab/lightgbm_cleanlab_sweep.py \
        --input_csv data/egfr_chembl/raw/ml-ready-egfr-regression.csv \
        --out_dir results/label_cleaning --thresholds 0.5

The released regressor uses the threshold 0.50, which keeps 2,813 of the 5,327 compounds and splits them into 2,250 and 563.
Several thresholds can be given (a comma-separated list, `inf` for no filter) to see how the choice moves the kept set and the
fit of a LightGBM model on it.
"""
import argparse
import logging
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict, train_test_split

RDLogger.DisableLog("rdApp.*")
logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("lightgbm_cleanlab_sweep")

SEED = 42
MIN_KEPT = 50


def fingerprints(smiles):
    """ECFP4 bits of every parsable SMILES, and the positions of the rows that parsed."""
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    bits, kept = [], []
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            bits.append(list(generator.GetFingerprint(mol)))
            kept.append(i)
    return np.array(bits), kept


def model(n_jobs):
    return lgb.LGBMRegressor(n_estimators=150, random_state=SEED, n_jobs=n_jobs, verbose=-1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--input_csv", type=Path, required=True, help="columns smiles and pIC50")
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--thresholds", default="0.5", help="comma-separated residual thresholds, inf for none (default 0.5)")
    ap.add_argument("--n_jobs", type=int, default=4)
    args = ap.parse_args()

    thresholds = [float(t) for t in args.thresholds.split(",")]
    df = pd.read_csv(args.input_csv)
    X, rows = fingerprints(df["smiles"])
    y = df["pIC50"].values[rows]
    df = df.iloc[rows].copy()
    log.info("%d of the input rows have a parsable SMILES", len(rows))

    folds = KFold(n_splits=5, shuffle=True, random_state=SEED)
    df["oof_pred"] = cross_val_predict(model(args.n_jobs), X, y, cv=folds, n_jobs=args.n_jobs)
    residuals = np.abs(y - df["oof_pred"].values)
    df["residual"] = residuals

    args.out_dir.mkdir(parents=True, exist_ok=True)
    metrics = []
    for t in thresholds:
        keep = residuals <= t
        X_sub, y_sub, df_sub = X[keep], y[keep], df[keep].copy()
        n = len(y_sub)
        if n < MIN_KEPT:
            log.info("threshold %s keeps %d compounds, fewer than %d: skipped", t, n, MIN_KEPT)
            continue
        X_train, X_test, y_train, y_test, _, idx_test = train_test_split(
            X_sub, y_sub, np.arange(n), test_size=0.2, random_state=SEED)
        fitted = model(args.n_jobs).fit(X_train, y_train)
        test_pred = fitted.predict(X_test)
        cv_pred = cross_val_predict(model(args.n_jobs), X_sub, y_sub, cv=folds, n_jobs=args.n_jobs)
        label = "no_filter" if np.isinf(t) else f"thresh_{t:.2f}"
        df_sub["split"] = "train"
        df_sub.iloc[idx_test, df_sub.columns.get_loc("split")] = "test"
        folder = args.out_dir / label
        folder.mkdir(parents=True, exist_ok=True)
        df_sub[df_sub["split"] == "train"].to_csv(folder / "train.csv", index=False)
        df_sub[df_sub["split"] == "test"].to_csv(folder / "test.csv", index=False)
        row = {"threshold": label, "kept": n, "train": n - len(idx_test), "test": len(idx_test),
               "test_r2": r2_score(y_test, test_pred), "test_mse": mean_squared_error(y_test, test_pred),
               "cv_r2": r2_score(y_sub, cv_pred), "cv_mse": mean_squared_error(y_sub, cv_pred)}
        metrics.append(row)
        log.info("%-12s kept %4d  train %4d  test %3d  test R2 %.4f  CV R2 %.4f", label, n, row["train"], row["test"],
                 row["test_r2"], row["cv_r2"])
    pd.DataFrame(metrics).to_csv(args.out_dir / "threshold_sweep_metrics.csv", index=False)


if __name__ == "__main__":
    main()
