"""Compare a replayed label-cleaning split with the archive's train.csv and test.csv.

    python pipelines/reproduce/check_split.py \
        --replay reproduction_output/label_cleaning/thresh_0.50 --reference data/egfr_chembl/clean

The replay is the output of pipelines/reward_model/cleanlab/lightgbm_cleanlab_sweep.py run on the raw table of the archive. The
two splits must hold the same compounds in the same order, with the same assignment to train and test, and the out-of-fold
predictions and residuals must agree to 1e-6. A compound whose residual sits within floating-point noise of the threshold would
change the kept set, so a mismatch here means that the LightGBM or numpy version differs enough to move a compound across it.

Exit status 0 only if both files agree.
"""
import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("check_split")
TOLERANCE = 1e-6


def compare(replay: Path, reference: Path, name: str) -> bool:
    a, b = pd.read_csv(replay / f"{name}.csv"), pd.read_csv(reference / f"{name}.csv")
    if a.shape != b.shape:
        log.info("%s: shape %s differs from the reference %s", name, a.shape, b.shape)
        return False
    same = {
        "ids": a["id"].astype(str).tolist() == b["id"].astype(str).tolist(),
        "smiles": a["smiles"].tolist() == b["smiles"].tolist(),
        "split": a["split"].tolist() == b["split"].tolist(),
    }
    d_oof = float(np.abs(a["oof_pred"] - b["oof_pred"]).max())
    d_res = float(np.abs(a["residual"] - b["residual"]).max())
    ok = all(same.values()) and d_oof <= TOLERANCE and d_res <= TOLERANCE
    log.info("%-5s %d rows  ids %s  smiles %s  split %s  max |d oof_pred| %.1e  max |d residual| %.1e  %s", name, len(a),
             same["ids"], same["smiles"], same["split"], d_oof, d_res, "PASS" if ok else "MISMATCH")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--replay", type=Path, required=True)
    ap.add_argument("--reference", type=Path, required=True)
    args = ap.parse_args()
    results = [compare(args.replay, args.reference, name) for name in ("train", "test")]
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
