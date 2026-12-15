"""Evaluate the released pIC50 regressor on a labelled set of docked poses.

    python pipelines/reward_model/gvp/evaluate_regressor.py \
        --weights weights/pic50_regressor/bondhopp_pic50_regressor.pt \
        --labels data/egfr_chembl/clean/test.csv \
        --pose-dir data/egfr_5cav/redocked_poses \
        --expected expected_results/regressor.csv

The regressor is loaded the way the RL reward loads it: the architecture is inferred from the tensor shapes of the weight
file, the weights are loaded strictly, and the model runs in evaluation mode. The ligand graphs of the compounds in --labels
are built from <pose-dir>/<id>/ligand.sdf, exactly as in training. The script prints the mean squared error, the root mean
squared error, R^2 and the Spearman correlation between predicted and measured pIC50.

`test.csv` is the 563-compound held-out validation split used for early stopping and checkpoint selection.

--expected is a CSV with the columns metric, expected and tolerance, and optionally printed and half_unit. A metric agrees
when |measured - expected| <= tolerance. The tolerance only has to cover floating-point differences between machines. When
`printed` is given, the script also says whether the measured value rounds to the value printed in the paper, which is
information and does not change the exit status. The MSE row of the file is the validation error that the training run
recorded for this checkpoint (0.14201322), so a match on it ties the released file to the original run.

Exit status 1 when a metric disagrees or when some compounds had no readable pose.
"""
import argparse
import csv
import json
import logging
import sys
from pathlib import Path

import torch
from torch_geometric.loader import DataLoader

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from pipelines.consistency.evaluate_consistency_target import (  # noqa: E402
    _extract_reward_state_dict,
    _infer_reward_kwargs,
)
from reward_model.model.gvp_reward_regressor import GVPRewardRegressor  # noqa: E402
from reward_model.utils.data_utils import build_graph_dataset  # noqa: E402
from reward_model.utils.training import compute_regression_metrics  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("evaluate_regressor")


def load_regressor(path: Path) -> torch.nn.Module:
    obj = torch.load(path, map_location="cpu", weights_only=False)
    state = _extract_reward_state_dict(obj)
    kwargs = _infer_reward_kwargs(state, obj)
    log.info("architecture inferred from the weight file: %s", kwargs)
    model = GVPRewardRegressor(**kwargs)
    model.load_state_dict(state, strict=True)
    return model.eval()


def compare(metrics: dict, expected_csv: Path):
    """Return (all metrics agree, one result dict per row of the expected file)."""
    results = []
    with open(expected_csv, newline="") as handle:
        for row in csv.DictReader(handle):
            measured = metrics[row["metric"]]
            diff = abs(measured - float(row["expected"]))
            result = {"metric": row["metric"], "measured": measured, "expected": float(row["expected"]),
                      "abs_difference": diff, "tolerance": float(row["tolerance"]), "agrees": diff <= float(row["tolerance"])}
            if row.get("printed"):
                result["printed"] = float(row["printed"])
                result["rounds_to_printed"] = abs(measured - float(row["printed"])) <= float(row["half_unit"])
            results.append(result)
    return all(r["agrees"] for r in results), results


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True, help="CSV with columns id and pIC50")
    ap.add_argument("--pose-dir", type=Path, required=True, help="folder holding <id>/ligand.sdf")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--expected", type=Path, default=None, help="CSV: metric,expected,tolerance[,printed,half_unit]")
    ap.add_argument("--out", type=Path, default=None, help="write the metrics here as JSON")
    args = ap.parse_args()

    model = load_regressor(args.weights)
    graphs, summary = build_graph_dataset(
        labels_csv=str(args.labels), sdf_dir=str(args.pose_dir), mol2_dir=str(args.pose_dir))
    log.info("graphs built: %s", summary)
    with open(args.labels) as handle:
        n_rows = sum(1 for _ in handle) - 1
    complete = len(graphs) == n_rows
    if not complete:
        log.error("only %d of %d compounds have a readable pose", len(graphs), n_rows)

    preds, targets = [], []
    with torch.no_grad():
        for batch in DataLoader(graphs, batch_size=args.batch_size, shuffle=False):
            preds.append(model(batch).view(-1).cpu())
            targets.append(batch.y.view(-1).cpu())
    metrics = compute_regression_metrics(torch.cat(targets).numpy(), torch.cat(preds).numpy())
    metrics["n"] = int(sum(len(t) for t in targets))
    log.info("n=%d  MSE %.6f  RMSE %.6f  R2 %.6f  Spearman %.6f", metrics["n"], metrics["mse"], metrics["rmse"], metrics["r2"],
             metrics["spearman_r"])

    ok = complete
    if args.expected:
        agree, results = compare(metrics, args.expected)
        for r in results:
            line = f"{r['metric']:<11} measured {r['measured']:.6f}  expected {r['expected']:.6f}  difference {r['abs_difference']:.1e}  " \
                   f"tolerance {r['tolerance']:.0e}  {'PASS' if r['agrees'] else 'MISMATCH'}"
            if "printed" in r:
                line += f"  | printed in the paper {r['printed']}: {'rounds to it' if r['rounds_to_printed'] else 'does NOT round to it'}"
            log.info(line)
        metrics["comparison"] = results
        ok = ok and agree
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.out.with_suffix(".json.partial")
        tmp.write_text(json.dumps(metrics, indent=2, default=float))
        tmp.replace(args.out)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
