"""Recompute the diversity of a run that was split over several GPUs, with the evaluator's own functions.

The evaluator's merge step first re-weights each shard's diversity by its number of valid molecules, which is only an
approximation of the whole-set value, and then recomputes both diversities over the merged per_molecule.csv. Diversity is one of
the metrics the paper reports, so this script recomputes both once more from the merged table and prints them beside what the
merge wrote to summary.json, as a check that the merge did not disturb them. Both use the RDKit topological fingerprint:
`diversity_rdkit_perpocket` is the mean over pockets of the within-pocket mean, `diversity_rdkit_pooled` averages the
within-pocket pairs of all pockets together.

    python pipelines/reproduce/merged_diversity.py <run folder holding per_molecule.csv and summary.json>
"""
import csv
import json
import logging
import sys
from pathlib import Path

from rdkit import Chem, RDLogger

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipelines.consistency.evaluate_pretrain_testset import rdkit_diversity_perpocket, rdkit_diversity_pooled  # noqa: E402

RDLogger.DisableLog("rdApp.*")
logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("merged_diversity")


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit("usage: merged_diversity.py RUN_DIR")
    run = Path(sys.argv[1])
    with open(run / "per_molecule.csv", newline="") as handle:
        rows = [r for r in csv.DictReader(handle) if (r.get("smiles") or "").strip()]
    pairs = []
    for r in rows:
        mol = Chem.MolFromSmiles(r["smiles"])
        if mol is not None:
            pairs.append((mol, r.get("pocket") or r.get("identifier") or ""))
    log.info("pooled %d valid molecules from %d rows", len(pairs), len(rows))

    log.info("  diversity_rdkit_perpocket (recomputed)   %.4f", rdkit_diversity_perpocket(pairs))
    log.info("  diversity_rdkit_pooled (recomputed)      %.4f", rdkit_diversity_pooled(pairs))

    summary = run / "summary.json"
    if summary.exists():
        metrics = json.loads(summary.read_text()).get("metrics", {})
        log.info("  merge reported diversity_rdkit_perpocket %s", metrics.get("diversity_rdkit_perpocket"))
        log.info("  merge reported diversity_rdkit_pooled    %s", metrics.get("diversity_rdkit_pooled"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
