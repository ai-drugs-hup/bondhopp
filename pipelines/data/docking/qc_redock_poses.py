"""Pose QC for a folder of re-docked ligands.

For every ``<poses-root>/<id>/ligand.sdf`` it measures, on heavy atoms only:
  min_dist   closest ligand-protein distance (A)
  burial     fraction of ligand atoms within 4 A of the protein
  clashes    ligand-protein atom PAIRS closer than r_lig + r_prot - 0.5 A
  in-box     whether the centroid, and every atom, lies inside the docking box

    python pipelines/data/docking/qc_redock_poses.py --poses-root .../raw --protein-pdb .../receptor.pdb \
        --center -52.087 -1.009 -22.963
"""
import argparse
import csv
import logging
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
from rdkit import Chem, RDLogger

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from pipelines.reinforcement_learning.reward import VDW, protein_atoms  # noqa: E402

LOG = logging.getLogger("qc_redock_poses")
CONTACT_A = 4.0


def pose_metrics(mol, pxyz: np.ndarray, prad: np.ndarray, center: Sequence[float], half_box: float,
                 tol: float = 0.5) -> dict:
    conf = mol.GetConformer()
    heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
    lxyz = np.array([list(conf.GetAtomPosition(i)) for i in heavy])
    lrad = np.array([VDW.get(mol.GetAtomWithIdx(i).GetSymbol(), 1.7) for i in heavy])
    d = np.linalg.norm(lxyz[:, None, :] - pxyz[None, :, :], axis=2)
    nearest = d.min(axis=1)
    offset = lxyz - np.asarray(center, dtype=float)
    centroid = lxyz.mean(axis=0) - np.asarray(center, dtype=float)
    return {
        "min_dist": float(d.min()),
        "burial": float((nearest < CONTACT_A).mean()),
        "clashes": int((d < (lrad[:, None] + prad[None, :] - tol)).sum()),
        "centroid_dist": float(np.linalg.norm(centroid)),
        "centroid_in_box": bool(np.all(np.abs(centroid) <= half_box)),
        "all_in_box": bool(np.all(np.abs(offset) <= half_box)),
    }


def summarise(rows: Sequence[dict]) -> dict:
    g = lambda k: np.array([r[k] for r in rows], dtype=float)      # noqa: E731
    return {
        "n": len(rows),
        "median_min_dist": float(np.median(g("min_dist"))),
        "max_min_dist": float(g("min_dist").max()),
        "median_burial": float(np.median(g("burial"))),
        "min_burial": float(g("burial").min()),
        "median_clashes": float(np.median(g("clashes"))),
        "p90_clashes": float(np.percentile(g("clashes"), 90)),
        "max_clashes": int(g("clashes").max()),
        "frac_centroid_in_box": float(g("centroid_in_box").mean()),
        "frac_all_in_box": float(g("all_in_box").mean()),
    }


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    RDLogger.DisableLog("rdApp.*")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--poses-root", required=True)
    p.add_argument("--protein-pdb", required=True, help="the receptor the poses were docked into")
    p.add_argument("--center", type=float, nargs=3, required=True, help="grid centre X Y Z")
    p.add_argument("--box", type=float, default=22.5, help="grid box edge (A)")
    p.add_argument("--out", default=None, help="per-pose CSV (default: <poses-root>/qc_poses.csv)")
    args = p.parse_args(argv)

    pxyz, prad = protein_atoms(args.protein_pdb)
    if len(pxyz) == 0:
        raise SystemExit(f"no protein atoms read from {args.protein_pdb}")
    root = Path(args.poses_root)
    sdfs = sorted(root.glob("*/ligand.sdf"))
    if not sdfs:
        raise SystemExit(f"no ligand.sdf under {root}")

    rows, unreadable = [], []
    for sdf in sdfs:
        mol = next(iter(Chem.SDMolSupplier(str(sdf), removeHs=False)), None)
        if mol is None or mol.GetNumConformers() == 0:
            unreadable.append(sdf.parent.name)
            continue
        row = pose_metrics(mol, pxyz, prad, args.center, args.box / 2)
        row["id"] = sdf.parent.name
        rows.append(row)

    out = Path(args.out) if args.out else root / "qc_poses.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", *[k for k in rows[0] if k != "id"]])
        w.writeheader()
        w.writerows(rows)
    s = summarise(rows)
    for k, v in s.items():
        LOG.info("%-22s %s", k, f"{v:.3f}" if isinstance(v, float) else v)
    LOG.info("unreadable poses: %d %s", len(unreadable), unreadable[:5])
    LOG.info("per-pose CSV: %s", out)
    return 1 if unreadable else 0


if __name__ == "__main__":
    sys.exit(main())
