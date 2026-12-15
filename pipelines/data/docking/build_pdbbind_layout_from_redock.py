"""Turn a folder of re-docked poses into a PDBBind-shaped raw tree that PDBBindDataset can process.

The EGFR fine-tune sets are read by the stock ``PDBBindDataset``, which wants

    <root>/raw/refined-set/<id>/<id>_ligand.sdf      one docked pose
    <root>/raw/refined-set/<id>/<id>_protein.pdb     the receptor (one file, hard-linked into every folder)
    <root>/raw/v2020-other-PL/                       must exist, may be empty
    <root>/raw/timesplit_no_lig_overlap_{train,val}, timesplit_test     one id per line

Split membership is taken from an existing set of id lists, so the dataset holds
the same molecules in the same splits for the target receptor. An id is kept only when its re-dock
produced a pose; every drop is reported. Nothing is invented: no pose, no fallback ligand.

    python pipelines/data/docking/build_pdbbind_layout_from_redock.py \
        --redock-root .../autodock_redocking_5cav --receptor-pdb .../protein_5cav/receptor.pdb \
        --split-dir .../pdbbind_egfr_finetune_filtered/raw --out-root <data_dir>/pdbbind_egfr5cav_filtered

The output folder must not exist. It is written as ``<out-root>.partial`` and renamed when complete,
because ``ProteinLigandDataset._featurize_split`` skips any split whose ``.pt`` already exists, so
reusing a dataset folder is a silent no-op.
"""
import argparse
import csv
import hashlib
import json
import logging
import os
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Set

LOG = logging.getLogger("build_pdbbind_layout_from_redock")

SPLIT_FILES = {
    "train": "timesplit_no_lig_overlap_train",
    "val": "timesplit_no_lig_overlap_val",
    "test": "timesplit_test",
}


def _folder_name(lig_id: str) -> str:
    return f"CHEMBL{lig_id}" if str(lig_id).isdigit() else str(lig_id)


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def folder_ids_docked(redock_root: Path) -> Set[str]:
    """Folder names whose summary row says a pose was written AND whose ligand.sdf is on disk."""
    ok = set()
    with open(Path(redock_root) / "redock_summary.csv", newline="") as fh:
        for row in csv.DictReader(fh):
            if row["status"] in ("ok", "cached"):
                name = _folder_name(row["id"])
                if (Path(redock_root) / name / "ligand.sdf").is_file():
                    ok.add(name)
    return ok


def _read_ids(path: Path) -> List[str]:
    return path.read_text().split()


def build_tree(redock_root: Path, receptor_pdb: Path, split_dir: Path, out_root: Path) -> dict:
    redock_root, receptor_pdb, split_dir, out_root = map(Path, (redock_root, receptor_pdb, split_dir, out_root))
    partial = Path(str(out_root) + ".partial")
    if out_root.exists() or partial.exists():
        raise FileExistsError(f"{out_root} (or its .partial) already exists; use a new dataset name")
    if not receptor_pdb.is_file():
        raise FileNotFoundError(f"receptor not found: {receptor_pdb}")

    old = {split: _read_ids(split_dir / fname) for split, fname in SPLIT_FILES.items()}
    seen: Dict[str, str] = {}
    for split, ids in old.items():
        for i in ids:
            if i in seen and seen[i] != split:
                raise ValueError(f"{i} is in more than one split ({seen[i]}, {split})")
            seen[i] = split

    docked = folder_ids_docked(redock_root)
    kept = {s: [i for i in ids if i in docked] for s, ids in old.items()}
    dropped = {s: [i for i in ids if i not in docked] for s, ids in old.items()}

    try:
        raw = partial / "raw"
        (raw / "refined-set").mkdir(parents=True)
        (raw / "v2020-other-PL").mkdir()
        for split, ids in kept.items():
            (raw / SPLIT_FILES[split]).write_text("".join(f"{i}\n" for i in ids))
            for i in ids:
                cdir = raw / "refined-set" / i
                cdir.mkdir()
                shutil.copyfile(redock_root / i / "ligand.sdf", cdir / f"{i}_ligand.sdf")
                os.link(receptor_pdb, cdir / f"{i}_protein.pdb")
        info = {
            "redock_root": str(redock_root),
            "redock_receptor_fld_md5": json.loads((redock_root / "RUN_INFO.json").read_text()).get("receptor_fld_md5"),
            "receptor_pdb": str(receptor_pdb), "receptor_md5": _md5(receptor_pdb),
            "split_dir": str(split_dir), "split_md5": {s: _md5(split_dir / f) for s, f in SPLIT_FILES.items()},
            "old_counts": {s: len(v) for s, v in old.items()},
            "kept": {s: len(v) for s, v in kept.items()},
            "dropped": dropped,
        }
        (partial / "BUILD_INFO.json").write_text(json.dumps(info, indent=2))
        partial.rename(out_root)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    return {"kept": info["kept"], "dropped": dropped, "old_counts": info["old_counts"]}


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--redock-root", type=Path, required=True)
    p.add_argument("--receptor-pdb", type=Path, required=True)
    p.add_argument("--split-dir", type=Path, required=True, help="dir holding the three old split id files")
    p.add_argument("--out-root", type=Path, required=True, help="new dataset folder (must not exist)")
    args = p.parse_args(argv)
    report = build_tree(args.redock_root, args.receptor_pdb, args.split_dir, args.out_root)
    for split in SPLIT_FILES:
        LOG.info("%-5s old %5d  kept %5d  dropped %4d", split, report["old_counts"][split],
                 report["kept"][split], len(report["dropped"][split]))
    LOG.info("built %s", args.out_root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
