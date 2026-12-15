#!/usr/bin/env python3
"""Verify the 5CAV all-atom EGFR set against the C-alpha source it was spliced from.

The all-atom set keeps every ligand tensor bit-identical and replaces only the protein nodes, so this
checks, per split: same membership and order, unchanged ligand fields and slices, a 10-dim element
one-hot, finite coordinates, and that no protein atom sits farther than ``--max-ligand-distance`` from
its ligand. It then loads the set through ``get_datamodule`` and pulls a real batch, and writes
``processed/verification.json`` and ``processed/SHA256SUMS``.

    python pipelines/consistency/verify_egfr5cav_dataset.py \
        --source <data_dir>/pdbbind_egfr5cav_filtered \
        --dataset <data_dir>/pdbbind_egfr5cav_filtered_allatom8

(The CrossDocked verifier hard-codes that set's split sizes and name; this one takes both from its inputs.)
"""
import argparse
import hashlib
import json
import logging
import sys
from pathlib import Path

import torch
from rdkit import Chem
from torch_geometric.data.separate import separate

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

SPLITS = ("train", "val", "test")


def same(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a, b)
    if isinstance(a, Chem.Mol):
        return isinstance(b, Chem.Mol) and a.ToBinary() == b.ToBinary()
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_split(name, old, old_slices, new, new_slices, max_dist, sample, generator) -> dict:
    n = len(new["protein"].path)
    if n == 0 or new["protein"].path != old["protein"].path:
        raise ValueError(f"{name}: split membership/order changed")
    if set(old["ligand"].keys()) != set(new["ligand"].keys()):
        raise ValueError(f"{name}: ligand fields changed")
    for key in old["ligand"].keys():
        if key not in new["ligand"] or not same(old["ligand"][key], new["ligand"][key]):
            raise ValueError(f"{name}: ligand field changed: {key}")
    for key, value in old_slices["ligand"].items():
        if not same(value, new_slices["ligand"][key]):
            raise ValueError(f"{name}: ligand slice changed: {key}")
    x = new["protein"].x
    if x.shape[1] != 10 or not bool(((x == 0) | (x == 1)).all()) or not bool((x.sum(1) == 1).all()):
        raise ValueError(f"{name}: invalid element one-hot features")
    if not bool(torch.isfinite(new["protein"].pos).all()):
        raise ValueError(f"{name}: non-finite protein coordinates")
    sampled = torch.randperm(n, generator=generator)[:min(sample, n)].tolist()
    worst = 0.0
    for index in sampled:
        item = separate(cls=new.__class__, batch=new, idx=index, slice_dict=new_slices, decrement=False)
        distance = torch.cdist(item["protein"].pos.float(), item["ligand"].pos.float())
        worst = max(worst, float(distance.min(1).values.max()))
    if worst > max_dist + 1e-5:
        raise ValueError(f"{name}: pocket crop/frame check failed ({worst} A)")
    return {"complexes": n, "ligand_fields_unchanged": True, "crop_checks": len(sampled),
            "max_crop_distance": worst, "protein_nodes": int(x.shape[0]),
            "protein_features": int(x.shape[1])}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, required=True, help="C-alpha source dataset root")
    ap.add_argument("--dataset", type=Path, required=True, help="all-atom dataset root")
    ap.add_argument("--max-ligand-distance", type=float, default=8.0)
    ap.add_argument("--sample", type=int, default=100, help="complexes per split for the crop check")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    processed = args.dataset / "processed"
    report = {"protein_features": 10, "max_ligand_distance": args.max_ligand_distance,
              "sample_seed": 0, "splits": {}, "sha256": {}}
    generator = torch.Generator().manual_seed(0)
    for split in SPLITS:
        old, old_slices = torch.load(args.source / "processed" / f"{split}.pt", map_location="cpu", weights_only=False)
        new, new_slices = torch.load(processed / f"{split}.pt", map_location="cpu", weights_only=False)
        report["splits"][split] = verify_split(split, old, old_slices, new, new_slices,
                                               args.max_ligand_distance, args.sample, generator)
        report["sha256"][f"{split}.pt"] = sha256(processed / f"{split}.pt")
        logging.info("%s verified: %d complexes, %d protein nodes", split,
                     report["splits"][split]["complexes"], report["splits"][split]["protein_nodes"])
        del old, new, old_slices, new_slices

    from utils._util_consistency import get_datamodule
    torch.manual_seed(0)
    dm = get_datamodule(args.dataset.name, data_dir=str(args.dataset.parent), batch_size=32, num_workers=0)
    dm.setup(stage="fit")
    batch = next(iter(dm.train_dataloader()))
    if batch["protein"].x.shape[1] != 10 or len(dm.train_dataset) != report["splits"]["train"]["complexes"] \
            or len(dm.val_dataset) != report["splits"]["val"]["complexes"]:
        raise ValueError("training data module does not load the verified splits/features")
    report["training_loader"] = {"train_complexes": len(dm.train_dataset), "val_complexes": len(dm.val_dataset),
                                 "batch_graphs": batch.num_graphs,
                                 "protein_features": int(batch["protein"].x.shape[1])}

    record = processed / "verification.json"
    partial = record.with_suffix(".json.partial")
    partial.write_text(json.dumps(report, indent=2) + "\n")
    partial.replace(record)
    checksums = dict(report["sha256"])
    checksums["verification.json"] = sha256(record)
    manifest = processed / "SHA256SUMS"
    partial = manifest.with_suffix(".partial")
    partial.write_text("".join(f"{digest}  {name}\n" for name, digest in checksums.items()))
    partial.replace(manifest)
    logging.info("verified; wrote %s and %s", record, manifest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
