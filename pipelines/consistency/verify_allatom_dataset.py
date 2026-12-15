"""Verify an all-atom CrossDocked build against its original processed splits."""

import argparse
import hashlib
import json
import logging
from pathlib import Path

import torch
from rdkit import Chem
from torch_geometric.data.separate import separate


def same(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a, b)
    if isinstance(a, Chem.Mol):
        return isinstance(b, Chem.Mol) and a.ToBinary() == b.ToBinary()
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--store", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    blob = torch.load(args.store, map_location="cpu", weights_only=False)
    meta = blob["meta"]
    if meta["n_failures"] or meta["dataset"] != "crossdocked":
        raise ValueError(f"Pocket store is not a complete CrossDocked store: {meta}")
    report = {"store_meta": meta, "protein_features": 10, "cutoff_angstrom": 8.0,
              "sample_seed": 0, "splits": {}, "sha256": {}}
    del blob
    generator = torch.Generator().manual_seed(0)
    processed = args.dataset / "processed"
    for split, expected in (("train", 99653), ("val", 300), ("test", 100)):
        old, old_slices = torch.load(args.source / "processed" / f"{split}.pt",
                                    map_location="cpu", weights_only=False)
        new, new_slices = torch.load(processed / f"{split}.pt",
                                    map_location="cpu", weights_only=False)
        n = len(new["protein"].path)
        if n != expected or new["protein"].path != old["protein"].path:
            raise ValueError(f"{split}: split membership/order changed")
        if set(old["ligand"].keys()) != set(new["ligand"].keys()):
            raise ValueError(f"{split}: ligand fields changed")
        for name in old["ligand"].keys():
            if name not in new["ligand"] or not same(old["ligand"][name], new["ligand"][name]):
                raise ValueError(f"{split}: ligand field changed: {name}")
        for name, value in old_slices["ligand"].items():
            if not same(value, new_slices["ligand"][name]):
                raise ValueError(f"{split}: ligand slice changed: {name}")
        features = new["protein"].x
        if features.shape[1] != 10 or not bool(((features == 0) | (features == 1)).all()) \
                or not bool((features.sum(1) == 1).all()):
            raise ValueError(f"{split}: invalid element one-hot features")
        if not bool(torch.isfinite(new["protein"].pos).all()):
            raise ValueError(f"{split}: non-finite protein coordinates")
        sampled = torch.randperm(n, generator=generator)[:min(100, n)].tolist()
        worst = 0.0
        for index in sampled:
            item = separate(cls=new.__class__, batch=new, idx=index,
                            slice_dict=new_slices, decrement=False)
            distance = torch.cdist(item["protein"].pos.float(), item["ligand"].pos.float())
            worst = max(worst, float(distance.min(1).values.max()))
        if worst > 8.00001:
            raise ValueError(f"{split}: pocket crop/frame check failed ({worst} A)")
        report["splits"][split] = {"complexes": n, "ligand_fields_unchanged": True,
                                   "crop_checks": len(sampled), "max_crop_distance": worst,
                                   "protein_nodes": int(features.shape[0])}
        report["sha256"][f"{split}.pt"] = sha256(processed / f"{split}.pt")
        logging.info("%s verified: %d complexes, ligand fields unchanged, 10-dim protein", split, n)
        del old, new, old_slices, new_slices, features, item, distance
    from utils._util_consistency import get_datamodule
    torch.manual_seed(0)
    dm = get_datamodule("crossdocked_allatom8", data_dir=str(args.dataset.parent),
                        batch_size=32, num_workers=0)
    dm.setup(stage="fit")
    batch = next(iter(dm.train_dataloader()))
    if len(dm.train_dataset) != 99653 or len(dm.val_dataset) != 300 \
            or batch.num_graphs != 32 or batch["protein"].x.shape[1] != 10:
        raise ValueError("Training data module does not load the verified splits/features")
    report["training_loader"] = {"train_complexes": len(dm.train_dataset),
                                 "val_complexes": len(dm.val_dataset), "batch_graphs": batch.num_graphs,
                                 "protein_features": int(batch["protein"].x.shape[1])}
    logging.info("Training data module loads processed-only data and a 32-graph batch")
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
    logging.info("Dataset verified; wrote %s and %s", record, manifest)


if __name__ == "__main__":
    main()
