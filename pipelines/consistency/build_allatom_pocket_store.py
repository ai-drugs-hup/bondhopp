#!/usr/bin/env python3
"""Build an all-atom pocket coordinate store from a processed dataset.

For each complex, applies the featuriser's 8 Å pocket crop (`chain_selection_transform`),
records heavy-atom coordinates and atomic numbers, and verifies C-alpha alignment before saving.

    python pipelines/consistency/build_allatom_pocket_store.py \\
        --dataset pdbbind_filtered_clean_recovered --data_dir <generative_data> \\
        --out <store.pt>
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from diffusion_hopping.data.featurization.allatom_pocket import (  # noqa: E402
    all_atom_pocket_positions, contains_the_c_alpha_positions)

LOG = logging.getLogger("build_allatom_pocket_store")


def iter_items(datamodule):
    """Yield (split, item) over every split the datamodule exposes."""
    datamodule.setup("fit")
    for split in ("train", "val"):
        dataset = getattr(datamodule, f"{split}_dataset", None)
        if dataset is None:
            LOG.warning("datamodule has no %s_dataset; skipping", split)
            continue
        for item in dataset:
            yield split, item
    # The consistency PDBBind datamodule loads test inside setup("fit") and rejects any other stage;
    # the CrossDocked one needs setup("test"). Ask for it only when fit did not provide it.
    if getattr(datamodule, "test_dataset", None) is None:
        datamodule.setup("test")
    for item in datamodule.test_dataset:
        yield "test", item


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="pdbbind_filtered_clean_recovered")
    ap.add_argument("--data_dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--receptor-root", type=Path, default=None,
                    help="root that each item's protein.path resolves against, when it is relative")
    ap.add_argument("--tolerance", type=float, default=1e-3,
                    help="max distance (A) a stored C-alpha may sit from its all-atom counterpart")
    ap.add_argument("--limit", type=int, default=None, help="stop after N complexes (smoke tests)")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(levelname)s %(message)s")

    from biopandas.pdb import PandasPdb
    from diffusion_hopping.data.featurization.pl_simple import ProteinLigandSimpleFeaturization
    from utils._util_consistency import get_datamodule

    # The crop depends on cutoff and mode, so these must match what built the dataset.
    featurizer = ProteinLigandSimpleFeaturization(c_alpha_only=True, cutoff=8.0, mode="residue")

    dm = get_datamodule(args.dataset, data_dir=str(args.data_dir), batch_size=1)
    store: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    failures: list[dict] = []
    seen, started = 0, time.time()

    for split, item in iter_items(dm):
        seen += 1
        if args.limit and seen > args.limit:
            break
        path = item["protein"].path
        key = str(path)
        if key in store:
            continue
        resolved = Path(path)
        if not resolved.is_absolute() and args.receptor_root is not None:
            rel = str(resolved)
            resolved = args.receptor_root / (rel[len("data/"):] if rel.startswith("data/") else rel)
        if not resolved.exists():
            failures.append({"key": key, "reason": f"receptor not found at {resolved}"})
            continue

        try:
            pdb = PandasPdb().read_pdb(str(resolved))
            pos, z, res, backbone = all_atom_pocket_positions(featurizer, pdb, item["ligand"].pos)
        except Exception as exc:
            # A complex that cannot be cropped is excluded and named. Carrying on silently would
            # leave the clash term unsupervised for that pocket while the loss still looked healthy.
            failures.append({"key": key, "reason": f"{type(exc).__name__}: {exc}"})
            continue

        ok, worst = contains_the_c_alpha_positions(pos, item["protein"].pos, args.tolerance)
        if not ok:
            failures.append({"key": key, "reason": f"c-alpha self-check failed, worst {worst:.4f} A"})
            continue

        # Four tensors, not two: element identity alone is what no published model that reaches
        # crystal parity actually conditions on. res is an index into residue_names with -1 for
        # anything not one of the 20 standard amino acids; backbone marks N / CA / C / O.
        store[key] = (pos.to(torch.float32), z, res, backbone)
        if seen % 500 == 0:
            rate = seen / max(time.time() - started, 1e-9)
            LOG.info("%d complexes, %d stored, %d failed (%.1f/s)",
                     seen, len(store), len(failures), rate)

    if not store:
        LOG.error("nothing stored; refusing to write an empty store")
        return 1

    atoms = sum(v[0].shape[0] for v in store.values())
    partial = args.out.with_suffix(args.out.suffix + ".partial")
    partial.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"store": store,
                "meta": {"dataset": args.dataset, "tolerance": args.tolerance,
                         "n_pockets": len(store), "n_atoms": atoms,
                         "n_failures": len(failures), "failures": failures[:200]}},
               partial)
    partial.rename(args.out)

    LOG.info("stored %d pockets, %d heavy atoms (mean %.0f/pocket), %d failures",
             len(store), atoms, atoms / len(store), len(failures))
    if failures:
        by_reason: dict[str, int] = {}
        for f in failures:
            by_reason[f["reason"].split(":")[0][:60]] = by_reason.get(f["reason"].split(":")[0][:60], 0) + 1
        for reason, n in sorted(by_reason.items(), key=lambda kv: -kv[1])[:5]:
            LOG.warning("  %5d x %s", n, reason)
    LOG.info("wrote %s", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
