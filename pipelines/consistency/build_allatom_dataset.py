#!/usr/bin/env python3
"""Build an all-atom-pocket dataset by replacing protein node features and positions in an existing processed split.

Keeps all ligand tensors unchanged and substitutes protein coordinates and features from the store built
by `build_allatom_pocket_store.py`.

The all-atom coordinates come from the store built by `build_allatom_pocket_store.py`, which called
the featuriser's own `chain_selection_transform` and self-checked every pocket against the stored
C-alpha positions (11,556 pockets, 4,511,920 heavy atoms, 0 failures). Re-deriving them here would
be a second implementation of the same crop, and the two would drift.

SELENIUM. `atom_names` has ten entries and `one_hot` raises on anything else, so the stock all-atom
branch would crash on selenomethionine. Measured: 92 atoms in 43 pockets (0.002 % of all atoms), all
Z=34. SeMet is methionine with sulfur replaced by selenium, a phasing substitution rather than a
different residue, so those atoms are typed as S. Dropping them instead would punch holes in exactly
the side chains this dataset exists to represent.

    python pipelines/consistency/build_allatom_dataset.py \\
        --src  <generative_data>/pdbbind_filtered_clean_recovered \\
        --dst  <generative_data>/pdbbind_filtered_clean_recovered_allatom \\
        --store <allatom_pocket_store.pt>
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

LOG = logging.getLogger("build_allatom_dataset")

# atom_names order in diffusion_hopping/data/featurization/util.py:8 -- the one-hot column order is
# that list's index order, so this mapping must not be re-sorted.
ATOM_NAMES = ["C", "N", "O", "S", "B", "Br", "Cl", "P", "I", "F"]
# residue_names order in diffusion_hopping/data/featurization/util.py:10 -- one-hot column order is
# that list's index order.
N_RESIDUES = 20
# Feature layout: element one-hot | amino-acid one-hot | is_backbone.
#
# Element alone is what NO published model that reaches crystal parity conditions on. MolPilot and
# MolCRAFT use element + amino acid + is_backbone; FLOWR uses atom names + residue names + charges.
# Residue identity is what lets a model infer side-chain SHAPE from a backbone atom -- with element
# alone a gamma carbon and a beta carbon are the same token. A non-standard residue (cofactor, ion,
# modified residue) gets an all-zero amino-acid block rather than a wrong one, which is honest: it
# is not one of the twenty.
N_FEATURES = len(ATOM_NAMES) + N_RESIDUES + 1
Z_TO_SYMBOL = {6: "C", 7: "N", 8: "O", 16: "S", 5: "B", 35: "Br",
               17: "Cl", 15: "P", 53: "I", 9: "F",
               34: "S"}  # Se -> S, see the module docstring
SPLITS = ("train", "val", "test")


def protein_features(z: torch.Tensor, res: torch.Tensor, backbone: torch.Tensor) -> torch.Tensor:
    """[P, N_FEATURES] = element one-hot | amino-acid one-hot | is_backbone."""
    idx = []
    unknown = {}
    for value in z.tolist():
        symbol = Z_TO_SYMBOL.get(int(value))
        if symbol is None:
            unknown[int(value)] = unknown.get(int(value), 0) + 1
            continue
        idx.append(ATOM_NAMES.index(symbol))
    if unknown:
        raise ValueError(
            f"pocket contains elements with no atom_names entry: {unknown}. Decide how each should "
            "be typed and add it to Z_TO_SYMBOL -- silently dropping protein atoms would remove the "
            "steric bulk this dataset exists to supply.")
    element = torch.nn.functional.one_hot(
        torch.tensor(idx, dtype=torch.long), len(ATOM_NAMES)).to(torch.float)

    res = res.to(torch.long)
    residue = torch.zeros((res.shape[0], N_RESIDUES), dtype=torch.float)
    known = res >= 0
    if bool(known.any()):
        residue[known] = torch.nn.functional.one_hot(res[known], N_RESIDUES).to(torch.float)
    return torch.cat([element, residue, backbone.to(torch.float).unsqueeze(-1)], dim=-1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, type=Path, help="C-alpha dataset root")
    ap.add_argument("--dst", required=True, type=Path, help="all-atom dataset root to create")
    ap.add_argument("--store", required=True, type=Path)
    ap.add_argument("--max-ligand-distance", type=float, default=None,
                    help="keep only protein heavy atoms within this many angstrom of a ligand heavy "
                         "atom. The store's crop is RESIDUE-based: chain_selection_transform selects "
                         "residues within 8 A and then every atom of those residues is kept, so a "
                         "side chain pointing away contributes atoms far outside 8 A. Measured: 390 "
                         "atoms per pocket stored, but only 221 within 8 A of the ligand. Passing 8.0 "
                         "therefore drops 43 % of the nodes without losing a single atom that could "
                         "reach the ligand.")
    ap.add_argument("--feature-layout", choices=("rich", "element"), default="rich",
                    help="protein features: 31-dim rich or 10-dim element one-hot")
    ap.add_argument("--processed-only", action="store_true",
                    help="do not copy raw/; valid when all three processed splits are present")
    ap.add_argument("--out", type=Path, default=None, help="optional JSON report")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    from torch_geometric.data.collate import collate
    from torch_geometric.data.separate import separate

    blob = torch.load(args.store, map_location="cpu", weights_only=False)
    store = blob["store"] if isinstance(blob, dict) and "store" in blob else blob
    LOG.info("store: %d pockets", len(store))

    src_proc = args.src / "processed"
    dst_proc = args.dst / "processed"
    if dst_proc.exists() and any(dst_proc.glob("*.pt")):
        LOG.error("%s already holds .pt files. Featurisation is skipped when these exist, so a "
                  "stale build here would be loaded silently. Remove it or pick a new --dst.",
                  dst_proc)
        return 1
    dst_proc.mkdir(parents=True, exist_ok=True)

    report = {"splits": {}, "selenium_atoms_retyped": 0, "unmatched": []}

    for split in SPLITS:
        src_file = src_proc / f"{split}.pt"
        if not src_file.exists():
            LOG.error("missing %s", src_file)
            return 1
        data, slices = torch.load(src_file, map_location="cpu", weights_only=False)
        n = len(data["protein"].path)
        LOG.info("[%s] %d complexes", split, n)

        out_list, missing, ca_nodes, aa_nodes, se, dropped = [], [], 0, 0, 0, 0
        for i in range(n):
            item = separate(cls=data.__class__, batch=data, idx=i,
                            slice_dict=slices, decrement=False)
            key = str(item["protein"].path)
            entry = store.get(key)
            if entry is None:
                missing.append(key)
                continue
            pos, z, res, backbone = entry
            if args.max_ligand_distance is not None:
                lig = item["ligand"].pos.to(torch.float)
                keep = torch.cdist(pos.to(torch.float), lig).min(dim=1).values <= args.max_ligand_distance
                if int(keep.sum()) == 0:
                    raise ValueError(
                        f"{key}: no protein atom within {args.max_ligand_distance} A of the ligand. "
                        "That cannot be a real pocket -- suspect a frame mismatch, not a sparse site.")
                pos, z, res, backbone = pos[keep], z[keep], res[keep], backbone[keep]
                dropped += int((~keep).sum())
            se += int((z == 34).sum())
            ca_nodes += int(item["protein"].pos.shape[0])
            aa_nodes += int(pos.shape[0])
            features = protein_features(z, res, backbone)
            item["protein"].x = features if args.feature_layout == "rich" else features[:, :len(ATOM_NAMES)]
            item["protein"].pos = pos.to(torch.float)
            out_list.append(item)

        if missing:
            # A partial split would train on a silently smaller dataset, so refuse rather than warn.
            LOG.error("[%s] %d complexes have no pocket in the store, first: %s",
                      split, len(missing), missing[:3])
            report["unmatched"].extend(missing[:20])
            return 1

        new_data, new_slices, _ = collate(out_list[0].__class__, data_list=out_list,
                                          increment=False, add_batch=False)
        expected_features = N_FEATURES if args.feature_layout == "rich" else len(ATOM_NAMES)
        assert new_data["protein"].x.shape[-1] == expected_features
        torch.save((new_data, new_slices), dst_proc / f"{split}.pt")

        report["splits"][split] = {
            "complexes": len(out_list),
            "c_alpha_nodes": ca_nodes,
            "all_atom_nodes": aa_nodes,
            "node_ratio": round(aa_nodes / max(ca_nodes, 1), 2),
            "selenium_atoms_retyped": se,
            "atoms_dropped_beyond_cutoff": dropped,
        }
        report["selenium_atoms_retyped"] += se
        LOG.info("[%s] wrote %d complexes | protein nodes %d -> %d (%.1fx) | Se retyped %d "
                 "| dropped beyond cutoff %d",
                 split, len(out_list), ca_nodes, aa_nodes, aa_nodes / max(ca_nodes, 1), se, dropped)

    # In processed-only mode the source markers describe the OLD C-alpha transform.
    # Do not copy false provenance: all three split files are complete and load directly.
    if not args.processed_only:
        for name in ("pre_filter.pt", "pre_transform.pt"):
            if (src_proc / name).exists():
                shutil.copy2(src_proc / name, dst_proc / name)
    if not args.processed_only and (args.src / "raw").exists():
        shutil.copytree(args.src / "raw", args.dst / "raw", dirs_exist_ok=True)
        LOG.info("copied raw/ split index files")

    LOG.info("")
    LOG.info("all-atom dataset written to %s", args.dst)
    LOG.info("selenium atoms retyped as sulfur: %d", report["selenium_atoms_retyped"])
    LOG.info("protein feature width: %d (%s)", expected_features, args.feature_layout)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
            fh.write("\n")
        LOG.info("wrote %s", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
