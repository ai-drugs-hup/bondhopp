#!/usr/bin/env python3
"""Measure steric clash between generated ligand poses and the all-atom receptor.

The generative model is conditioned on C-alpha positions only, so it has never seen a side
chain and cannot avoid one. This script measures the consequence: how close generated heavy
atoms come to protein heavy atoms, scored against the FULL receptor rather than the C-alpha
subset the model sees.

It always runs the crystal-ligand control alongside the generated poses. The control is not
optional: a broken pocket-to-receptor mapping, a frame mismatch or a bad receptor file all
look exactly like a clashing model, and the control is what separates them. Reference ligands
sit around 2.8 A median worst contact; if the control does not reproduce that, no generated
number from the same run means anything.

Pocket-to-receptor mapping
--------------------------
Stored pose filenames are the CrossDocked path lowercased with "/" and "." deleted, so
    ABL2_HUMAN_274_551_0/4xli_B_rec_4xli_1n1_lig_tt_min_0_pocket10.pdb
becomes
    abl2_human_274_551_04xli_b_rec_4xli_1n1_lig_tt_min_0_pocket10pdb
Rather than guess where the separators were, we apply the same mangling forward to the test
set's own directory listing and match on the result.

Outputs (written to <out>.partial, then moved into place):
    per_molecule.csv  one row per molecule with its worst contact
    summary.json      clash rate and contact percentiles, control and generated side by side
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit import RDLogger

LOG = logging.getLogger("measure_pose_clashes")

# Mirrors protein_atoms() / VDW in pipelines/reinforcement_learning/reward.py:26-42. Duplicated
# rather than imported because that module hardcodes a workspace path and pulls in torch and
# the reward checkpoint at import time. If the radii there change, change them here too.
VDW = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80,
       "F": 1.47, "Cl": 1.75, "Br": 1.85, "I": 1.98, "B": 1.92}

VDW_FALLBACK = 1.70  # carbon, for any element not in the table above

# Element-aware steric clash criterion: d < 0.75 * (r_i + r_j) using Bondi van der Waals radii.
# Both the element-aware rate and the flat 2.2 A heavy-atom rate are computed and logged.
DEFAULT_CLASH_A = 2.2
DEFAULT_VDW_SCALE = 0.75

WATERS = {"HOH", "WAT", "DOD"}


def receptor_heavy_atoms(pdb_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Heavy-atom coordinates AND van der Waals radii of a receptor PDB.

    Waters and hydrogens excluded. The radii are returned alongside the coordinates because the
    element-aware criterion needs them per atom; returning coordinates alone is what let the flat
    threshold masquerade as a van der Waals test for as long as it did."""
    xyz = []
    radii = []
    with open(pdb_path, "r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if not line.startswith(("ATOM", "HETATM")):
                continue
            if line[17:20].strip() in WATERS:
                continue
            element = line[76:78].strip() or line[12:16].strip()[:1]
            if element.upper() == "H":
                continue
            try:
                xyz.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
                radii.append(VDW.get(element.capitalize(), VDW_FALLBACK))
            except ValueError:
                # A malformed coordinate field is a corrupt record, not a missing atom.
                # Skipping it silently would understate the atom count, so say so.
                LOG.warning("unparseable coordinate in %s: %r", pdb_path.name, line[:54])
                continue
    if not xyz:
        raise ValueError(f"no heavy atoms parsed from {pdb_path}")
    return np.asarray(xyz, dtype=np.float64), np.asarray(radii, dtype=np.float64)


def ligand_heavy_atoms(mol: Chem.Mol) -> tuple[np.ndarray, np.ndarray] | None:
    """Heavy-atom coordinates of one RDKit molecule, or None if it carries no conformer.

    Coordinates are read one atom at a time through Point3D rather than via
    Conformer.GetPositions(). In this environment the array GetPositions() hands back carries a
    dtype that numpy 1.26 cannot use in a ufunc — the subtraction raises, and formatting that
    error raises again, so the real cause is hidden. Going through Point3D returns plain floats
    and never crosses RDKit's numpy bridge. Do not "simplify" this back to GetPositions().
    """
    if mol is None or mol.GetNumConformers() == 0:
        return None
    conf = mol.GetConformer()
    keep = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
    if not keep:
        return None
    xyz = np.asarray(
        [(conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z)
         for i in keep], dtype=np.float64)
    radii = np.asarray(
        [VDW.get(mol.GetAtomWithIdx(i).GetSymbol().capitalize(), VDW_FALLBACK) for i in keep],
        dtype=np.float64)
    return xyz, radii


def worst_contact(ligand_xyz: np.ndarray, receptor_xyz: np.ndarray) -> float:
    """Smallest ligand-heavy-atom to receptor-heavy-atom distance, in angstrom."""
    # ~30 x ~3000 pairs per molecule: a dense block is faster than building a tree.
    diff = ligand_xyz[:, None, :] - receptor_xyz[None, :, :]
    return float(np.sqrt((diff * diff).sum(-1)).min())


def worst_overlap(ligand_xyz, ligand_r, receptor_xyz, receptor_r, scale=DEFAULT_VDW_SCALE) -> float:
    """Smallest `d_ij - scale*(r_i + r_j)` over all pairs, in angstrom. Negative means a clash.

    This is PoseBusters' "Minimum distance to protein" test (radius_scale 1.0, clash_cutoff 0.75),
    and the same criterion the training clash loss penalises. A flat cutoff over-penalises small
    atoms and under-penalises large ones, so the two disagree most exactly where halogens and
    sulfur sit."""
    diff = ligand_xyz[:, None, :] - receptor_xyz[None, :, :]
    d = np.sqrt((diff * diff).sum(-1))
    floor = scale * (ligand_r[:, None] + receptor_r[None, :])
    return float((d - floor).min())


def mangle(system: str, pocket_file: str) -> str:
    """Apply the archive's own name mangling: lowercase, then delete '/' and '.'."""
    return f"{system}/{pocket_file}".lower().replace("/", "").replace(".", "")


def build_pocket_map(test_set: Path) -> dict[str, tuple[Path, Path]]:
    """Map mangled pocket key -> (receptor pdb, reference ligand sdf).

    Built by mangling the test set's own listing forward, never by parsing the mangled name.
    """
    mapping: dict[str, tuple[Path, Path]] = {}
    for system_dir in sorted(p for p in test_set.iterdir() if p.is_dir()):
        receptors = sorted(system_dir.glob("*_rec.pdb"))
        ligands = sorted(system_dir.glob("*_lig_*.sdf"))
        if not receptors or not ligands:
            LOG.warning("skipping %s: %d receptor(s), %d reference ligand(s)",
                        system_dir.name, len(receptors), len(ligands))
            continue
        # A system directory can hold more than one pocket — seven of them do here, which is
        # how 93 directories yield 100 pockets. Take every reference ligand, not just the
        # first, and pair each with the receptor whose stem prefixes its name
        # (4xli_B_rec.pdb  <-  4xli_B_rec_4xli_1n1_lig_tt_min_0.sdf).
        for reference in ligands:
            matches = [r for r in receptors if reference.stem.startswith(r.stem + "_")]
            if len(matches) != 1:
                raise ValueError(
                    f"{reference} matches {len(matches)} receptors in {system_dir}; "
                    "cannot pair pocket to receptor unambiguously")
            key = mangle(system_dir.name, f"{reference.stem}_pocket10.pdb")
            if key in mapping:
                raise ValueError(f"mangled key collision on {key!r} at {system_dir}")
            mapping[key] = (matches[0], reference)
    if not mapping:
        raise ValueError(f"no usable systems under {test_set}")
    LOG.info("mapped %d pockets from %s", len(mapping), test_set)
    return mapping


def read_poses(sdf: Path) -> list[Chem.Mol]:
    """Read an SDF for geometry only. Sanitisation is off: a molecule the model got
    chemically wrong still has coordinates, and dropping it would bias the clash rate
    toward the molecules that happen to sanitise."""
    supplier = Chem.SDMolSupplier(str(sdf), sanitize=False, removeHs=False)
    return [m for m in supplier if m is not None]


def measure_run(run_dir: Path, data_root: Path, scale=DEFAULT_VDW_SCALE):
    """Measure a concatenated-run layout: generated.sdf plus per_molecule.csv.

    This is what evaluate_pretrain_testset.py writes. The SDF records carry no pocket in their
    title, so order is the only link to the CSV rows, and the CSV's `pocket` column holds the
    receptor path directly — no name mangling needed, unlike the CrossDocked store.
    """
    import csv as _csv

    sdf, csv_path = run_dir / "generated.sdf", run_dir / "per_molecule.csv"
    for p in (sdf, csv_path):
        if not p.exists():
            raise FileNotFoundError(f"{p} not found; was the run made with --save_sdf?")

    with open(csv_path, newline="", encoding="utf-8") as fh:
        rows_csv = [r for r in _csv.DictReader(fh) if (r.get("smiles") or "").strip()]
    mols = list(Chem.SDMolSupplier(str(sdf), sanitize=False, removeHs=False))
    if len(mols) != len(rows_csv):
        raise ValueError(
            f"{sdf.name} holds {len(mols)} records but per_molecule.csv has {len(rows_csv)} rows "
            "with a SMILES. Order is the only link between them, so refusing to guess the pairing.")

    receptor_cache: dict[str, np.ndarray] = {}
    rows, missing = [], 0
    control_done: set[str] = set()
    for row, mol in zip(rows_csv, mols):
        rel = row["pocket"].lstrip("/")
        receptor_path = data_root / (rel[len("data/"):] if rel.startswith("data/") else rel)
        key = str(receptor_path)
        if key not in receptor_cache:
            if not receptor_path.exists():
                missing += 1
                LOG.warning("receptor missing: %s", receptor_path)
                receptor_cache[key] = None
            else:
                receptor_cache[key] = receptor_heavy_atoms(receptor_path)
        cached = receptor_cache[key]
        if cached is None:
            continue
        receptor, receptor_r = cached
        # Control, from this run's own complexes: the crystal ligand that sits beside the
        # receptor. Measuring PDBBind poses against a CrossDocked control would validate the
        # code but not the reference distribution these poses should be judged against.
        if key not in control_done:
            control_done.add(key)
            reference = receptor_path.parent / "ligand.sdf"
            if reference.exists():
                for ref_mol in Chem.SDMolSupplier(str(reference), sanitize=False, removeHs=False):
                    got_ref = ligand_heavy_atoms(ref_mol)
                    if got_ref is not None:
                        ref_xyz, ref_r = got_ref
                        rows.append({"pocket": receptor_path.parent.name, "source": "crystal",
                                     "n_heavy": len(ref_xyz),
                                     "worst_contact_a": worst_contact(ref_xyz, receptor),
                                     "worst_overlap_a": worst_overlap(
                                         ref_xyz, ref_r, receptor, receptor_r, scale)})
            else:
                LOG.warning("no crystal ligand beside %s", receptor_path)
        got = ligand_heavy_atoms(mol)
        if got is None:
            continue
        xyz, lig_r = got
        rows.append({"pocket": receptor_path.parent.name, "source": "generated",
                     "n_heavy": len(xyz), "worst_contact_a": worst_contact(xyz, receptor),
                     "worst_overlap_a": worst_overlap(xyz, lig_r, receptor, receptor_r, scale)})
    return rows, missing


def measure(pocket_map, poses_dir, clash_a, scale=DEFAULT_VDW_SCALE):
    """Return (rows, n_missing_receptor). One row per molecule, control and generated."""
    rows = []
    unmatched = 0

    for key, (receptor_path, reference_path) in sorted(pocket_map.items()):
        receptor, receptor_r = receptor_heavy_atoms(receptor_path)

        # -- control: the crystal ligand, scored in place against the same receptor --
        for mol in read_poses(reference_path):
            got = ligand_heavy_atoms(mol)
            if got is None:
                continue
            xyz, lig_r = got
            rows.append({"pocket": key, "source": "crystal", "n_heavy": len(xyz),
                         "worst_contact_a": worst_contact(xyz, receptor),
                         "worst_overlap_a": worst_overlap(xyz, lig_r, receptor, receptor_r, scale)})

        # -- generated poses for this pocket, if present --
        if poses_dir is None:
            continue
        sdf = poses_dir / f"samples_{key}.sdf"
        if not sdf.exists():
            unmatched += 1
            LOG.warning("no generated poses for pocket %s (looked for %s)", key, sdf.name)
            continue
        for idx, mol in enumerate(read_poses(sdf)):
            got = ligand_heavy_atoms(mol)
            if got is None:
                LOG.warning("%s record %d has no conformer", sdf.name, idx)
                continue
            xyz, lig_r = got
            rows.append({"pocket": key, "source": "generated", "n_heavy": len(xyz),
                         "worst_contact_a": worst_contact(xyz, receptor),
                         "worst_overlap_a": worst_overlap(xyz, lig_r, receptor, receptor_r, scale)})

    return rows, unmatched


def summarise(rows, source, clash_a):
    vals = np.asarray([r["worst_contact_a"] for r in rows if r["source"] == source])
    if vals.size == 0:
        return None
    overlaps = np.asarray([r["worst_overlap_a"] for r in rows if r["source"] == source])
    return {
        "n_molecules": int(vals.size),
        # The element-aware rate is the one to quote: it is PoseBusters' own criterion and the one
        # the training loss penalises. The flat rate is kept so figures recorded before this
        # change stay comparable -- they are NOT the same quantity and must not be interchanged.
        "clash_rate_vdw": float((overlaps < 0).mean()),
        "vdw_scale": DEFAULT_VDW_SCALE,
        "worst_overlap_a": {
            "p1": float(np.percentile(overlaps, 1)),
            "median": float(np.median(overlaps)),
            "min": float(overlaps.min()),
        },
        "clash_rate_flat": float((vals < clash_a).mean()),
        "clash_rate": float((vals < clash_a).mean()),  # retained: old readers expect this key
        "clash_threshold_a": clash_a,
        "worst_contact_a": {
            "p1": float(np.percentile(vals, 1)),
            "p5": float(np.percentile(vals, 5)),
            "median": float(np.median(vals)),
            "mean": float(vals.mean()),
            "min": float(vals.min()),
        },
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test-set", type=Path, default=None,
                    help="directory of per-system folders holding *_rec.pdb and *_lig_*.sdf")
    ap.add_argument("--poses", type=Path, default=None,
                    help="directory of samples_<pocket>.sdf; omit to run the control alone")
    ap.add_argument("--run", type=Path, default=None,
                    help="directory holding generated.sdf + per_molecule.csv (PDBBind layout)")
    ap.add_argument("--data-root", type=Path, default=None,
                    help="root the per_molecule.csv pocket paths resolve against (--run only)")
    ap.add_argument("--out", required=True, type=Path, help="output directory (created)")
    ap.add_argument("--label", default="", help="free-text label recorded in summary.json")
    ap.add_argument("--clash-threshold", type=float, default=DEFAULT_CLASH_A,
                    help=f"contact below this counts as a clash (default {DEFAULT_CLASH_A} A)")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(levelname)s %(message)s")
    RDLogger.DisableLog("rdApp.*")

    if args.test_set is None and args.run is None:
        LOG.error("give --test-set, or --run (whose complexes supply their own control)")
        return 2
    if args.test_set is not None and not args.test_set.is_dir():
        LOG.error("test set not found: %s", args.test_set)
        return 2
    if args.poses is not None and not args.poses.is_dir():
        LOG.error("poses directory not found: %s", args.poses)
        return 2

    if args.run is not None and args.data_root is None:
        LOG.error("--run needs --data-root to resolve the pocket paths in per_molecule.csv")
        return 2

    pocket_map = build_pocket_map(args.test_set) if args.test_set else {}
    # The control always runs, whichever layout the generated poses are in.
    rows, unmatched = measure(pocket_map, args.poses, args.clash_threshold)
    if args.run is not None:
        gen_rows, missing = measure_run(args.run, args.data_root)
        rows.extend(gen_rows)
        unmatched += missing
    if not rows:
        LOG.error("no molecules measured")
        return 1

    control = summarise(rows, "crystal", args.clash_threshold)
    generated = summarise(rows, "generated", args.clash_threshold)

    summary = {
        "label": args.label,
        "inputs": {
            "test_set": str(args.test_set),
            "poses": str(args.poses) if args.poses else None,
            "run": str(args.run) if args.run else None,
            "pockets_mapped": len(pocket_map),
            "control_source": "test_set" if args.test_set else "run complexes (ligand.sdf)",
            "pockets_without_poses": unmatched,
        },
        "control_crystal_ligands": control,
        "generated": generated,
    }

    # One run, one output directory: build it aside, then move it into place.
    partial = args.out.with_name(args.out.name + ".partial")
    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir(parents=True)
    with open(partial / "per_molecule.csv", "w", encoding="utf-8") as fh:
        fh.write("pocket,source,n_heavy,worst_contact_a\n")
        for r in rows:
            fh.write(f'{r["pocket"]},{r["source"]},{r["n_heavy"]},{r["worst_contact_a"]:.4f}\n')
    with open(partial / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
        fh.write("\n")
    if args.out.exists():
        shutil.rmtree(args.out)
    partial.rename(args.out)

    LOG.info("control (crystal ligands): n=%d  median worst contact %.2f A  p1 %.2f A",
             control["n_molecules"], control["worst_contact_a"]["median"],
             control["worst_contact_a"]["p1"])
    if generated:
        LOG.info("generated: n=%d  clash rate %.3f (<%.1f A)  median worst contact %.2f A",
                 generated["n_molecules"], generated["clash_rate"],
                 args.clash_threshold, generated["worst_contact_a"]["median"])
    LOG.info("wrote %s", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
