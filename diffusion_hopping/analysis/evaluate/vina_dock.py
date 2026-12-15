"""AutoDock Vina (python `vina` v1.2.x) docking for the CrossDocked comparison.

This is the canonical-leaderboard engine (TargetDiff lineage), separate from our AutoDock-GPU pipeline.
We compute **Vina Dock** (full redock, best pose) -- the standard headline column -- for both the generated
molecules and the crystal-ligand references, so the generated docking score sits on the same axis as the
published CrossDocked benchmark.

Why only Vina Dock (not Vina Score / Vina Min):
  Vina Score/Min score the molecule's *as-generated* pose, which assumes the generator emits coordinates in
  the receptor frame (as TargetDiff does). Our de-novo generator emits centre-of-mass-removed coordinates
  (origin-centred), so the as-generated pose is not seated in the pocket. Vina Dock re-searches the box and is
  therefore frame-robust: we seat the ligand at the reference centroid as a starting point and let Vina dock
  it. (To add Score/Min later, the generator would need to emit pocket-frame coordinates.)

Box = TargetDiff protocol: centred on the reference (pocket) centroid, per-axis size = ligand bounding box
+ 5 Angstrom padding each side, exhaustiveness 8.

Toolchain: needs `obabel` on PATH (ligand/receptor -> pdbqt) and the `vina` python package. Receptor pdbqt is
prepared once per pocket and cached on disk (atomic rename, safe across worker processes).
"""
import os
import copy
import hashlib
import tempfile
import subprocess
import numpy as np
from rdkit import Chem


def _run(cmd):
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def mol_coords(mol):
    conf = mol.GetConformer()
    return np.array([list(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())], dtype=float)


def box_from_coords(coords, pad=5.0, floor=10.0):
    """TargetDiff box size: per-axis extent + 2*pad (pad each side), floored to avoid degenerate boxes."""
    extent = coords.max(axis=0) - coords.min(axis=0)
    return [float(max(e + 2.0 * pad, floor)) for e in extent]


def prep_receptor_pdbqt(receptor_pdb, cache_dir, obabel="obabel"):
    """Convert a receptor PDB to a rigid pdbqt (obabel -xr), cached per receptor. Atomic across processes.
    The cache name is a hash of the receptor path (short + collision-free); the temp file keeps a .pdbqt
    suffix and we pass -opdbqt so obabel does not misread the format from the temp extension."""
    os.makedirs(cache_dir, exist_ok=True)
    key = hashlib.md5(str(receptor_pdb).encode()).hexdigest()
    out = os.path.join(cache_dir, key + ".pdbqt")
    if os.path.exists(out) and os.path.getsize(out) > 0:
        return out
    tmp = os.path.join(cache_dir, f"{key}.{os.getpid()}.tmp.pdbqt")
    _run([obabel, str(receptor_pdb), "-O", tmp, "-opdbqt", "-xr"])
    os.replace(tmp, out)   # atomic: a concurrent worker either sees the final file or its own temp
    return out


def vina_dock_one(task):
    """Vina Dock a single ligand. task keys:
        mol (RDKit, seated at the box centre), receptor_pdb, center [3], box_size [3],
        receptor_cache_dir, exhaustiveness, n_poses, seed, obabel.
    Returns the best-pose Vina Dock energy (float, kcal/mol; negative = binding) or None on any failure."""
    from vina import Vina
    mol = task.get("mol")
    if mol is None:
        return None
    obabel = task.get("obabel", "obabel")
    try:
        rec_pdbqt = prep_receptor_pdbqt(task["receptor_pdb"], task["receptor_cache_dir"], obabel)
        with tempfile.TemporaryDirectory(prefix="vina_") as td:
            sdf = os.path.join(td, "lig.sdf")
            lig_pdbqt = os.path.join(td, "lig.pdbqt")
            w = Chem.SDWriter(sdf); w.write(mol); w.close()
            _run([obabel, sdf, "-O", lig_pdbqt, "-opdbqt"])
            v = Vina(sf_name="vina", cpu=1, seed=int(task.get("seed", 42)), verbosity=0)
            v.set_receptor(rec_pdbqt)
            v.set_ligand_from_file(lig_pdbqt)
            v.compute_vina_maps(center=task["center"], box_size=task["box_size"])
            v.dock(exhaustiveness=int(task.get("exhaustiveness", 8)), n_poses=int(task.get("n_poses", 10)))
            e = float(v.energies(n_poses=1)[0][0])
        return e if e < 0 else None
    except Exception:
        return None


def make_task(mol, receptor_pdb, center, box_size, receptor_cache_dir,
              exhaustiveness=8, n_poses=10, seed=42, obabel="obabel", seat=True):
    """Build a picklable docking task. If seat=True, translate the ligand so its centroid sits at `center`
    (the pocket), guaranteeing it starts inside the box; Vina Dock then re-searches the box."""
    m = mol
    if seat and mol is not None and mol.GetNumConformers() > 0:
        m = copy.deepcopy(mol)
        coords = mol_coords(m)
        shift = np.asarray(center, dtype=float) - coords.mean(axis=0)
        conf = m.GetConformer()
        for i in range(m.GetNumAtoms()):
            x, y, z = coords[i] + shift
            conf.SetAtomPosition(i, (float(x), float(y), float(z)))
    return {
        "mol": m,
        "receptor_pdb": str(receptor_pdb),
        "center": [float(c) for c in center],
        "box_size": [float(s) for s in box_size],
        "receptor_cache_dir": str(receptor_cache_dir),
        "exhaustiveness": int(exhaustiveness),
        "n_poses": int(n_poses),
        "seed": int(seed),
        "obabel": obabel,
    }


def vina_dock_batch(tasks, workers=8):
    """Dock a list of tasks across processes (Vina holds the GIL, so threads would serialize)."""
    from tqdm.contrib.concurrent import process_map
    if workers <= 1:
        return [vina_dock_one(t) for t in tasks]
    return process_map(vina_dock_one, tasks, max_workers=workers, chunksize=1, desc="Vina docking")
