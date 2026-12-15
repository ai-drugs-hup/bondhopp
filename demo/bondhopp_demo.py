"""Helpers behind demo/BondHopp_demo.ipynb: fetch a pocket, load a released generator, sample, inspect.

Everything that touches the model goes through the code the paper's evaluation uses:

* the generator is loaded with `build_consistency_student_from_checkpoint` (the loader `check_weights.py` checks),
* the pocket is featurised with `ProteinLigandSimpleFeaturization(c_alpha_only=False, cutoff=8.0, mode="residue")`
  (all-atom pocket encoder, the width the released weights were trained with),
* ligand sizes are served by `SizePool` (the donor complex is resized to N ligand atoms, then noised to sigma_max),
* the sampler is `ConsistencySamplingAndEditing_DiffHopp` on a decreasing Karras schedule.

`sample_with_trace` repeats that sampler's loop to keep the intermediate states. It consumes the random numbers in the
same order, so with the same seed it returns the same molecules; `check_trace_matches_sampler` runs both and compares.

The pocket is taken from a public PDB entry at run time. No PDBBind structure, pocket or index file is used or shipped.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO, REPO / "pipelines" / "consistency"):      # train_rlcm imports `pretrain_consistency` as a top-level module
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import torch                                                # noqa: E402
from rdkit import Chem, RDLogger                            # noqa: E402
from rdkit.Chem import QED, Crippen, RDConfig               # noqa: E402

RDLogger.DisableLog("rdApp.*")

# sigma_min / sigma_max / rho / sigma_data of every released generator (pipelines/reinforcement_learning/eval_rl_policies.py)
SAMPLER_CFG = SimpleNamespace(sigma_min=0.002, sigma_max=80.0, rho=7.0, sigma_data=0.5)
POCKET_CUTOFF = 8.0           # residues with any atom within 8 A of the donor ligand form the pocket (as in ArmPool)

# md5 of the released generator files (weights/<name>/provenance.json, "exported_md5")
GENERATORS = {
    "pretrain_pdbbind": "7a06130bd0cb6f70350b626775c412ed",
    "finetune_egfr5cav": "88ccd9579157a07e7a701f892e9cdc7d",
    "rl_phase1_round100": "0afb494669dee9a92eac1d9526067387",
    "rl_phase2_round100": "7f5bcca7b414c6c43145b97637f1cabf",
}

# HETATM residue names that are crystallisation additives, ions or solvent, never the ligand we want as the donor
_NOT_A_LIGAND = {"HOH", "WAT", "SO4", "PO4", "GOL", "EDO", "PEG", "PGE", "ACT", "DMS", "FMT", "CL", "NA", "K", "MG", "ZN",
                 "CA", "MN", "NI", "CO", "CD", "IOD", "BR", "TRS", "MPD", "BME", "DTT", "EPE", "MES", "NO3", "SCN", "ACE"}
_ELEMENT_COLOURS = {"C": "#3cb371", "N": "#3050f8", "O": "#ee1111", "S": "#e6c300", "F": "#90e050", "Cl": "#1ff01f",
                    "Br": "#a62929", "I": "#940094", "P": "#ff8000", "B": "#ffb5b5"}


# ---------------------------------------------------------------------------------------------------------------
# weights
# ---------------------------------------------------------------------------------------------------------------
def md5_of(path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def find_weight(root, name):
    """Path of `bondhopp_<name>.pt` anywhere below `root`, or None."""
    hits = sorted(Path(root).rglob(f"bondhopp_{name}.pt"))
    return hits[0] if hits else None


def get_weight(name, weights_dir="weights", local_dir=None):
    """Return the path of a released generator, checked against the md5 sum recorded at release.

    The weights are in the `weights/` folder of the repository. `local_dir` (if provided) is searched first.
    Raises `ValueError` if the md5 checksum does not match.
    """
    if name not in GENERATORS:
        raise KeyError(f"{name!r} is not a generator; choose one of {sorted(GENERATORS)}")
    path = None
    for root in (local_dir, weights_dir):
        if root and Path(root).exists() and find_weight(root, name):
            path = find_weight(root, name)
            break
    if path is None:
        raise FileNotFoundError(f"bondhopp_{name}.pt not found under {local_dir or weights_dir}. The weights are the weights/ folder "
                                "of the repository: restore it with `git checkout -- weights`, or give a folder that holds the "
                                "file as LOCAL_WEIGHTS_DIR (it is found anywhere below that folder).")
    got = md5_of(path)
    if got != GENERATORS[name]:
        raise ValueError(f"{path}: md5 {got} differs from the released {GENERATORS[name]}; restore it with `git checkout -- weights`")
    return path


def load_generator(path, horizon=100, device="cuda"):
    """Load a released generator and check that every tensor was loaded (250/250), not left at random initialisation."""
    from train_rlcm import build_consistency_student_from_checkpoint
    from utils.rl_training_utils import c_alpha_only_for_protein_features, policy_protein_features
    model = build_consistency_student_from_checkpoint(str(path), T=horizon)
    n_have = len(model.state_dict())
    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    raw = ckpt.get("state_dict", ckpt.get("model", ckpt))
    if len(raw) != n_have:
        raise RuntimeError(f"{path}: {len(raw)} tensors in the file but the model has {n_have}")
    c_alpha_only = c_alpha_only_for_protein_features(policy_protein_features(model))
    model = model.to(torch.device(device)).eval()
    return model, c_alpha_only


# ---------------------------------------------------------------------------------------------------------------
# pocket from a public PDB entry
# ---------------------------------------------------------------------------------------------------------------
@dataclass
class Pocket:
    pdb_id: str
    chain: str
    receptor_pdb: Path            # protein heavy atoms of one chain, first alternate location
    donor_sdf: Path               # the reference ligand (or pseudo-atoms around `center`) that defines the pocket
    donor_name: str
    center: np.ndarray            # centroid of the donor, in the PDB frame
    n_donor_atoms: int
    info: dict = field(default_factory=dict)


def fetch_pdb(pdb_id, out_dir):
    out = Path(out_dir) / f"{pdb_id.upper()}.pdb"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(f"https://files.rcsb.org/download/{pdb_id.upper()}.pdb",
                                     headers={"User-Agent": "bondhopp-demo"})
        with urllib.request.urlopen(req, timeout=60) as r:
            data = r.read()
        if not data.startswith((b"HEADER", b"REMARK", b"TITLE", b"CRYST1", b"ATOM", b"COMPND")):
            raise ValueError(f"RCSB returned something that is not a PDB file for {pdb_id}")
        out.write_bytes(data)
    return out


def _element(line):
    el = line[76:78].strip()
    return (el or line[12:16].strip().lstrip("0123456789")[:1]).capitalize()


def prepare_pocket(pdb_path, chain="A", ligand_resname=None, center=None, out_dir="pocket", pdb_id=None):
    """Write the chain's protein heavy atoms and the donor ligand that defines the pocket.

    `ligand_resname`: three-letter code of the bound ligand to centre the pocket on (default: the largest HETATM group of
    the chain that is not solvent, an ion or a common additive). `center=(x, y, z)` instead places 16 pseudo-atoms within
    3 A of that point, for a structure without a ligand. Only the first model and the first alternate location are used.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prot, het = [], {}
    for line in Path(pdb_path).read_text().splitlines():
        rec = line[:6].strip()
        if rec == "ENDMDL":
            break
        if rec not in ("ATOM", "HETATM") or line[21] != chain or line[16] not in (" ", "A", "1"):
            continue
        if rec == "ATOM":
            if _element(line) != "H":
                prot.append(line)
        elif line[17:20].strip() not in ("HOH", "WAT"):
            het.setdefault((line[17:20].strip(), line[22:27]), []).append(line)
    if not prot:
        raise ValueError(f"no protein atoms of chain {chain} in {pdb_path}")
    receptor = out_dir / "receptor.pdb"
    receptor.write_text("\n".join(prot) + "\nEND\n")

    donor_sdf = out_dir / "donor.sdf"
    if center is not None:
        c = np.asarray(center, dtype=float)
        pts = c + np.random.default_rng(0).normal(size=(16, 3)) * 1.5
        mol = Chem.RWMol()
        for _ in pts:
            mol.AddAtom(Chem.Atom(6))
        conf = Chem.Conformer(len(pts))
        for i, p in enumerate(pts):
            conf.SetAtomPosition(i, [float(v) for v in p])
        mol = mol.GetMol()
        mol.AddConformer(conf)
        name = "pseudo-atoms"
        centre = pts.mean(axis=0)
    else:
        groups = {k: v for k, v in het.items() if k[0] not in _NOT_A_LIGAND and (ligand_resname is None or k[0] == ligand_resname.upper())}
        groups = {k: v for k, v in groups.items() if len(v) >= 6}
        if not groups:
            raise ValueError(f"no ligand{' ' + ligand_resname if ligand_resname else ''} on chain {chain}; "
                             "give ligand_resname=... or center=(x, y, z)")
        key = max(groups, key=lambda k: len(groups[k]))
        block = "\n".join(groups[key]) + "\nEND\n"
        mol = Chem.MolFromPDBBlock(block, sanitize=False, removeHs=True, proximityBonding=True)
        if mol is None or mol.GetNumConformers() == 0:
            raise ValueError(f"could not read ligand {key[0]} from {pdb_path}")
        mol.UpdatePropertyCache(strict=False)
        name = f"{key[0]} {key[1].strip()}"
        centre = mol.GetConformer().GetPositions().mean(axis=0)
    writer = Chem.SDWriter(str(donor_sdf))
    writer.write(mol)
    writer.close()
    return Pocket(pdb_id=(pdb_id or Path(pdb_path).stem).upper(), chain=chain, receptor_pdb=receptor, donor_sdf=donor_sdf,
                  donor_name=name, center=centre, n_donor_atoms=mol.GetNumAtoms(),
                  info={"protein_atoms": len(prot), "ligands_found": sorted({k[0] for k in het})})


def make_pool(pocket, c_alpha_only, seed=0):
    """A `SizePool` whose donor is the pocket's reference ligand, featurised exactly as the paper's pocket is."""
    from diffusion_hopping.data.featurization import ProteinLigandSimpleFeaturization
    from diffusion_hopping.data.protein_ligand import Ligand, Protein, ProteinLigandComplex
    from pipelines.reinforcement_learning.size_pool import SizePool

    feat = ProteinLigandSimpleFeaturization(c_alpha_only=c_alpha_only, cutoff=POCKET_CUTOFF, mode="residue")
    donor = feat(ProteinLigandComplex(protein=Protein(str(pocket.receptor_pdb)), ligand=Ligand(str(pocket.donor_sdf)),
                                      identifier=pocket.pdb_id))
    pool = SizePool.__new__(SizePool)            # skip __init__: it wants the training CSV and a folder of arm SDFs
    pool.donor, pool.donor_id, pool.Nd, pool.jitter = donor, pocket.donor_name, int(donor["ligand"].x.shape[0]), 1.0
    pool.rng = np.random.default_rng(seed)
    pool.n_pocket_atoms = int(donor["protein"].x.shape[0])
    return pool


# ---------------------------------------------------------------------------------------------------------------
# sampling
# ---------------------------------------------------------------------------------------------------------------
def karras_sigmas(horizon, device="cpu"):
    """Decreasing Karras schedule with `horizon` levels, sigma_max first (as evaluate / eval_rl_policies build it)."""
    from pretrain_consistency import karras_schedule
    c = SAMPLER_CFG
    return list(reversed(karras_schedule(horizon, c.sigma_min, c.sigma_max, c.rho, torch.device(device))))


def library_sample(model, batch, sigmas, horizon):
    """The paper's sampler, unchanged (utils/eval_sampling.py): returns (molecules, final state, bond logits and pairs)."""
    from consistency.models_consistency import ConsistencySamplingAndEditing_DiffHopp
    c = SAMPLER_CFG
    sampler = ConsistencySamplingAndEditing_DiffHopp(sigma_min=c.sigma_min, sigma_max=c.sigma_max, rho=c.rho,
                                                     sigma_data=c.sigma_data, final_timesteps=horizon)
    batch["ligand"].x = batch["ligand"].x.float()
    batch["ligand"].pos = batch["ligand"].pos.float()
    model.eval()
    with torch.no_grad():
        states, bond_out = sampler(model, batch, sigmas, return_bonds=True)
    return model.molecule_builder(states[-1]), states[-1], bond_out


@dataclass
class Trace:
    """Per molecule: the states at every step, in the PDB frame. `z` is the noisy input, `clean` the network's estimate."""
    sigmas: list
    elements: list                 # per molecule, final element symbols (from the clean estimate at the last step)
    z_pos: list                    # [mol] -> array [steps+1, n, 3]  (step 0: pure noise at sigma_max)
    z_el: list                     # [mol] -> [steps+1][n] element argmax of the noisy atom features
    clean_pos: list                # [mol] -> array [steps+1, n, 3]
    clean_el: list
    bonds: list                    # [mol] -> [steps+1] -> list of (i, j, order) predicted by the bond head at that step
    final_bonds: list              # [mol] -> list of (i, j, order) read out at sigma_min (the paper's final read-out)
    final_state: object = None     # batched HeteroData of the last clean state, for `model.molecule_builder`
    bond_out: tuple = None


def _bond_list(logits, pairs, lo, hi):
    """(i, j, class) with i < j for the pairs of one molecule, atom indices local to it (class 1..4 = single..aromatic)."""
    cls = logits.argmax(-1).cpu().numpy()
    i, j = pairs[0].cpu().numpy(), pairs[1].cpu().numpy()
    keep = (cls > 0) & (i < j) & (i >= lo) & (i < hi) & (j >= lo) & (j < hi)
    return [(int(a - lo), int(b - lo), int(c)) for a, b, c in zip(i[keep], j[keep], cls[keep])]


def sample_with_trace(model, batch, sigmas):
    """The loop of `ConsistencySamplingAndEditing_DiffHopp.__call__`, keeping z_t, the clean estimate and the bonds per step.

    It must stay in step with that function: same operations, same order of random draws. `check_trace_matches_sampler`
    compares the two on one seed.
    """
    import diffusion_hopping.model.util as util
    from consistency.models_consistency import bonds_to_dense_onehot, model_forward_wrapper, pad_dims_like
    from diffusion_hopping.data.featurization.util import atom_names

    cm = model.consistency_model
    c = SAMPLER_CFG
    x_0 = batch
    x_0["ligand"].x = x_0["ligand"].x.float()
    x_0["ligand"].pos = x_0["ligand"].pos.float()
    device = x_0["ligand"].x.device
    model.eval()
    mask = cm.get_mask(x_0)
    n_graphs = x_0.num_graphs
    mean = util.scatter_mean(x_0["ligand"].pos[mask], x_0["ligand"].batch[mask], dim=0, dim_size=n_graphs)
    x_0 = cm.normalize(cm.centered_complex(x_0, mask))
    mol_of_atom = x_0["ligand"].batch[mask].cpu().numpy()
    bounds = [(int(np.searchsorted(mol_of_atom, g, "left")), int(np.searchsorted(mol_of_atom, g, "right"))) for g in range(n_graphs)]
    num_bc = getattr(cm.estimator, "num_bond_classes", 5)
    do_bond_fb = getattr(cm.estimator, "bond_input", False)

    def export(x):
        d = cm.uncentered_complex(cm.denormalize(x.detach()), mean=mean)
        return d["ligand"].x[mask].detach().cpu(), d["ligand"].pos[mask].detach().cpu()

    steps = {"z": [], "clean": [], "bonds": []}

    def record(x, bond_out, noisy):
        ex, ep = export(x)
        steps["z" if noisy else "clean"].append((ex.argmax(-1).numpy(), ep.numpy()))
        if not noisy:
            steps["bonds"].append(bond_out)

    with torch.no_grad():
        x = x_0.clone()
        x["protein"].x = x["protein"].x.to(dtype=torch.float)
        x["protein"].pos = x["protein"].pos.to(dtype=torch.float)
        n = x["ligand"].x[mask].shape[0]
        x["ligand"].x[mask] = torch.randn_like(x_0["ligand"].x[mask], device=device)
        x["ligand"].pos[mask] = util.centered_batch(torch.randn_like(x["ligand"].pos[mask], device=device),
                                                    x["ligand"].batch[mask], dim_size=x.num_graphs)
        record(x, None, noisy=True)

        def fwd(sig):
            sx, sp, bo = model_forward_wrapper(model, x, mask, sig.unsqueeze(-1), c.sigma_data, c.sigma_min, return_bonds=True)
            return sx, sp, bo, (bonds_to_dense_onehot(bo, n, num_bc) if do_bond_fb else None)

        sigma = torch.full((n,), sigmas[0], dtype=torch.float, device=device)
        x["ligand"].x[mask], x["ligand"].pos[mask], bo, bond_dense = fwd(sigma)
        record(x, bo, noisy=False)

        for sig in sigmas[:-1]:
            sigma = torch.full((n,), sig, dtype=torch.float, device=device)
            x_eps = torch.randn_like(x["ligand"].x[mask])
            pos_eps = util.centered_batch(torch.randn_like(x["ligand"].pos[mask]), x["ligand"].batch[mask], dim_size=x.num_graphs)
            amp = pad_dims_like((sigma ** 2 - c.sigma_min ** 2) ** 0.5, x["ligand"].x[mask].to(dtype=torch.float))
            x["ligand"].x[mask] = x["ligand"].x[mask].to(dtype=torch.float) + amp * x_eps
            amp = pad_dims_like((sigma ** 2 - c.sigma_min ** 2) ** 0.5, x["ligand"].pos[mask].to(dtype=torch.float))
            x["ligand"].pos[mask] = x["ligand"].pos[mask].to(dtype=torch.float) + amp * pos_eps
            record(x, None, noisy=True)
            if do_bond_fb and bond_dense is not None:
                x["ligand"].bond_e_input = bond_dense
            x["ligand"].x[mask], x["ligand"].pos[mask], bo, bond_dense = fwd(sigma)
            x["ligand"].pos[mask] = util.centered_batch(x["ligand"].pos[mask], x["ligand"].batch[mask], dim_size=x.num_graphs)
            record(x, bo, noisy=False)

        final_state = cm.uncentered_complex(cm.denormalize(x.detach()), mean=mean)
        final_sigma = torch.full((n,), float(sigmas[-1]), dtype=torch.float, device=device)
        _, _, bond_final = model_forward_wrapper(model, x, mask, final_sigma.unsqueeze(-1), c.sigma_data, c.sigma_min,
                                                 return_bonds=True)

    def per_mol(entries, g, which):
        lo, hi = bounds[g]
        return np.stack([e[which][lo:hi] for e in entries])

    z_pos = [per_mol(steps["z"], g, 1) for g in range(n_graphs)]
    clean_pos = [per_mol(steps["clean"], g, 1) for g in range(n_graphs)]
    z_el = [[[atom_names[k] for k in row] for row in per_mol(steps["z"], g, 0)] for g in range(n_graphs)]
    clean_el = [[[atom_names[k] for k in row] for row in per_mol(steps["clean"], g, 0)] for g in range(n_graphs)]
    bonds = [[_bond_list(bo[0], bo[1], *bounds[g]) for bo in steps["bonds"]] for g in range(n_graphs)]
    final_bonds = [_bond_list(bond_final[0], bond_final[1], *bounds[g]) for g in range(n_graphs)]
    return Trace(sigmas=[float(s) for s in sigmas], elements=[ce[-1] for ce in clean_el], z_pos=z_pos, z_el=z_el,
                 clean_pos=clean_pos, clean_el=clean_el, bonds=bonds, final_bonds=final_bonds, final_state=final_state,
                 bond_out=bond_final)


def check_trace_matches_sampler(model, pool, sizes, sigmas, horizon, seed=0, device="cuda"):
    """Run the library sampler and `sample_with_trace` on the same seed; return the largest coordinate difference (A)."""
    def fresh():
        pool.rng = np.random.default_rng(seed + 1)
        return pool.batch(sizes, torch.device(device))

    torch.manual_seed(seed)
    _, final_a, _ = library_sample(model, fresh(), sigmas, horizon)
    torch.manual_seed(seed)
    trace = sample_with_trace(model, fresh(), sigmas)
    a = final_a["ligand"].pos.cpu().numpy()
    mask = model.consistency_model.get_mask(final_a).cpu().numpy()
    b = np.concatenate([p[-1] for p in trace.clean_pos])
    return float(np.abs(a[mask] - b).max())


# ---------------------------------------------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------------------------------------------
def _sa_scorer():
    sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
    import sascorer
    return sascorer


def connected_from_bonds(n_atoms, bonds):
    """True if the bonds the network predicted join all atoms into one piece."""
    if n_atoms == 0:
        return False
    parent = list(range(n_atoms))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i, j, _ in bonds:
        parent[find(i)] = find(j)
    return len({find(a) for a in range(n_atoms)}) == 1


def summarise(mols, trace, pocket_xyz=None):
    """One row per generated molecule. `mols` come from `model.molecule_builder` (OpenBabel bond perception, as in the paper)."""
    import pandas as pd
    sa = _sa_scorer()
    rows = []
    for k, mol in enumerate(mols):
        n = len(trace.elements[k])
        row = {"mol": k + 1, "atoms": n, "valid": mol is not None, "smiles": "", "single_fragment": False,
               "bonds_connected": connected_from_bonds(n, trace.final_bonds[k]), "QED": np.nan, "SA": np.nan, "logP": np.nan,
               "min_dist_to_protein_A": np.nan}
        if mol is not None:
            frags = Chem.GetMolFrags(mol)
            row.update(smiles=Chem.MolToSmiles(mol), single_fragment=len(frags) == 1, QED=float(QED.qed(mol)),
                       SA=float(sa.calculateScore(mol)), logP=float(Crippen.MolLogP(mol)))
        if pocket_xyz is not None:
            d = np.linalg.norm(trace.clean_pos[k][-1][:, None, :] - pocket_xyz[None, :, :], axis=2)
            row["min_dist_to_protein_A"] = float(d.min())
        rows.append(row)
    return pd.DataFrame(rows)


def compare_table(tables):
    """Models side by side: `tables` maps a model name to the `summarise` table of its molecules for the same pocket and sizes.

    Rates are over all generated molecules. QED and SA are means over the valid ones (RDKit SA runs from 1 easy to 10 hard,
    and the paper reports (10 - SA) / 9, which is 0 to 1 with higher easier).
    """
    import pandas as pd
    out = {}
    for name, tb in tables.items():
        ok = tb[tb.valid]
        out[name] = {
            "molecules": len(tb),
            "valid, %": 100 * tb.valid.mean(),
            "single fragment, %": 100 * tb.single_fragment.mean(),
            "bond head connects all atoms, %": 100 * tb.bonds_connected.mean(),
            "QED, mean of valid": ok.QED.mean(),
            "SA score, mean of valid": ok.SA.mean(),
            "normalised SA, mean of valid": ((10 - ok.SA) / 9).mean(),
            "closest protein atom (A), mean": tb.min_dist_to_protein_A.mean(),
        }
    return pd.DataFrame(out)


def protein_coordinates(pocket):
    """Heavy-atom coordinates of the prepared chain, shape [n, 3]."""
    lines = [l for l in Path(pocket.receptor_pdb).read_text().splitlines() if l.startswith("ATOM")]
    return np.array([[float(l[30:38]), float(l[38:46]), float(l[46:54])] for l in lines])


def grid_image(mols, legends, per_row=3, size=(320, 240)):
    """RDKit 2D depiction of the built molecules (the 3D conformer is dropped so the drawing is a clean 2D layout)."""
    from rdkit.Chem import Draw
    flat = []
    for m in mols:
        m2 = Chem.Mol(m)
        m2.RemoveAllConformers()
        flat.append(m2)
    return Draw.MolsToGridImage(flat, molsPerRow=per_row, subImgSize=size, legends=list(legends))


# ---------------------------------------------------------------------------------------------------------------
# viewer (self-contained HTML + 3Dmol.js, no widget framework)
# ---------------------------------------------------------------------------------------------------------------
def _pocket_pdb_text(pocket, ligand_xyz, radius=8.0):
    """ATOM lines of the residues with any atom within `radius` A of any of the given ligand atoms."""
    atoms = [l for l in Path(pocket.receptor_pdb).read_text().splitlines() if l.startswith("ATOM")]
    xyz = np.array([[float(l[30:38]), float(l[38:46]), float(l[46:54])] for l in atoms])
    d = np.linalg.norm(xyz[:, None, :] - np.asarray(ligand_xyz)[None, :, :], axis=2).min(axis=1)
    keep = {(l[21], l[22:27]) for l, near in zip(atoms, d < radius) if near}
    return "\n".join(l for l in atoms if (l[21], l[22:27]) in keep) + "\nEND\n"


def _round(a):
    return np.round(np.asarray(a, dtype=float), 3).tolist()


def viewer_payload(pocket, trace, mols, rows, which, hinge=("A", 793, "Met793 (hinge)"), with_trajectory=True):
    """JSON for the viewer: pocket residues, and for each chosen molecule its final state and (optionally) its trajectory."""
    poses = np.concatenate([trace.clean_pos[k][-1] for k in which])
    payload = {"pdb": _pocket_pdb_text(pocket, poses), "hinge": {"chain": hinge[0], "resi": int(hinge[1]), "label": hinge[2]} if hinge else None,
               "colours": _ELEMENT_COLOURS, "sigmas": trace.sigmas, "mols": []}
    for k in which:
        mol = mols[k]
        ob = None
        if mol is not None and mol.GetNumAtoms() == len(trace.elements[k]):
            ob = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx(), 4 if b.GetIsAromatic() else int(b.GetBondTypeAsDouble())) for b in mol.GetBonds()]
        item = {"label": f"molecule {k + 1}" + (f"  {rows.loc[k, 'smiles']}" if rows.loc[k, "smiles"] else "  (OpenBabel could not build it)"),
                "elements": trace.elements[k], "pos": _round(trace.clean_pos[k][-1]), "bonds_pred": trace.final_bonds[k],
                "bonds_obabel": ob}
        if with_trajectory:
            item.update(z_pos=_round(trace.z_pos[k]), z_el=trace.z_el[k], clean_pos=_round(trace.clean_pos[k]),
                        clean_el=trace.clean_el[k], bonds_steps=trace.bonds[k])
        payload["mols"].append(item)
    return payload


def compare_payload(pocket, runs, k=6, hinge=("A", 793, "Met793 (hinge)")):
    """One viewer for several models: the first `k` molecules of each. `runs` maps a model name to (mols, trace, table)."""
    poses = np.concatenate([tr.clean_pos[i][-1] for _, tr, _ in runs.values() for i in range(min(k, len(tr.elements)))])
    payload = None
    for name, (mols, tr, tb) in runs.items():
        part = viewer_payload(pocket, tr, mols, tb, list(range(min(k, len(mols)))), hinge=hinge, with_trajectory=False)
        for item in part["mols"]:
            item["label"] = f"{name}: {item['label']}"
        if payload is None:
            payload = part
        else:
            payload["mols"].extend(part["mols"])
    payload["pdb"] = _pocket_pdb_text(pocket, poses)
    return payload


_VIEWER_TEMPLATE = r"""
<div id="__ID__" style="font-family:sans-serif;font-size:13px">
 <div style="margin-bottom:4px">
  molecule <select id="__ID__mol"></select>
  <label style="margin-left:10px"><input type="checkbox" id="__ID__surf" __SURF__> pocket surface</label>
  <span id="__ID__bondsel" style="margin-left:10px">bonds
   <select id="__ID__bonds"><option value="pred">predicted by the network</option><option value="obabel">OpenBabel (paper's molecules)</option></select></span>
 </div>
 <div id="__ID__traj" style="margin-bottom:4px;display:__TRAJ__">
  <button id="__ID__play">&#9654; play</button>
  step <input type="range" id="__ID__step" min="0" max="0" value="0" style="width:300px;vertical-align:middle">
  <span id="__ID__info"></span><br>
  show <label><input type="radio" name="__ID__what" value="clean" checked> clean estimate f(z_t, sigma_t)</label>
  <label><input type="radio" name="__ID__what" value="z"> noisy state z_t</label>
 </div>
 <div id="__ID__view" style="width:100%;height:540px;position:relative;border:1px solid #ccc"></div>
 <div style="color:#555;margin-top:2px">drag to rotate, scroll to zoom. Grey: protein, yellow: the highlighted hinge residue. Bond colour: single grey, double orange, triple red, aromatic purple.</div>
</div>
<script>
(function(){
const P = __PAYLOAD__;
const ID = "__ID__";
const $ = (s) => document.getElementById(ID + s);
function boot(){
  const viewer = $3Dmol.createViewer($("view"), {backgroundColor: "white"});
  viewer.addModel(P.pdb, "pdb");
  viewer.setStyle({}, {cartoon: {color: "#bbbbbb", opacity: 0.6}, stick: {radius: 0.08, colorscheme: "greyCarbon"}});
  if (P.hinge) viewer.setStyle({chain: P.hinge.chain, resi: P.hinge.resi}, {stick: {radius: 0.25, color: "#e6c300"}, cartoon: {color: "#e6c300"}});
  if (P.hinge) viewer.addLabel(P.hinge.label, {position: null, backgroundOpacity: 0.0, fontColor: "#a08000", fontSize: 12,
                  alignment: "bottomCenter"}, {chain: P.hinge.chain, resi: P.hinge.resi, atom: "CA"});
  let surface = null;
  function setSurface(on){
    if (surface !== null) { viewer.removeSurface(surface); surface = null; }
    if (on) { const r = viewer.addSurface($3Dmol.SurfaceType.VDW, {opacity: 0.35, color: "#9aa7b8"}, {model: 0}, {model: 0}); 
      Promise.resolve(r).then(s => { surface = s; viewer.render(); }).catch(e => { console.warn("surface failed:", e); }); }
    viewer.render();
  }
  const sel = $("mol");
  P.mols.forEach((m, i) => { const o = document.createElement("option"); o.value = i; o.text = m.label; sel.add(o); });
  const hasTraj = P.mols[0].clean_pos !== undefined;
  let play = null, fresh = true, zoomModel = null;
  function cur(){ return P.mols[+sel.value]; }
  function bondsFor(m, step){
    const kind = $("bonds").value;
    // OpenBabel bonds exist only for the final molecule, so every earlier step shows the network's bonds
    if (hasTraj && $("traj").style.display !== "none" && step < m.clean_pos.length - 1) {
      return (m.bonds_steps[step]) || [];
    }
    return kind === "obabel" && m.bonds_obabel ? m.bonds_obabel : m.bonds_pred;
  }
  const bondCol = {1: "#888888", 2: "#ff9900", 3: "#dd0000", 4: "#9b59b6"};
  function sub(a, b){ return [a[0]-b[0], a[1]-b[1], a[2]-b[2]]; }
  function draw(){
    const m = cur(); const step = hasTraj ? +$("step").value : 0;
    const showZ = hasTraj && document.querySelector('input[name="' + ID + 'what"]:checked').value === "z";
    let pos = m.pos, el = m.elements, bonds = null;
    if (hasTraj){
      const last = m.clean_pos.length - 1;
      pos = (showZ ? m.z_pos : m.clean_pos)[step]; el = (showZ ? m.z_el : m.clean_el)[step];
      bonds = showZ ? [] : bondsFor(m, step);
      if (!showZ && step === last) { pos = m.pos; bonds = $("bonds").value === "obabel" && m.bonds_obabel ? m.bonds_obabel : m.bonds_pred; }
      const sig = step === 0 ? P.sigmas[0] : P.sigmas[Math.min(step - 1, P.sigmas.length - 2)];
      $("info").textContent = " " + step + " / " + last + (step === last ? "  (final, bonds read out at sigma_min)" : "  sigma = " + sig.toPrecision(3) +
        ($("bonds").value === "obabel" && !showZ ? "  (network bonds: OpenBabel bonds exist only for the final molecule)" : ""));
    } else { bonds = bondsFor(m, 0); }
    viewer.removeAllShapes();
    pos.forEach((p, i) => viewer.addSphere({center: {x: p[0], y: p[1], z: p[2]}, radius: 0.36, color: P.colours[el[i]] || "#999999"}));
    bonds.forEach(b => {
      const s = pos[b[0]], e = pos[b[1]];
      if (!s || !e) return;
      const d = sub(e, s), L = Math.hypot(d[0], d[1], d[2]) || 1;
      const ref = Math.abs(d[0]) < 0.8 * L ? [1, 0, 0] : [0, 1, 0];
      let n = [d[1]*ref[2]-d[2]*ref[1], d[2]*ref[0]-d[0]*ref[2], d[0]*ref[1]-d[1]*ref[0]];
      const nl = Math.hypot(n[0], n[1], n[2]) || 1; n = n.map(v => v / nl);
      const k = b[2] === 3 ? 3 : (b[2] === 2 ? 2 : 1);
      for (let t = 0; t < k; t++){
        const off = (t - (k - 1) / 2) * 0.16;
        viewer.addCylinder({start: {x: s[0]+n[0]*off, y: s[1]+n[1]*off, z: s[2]+n[2]*off},
                            end: {x: e[0]+n[0]*off, y: e[1]+n[1]*off, z: e[2]+n[2]*off}, radius: 0.07, color: bondCol[b[2]] || "#888888", fromCap: 1, toCap: 1});
      }
    });
    if (fresh){
      // an invisible model holding the final pose lets 3Dmol frame the ligand, which is drawn as shapes
      if (zoomModel) viewer.removeModel(zoomModel);
      const xyz = m.pos.length + "\n\n" + m.pos.map((p, i) => "C " + p.join(" ")).join("\n");
      zoomModel = viewer.addModel(xyz, "xyz"); zoomModel.setStyle({}, {});
      viewer.zoomTo({model: zoomModel.getID()}); viewer.zoom(0.5); fresh = false;
    }
    viewer.render();
  }
  function reset(){
    fresh = true;
    if (hasTraj){ const last = cur().clean_pos.length - 1; $("step").max = last; $("step").value = last; }
    draw();
  }
  sel.onchange = reset;
  $("bonds").onchange = draw;
  $("surf").onchange = () => setSurface($("surf").checked);
  if (hasTraj){
    document.querySelectorAll('input[name="' + ID + 'what"]').forEach(r => r.onchange = draw);
    $("step").oninput = draw;
    $("play").onclick = function(){
      if (play){ clearInterval(play); play = null; this.innerHTML = "&#9654; play"; return; }
      const last = cur().clean_pos.length - 1;
      if (+$("step").value >= last) $("step").value = 0;
      this.innerHTML = "&#10074;&#10074; pause";
      play = setInterval(() => {
        const s = +$("step").value + 1;
        if (s > last){ clearInterval(play); play = null; $("play").innerHTML = "&#9654; play"; return; }
        $("step").value = s; draw();
      }, 120);
    };
  }
  setSurface($("surf").checked);
  reset();
}
function load(){
  if (window.$3Dmol) { boot(); return; }
  const s = document.createElement("script");
  s.src = "https://cdn.jsdelivr.net/npm/3dmol@2.4.2/build/3Dmol-min.js";
  s.onload = boot; document.head.appendChild(s);
}
load();
})();
</script>
"""


def viewer_html(payload, trajectory=False, surface=True, uid="bh"):
    """HTML for IPython.display.HTML: one pocket, a molecule selector and, if `trajectory`, a step slider."""
    html = (_VIEWER_TEMPLATE.replace("__ID__", uid).replace("__PAYLOAD__", json.dumps(payload))
            .replace("__SURF__", "checked" if surface else "").replace("__TRAJ__", "block" if trajectory else "none"))
    return html
