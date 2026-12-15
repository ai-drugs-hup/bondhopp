from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import torch
from rdkit import Chem
from torch_geometric.data import Data


TURBOHOPP_ATOM_TYPES = ["C", "N", "O", "S", "B", "Br", "Cl", "P", "I", "F"]
ATOM_SYMBOL_TO_INDEX = {symbol: idx for idx, symbol in enumerate(TURBOHOPP_ATOM_TYPES)}
N_LIG_TYPES = len(TURBOHOPP_ATOM_TYPES)   # pocket-aware: protein atoms use z = element + N_LIG_TYPES (-> num_atom_types=20)


def load_pocket(pdb_path):
    """Load receptor heavy atoms -> (pos[N,3], z[N]) with z = element_index + N_LIG_TYPES (protein-offset). Skips atoms
    whose element is outside the ligand vocab (rare metals etc.)."""
    xyz, z = [], []
    for line in open(pdb_path):
        if not line.startswith(("ATOM", "HETATM")):
            continue
        el = (line[76:78].strip() or line[12:16].strip()[0]).capitalize()
        if el == "H" or el not in ATOM_SYMBOL_TO_INDEX:
            continue
        try:
            xyz.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
            z.append(ATOM_SYMBOL_TO_INDEX[el] + N_LIG_TYPES)
        except ValueError:
            continue
    return torch.tensor(xyz, dtype=torch.float32), torch.tensor(z, dtype=torch.long)


def _to_graph_pocket(mol, target, sample_id, prot_xyz, prot_z, r_include=8.0, r_edge=5.0):
    """Pocket-aware graph: ligand atoms (z 0-9) + receptor pocket atoms within r_include of the ligand (z 10-19),
    a radius graph at r_edge over the joint set (captures ligand-protein interactions), is_ligand mask for the
    readout. ecfp kept (graph-level) for collation but ignored by the pose/pocket model (use_ecfp=False)."""
    base = _to_graph(mol, target, sample_id)   # reuse ligand z/pos/ecfp validation
    if base is None:
        return None
    lig_pos, lig_z = base.pos, base.z
    d = torch.cdist(lig_pos, prot_xyz)                       # [n_lig, n_prot]
    near = (d.min(0).values < r_include)                     # pocket atoms near the ligand
    p_pos, p_z = prot_xyz[near], prot_z[near]
    pos = torch.cat([lig_pos, p_pos], 0)
    z = torch.cat([lig_z, p_z], 0)
    n_lig = lig_pos.shape[0]
    is_lig = torch.zeros(pos.shape[0], dtype=torch.bool); is_lig[:n_lig] = True
    dd = torch.cdist(pos, pos)                               # radius graph over the joint set (covalent + contacts)
    dd.fill_diagonal_(float("inf"))
    src, dst = torch.nonzero(dd < r_edge, as_tuple=True)
    if src.numel() == 0:
        return None
    return Data(z=z, pos=pos, edge_index=torch.stack([src, dst]), y=base.y, ecfp=base.ecfp,
                is_ligand=is_lig, sample_id=str(sample_id))


@dataclass
class DatasetSummary:
    total_rows: int
    valid_graphs: int
    missing_files: int
    parse_failures: int
    missing_conformers: int
    used_sdf: int
    used_mol2: int


def _read_sdf(path: Path) -> Optional[Chem.Mol]:
    if not path.exists():
        return None
    supplier = Chem.SDMolSupplier(str(path), removeHs=True, sanitize=True)
    if len(supplier) == 0 or supplier[0] is None:
        supplier = Chem.SDMolSupplier(str(path), removeHs=True, sanitize=False)
        if len(supplier) == 0 or supplier[0] is None:
            return None
        mol = supplier[0]
        mol.UpdatePropertyCache(strict=False)
        try:
            Chem.SanitizeMol(mol, sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES)
        except ValueError:
            pass
        return mol
    return supplier[0]


def _read_mol2(path: Path) -> Optional[Chem.Mol]:
    if not path.exists():
        return None
    try:
        mol = Chem.MolFromMol2File(str(path), removeHs=True, sanitize=True)
    except Exception:
        return None
    return mol if mol is not None else None


def _to_graph(mol: Chem.Mol, target: float, sample_id: str) -> Optional[Data]:
    # Align with TurboHopp ligand featurization by dropping explicit hydrogens.
    try:
        mol = Chem.RemoveHs(mol, sanitize=False)
    except Exception:
        pass
    if mol is None:
        return None
    if mol.GetNumConformers() == 0:
        return None
    if mol.GetNumAtoms() < 2:
        return None

    # ECFP4 Fingerprint
    from rdkit.Chem import rdFingerprintGenerator
    try:
        Chem.GetSymmSSSR(mol) # Initialize RingInfo to prevent segfaults
        mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        fpt = mfpgen.GetFingerprint(mol)
        ecfp = [float(b) for b in fpt]
    except Exception:
        ecfp = [0.0] * 2048

    conf = mol.GetConformer()
    z = []
    pos = []
    edge_index = [[], []]

    for atom in mol.GetAtoms():
        atom_symbol = atom.GetSymbol()
        atom_type_idx = ATOM_SYMBOL_TO_INDEX.get(atom_symbol)
        if atom_type_idx is None:
            return None
        z.append(atom_type_idx)
        p = conf.GetAtomPosition(atom.GetIdx())
        pos.append([float(p.x), float(p.y), float(p.z)])

    for bond in mol.GetBonds():
        src = bond.GetBeginAtomIdx()
        dst = bond.GetEndAtomIdx()
        edge_index[0].extend([src, dst])
        edge_index[1].extend([dst, src])

    if len(edge_index[0]) == 0:
        return None

    graph = Data(
        z=torch.tensor(z, dtype=torch.long),
        pos=torch.tensor(pos, dtype=torch.float32),
        edge_index=torch.tensor(edge_index, dtype=torch.long),
        y=torch.tensor([float(target)], dtype=torch.float32),
        ecfp=torch.tensor([ecfp], dtype=torch.float32), # Add batch dim locally for collation
    )
    graph.sample_id = str(sample_id)
    return graph


def build_graph_dataset(
    labels_csv: str,
    sdf_dir: str,
    mol2_dir: str,
    id_col: str = "id",
    target_col: str = "pIC50",
    protein_pdb: Optional[str] = None,
    r_include: float = 8.0,
    r_edge: float = 5.0,
) -> Tuple[List[Data], Dict[str, int]]:
    # protein_pdb set -> pocket-aware graphs (ligand + receptor pocket atoms + interaction edges); else ligand-only.
    pocket = load_pocket(protein_pdb) if protein_pdb else None
    df = pd.read_csv(labels_csv)
    missing_cols = [col for col in (id_col, target_col) if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns in labels csv: {missing_cols}")

    sdf_root = Path(sdf_dir)
    mol2_root = Path(mol2_dir)

    graphs: List[Data] = []
    summary = DatasetSummary(
        total_rows=len(df),
        valid_graphs=0,
        missing_files=0,
        parse_failures=0,
        missing_conformers=0,
        used_sdf=0,
        used_mol2=0,
    )

    for _, row in df.iterrows():
        raw_id = str(row[id_col]).strip()
        sample_id = raw_id.removesuffix(".sdf").removesuffix(".mol2")
        target = float(row[target_col])

        sdf_path = sdf_root / f"{sample_id}.sdf"
        if not sdf_path.exists():
            sdf_path = sdf_root / f"{sample_id}" / "ligand.sdf"
        if not sdf_path.exists() and sample_id.isdigit():
            sdf_path = sdf_root / f"CHEMBL{sample_id}" / "ligand.sdf"

        mol = _read_sdf(sdf_path)
        source = "sdf"

        if mol is None:
            # SDF missing/parse-failed -> fall back to mol2 (recovers bond-order/valence cases SDF chokes on).
            # MUST be the SAME pose: mirror the SDF layouts under mol2_dir. Keep mol2_dir == sdf_dir's pose source
            # (do NOT point it at a raw-conformer mol2 dir, or you'd mix conformer geometry into docked poses).
            mol2_path = mol2_root / f"{sample_id}.mol2"
            if not mol2_path.exists():
                mol2_path = mol2_root / f"{sample_id}" / "ligand.mol2"
            if not mol2_path.exists() and sample_id.isdigit():
                mol2_path = mol2_root / f"CHEMBL{sample_id}" / "ligand.mol2"
            mol = _read_mol2(mol2_path)
            source = "mol2"

        if mol is None:
            summary.missing_files += 1
            continue

        if mol.GetNumConformers() == 0:
            summary.missing_conformers += 1
            continue

        graph = _to_graph_pocket(mol, target, sample_id, pocket[0], pocket[1], r_include, r_edge) \
            if pocket is not None else _to_graph(mol, target, sample_id)
        if graph is None:
            summary.parse_failures += 1
            continue
            
        # No RF leakage allowed
        graph.rf_oof_pred = torch.tensor([0.0], dtype=torch.float32)

        graphs.append(graph)
        summary.valid_graphs += 1
        if source == "sdf":
            summary.used_sdf += 1
        else:
            summary.used_mol2 += 1

    return graphs, summary.__dict__
