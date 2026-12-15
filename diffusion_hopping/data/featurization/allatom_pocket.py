"""All-atom pocket heavy-atom coordinates and Bondi van der Waals radii.

Extracts all heavy atoms within the pocket crop using the featuriser's own `chain_selection_transform`
so the cropped region matches the pocket representation exactly. Coordinates are stored in the raw PDB
frame (`center_complex=False`); any downstream loss operating in the centred/normalised training frame
must apply the same per-graph ligand-centroid translation and `pos_norm` scaling.
"""

from __future__ import annotations

import torch

__all__ = ["VDW_RADII", "VDW_FALLBACK", "all_atom_pocket_positions",
           "contains_the_c_alpha_positions"]

#: Bondi van der Waals radii in angstrom, keyed by atomic number. The clash floor is expressed as
#: `scale * (r_i + r_j)` (element-aware van der Waals overlap criterion). Fallback is carbon.
VDW_RADII = {
    1: 1.20, 5: 1.92, 6: 1.70, 7: 1.55, 8: 1.52, 9: 1.47, 11: 2.27, 12: 1.73,
    15: 1.80, 16: 1.80, 17: 1.75, 19: 2.75, 20: 2.31, 25: 1.97, 26: 1.96,
    30: 1.39, 34: 1.90, 35: 1.85, 53: 1.98,
}
VDW_FALLBACK = 1.70


def vdw_radius_table(max_z: int = 100) -> torch.Tensor:
    """A lookup tensor so a radius per atom is an index, not a Python dict comprehension."""
    table = torch.full((max_z + 1,), VDW_FALLBACK, dtype=torch.float32)
    for z, r in VDW_RADII.items():
        if z <= max_z:
            table[z] = r
    return table


def all_atom_pocket_positions(featurizer, protein_pandas_pdb, ligand_positions):
    """Heavy-atom coordinates and atomic numbers of the same pocket crop the model was given.

    Mirrors the `c_alpha_only=False` branch of `ProteinLigandSimpleFeaturization.__call__`
    (`pl_simple.py:70-81`) for POSITIONS ONLY. `get_protein_atom_types` is deliberately not called:
    its atom-name one-hot is a different feature space and this store is never a model input.
    Elements come back as plain atomic numbers instead, because the clash term needs a van der Waals
    radius per atom and an int column is far cheaper than a one-hot we would only argmax.

    Args:
        featurizer: the SAME `ProteinLigandSimpleFeaturization` the dataset was built with, so the
            crop cutoff and mode match.
        protein_pandas_pdb: `PandasPdb` for the receptor, i.e. `Protein(path).pandas_pdb()`.
        ligand_positions: the ligand coordinates in the RAW frame — the crop is defined relative to
            them, so passing centred coordinates silently produces a different pocket.

    Returns:
        (pos [P, 3] float32 in the raw PDB frame,
         z [P] int16 atomic numbers,
         res [P] int8 index into `residue_names`, or -1 for anything that is not one of the 20
             standard amino acids -- the all-atom crop keeps cofactors, ions and modified residues
             that the C-alpha branch filters out, and those have no residue one-hot,
         backbone [P] bool, true for N / CA / C / O),
        hydrogens removed.

    The last two exist because every published model that reaches crystal parity carries more than
    element identity: MolPilot and MolCRAFT condition on element + amino acid + is_backbone, FLOWR
    on atom names + residue names + charges. Residue identity is what lets a model infer side-chain
    SHAPE from a backbone atom -- with element alone, a gamma carbon and a beta carbon are the same
    token.
    """
    from rdkit.Chem import GetPeriodicTable

    protein = featurizer.chain_selection_transform(protein_pandas_pdb, ligand_positions)
    protein_df = protein.get("hydrogen", invert=True)
    pos = featurizer.get_protein_positions(protein_df)

    table = GetPeriodicTable()
    numbers = []
    for symbol in protein_df["element_symbol"].values:
        text = str(symbol).strip().capitalize()
        try:
            numbers.append(table.GetAtomicNumber(text))
        except Exception:
            # An unparseable element symbol becomes carbon rather than crashing the build. It only
            # shifts that atom's radius to the fallback, which is what an unknown element gets
            # anyway, and a single bad column in a deposited PDB must not cost the whole pocket.
            numbers.append(6)

    from diffusion_hopping.data.featurization.util import residue_names
    res_lookup = {name: i for i, name in enumerate(residue_names)}
    from biopandas.pdb.engines import amino3to1dict

    res_idx = []
    for three in protein_df["residue_name"].values:
        one = amino3to1dict.get(str(three).strip().upper())
        res_idx.append(res_lookup.get(one, -1) if one is not None else -1)

    # PDB backbone atom names. Anything else -- side chain, cofactor, ion -- is not backbone.
    BACKBONE = {"N", "CA", "C", "O"}
    is_backbone = [str(a).strip().upper() in BACKBONE for a in protein_df["atom_name"].values]

    return (pos,
            torch.tensor(numbers, dtype=torch.int16),
            torch.tensor(res_idx, dtype=torch.int8),
            torch.tensor(is_backbone, dtype=torch.bool))


def contains_the_c_alpha_positions(all_atom: torch.Tensor, c_alpha: torch.Tensor,
                                   tolerance: float = 1e-3) -> tuple[bool, float]:
    """Every stored C-alpha must reappear in the all-atom set, at distance ~0.

    This is the self-check that the two stores describe one pocket in one frame. It is cheap, and it
    is the only thing standing between a silent crop mismatch and a loss term that penalises the
    model against the wrong protein. Returns (ok, worst distance in angstrom).
    """
    if all_atom.numel() == 0 or c_alpha.numel() == 0:
        return False, float("inf")
    d = torch.cdist(c_alpha.to(torch.float64), all_atom.to(torch.float64))
    worst = float(d.min(dim=1).values.max())
    return worst <= tolerance, worst
