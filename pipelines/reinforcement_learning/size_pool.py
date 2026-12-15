"""SizePool — de-novo ligand size sampler on a fixed protein pocket.

Samples target ligand heavy-atom counts N from the empirical heavy-atom distribution of
in-domain actives, cloning a fixed donor pocket template and resizing its ligand tensors to N
atoms before denoising from Gaussian noise at sigma_max.
"""
import glob
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from torch_geometric.loader import DataLoader as PyGDataLoader

from pipelines.reinforcement_learning.arm_pool import ArmPool
RDLogger.DisableLog("rdApp.*")

WS = str(Path(__file__).resolve().parents[2])   # repository root
DEFAULT_SIZE_CSV = f"{WS}/data/egfr_chembl/clean/train.csv"


# Expected nearest ligand-to-protein heavy-atom distance (A) for a ligand positioned in its receptor's frame
# (2.55-3.01 A across the 24 5CAV reference ligands); guards against coordinate-frame mismatches.
FRAME_MIN_DIST, FRAME_MAX_DIST = 1.0, 5.0


def assert_frames_agree(ligand_xyz, protein_xyz, what):
    """Raise unless the ligand sits in contact with the protein, i.e. both are read in one coordinate frame.

    The conditioning pocket (donor ligand) and the scoring pocket (the receptor the clash term reads) arrive
    through separate objects, so nothing else forces them to agree. If they do not, every clash reads 0 and
    the arm looks perfect.
    """
    lig, prot = np.asarray(ligand_xyz, dtype=float), np.asarray(protein_xyz, dtype=float)
    if len(lig) == 0 or len(prot) == 0:
        raise ValueError(f"{what}: cannot compare frames, {len(lig)} ligand atoms against {len(prot)} protein atoms")
    d = float(np.linalg.norm(lig[:, None, :] - prot[None, :, :], axis=2).min())
    if not FRAME_MIN_DIST <= d <= FRAME_MAX_DIST:
        raise ValueError(
            f"{what}: nearest ligand-to-protein heavy-atom distance is {d:.2f} A (expected "
            f"{FRAME_MIN_DIST}-{FRAME_MAX_DIST} A). The ligand and the receptor are not in the same frame, so "
            "every clash would read 0 and the arm would look perfect.")


class SizePool:
    """Sample N ~ active heavy-atom distribution; serve cloned complexes resized to N ligand atoms."""

    def __init__(self, protein_pdb, ligands_dir, size_csv=DEFAULT_SIZE_CSV,
                 n_min=18, n_max=50, jitter=1.0, seed=0, c_alpha_only=True):
        # donor = the largest pocket-placed arm (widest pocket coverage); reuse ArmPool's validated featurization
        # c_alpha_only must match the POLICY's pocket encoder (20-dim C-alpha vs 10-dim all-atom), not a default.
        pool = ArmPool(protein_pdb=protein_pdb, ligands_dir=ligands_dir, c_alpha_only=c_alpha_only)
        sizes = [int(t["ligand"].x.shape[0]) for t in pool.templates]
        di = int(np.argmax(sizes))
        self.donor = pool.templates[di]
        self.donor_id = pool.ids[di]
        self.Nd = sizes[di]
        self.jitter = jitter

        # empirical active heavy-atom distribution (clip to a sane de-novo range)
        df = pd.read_csv(size_csv)
        N = np.array([m.GetNumHeavyAtoms() for s in df["smiles"]
                      if (m := Chem.MolFromSmiles(s)) is not None])
        self.size_dist = N[(N >= n_min) & (N <= n_max)]
        if len(self.size_dist) == 0:
            raise ValueError(f"no actives with {n_min}<=N<={n_max} in {size_csv}")
        self.n_min, self.n_max = n_min, n_max
        self.rng = np.random.default_rng(seed)

    def __repr__(self):
        return (f"SizePool(donor={self.donor_id} Nd={self.Nd}, "
                f"N~actives[{self.n_min},{self.n_max}] median={int(np.median(self.size_dist))}, "
                f"n_actives={len(self.size_dist)})")

    def assert_in_frame_of(self, protein_xyz):
        """Check the donor ligand (the pocket this pool conditions on) against the receptor that scores it."""
        # tolist(), not numpy(): torch 2.7 here is built against numpy 2.x and this env pins numpy 1.x
        assert_frames_agree(self.donor["ligand"].pos.tolist(), protein_xyz, f"donor {self.donor_id}")

    def sample_sizes(self, k):
        """Draw k ligand sizes from the empirical active distribution."""
        return [int(x) for x in self.rng.choice(self.size_dist, size=k, replace=True)]

    def _resize_one(self, N):
        """Clone the donor complex and resize its LIGAND to N atoms (pocket/protein untouched)."""
        if N <= self.Nd:
            idx = self.rng.choice(self.Nd, size=N, replace=False)
            n_pad = 0
        else:                                   # N>Nd: keep all donor atoms + jitter-padded duplicates
            extra = self.rng.choice(self.Nd, size=N - self.Nd, replace=True)
            idx = np.concatenate([np.arange(self.Nd), extra])
            n_pad = N - self.Nd
        # as_tensor, not from_numpy: torch 2.7 (needed for the Blackwell GPU) is built against
        # numpy 2.x, so its zero-copy from_numpy bridge rejects this env's pinned numpy 1.x
        # arrays with "expected np.ndarray (got numpy.ndarray)". as_tensor copies and works.
        idx_t = torch.as_tensor(idx).long()

        g = self.donor.clone()
        lig = g["ligand"]
        x = lig.x[idx_t].clone()
        pos = lig.pos[idx_t].clone()
        if n_pad:                               # padded atoms sit near real donor atoms (irrelevant: noised next)
            pos[self.Nd:] = pos[self.Nd:] + torch.randn_like(pos[self.Nd:]) * self.jitter
        g["ligand"].x = x
        g["ligand"].pos = pos
        g["ligand"].scaffold_mask = lig.scaffold_mask[idx_t].clone()   # shape-only (condition_on_fg=False)
        g.identifier = f"N{int(N)}"             # per-size id -> per-size advantage baseline in the tracker
        return g

    def batch(self, sizes, device):
        """Return a single batched complex with one graph per requested size."""
        items = [self._resize_one(int(N)) for N in sizes]
        loader = PyGDataLoader(items, batch_size=len(items), shuffle=False, num_workers=0)
        return next(iter(loader)).to(device)
