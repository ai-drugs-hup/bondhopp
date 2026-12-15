"""ArmPool — the fixed set of reference-ligand "arms", each featurized against the LOCKED EGFR pocket
(5CAV in the released runs; the pocket comes from the config).

The earlier trainer put a multi-armed bandit over WHICH reference ligand seeds the rollout.
Each arm = (protein
+ one reference ligand) featurized ONCE into the model's HeteroData complex graph (10-dim ligand atom
one-hot, 20-dim c_alpha residue one-hot — matches the exp21/finetune featurization). `batch(indices)`
returns a cloned, batched complex ready for the consistency rollout (clone so the in-place noising of a
rollout never mutates the cached template).

Reuses the generation pipeline's featurization primitives so the RL rollout sees EXACTLY what
evaluate_consistency_target.py fed the model when we generated and evaluated.
"""
import os
import glob
import csv

from torch_geometric.loader import DataLoader as PyGDataLoader

from diffusion_hopping.data.featurization import ProteinLigandSimpleFeaturization
from diffusion_hopping.data.protein_ligand import Protein, Ligand, ProteinLigandComplex


def require_pocket_inputs(protein_pdb, arms_dir, where):
    """Require explicit `protein_pdb` and `arms_dir` inputs so pocket coordinates cannot mismatch silently."""
    missing = [k for k, v in (("protein_pdb", protein_pdb), ("arms_dir", arms_dir)) if not v]
    if missing:
        raise ValueError(f"{where}: no {' and no '.join(missing)} given. There is no default pocket; "
                         "set it in the config YAML or on the command line.")


class ArmPool:
    """Featurize each reference-ligand arm against a fixed pocket; serve cloned batches for rollouts."""

    def __init__(self, protein_pdb, ligands_dir, c_alpha_only=True, cutoff=8.0):
        if not os.path.isfile(protein_pdb):
            raise FileNotFoundError(f"pocket PDB not found: {protein_pdb}")
        sdfs = sorted(glob.glob(os.path.join(ligands_dir, "*.sdf")))
        if not sdfs:
            raise FileNotFoundError(f"no arm SDFs in {ligands_dir}")

        featurizer = ProteinLigandSimpleFeaturization(c_alpha_only=c_alpha_only, cutoff=cutoff, mode="residue")
        protein = Protein(protein_pdb)

        self.ids, self.templates, self.skipped = [], [], []
        for sdf in sdfs:
            stem = os.path.splitext(os.path.basename(sdf))[0]
            try:
                cx = ProteinLigandComplex(protein=protein, ligand=Ligand(sdf), identifier=stem)
                self.templates.append(featurizer(cx))
                self.ids.append(stem)
            except Exception as exc:  # noqa: BLE001 — a bad SDF must not kill the whole pool
                self.skipped.append((stem, str(exc)))

        if not self.templates:
            raise RuntimeError(f"no arm could be featurized against {protein_pdb} (skipped {len(self.skipped)})")

        self.meta = self._load_manifest(os.path.join(ligands_dir, "manifest.csv"))

    @staticmethod
    def _load_manifest(path):
        """Per-arm metadata (pIC50, vina, n_heavy, ...) keyed by id — usable as a bandit prior. {} if absent."""
        if not os.path.isfile(path):
            return {}
        out = {}
        with open(path) as f:
            for row in csv.DictReader(f):
                out[row["id"]] = row
        return out

    def __len__(self):
        return len(self.templates)

    def metadata(self, arm_index):
        return self.meta.get(self.ids[arm_index], {})

    def pic50_prior(self):
        """List of arm pIC50s (float), aligned with arm index — an optimistic bandit init if wanted."""
        return [float(self.meta.get(i, {}).get("pIC50", 0.0)) for i in self.ids]

    def batch(self, arm_indices, device):
        """Clone the chosen arm templates and return a single batched complex on `device`.

        Clone is essential: the rollout noises ligand positions in place, so reusing a cached template
        across rounds would corrupt the seed. One graph per index (indices may repeat -> same arm twice).
        """
        items = [self.templates[i].clone() for i in arm_indices]
        loader = PyGDataLoader(items, batch_size=len(items), shuffle=False, num_workers=0)
        return next(iter(loader)).to(device)
