"""Applicability domain (AD) for the EGFR pIC50 reward model (soft-floor saturating gate).

s(q) = mean ECFP4 Tanimoto similarity to the k nearest scaffold-deduplicated training molecules (991 scaffolds).
w(q) = confidence weight: 0 below t_lo (0.20), linearly ramps to 1 at t_hi (0.25), and saturates at 1 above t_hi.
"""
import pickle
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
RDLogger.DisableLog("rdApp.*")

WS = str(Path(__file__).resolve().parents[2])   # repository root
DEFAULT_CACHE = f"{WS}/data/applicability_domain/train_ecfp4_scaffold_dedup_pic50.pkl"
T_LO, T_HI = 0.20, 0.25   # applicability-domain gate onset and saturation thresholds


class ApplicabilityDomain:
    """Cached ECFP4 kNN applicability domain with a soft-floor saturating gate."""

    def __init__(self, cache=DEFAULT_CACHE, k=5, t_lo=T_LO, t_hi=T_HI, radius=2, nbits=2048,
                 pull_potency_quantile=0.75):
        blob = pickle.load(open(cache, "rb"))
        self.fps = [DataStructs.CreateFromBitString(s) for s in blob["fps"]]
        self.k, self.t_lo, self.t_hi, self.radius, self.nbits = k, t_lo, t_hi, radius, nbits
        # Potent sub-reference (pIC50 >= quantile) used for the potency-weighted domain pull.
        self.pic50 = blob.get("pic50")
        self.pull_potency_quantile = pull_potency_quantile
        if self.pic50 is not None and any(p is not None for p in self.pic50):
            pic = np.array([p if p is not None else -np.inf for p in self.pic50], dtype=float)
            thr = float(np.quantile(pic[np.isfinite(pic)], pull_potency_quantile))
            self.potent_fps = [fp for fp, p in zip(self.fps, pic) if p >= thr]
            self.potent_thr = thr
        else:
            self.potent_fps, self.potent_thr = self.fps, None   # no pIC50 -> s_pot degenerates to s

    def _topk_mean(self, fp, ref):
        sims = DataStructs.BulkTanimotoSimilarity(fp, ref)
        return float(np.mean(sorted(sims, reverse=True)[: self.k]))

    def score(self, mol):
        """Return (s, w): s = mean Tanimoto to the k nearest train mols; w = clipped confidence weight.
        Back-compat 2-tuple; use score_full for the potency-weighted similarity s_pot."""
        s, w, _ = self.score_full(mol)
        return s, w

    def score_full(self, mol):
        """Return (s, w, s_pot): s/w on the FULL reference (density trust); s_pot = mean Tanimoto to the k
        nearest POTENT actives (direction toward potent chemotypes). s_pot == s when no pIC50 in the cache."""
        try:
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, self.radius, nBits=self.nbits)
        except Exception:
            return 0.0, 0.0, 0.0
        s = self._topk_mean(fp, self.fps)
        w = float(np.clip((s - self.t_lo) / (self.t_hi - self.t_lo), 0.0, 1.0))
        s_pot = s if self.potent_fps is self.fps else self._topk_mean(fp, self.potent_fps)
        return s, w, s_pot
