"""RL reward R(s) for EGFR potency optimization.

R(s) = beta * clip(w(s) / pot_gate_w, 0, 1) * pIC50_hat(s)   in-domain potency (gated AD trust weight)
     + gamma * clip(s_pot(s) / pull_gate_s, 0, 1)            domain pull toward potent actives
     + min(QED(s) / qed_thr, 1) + clip((10 - SA(s)) / (10 - sa_thr), 0, 1) + C(s)
     - delta * clash(s)                                      ligand-protein vdW-overlap penalty
"""
import os
import sys
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import QED, Crippen, RDConfig

RDLogger.DisableLog("rdApp.*")
sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
import sascorer  # noqa: E402

from pipelines.consistency.evaluate_consistency_target import RewardModelScorer
from pipelines.reinforcement_learning.applicability_domain import ApplicabilityDomain

WS = str(Path(__file__).resolve().parents[2])
REWARD_CKPT = f"{WS}/weights/pic50_regressor/bondhopp_pic50_regressor.pt"
VDW = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80, "F": 1.47, "Cl": 1.75, "Br": 1.85, "I": 1.98, "H": 1.20, "B": 1.92}
INVALID_FLOOR = -2.0


def logp_gate(logp, logp_max, span=2.0):
    """Return 1 up to logp_max, falling linearly to 0 at logp_max + span."""
    return float(np.clip((logp_max + span - logp) / span, 0.0, 1.0))


_PT = Chem.GetPeriodicTable()
BOND_LO, BOND_HI = 0.8, 1.25


def bond_stats(mol, lo=BOND_LO, hi=BOND_HI):
    """3D bond-length geometry statistics for heavy atoms.

    Returns (median, bad, close): median ratio of bond length to covalent-radius sum,
    fraction of bonds outside [lo, hi], and count of non-bonded heavy-atom pairs < 2.2 A.
    Returns (nan, 1.0, 0) if the molecule has no heavy-atom bonds.
    """
    conf = mol.GetConformer()
    heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
    pos = {i: np.array(conf.GetAtomPosition(i)) for i in heavy}
    rc = {i: _PT.GetRcovalent(mol.GetAtomWithIdx(i).GetAtomicNum()) for i in heavy}
    ratios = []
    bonded = set()
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if i in pos and j in pos:
            ratios.append(float(np.linalg.norm(pos[i] - pos[j])) / (rc[i] + rc[j]))
            bonded.add((min(i, j), max(i, j)))
    if not ratios:
        return float("nan"), 1.0, 0
    r = np.array(ratios)
    xyz = np.array([pos[i] for i in heavy])
    d = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1)
    close = sum(
        1
        for a in range(len(heavy))
        for c in range(a + 1, len(heavy))
        if d[a, c] < 2.2 and (min(heavy[a], heavy[c]), max(heavy[a], heavy[c])) not in bonded
    )
    return float(np.median(r)), float(((r < lo) | (r > hi)).mean()), int(close)


def protein_atoms(pdb):
    """Heavy-atom coordinates and vdW radii from a protein PDB file."""
    xyz, rad = [], []
    for line in open(pdb):
        if line.startswith(("ATOM", "HETATM")):
            el = line[76:78].strip() or line[12:16].strip()[0]
            if el == "H":
                continue
            try:
                xyz.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
                rad.append(VDW.get(el, 1.7))
            except ValueError:
                continue
    return np.array(xyz), np.array(rad)


class RewardFunction:
    def __init__(
        self,
        protein_pdb,
        reward_ckpt=REWARD_CKPT,
        ad=None,
        beta=3.0,
        gamma=2.0,
        delta=0.2,
        clash_tol=0.5,
        qed_thr=0.35,
        sa_thr=4.0,
        pull_gate_s=0.25,
        pot_gate_w=0.1,
        conn_min=0.9,
        logp_max=None,
        logp_span=2.0,
        bond_bad_max=None,
        device=None,
    ):
        self.beta, self.gamma, self.delta, self.clash_tol = beta, gamma, delta, clash_tol
        self.qed_thr, self.sa_thr = qed_thr, sa_thr
        self.pull_gate_s = pull_gate_s
        self.pot_gate_w = pot_gate_w
        self.conn_min = conn_min
        self.logp_max, self.logp_span = logp_max, logp_span
        self.bond_bad_max = bond_bad_max
        self.ad = ad or ApplicabilityDomain()
        self.scorer = RewardModelScorer(reward_ckpt, device=device)
        self.pxyz, self.prad = protein_atoms(protein_pdb)

    def clash(self, mol):
        conf = mol.GetConformer()
        heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
        lxyz = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in heavy])
        lrad = np.array([VDW.get(mol.GetAtomWithIdx(i).GetSymbol(), 1.7) for i in heavy])
        d = np.linalg.norm(lxyz[:, None, :] - self.pxyz[None, :, :], axis=2)
        return int((d < (lrad[:, None] + self.prad[None, :] - self.clash_tol)).sum())

    def pic50(self, mol):
        v = self.scorer.inspect_molecule(mol).get("predicted_pIC50")
        return float(v) if v is not None else 0.0

    def __call__(self, mols, with_clash=True):
        """Return a list of per-molecule reward dictionaries."""
        out = []
        pic50s = self.scorer.predict_pic50_batch(mols)
        for i, mol in enumerate(mols):
            if mol is None:
                out.append({"valid": False, "reward": INVALID_FLOOR})
                continue
            try:
                qed = QED.qed(mol)
                sa = sascorer.calculateScore(mol)
                logp = float(Crippen.MolLogP(mol))
                conn = max(len(f) for f in Chem.GetMolFrags(mol)) / mol.GetNumAtoms()
                if self.conn_min > 0.0 and conn < self.conn_min:
                    out.append({"valid": False, "reward": INVALID_FLOOR})
                    continue
                bond_ratio, bond_bad, bond_close = bond_stats(mol)
                if self.bond_bad_max is not None and bond_bad > self.bond_bad_max:
                    out.append({"valid": False, "reward": INVALID_FLOOR, "bond_rejected": True})
                    continue
                s, w, s_pot = self.ad.score_full(mol)
                pic50 = pic50s[i] if pic50s[i] is not None else 0.0
                clash = self.clash(mol) if with_clash else 0
            except Exception:
                out.append({"valid": False, "reward": INVALID_FLOOR})
                continue
            if not all(np.isfinite(v) for v in (qed, sa, conn, s, w, pic50, logp)):
                out.append({"valid": False, "reward": INVALID_FLOOR})
                continue
            w_gate = float(np.clip(w / self.pot_gate_w, 0.0, 1.0))
            pot = self.beta * w_gate * pic50
            pull = self.gamma * float(np.clip(s_pot / self.pull_gate_s, 0.0, 1.0))
            qed_r = min(qed / self.qed_thr, 1.0)
            sa_r = float(np.clip((10 - sa) / (10 - self.sa_thr), 0.0, 1.0))
            guard = qed_r + sa_r + conn
            if self.logp_max is not None:
                guard += logp_gate(logp, self.logp_max, self.logp_span)
            clash_pen = self.delta * clash
            R = pot + pull + guard - clash_pen
            out.append({
                "valid": True,
                "qed": round(qed, 3),
                "sa": round(sa, 2),
                "conn": round(conn, 3),
                "ad_score": round(s, 3),
                "ad_w": round(w, 3),
                "ad_spot": round(s_pot, 3),
                "pic50": round(pic50, 2),
                "clash": clash,
                "logp": round(logp, 2),
                "bond_ratio": round(bond_ratio if np.isfinite(bond_ratio) else 0.0, 3),
                "bond_bad": round(bond_bad, 3),
                "bond_close": bond_close,
                "pot": round(pot, 3),
                "pull": round(pull, 3),
                "guard": round(guard, 3),
                "clash_pen": round(clash_pen, 3),
                "reward": round(R, 3),
            })
        return out
