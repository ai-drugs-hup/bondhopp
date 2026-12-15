"""Unit tests for optional RL reward and advantage flags: clash frame, logP gate, gate-aware advantage, and bond-length gate.

Each flag is off by default and preserves the baseline behaviour when unset:
* clash frame (`crystal` vs `legacy`): `crystal` restores the pre-centring centroid before clash scoring.
* logP gate (`logp_max`): saturating logP penalty in the guard when enabled.
* advantage (`gate` vs `size_std`): `gate` normalises rewards per atom count inside the AD gate with fixed penalties outside.
* bond gate (`bond_bad_max`): floors molecules whose share of out-of-band bond lengths exceeds the threshold while always logging geometry stats.
"""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from rdkit import Chem
from rdkit.Chem import AllChem

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "pipelines" / "consistency"))     # rl_training_utils does `from pretrain_consistency import *`
from pipelines.reinforcement_learning.reward import RewardFunction, bond_stats, logp_gate
from utils.rl_training_utils import (PerIDStatTracker, gate_aware_advantages, gate_signal_report,
                                     shift_mols_to_frame)


def _mol(smiles="CCO", seed=1):
    m = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(m, randomSeed=seed) == 0
    return Chem.RemoveHs(m)


def _xyz(mol, j=0):
    p = mol.GetConformer().GetAtomPosition(j)
    return (p.x, p.y, p.z)


# --- clash frame ----------------------------------------------------------------------------------

def test_shift_moves_each_molecule_by_its_own_offset_and_leaves_the_input_alone():
    a, b = _mol("CCO", 1), _mol("CCN", 2)
    a0, b0 = _xyz(a), _xyz(b)
    out = shift_mols_to_frame([a, b], [[10.0, 0.0, 0.0], [0.0, -5.0, 2.0]])
    assert _xyz(out[0]) == pytest.approx((a0[0] + 10.0, a0[1], a0[2]), abs=1e-4)
    assert _xyz(out[1]) == pytest.approx((b0[0], b0[1] - 5.0, b0[2] + 2.0), abs=1e-4)
    assert _xyz(a) == a0 and _xyz(b) == b0                       # copies, not in-place


def test_shift_passes_failed_molecules_through_as_none():
    out = shift_mols_to_frame([None, _mol()], [[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]])
    assert out[0] is None and out[1] is not None


# --- logP gate ------------------------------------------------------------------------------------

@pytest.mark.parametrize("logp,expected", [(2.0, 1.0), (5.0, 1.0), (6.0, 0.5), (7.0, 0.0), (9.0, 0.0)])
def test_logp_gate_is_flat_below_the_limit_then_falls_linearly(logp, expected):
    assert logp_gate(logp, logp_max=5.0, span=2.0) == pytest.approx(expected)


# --- reward integration (no GVP model, no AD cache: both stubbed) ---------------------------------

class _Scorer:
    def predict_pic50_batch(self, mols):
        return [7.0 if m is not None else None for m in mols]


class _AD:
    def score_full(self, mol):
        return 0.3, 0.9, 0.3                                     # s, w, s_pot: in-domain


def _reward(**kw):
    rf = RewardFunction.__new__(RewardFunction)
    rf.beta, rf.gamma, rf.delta, rf.clash_tol = 1.0, 2.0, 0.2, 0.5
    rf.qed_thr, rf.sa_thr = 0.35, 4.0
    rf.pull_gate_s, rf.pot_gate_w, rf.conn_min = 0.25, 0.10, 0.0
    rf.logp_max, rf.logp_span = kw.get("logp_max"), 2.0
    rf.bond_bad_max = kw.get("bond_bad_max")
    rf.ad, rf.scorer = _AD(), _Scorer()
    rf.pxyz, rf.prad = np.array([[50.0, 0.0, 0.0]]), np.array([1.7])
    return rf


def test_logp_is_always_reported_and_a_greasy_molecule_earns_no_gate_bonus():
    greasy, small = _mol("C" * 24), _mol("CCO")                  # logP well above 7 / well below 5
    off_g, on_g = _reward()([greasy], with_clash=False)[0], _reward(logp_max=5.0)([greasy], with_clash=False)[0]
    assert off_g["logp"] > 7.0 and on_g["logp"] == off_g["logp"]           # reported with the gate on or off
    assert on_g["guard"] == pytest.approx(off_g["guard"])                  # gate fully closed: +0
    on_s = _reward(logp_max=5.0)([small], with_clash=False)[0]
    off_s = _reward()([small], with_clash=False)[0]
    assert on_s["guard"] == pytest.approx(off_s["guard"] + 1.0)            # gate fully open: +1
    # the RELATIVE signal the policy sees: the greasy molecule now trails by a full unit
    assert (on_s["reward"] - on_g["reward"]) == pytest.approx((off_s["reward"] - off_g["reward"]) + 1.0)


def test_a_molecule_under_the_logp_limit_is_scored_exactly_as_before():
    small = _mol("CCO")
    assert _reward(logp_max=5.0)([small], with_clash=False)[0]["reward"] == \
        pytest.approx(_reward()([small], with_clash=False)[0]["reward"] + 1.0)   # +1: the gate is fully open


def test_the_clash_term_fires_once_the_molecule_is_in_the_protein_frame():
    rf = _reward()
    rf.pxyz, rf.prad = np.array([[200.0, 0.0, 0.0]]), np.array([1.7])            # protein far from the origin
    mol = _mol("CCO")
    near_origin = rf([mol], with_clash=True)[0]
    moved = shift_mols_to_frame([mol], [[200.0 - _xyz(mol)[0], -_xyz(mol)[1], -_xyz(mol)[2]]])[0]
    in_frame = rf([moved], with_clash=True)[0]
    assert near_origin["clash"] == 0 and near_origin["clash_pen"] == 0.0
    assert in_frame["clash"] >= 1 and in_frame["clash_pen"] > 0.0


# --- the existing tracker, pinned so the numpy-free rewrite below cannot change the baseline ------

def test_tracker_z_scores_match_hand_arithmetic():
    # one size, four rewards, min_count 4: mean 2.5, std sqrt(1.25) = 1.118034 (+1e-6 in the code)
    adv = PerIDStatTracker(buffer_size=32, min_count=4).update(torch.full((4,), 30), torch.tensor([1.0, 2.0, 3.0, 4.0]))
    assert adv.dtype == np.float32
    assert adv.tolist() == pytest.approx([-1.341640, -0.447213, 0.447213, 1.341640], abs=1e-4)


def test_tracker_keeps_sizes_apart():
    ids = torch.tensor([10, 10, 10, 10, 20, 20, 20, 20])
    adv = PerIDStatTracker(32, 4).update(ids, torch.tensor([1.0, 2.0, 3.0, 4.0, 101.0, 102.0, 103.0, 104.0]))
    assert adv[:4].tolist() == pytest.approx(adv[4:].tolist(), abs=1e-4)      # same z-scores despite +100 offset


# --- gate-aware advantage -------------------------------------------------------------------------

def _batch(n_gate=12, seed=0):
    """rewards for a trimodal batch of one size: n_gate in-gate (~20 +- 1), 6 out-of-domain (~3), 4 invalid (-2)."""
    rng = np.random.default_rng(seed)
    rewards = np.concatenate([20 + rng.normal(0, 1.0, n_gate), 3 + rng.normal(0, 0.3, 6), np.full(4, -2.0)])
    valid = np.array([True] * (n_gate + 6) + [False] * 4)
    in_gate = np.array([True] * n_gate + [False] * 10)
    sizes = torch.full((len(rewards),), 30)
    return torch.tensor(rewards, dtype=torch.float32), valid, in_gate, sizes


def test_in_gate_advantages_recover_the_potency_spread_the_baseline_shrinks():
    rewards, valid, in_gate, sizes = _batch()
    base = PerIDStatTracker(buffer_size=32, min_count=4).update(sizes, rewards)
    gated = gate_aware_advantages(PerIDStatTracker(32, 4), sizes, rewards, valid, in_gate)
    assert np.std(base[in_gate]) < 0.5                            # baseline: the modes' gap swamps the std
    assert np.std(gated[in_gate]) > 0.9                           # gated: a proper z-score inside the gate


def test_out_of_domain_and_invalid_get_their_own_ordered_penalties():
    rewards, valid, in_gate, sizes = _batch()
    adv = gate_aware_advantages(PerIDStatTracker(32, 4), sizes, rewards, valid, in_gate, adv_ood=1.0, adv_invalid=2.0)
    ood, invalid = adv[valid & ~in_gate], adv[~valid]
    assert np.allclose(ood, ood[0]) and np.allclose(invalid, invalid[0])
    assert invalid[0] < ood[0] < np.mean(adv[in_gate])            # invalid worst, then out-of-domain


def test_the_batch_advantage_is_centred():
    rewards, valid, in_gate, sizes = _batch()
    assert gate_aware_advantages(PerIDStatTracker(32, 4), sizes, rewards, valid, in_gate).mean() == pytest.approx(0.0, abs=1e-5)


@pytest.mark.parametrize("valid_v,gate_v", [(False, False), (True, False)])
def test_a_round_with_nothing_in_the_gate_gives_no_signal(valid_v, gate_v):
    n = 16
    rewards = torch.full((n,), -2.0 if not valid_v else 3.0)
    adv = gate_aware_advantages(PerIDStatTracker(32, 4), torch.full((n,), 30), rewards,
                                np.full(n, valid_v), np.full(n, gate_v))
    assert np.all(adv == 0.0)                                     # constant penalty, centred away: skip_pg fires


def test_sizes_are_normalised_separately_inside_the_gate():
    rng = np.random.default_rng(3)
    rewards = torch.tensor(np.concatenate([15 + rng.normal(0, 1, 20), 25 + rng.normal(0, 1, 20)]), dtype=torch.float32)
    sizes = torch.tensor([20] * 20 + [40] * 20)
    valid = in_gate = np.ones(40, dtype=bool)
    adv = gate_aware_advantages(PerIDStatTracker(32, 4), sizes, rewards, valid, in_gate)
    assert abs(adv[:20].mean()) < 0.3 and abs(adv[20:].mean()) < 0.3   # size offset removed, as in the baseline


# --- gate signal report ---------------------------------------------------------------------------
# The counts that say whether a gateadv round could learn anything. Out-of-domain molecules all receive
# the SAME constant, so the in-gate channel is the only one carrying potency: an empty gate is a flat
# plateau (test_a_round_with_nothing_in_the_gate_gives_no_signal, above), and a size with fewer than
# min_count in-gate molecules falls back to that round's in-gate mean/std rather than a per-size one.
# Logged per round so a dead arm is visible in round 0 instead of after 36 h.

def test_the_report_counts_valid_and_in_gate_molecules():
    valid = np.array([True, True, True, False])
    in_gate = np.array([True, False, True, False])
    n, n_valid, n_gate, _ = gate_signal_report(torch.tensor([30, 30, 31, 31]), valid, in_gate, min_count=4)
    assert (n, n_valid, n_gate) == (4, 3, 2)


def test_a_molecule_cannot_be_in_the_gate_without_being_valid():
    """gate_aware_advantages ANDs in_gate with valid; the report must agree or it would overcount."""
    n, n_valid, n_gate, _ = gate_signal_report(
        torch.tensor([30, 30]), np.array([True, False]), np.array([True, True]), min_count=4)
    assert (n, n_valid, n_gate) == (2, 1, 1)


@pytest.mark.parametrize("min_count,expected", [(2, 1), (3, 1), (4, 0)])
def test_it_counts_only_the_sizes_that_reach_min_count_in_the_gate(min_count, expected):
    """Size 30 has 3 in-gate molecules, size 31 has 1. Only size 30 can get a real per-size z-score.

    min_count=3 is the case that matters: PerIDStatTracker switches to its per-size statistics at
    `len(buffer) >= min_count`, so a size holding EXACTLY min_count molecules counts. An off-by-one
    here would under-report the signal and argue for a warm start that is not needed.
    """
    sizes = torch.tensor([30, 30, 30, 31])
    valid = in_gate = np.ones(4, dtype=bool)
    assert gate_signal_report(sizes, valid, in_gate, min_count=min_count)[3] == expected


def test_an_empty_gate_reports_no_signal_at_all():
    """The round-0 hazard: ad_w measured 0.007-0.038 against a gate of 0.10 on the 5CAV screen."""
    valid, in_gate = np.ones(8, dtype=bool), np.zeros(8, dtype=bool)
    assert gate_signal_report(torch.tensor([30] * 8), valid, in_gate, min_count=4) == (8, 8, 0, 0)


# --- bond-length gate -------------------------------------------------------------------------------------------

def _scaled(mol, factor):
    """The same molecule with every coordinate scaled about the origin: bond lengths x factor, graph untouched."""
    out = Chem.Mol(mol)
    conf = out.GetConformer()
    for j in range(out.GetNumAtoms()):
        x, y, z = _xyz(out, j)
        conf.SetAtomPosition(j, (x * factor, y * factor, z * factor))
    return out


def test_a_relaxed_molecule_sits_at_about_the_covalent_sum_and_a_squeezed_one_does_not():
    mol = _mol("c1ccccc1CC(=O)N")
    ratio, bad, close = bond_stats(mol)
    assert 0.85 < ratio < 1.15 and bad == 0.0 and close == 0
    ratio_s, bad_s, close_s = bond_stats(_scaled(mol, 0.7))
    assert ratio_s == pytest.approx(ratio * 0.7, rel=1e-6)
    assert bad_s == 1.0 and close_s > 0                 # every bond under 0.8x, and non-bonded pairs now touch


def test_bond_statistics_do_not_depend_on_where_the_molecule_sits():
    mol = _mol("CCOC(=O)c1ccccc1")
    moved = shift_mols_to_frame([mol], [(30.0, -12.0, 7.5)])[0]
    assert bond_stats(moved) == pytest.approx(bond_stats(mol))


def test_the_bond_statistics_are_reported_with_the_gate_off_and_change_nothing():
    mol = _mol("CCOC(=O)c1ccccc1")
    off = _reward()([_scaled(mol, 0.7)], with_clash=False)[0]
    assert off["valid"] and off["bond_ratio"] < 0.8 and off["bond_bad"] == 1.0 and off["bond_close"] > 0
    ref = _reward()([mol], with_clash=False)[0]
    assert ref["bond_bad"] == 0.0 and ref["bond_ratio"] > 0.85
    assert off["reward"] == pytest.approx(ref["reward"])        # the gate is OFF: geometry earns and costs nothing


def test_the_gate_floors_a_squeezed_molecule_and_leaves_a_relaxed_one_alone():
    mol = _mol("CCOC(=O)c1ccccc1")
    rf = _reward(bond_bad_max=0.10)
    squeezed, fine = rf([_scaled(mol, 0.7), mol], with_clash=False)
    assert squeezed == {"valid": False, "reward": -2.0, "bond_rejected": True}
    assert fine["valid"] and fine["reward"] == pytest.approx(_reward()([mol], with_clash=False)[0]["reward"])


def test_a_gate_of_zero_rejects_any_molecule_with_a_bond_outside_the_band():
    mol = _scaled(_mol("CCOC(=O)c1ccccc1"), 0.9)                 # ratios ~0.9-1.0 of a relaxed geometry: some bonds near the edge
    stretched = _scaled(mol, 1.6)
    assert _reward(bond_bad_max=0.0)([stretched], with_clash=False)[0].get("bond_rejected") is True


def test_the_trainer_counts_gate_rejections_over_all_scored_molecules_not_only_the_valid_ones():
    from pipelines.reinforcement_learning import rl_denovo_train as T
    scored = [{"valid": False, "reward": -2.0, "bond_rejected": True}, {"valid": False, "reward": -2.0},
              {"valid": True, "reward": 5.0, "bond_ratio": 0.95, "bond_bad": 0.0, "bond_close": 0, **{k: 0.0 for k in T.COMPONENT_KEYS if not k.startswith("bond")}}]
    vf, means = T.component_means(scored)
    assert vf == pytest.approx(1 / 3) and means["bond_rej"] == pytest.approx(1 / 3) and means["bond_ratio"] == pytest.approx(0.95)
