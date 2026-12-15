"""Optional RL flags must be off by default and must reach the code they control.

With none of the optional flags set, the trainer resolves to the legacy clash frame, the per-size advantage,
and no logP gate. Each flag, when set from YAML or the command line, must update the corresponding option.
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
sys.path.insert(0, str(_ROOT / "pipelines" / "consistency"))
from pipelines.reinforcement_learning import rl_denovo_train as T
from utils.rl_training_utils import PerIDStatTracker


# The trainer has no default pocket (arm_pool.require_pocket_inputs), so every parse names one.
_POCKET = "protein_pdb: /x/receptor.pdb\narms_dir: /x/arms\n"


def _args(monkeypatch, tmp_path, yaml_text="seed: 0\n", cli=()):
    cfg = tmp_path / "c.yaml"
    cfg.write_text(_POCKET + yaml_text)
    monkeypatch.setattr(sys, "argv", ["rl_denovo_train.py", "--config", str(cfg), *cli])
    return T.parse_args()


def test_every_new_flag_defaults_to_the_exp12_behaviour(monkeypatch, tmp_path):
    a = _args(monkeypatch, tmp_path)
    assert (a.clash_frame, a.advantage, a.logp_max) == ("legacy", "size_std", None)
    assert (a.logp_span, a.adv_ood, a.adv_invalid) == (2.0, 1.0, 2.0)


def test_flags_are_read_from_yaml(monkeypatch, tmp_path):
    a = _args(monkeypatch, tmp_path, "clash_frame: crystal\nadvantage: gate\nlogp_max: 5.0\nadv_ood: 0.5\n")
    assert (a.clash_frame, a.advantage, a.logp_max, a.adv_ood) == ("crystal", "gate", 5.0, 0.5)


def test_the_command_line_beats_yaml(monkeypatch, tmp_path):
    a = _args(monkeypatch, tmp_path, "clash_frame: crystal\n", cli=["--clash_frame", "legacy"])
    assert a.clash_frame == "legacy"


@pytest.mark.parametrize("yaml_text", ["clash_frame: crystall\n", "advantage: gated\n"])
def test_a_misspelt_choice_stops_the_run_before_it_starts(monkeypatch, tmp_path, yaml_text):
    with pytest.raises(SystemExit):
        _args(monkeypatch, tmp_path, yaml_text)


def test_the_new_progress_columns_come_after_the_exp12_ones():
    assert T.COMPONENT_KEYS[:10] == ["pot", "pull", "guard", "clash_pen", "pic50", "qed", "sa", "conn", "ad_w", "ad_spot"]
    assert T.COMPONENT_KEYS[10:] == ["logp", "clash", "bond_ratio", "bond_bad", "bond_close", "bond_rej"]


# --- score_batch ----------------------------------------------------------------------------------

class _RF:
    """Records the molecules it was asked to score."""
    def __init__(self):
        self.seen = None

    def __call__(self, mols, with_clash=True):
        self.seen = mols
        return [{"valid": m is not None, "reward": 0.0} for m in mols]


def _mol():
    m = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    assert AllChem.EmbedMolecule(m, randomSeed=1) == 0
    return Chem.RemoveHs(m)


def _x(m):
    return m.GetConformer().GetAtomPosition(0).x


def test_legacy_scores_the_molecules_where_the_sampler_left_them():
    rf, m = _RF(), _mol()
    T.score_batch(rf, [m], [[100.0, 0.0, 0.0]], "legacy", True)
    assert rf.seen[0] is m


def test_crystal_scores_them_after_adding_the_centroid_back():
    rf, m = _RF(), _mol()
    x0 = _x(m)
    T.score_batch(rf, [m], [[100.0, 0.0, 0.0]], "crystal", True)
    assert _x(rf.seen[0]) == pytest.approx(x0 + 100.0, abs=1e-3)
    assert _x(m) == x0                                             # the sampled molecule itself is untouched


# --- round_advantages -----------------------------------------------------------------------------

def _scored(pattern):
    """pattern chars: G in-gate, O out-of-domain, X invalid."""
    out = []
    for i, c in enumerate(pattern):
        if c == "X":
            out.append({"valid": False, "reward": -2.0})
        else:
            out.append({"valid": True, "ad_w": 0.9 if c == "G" else 0.01, "reward": (20.0 + 0.1 * i) if c == "G" else 3.0})
    return out


class _A:
    advantage, pot_gate_w, adv_ood, adv_invalid = "size_std", 0.10, 1.0, 2.0
    advantage_switch_round = None


def test_size_std_is_exactly_the_tracker_over_the_whole_batch():
    scored, sizes = _scored("GGGGGGGGOOXX"), torch.full((12,), 30)
    rewards = np.array([r["reward"] for r in scored], dtype=np.float32)
    got = T.round_advantages(_A(), PerIDStatTracker(32, 4), sizes, rewards, scored)
    want = PerIDStatTracker(32, 4).update(sizes, torch.tensor(rewards))
    assert np.array_equal(got, want)


def test_gate_mode_penalises_the_off_gate_channels_and_scores_the_gate_on_its_own():
    a = _A()
    a.advantage = "gate"
    scored, sizes = _scored("GGGGGGGGOOXX"), torch.full((12,), 30)
    rewards = np.array([r["reward"] for r in scored], dtype=np.float32)
    got = T.round_advantages(a, PerIDStatTracker(32, 4), sizes, rewards, scored)
    assert got[11] < got[9] < got[:8].mean()                       # invalid < out-of-domain < in-gate
    assert np.std(got[:8]) > 0.9


def test_nan_advantages_become_zero_in_both_modes():
    scored, sizes = _scored("GGGG"), torch.full((4,), 30)
    rewards = np.array([5.0, 5.0, 5.0, 5.0], dtype=np.float32)        # zero variance
    for mode in ("size_std", "gate"):
        a = _A()
        a.advantage = mode
        assert np.all(np.isfinite(T.round_advantages(a, PerIDStatTracker(32, 4), sizes, rewards, scored)))


# --- bond-length gate and the advantage curriculum ---------------------------------------------------------------

def test_the_bond_gate_and_the_advantage_switch_are_off_by_default(monkeypatch, tmp_path):
    a = _args(monkeypatch, tmp_path)
    assert (a.bond_bad_max, a.advantage_switch_round) == (None, None)


def test_the_bond_gate_and_the_switch_read_from_the_command_line(monkeypatch, tmp_path):
    a = _args(monkeypatch, tmp_path,
              cli=["--advantage", "gate", "--advantage_switch_round", "100", "--bond_bad_max", "0.10"])
    assert (a.bond_bad_max, a.advantage_switch_round, a.advantage) == (0.10, 100, "gate")


def test_a_gate_of_exactly_zero_is_kept_and_not_mistaken_for_unset(monkeypatch, tmp_path):
    assert _args(monkeypatch, tmp_path, cli=["--bond_bad_max", "0"]).bond_bad_max == 0.0


@pytest.mark.parametrize("value", ["1.0", "-0.1", "2"])
def test_a_bond_gate_outside_zero_to_one_stops_the_run(monkeypatch, tmp_path, value):
    with pytest.raises(SystemExit):
        _args(monkeypatch, tmp_path, cli=["--bond_bad_max", value])


def test_a_switch_round_without_the_gate_advantage_stops_the_run(monkeypatch, tmp_path):
    with pytest.raises(SystemExit):
        _args(monkeypatch, tmp_path, cli=["--advantage_switch_round", "100"])


def test_the_advantage_is_ordinary_before_the_switch_and_the_gate_from_it(monkeypatch, tmp_path):
    a = _args(monkeypatch, tmp_path, cli=["--advantage", "gate", "--advantage_switch_round", "100"])
    assert [T.advantage_mode(a, r) for r in (0, 99, 100, 239)] == ["size_std", "size_std", "gate", "gate"]
    b = _args(monkeypatch, tmp_path, cli=["--advantage", "gate"])
    assert T.advantage_mode(b, 0) == "gate"                       # no switch round: gate from round 0
    c = _args(monkeypatch, tmp_path)
    assert T.advantage_mode(c, 500) == "size_std"
