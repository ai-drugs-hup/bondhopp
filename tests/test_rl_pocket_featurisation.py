"""The RL pocket featurisation must follow the policy encoder width (20-dim C-alpha vs 10-dim all-atom).

`build_consistency_student_from_checkpoint` infers the protein feature width from the checkpoint weights,
and `c_alpha_only_for_protein_features` keeps SizePool/ArmPool aligned with the loaded policy.
"""
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "pipelines" / "consistency"))

from utils.rl_training_utils import c_alpha_only_for_protein_features


# --- the mapping itself ---------------------------------------------------------------------------

def test_twenty_features_is_the_c_alpha_residue_one_hot():
    assert c_alpha_only_for_protein_features(20) is True


def test_ten_features_is_the_all_atom_element_one_hot():
    """All-atom pocket checkpoints (10-dim) must resolve to c_alpha_only=False."""
    assert c_alpha_only_for_protein_features(10) is False


@pytest.mark.parametrize("bad", [0, 1, 9, 11, 19, 21, 128])
def test_an_unknown_width_is_refused_by_name(bad):
    """Silently guessing a featurisation is how a run burns GPU-hours on a random pocket encoder."""
    with pytest.raises(ValueError) as exc:
        c_alpha_only_for_protein_features(bad)
    msg = str(exc.value)
    assert str(bad) in msg
    assert "protein_features" in msg


# --- the plumbing ---------------------------------------------------------------------------------

def test_arm_pool_passes_c_alpha_only_through_to_the_featurizer(monkeypatch):
    import pipelines.reinforcement_learning.arm_pool as ap

    seen = {}

    class _Spy:
        def __init__(self, c_alpha_only, cutoff, mode):
            seen["c_alpha_only"] = c_alpha_only
            seen["cutoff"] = cutoff

        def __call__(self, cx):
            raise AssertionError("not reached: the spy stops before featurising")

    monkeypatch.setattr(ap, "ProteinLigandSimpleFeaturization", _Spy)
    monkeypatch.setattr(ap.os.path, "isfile", lambda p: True)
    monkeypatch.setattr(ap.glob, "glob", lambda p: ["/nonexistent/arm.sdf"])
    monkeypatch.setattr(ap, "Protein", lambda p: object())

    with pytest.raises(RuntimeError):
        # every arm fails to featurise (the spy raises), so the pool raises -- after the featurizer
        # has been constructed, which is the thing under test.
        ap.ArmPool(protein_pdb="/nonexistent/p.pdb", ligands_dir="/nonexistent", c_alpha_only=False)

    assert seen["c_alpha_only"] is False, "ArmPool ignored c_alpha_only and would emit 20-dim pockets"


def test_size_pool_forwards_c_alpha_only_to_arm_pool(monkeypatch):
    import pipelines.reinforcement_learning.size_pool as sp

    seen = {}

    def _fake_arm_pool(protein_pdb, ligands_dir, c_alpha_only):
        seen["c_alpha_only"] = c_alpha_only
        raise RuntimeError("stop here -- the forwarding is what is under test")

    monkeypatch.setattr(sp, "ArmPool", _fake_arm_pool)
    with pytest.raises(RuntimeError):
        sp.SizePool(protein_pdb="/nonexistent/p.pdb", ligands_dir="/nonexistent",
                    size_csv="/nonexistent/train.csv", c_alpha_only=False)

    assert seen["c_alpha_only"] is False, "SizePool dropped c_alpha_only on the floor"


def test_the_default_is_still_the_c_alpha_pocket(monkeypatch):
    """C-alpha pocket configs (20-dim) remain supported by default."""
    import pipelines.reinforcement_learning.size_pool as sp

    seen = {}

    def _fake_arm_pool(protein_pdb, ligands_dir, c_alpha_only):
        seen["c_alpha_only"] = c_alpha_only
        raise RuntimeError("stop")

    monkeypatch.setattr(sp, "ArmPool", _fake_arm_pool)
    with pytest.raises(RuntimeError):
        sp.SizePool(protein_pdb="/x", ligands_dir="/x", size_csv="/x")

    assert seen["c_alpha_only"] is True
