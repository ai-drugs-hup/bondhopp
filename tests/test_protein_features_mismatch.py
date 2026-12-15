"""A pocket-featurisation mismatch must fail loudly, not load a random protein encoder.

`protein_features` is 20 for the C-alpha residue one-hot and 10 for the all-atom atom one-hot. The
checkpoint loaders used to skip shape-mismatched tensors and then load `strict=False`. For the
protein encoder that is ~4 tensors out of hundreds, so coverage checks still passed, no warning
fired, and the model sampled from a randomly initialised pocket encoder — a wrong result that looks
entirely normal. These tests pin the refusal so that cannot come back.
"""

import sys
from pathlib import Path

import pytest
import torch

# train_rlcm.py imports its siblings by bare name, which resolves when it runs as a script from
# its own directory but not as a package import. Mirror that here rather than reshaping the
# production imports for a test's convenience.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipelines" / "consistency"))

from pipelines.consistency.train_rlcm import (  # noqa: E402
    _build_loadable_state_dict, _infer_consistency_params_from_state_dict)

RESIDUE_W = "consistency_model.estimator.residue_encoder.0.weight"


def test_protein_features_is_inferred_from_the_checkpoint():
    # 20-dim C-alpha residue one-hot -> Linear(20, 40)
    inferred = _infer_consistency_params_from_state_dict({RESIDUE_W: torch.zeros(40, 20)})
    assert inferred["protein_features"] == 20


def test_all_atom_checkpoint_infers_ten():
    inferred = _infer_consistency_params_from_state_dict({RESIDUE_W: torch.zeros(20, 10)})
    assert inferred["protein_features"] == 10


def test_mismatched_protein_encoder_raises_rather_than_skipping():
    # Checkpoint is all-atom (10), the model was built C-alpha (20). Loading this silently is the
    # exact failure these tests exist to prevent.
    raw = {RESIDUE_W: torch.zeros(20, 10)}
    target = {RESIDUE_W: torch.zeros(40, 20)}
    with pytest.raises(ValueError, match="pocket-featurisation mismatch"):
        _build_loadable_state_dict(raw, target)


def test_matching_shapes_still_load():
    raw = {RESIDUE_W: torch.ones(40, 20)}
    target = {RESIDUE_W: torch.zeros(40, 20)}
    loadable, overlap = _build_loadable_state_dict(raw, target)
    assert overlap == 1
    assert torch.equal(loadable[RESIDUE_W], torch.ones(40, 20))


def test_unrelated_shape_mismatch_is_still_skipped_not_raised():
    # The refusal is deliberately narrow: only the protein encoder fails loudly, because only it
    # fails silently. Everything else keeps the old tolerant behaviour.
    key = "consistency_model.estimator.atom_encoder.2.bias"
    loadable, overlap = _build_loadable_state_dict({key: torch.zeros(64)}, {key: torch.zeros(128)})
    assert overlap == 0 and key not in loadable
