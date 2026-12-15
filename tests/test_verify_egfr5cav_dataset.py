"""Does the EGFR all-atom verifier catch each way the splice can go wrong?

The all-atom set is spliced from the C-alpha source: ligand tensors must be bit-identical and only the
protein nodes may change. A wrong-width feature matrix, a moved ligand, a reordered split or a pocket
that was not trimmed all produce a plausible loss curve and a worse model, so each is checked and each
is tested here by corrupting a known-good pair one way at a time.
"""
import copy
import sys
from pathlib import Path

import pytest
import torch
from torch_geometric.data import HeteroData, InMemoryDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipelines.consistency.verify_egfr5cav_dataset import verify_split


class _Bag(InMemoryDataset):
    def __init__(self, items):
        super().__init__()
        self.data, self.slices = self.collate(items)


def _item(i, n_prot=6, width=10, far=False):
    d = HeteroData()
    d["ligand"].pos = torch.tensor([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]]) + i
    d["ligand"].x = torch.ones(2, 10)
    d["ligand"].path = f"lig{i}"
    xs = torch.linspace(-3.0, 3.0, n_prot)
    pos = torch.stack([xs, torch.zeros(n_prot), torch.zeros(n_prot)], 1) + i
    if far:
        pos[0, 0] += 50.0                                     # one atom well outside 8 A
    d["protein"].pos = pos
    x = torch.zeros(n_prot, width)
    x[torch.arange(n_prot), torch.arange(n_prot) % min(width, 10)] = 1.0     # valid one-hot
    d["protein"].x = x
    d["protein"].path = f"prot{i}"
    return d


def _pair(n=3, **new_kw):
    old = _Bag([_item(i, width=20) for i in range(n)])        # C-alpha source: 20-dim
    new = _Bag([_item(i, **new_kw) for i in range(n)])        # all-atom: 10-dim
    return old, new


def _verify(old, new):
    return verify_split("train", old.data, old.slices, new.data, new.slices,
                        max_dist=8.0, sample=10, generator=torch.Generator().manual_seed(0))


def test_a_faithful_splice_passes_and_reports_its_counts():
    old, new = _pair()
    out = _verify(old, new)
    assert out["complexes"] == 3 and out["protein_features"] == 10
    assert out["max_crop_distance"] <= 8.0 and out["ligand_fields_unchanged"] is True


def test_a_moved_ligand_is_caught():
    old, new = _pair()
    new.data["ligand"].pos = new.data["ligand"].pos + 0.01
    with pytest.raises(ValueError, match="ligand field changed"):
        _verify(old, new)


def test_a_reordered_split_is_caught():
    old, new = _pair()
    new.data["protein"].path = list(reversed(new.data["protein"].path))
    with pytest.raises(ValueError, match="membership/order"):
        _verify(old, new)


def test_a_wrong_feature_width_is_caught():
    old = _Bag([_item(i, width=20) for i in range(3)])
    new = _Bag([_item(i, width=20) for i in range(3)])         # still C-alpha width
    with pytest.raises(ValueError, match="one-hot"):
        _verify(old, new)


def test_features_that_are_not_one_hot_are_caught():
    old, new = _pair()
    new.data["protein"].x = new.data["protein"].x * 0.5
    with pytest.raises(ValueError, match="one-hot"):
        _verify(old, new)


def test_a_row_with_no_atom_type_is_caught():
    old, new = _pair()
    new.data["protein"].x = new.data["protein"].x.clone()
    new.data["protein"].x[0] = 0.0                            # binary, but this atom has no element
    with pytest.raises(ValueError, match="one-hot"):
        _verify(old, new)


def test_a_row_with_two_atom_types_is_caught():
    old, new = _pair()
    new.data["protein"].x = new.data["protein"].x.clone()
    new.data["protein"].x[0] = 1.0                            # binary, but every element at once
    with pytest.raises(ValueError, match="one-hot"):
        _verify(old, new)


def test_a_pocket_that_was_not_trimmed_is_caught():
    old = _Bag([_item(i, width=20) for i in range(3)])
    new = _Bag([_item(i, far=True) for i in range(3)])
    with pytest.raises(ValueError, match="crop"):
        _verify(old, new)


def test_non_finite_coordinates_are_caught():
    old, new = _pair()
    new.data["protein"].pos = new.data["protein"].pos.clone()
    new.data["protein"].pos[0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        _verify(old, new)


def test_a_shrunken_split_is_refused():
    old = _Bag([_item(0, width=20)])
    new = copy.deepcopy(old)
    new.data["protein"].path = []
    with pytest.raises(ValueError):
        _verify(old, new)
