"""Custom-pocket generation must feed an all-atom model the pocket it was trained on.

`_resolve_c_alpha_only` mirrors get_datamodule's featurisation choice. For a name it did not know,
such as `pdbbind_egfr5cav_filtered_allatom8` (four parts), it fell through to `return True`, so an
all-atom model was handed 20-dim C-alpha features. And even with element features, the `_allatom8`
datasets are trimmed to atoms within 8 A of a ligand atom (350 -> 219 nodes on 5CAV), while the custom
path cropped whole residues: the model would generate against ~60 % more protein than it trained on.
"""
import sys
from pathlib import Path

import pytest
import torch
from torch_geometric.data import HeteroData

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipelines.consistency.evaluate_consistency_target import (
    _resolve_c_alpha_only,
    _trim_protein_to_ligand,
    _trims_to_ligand,
)


@pytest.mark.parametrize("name", [
    "pdbbind_egfr5cav_filtered_allatom8",
    "pdbbind_filtered_clean_recovered_allatom8",
    "pdbbind_filtered_clean_recovered_allatom",
    "crossdocked_allatom8",
])
def test_all_atom_names_use_element_features(name):
    assert _resolve_c_alpha_only(name) is False


@pytest.mark.parametrize("name,expected", [
    ("pdbbind_egfr_finetune", True),
    ("pdbbind_egfr_finetune_filtered", True),
    ("pdbbind_egfr5cav_filtered", True),            # the C-alpha source set
    ("pdbbind_filtered", True),
    ("pdbbind_full", True),
    ("pdbbind_full_clean_recovered", True),
    ("pdbbind_filtered_full", False),               # the all-atom '_full' suffix variant
])
def test_existing_names_keep_their_featurisation(name, expected):
    assert _resolve_c_alpha_only(name) is expected


def test_only_the_allatom8_sets_are_trimmed():
    assert _trims_to_ligand("pdbbind_egfr5cav_filtered_allatom8")
    assert _trims_to_ligand("crossdocked_allatom8")
    assert not _trims_to_ligand("pdbbind_filtered_clean_recovered_allatom")   # residue crop, untrimmed
    assert not _trims_to_ligand("pdbbind_egfr5cav_filtered")


def _item(protein_xs, ligand_x=0.0):
    d = HeteroData()
    d["protein"].pos = torch.tensor([[x, 0.0, 0.0] for x in protein_xs])
    d["protein"].x = torch.arange(len(protein_xs)).unsqueeze(1).float().repeat(1, 10)
    d["ligand"].pos = torch.tensor([[ligand_x, 0.0, 0.0]])
    return d


def test_trim_keeps_atoms_within_the_cutoff_and_the_boundary():
    item = _trim_protein_to_ligand(_item([1.0, 8.0, 8.5, 20.0]), max_dist=8.0)
    assert item["protein"].pos[:, 0].tolist() == [1.0, 8.0]          # <= 8.0, as in build_allatom_dataset
    assert item["protein"].x[:, 0].tolist() == [0.0, 1.0]            # x follows pos


def test_trim_uses_the_nearest_ligand_atom():
    item = _item([15.0])
    item["ligand"].pos = torch.tensor([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]])   # second atom is 5 A away
    assert _trim_protein_to_ligand(item, 8.0)["protein"].pos.shape[0] == 1


def test_trim_with_nothing_in_range_raises_instead_of_returning_an_empty_pocket():
    with pytest.raises(ValueError, match="no protein atom within"):
        _trim_protein_to_ligand(_item([30.0, 40.0]), max_dist=8.0)
