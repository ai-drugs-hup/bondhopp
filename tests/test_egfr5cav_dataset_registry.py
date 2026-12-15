"""The two 5CAV dataset names must resolve to the featurisation each stage of the build expects.

`pdbbind_egfr5cav_filtered` is the C-alpha source set (QED > 0.3 applied at processing time).
`pdbbind_egfr5cav_filtered_allatom8` is the all-atom set spliced from it (`protein_features: 10`),
carrying no additional QED filter and `c_alpha_only=False`. Unregistered names raise an error.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from diffusion_hopping.data.filter import QEDThresholdFilter
from utils._util_consistency import get_data_module_choices, get_datamodule


def test_both_names_are_registered():
    choices = get_data_module_choices()
    assert "pdbbind_egfr5cav_filtered" in choices
    assert "pdbbind_egfr5cav_filtered_allatom8" in choices


def test_the_source_set_is_c_alpha_with_a_qed_filter(tmp_path):
    dm = get_datamodule("pdbbind_egfr5cav_filtered", data_dir=str(tmp_path))
    assert dm.pre_transform.c_alpha_only is True
    assert dm.pre_transform.cutoff == 8.0
    assert isinstance(dm.pre_filter, QEDThresholdFilter) and dm.pre_filter.threshold == 0.3
    assert dm.root == f"{tmp_path}/pdbbind_egfr5cav_filtered"


def test_the_all_atom_set_is_all_atom_and_unfiltered(tmp_path):
    dm = get_datamodule("pdbbind_egfr5cav_filtered_allatom8", data_dir=str(tmp_path))
    assert dm.pre_transform.c_alpha_only is False
    assert dm.pre_transform.cutoff == 8.0
    assert dm.pre_filter is None
    assert dm.root == f"{tmp_path}/pdbbind_egfr5cav_filtered_allatom8"


def test_a_misspelt_name_raises(tmp_path):
    with pytest.raises(ValueError, match="Unknown dataset name"):
        get_datamodule("pdbbind_egfr5cav_filterd", data_dir=str(tmp_path))
