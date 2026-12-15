"""Diversity is the RDKit topological-fingerprint distance, in the two aggregations the printed tables use.

The PDBBind comparison table (DiffHopp and TurboHopp definition) averages, over pockets, the mean of (1 - Tanimoto) over the
pairs inside a pocket. The CrossDocked2020 table (TargetDiff and MolPilot definition) pools the within-pocket pairs of all pockets
and averages them, so a pocket weighs by its number of pairs. Neither subsamples nor deduplicates. These tests pin both, and that
the ECFP4 versions are gone from the evaluator.
"""
import math
import sys
from itertools import combinations
from pathlib import Path

import pytest
from rdkit import Chem, DataStructs

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipelines.consistency import evaluate_pretrain_testset as ev  # noqa: E402


def mols(*smiles):
    return [Chem.MolFromSmiles(s) for s in smiles]


def pair_distances(ms):
    fps = [Chem.RDKFingerprint(m) for m in ms]
    return [1.0 - DataStructs.TanimotoSimilarity(a, b) for a, b in combinations(fps, 2)]


POCKET_A = mols("CCO", "c1ccccc1")                                   # one pair
POCKET_B = mols("CCN", "CC(=O)O", "CCCC", "c1ccncc1")                # six pairs
SINGLE = mols("CCCCCC")                                              # no pair


def test_perpocket_is_the_mean_of_the_pocket_means():
    a, b = pair_distances(POCKET_A), pair_distances(POCKET_B)
    expected = (sum(a) / len(a) + sum(b) / len(b)) / 2
    assert ev.rdkit_diversity_perpocket({"a": POCKET_A, "b": POCKET_B}) == pytest.approx(expected, abs=1e-12)


def test_pooled_averages_all_within_pocket_pairs_together():
    both = pair_distances(POCKET_A) + pair_distances(POCKET_B)
    assert ev.rdkit_diversity_pooled({"a": POCKET_A, "b": POCKET_B}) == pytest.approx(sum(both) / len(both), abs=1e-12)


def test_the_two_aggregations_differ_when_pockets_have_different_numbers_of_pairs():
    pockets = {"a": POCKET_A, "b": POCKET_B}
    assert abs(ev.rdkit_diversity_perpocket(pockets) - ev.rdkit_diversity_pooled(pockets)) > 1e-3


def test_a_pocket_with_one_molecule_counts_in_neither_value():
    pockets = {"a": POCKET_A, "b": POCKET_B}
    with_single = {**pockets, "c": SINGLE}
    assert ev.rdkit_diversity_perpocket(with_single) == pytest.approx(ev.rdkit_diversity_perpocket(pockets), abs=1e-12)
    assert ev.rdkit_diversity_pooled(with_single) == pytest.approx(ev.rdkit_diversity_pooled(pockets), abs=1e-12)


def test_identical_molecules_have_zero_diversity_and_duplicates_are_not_dropped():
    same = mols("CCO", "CCO", "CCO")
    assert ev.rdkit_diversity_perpocket({"a": same}) == 0.0
    assert ev.rdkit_diversity_pooled({"a": same}) == 0.0
    mixed = mols("CCO", "CCO", "c1ccccc1")                            # two identical + one different: pairs 0, d, d
    d = pair_distances(mixed)
    assert ev.rdkit_diversity_pooled({"a": mixed}) == pytest.approx(sum(d) / 3, abs=1e-12)


def test_dict_and_pair_inputs_agree_and_failed_molecules_are_ignored():
    pairs = [(m, "a") for m in POCKET_A] + [(m, "b") for m in POCKET_B] + [(None, "b")]
    pockets = {"a": POCKET_A, "b": POCKET_B}
    assert ev.rdkit_diversity_perpocket(pairs) == pytest.approx(ev.rdkit_diversity_perpocket(pockets), abs=1e-12)
    assert ev.rdkit_diversity_pooled(pairs) == pytest.approx(ev.rdkit_diversity_pooled(pockets), abs=1e-12)


def test_nothing_to_compare_gives_nan():
    assert math.isnan(ev.rdkit_diversity_perpocket({"c": SINGLE}))
    assert math.isnan(ev.rdkit_diversity_pooled({}))


def test_the_ecfp4_diversity_is_gone_from_the_evaluator():
    for name in ("mean_pairwise_diversity", "mean_perpocket_diversity", "_ecfp4"):
        assert not hasattr(ev, name), name
    source = Path(ev.__file__).read_text()
    assert '"diversity_perpocket"' not in source and "GetMorganFingerprintAsBitVect" not in source
