"""Pose QC unit tests for re-docked ligands.

Verifies min ligand-protein distance, burial (fraction of ligand heavy atoms within 4 A of the protein),
vdW clashes at 0.5 A tolerance, and whether the pose sits in the grid box using analytic geometry.
"""
import sys
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Geometry import Point3D

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipelines.data.docking.qc_redock_poses import pose_metrics, summarise

CENTER = (0.0, 0.0, 0.0)


def _ligand(xs):
    """Propane-free toy ligand: one carbon per x in xs, on the x axis."""
    m = Chem.RWMol()
    for _ in xs:
        m.AddAtom(Chem.Atom(6))
    conf = Chem.Conformer(len(xs))
    for i, x in enumerate(xs):
        conf.SetAtomPosition(i, Point3D(x, 0.0, 0.0))
    m.AddConformer(conf)
    return m.GetMol()


def _protein(*xyz):
    pxyz = np.array(xyz, dtype=float)
    return pxyz, np.full(len(pxyz), 1.70)          # carbon radius, as reward.VDW


def test_contact_burial_and_no_clash_just_outside_the_threshold():
    # C-C clash threshold is 1.70 + 1.70 - 0.5 = 2.9 A; the protein atom is 3.0 A from ligand atom 0.
    pxyz, prad = _protein((-3.0, 0, 0))
    m = pose_metrics(_ligand([0.0, 1.5]), pxyz, prad, CENTER, half_box=11.25)
    assert m["min_dist"] == pytest.approx(3.0)
    assert m["burial"] == pytest.approx(0.5)        # atom 0 at 3.0 A, atom 1 at 4.5 A
    assert m["clashes"] == 0


def test_a_protein_atom_inside_the_threshold_is_one_clash():
    pxyz, prad = _protein((-2.0, 0, 0))            # 2.0 A < 2.9 A from atom 0; 3.5 A from atom 1
    m = pose_metrics(_ligand([0.0, 1.5]), pxyz, prad, CENTER, half_box=11.25)
    assert m["clashes"] == 1
    assert m["min_dist"] == pytest.approx(2.0)


def test_clash_count_is_pairs_not_molecules():
    # Both within 2.9 A of atom 0 (2.0 and 2.24 A) and neither of atom 1 (3.5 and 3.2 A).
    pxyz, prad = _protein((-2.0, 0, 0), (-1.0, 2.0, 0.0))
    m = pose_metrics(_ligand([0.0, 1.5]), pxyz, prad, CENTER, half_box=11.25)
    assert m["clashes"] == 2


def test_box_flags_separate_centroid_from_every_atom():
    pxyz, prad = _protein((-3.0, 0, 0))
    inside = pose_metrics(_ligand([0.0, 1.5]), pxyz, prad, CENTER, half_box=11.25)
    assert inside["centroid_in_box"] and inside["all_in_box"]
    straddle = pose_metrics(_ligand([10.0, 12.0]), pxyz, prad, CENTER, half_box=11.25)
    assert straddle["centroid_in_box"] and not straddle["all_in_box"]     # centroid 11.0, one atom at 12.0
    outside = pose_metrics(_ligand([200.0, 201.5]), pxyz, prad, CENTER, half_box=11.25)
    assert not outside["centroid_in_box"] and outside["centroid_dist"] == pytest.approx(200.75)
    near_miss = pose_metrics(_ligand([15.0, 16.5]), pxyz, prad, CENTER, half_box=11.25)
    assert not near_miss["centroid_in_box"]                            # centroid 15.75 A > 11.25 A


def test_summarise_reports_the_benchmark_rows():
    rows = [dict(min_dist=2.5, burial=0.9, clashes=0, centroid_in_box=True, all_in_box=True),
            dict(min_dist=3.0, burial=0.8, clashes=2, centroid_in_box=True, all_in_box=False),
            dict(min_dist=2.75, burial=0.7, clashes=0, centroid_in_box=False, all_in_box=False)]
    s = summarise(rows)
    assert s["n"] == 3
    assert s["median_min_dist"] == pytest.approx(2.75)
    assert s["median_burial"] == pytest.approx(0.8)
    assert s["median_clashes"] == 0 and s["max_clashes"] == 2
    assert s["frac_centroid_in_box"] == pytest.approx(2 / 3)
    assert s["frac_all_in_box"] == pytest.approx(1 / 3)
