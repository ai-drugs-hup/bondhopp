"""Building a pocket's RL arm set must refuse to emit out-of-frame poses.

If reference ligands are in a different coordinate frame from the target receptor, an 8 A pocket crop
contains zero protein atoms. The frame check prevents silent coordinate-frame mismatches.
"""
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

from pipelines.reinforcement_learning.build_arm_set_for_pocket import (
    OutOfFrameError, build_arm_set, centroid_of_sdf, pdb_centroid,
)


def _write_sdf(path: Path, coords):
    """A minimal V2000 SDF with len(coords) atoms."""
    lines = ["probe", "  test", "", f"{len(coords):3d}  0  0  0  0  0  0  0  0  0999 V2000"]
    for (x, y, z) in coords:
        lines.append(f"{x:10.4f}{y:10.4f}{z:10.4f} C   0  0  0  0  0  0  0  0  0  0  0  0")
    lines += ["M  END", "$$$$", ""]
    path.write_text("\n".join(lines))


def _write_pdb(path: Path, coords):
    rows = []
    for i, (x, y, z) in enumerate(coords, 1):
        rows.append(f"ATOM  {i:5d}  CA  ALA A{i:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C")
    path.write_text("\n".join(rows) + "\nEND\n")


@pytest.fixture
def world(tmp_path):
    src = tmp_path / "src_arms"
    poses = tmp_path / "poses"
    out = tmp_path / "out"
    src.mkdir()
    poses.mkdir()
    # two arms, in the OLD frame in src (irrelevant -- src only supplies the id list)
    for arm in ("ARM1", "ARM2"):
        _write_sdf(src / f"{arm}.sdf", [(0.0, 200.0, 0.0), (1.0, 201.0, 1.0)])
        (poses / arm).mkdir()
        _write_sdf(poses / arm / "ligand.sdf", [(0.0, 0.0, 0.0), (2.0, 0.0, 0.0)])
    (src / "manifest.csv").write_text("id,pIC50\nARM1,9.0\nARM2,8.0\n")
    receptor = tmp_path / "receptor.pdb"
    _write_pdb(receptor, [(0.0, 0.0, 0.0), (5.0, 5.0, 5.0)])
    return src, poses, receptor, out


# --- the geometry helpers -------------------------------------------------------------------------

def test_centroid_of_sdf_averages_the_atom_block(tmp_path):
    p = tmp_path / "a.sdf"
    _write_sdf(p, [(0.0, 0.0, 0.0), (4.0, 2.0, 6.0)])
    assert centroid_of_sdf(p) == pytest.approx((2.0, 1.0, 3.0))


def test_pdb_centroid_reads_atom_records(tmp_path):
    p = tmp_path / "r.pdb"
    _write_pdb(p, [(0.0, 0.0, 0.0), (2.0, 4.0, 6.0)])
    assert pdb_centroid(p) == pytest.approx((1.0, 2.0, 3.0))


# --- the builder ----------------------------------------------------------------------------------

def test_it_writes_one_sdf_per_arm_plus_the_manifest(world):
    src, poses, receptor, out = world
    ids = build_arm_set(src, poses, receptor, out, max_centroid_distance=25.0)
    assert ids == ["ARM1", "ARM2"]
    assert (out / "ARM1.sdf").is_file() and (out / "ARM2.sdf").is_file()
    assert (out / "manifest.csv").is_file()


def test_the_written_pose_is_the_new_frame_not_the_source(world):
    src, poses, receptor, out = world
    build_arm_set(src, poses, receptor, out, max_centroid_distance=25.0)
    assert centroid_of_sdf(out / "ARM1.sdf") == pytest.approx((1.0, 0.0, 0.0))


def test_an_out_of_frame_pose_is_refused_by_name(world):
    """The whole point: a 216 A offset must stop the build, not sail through."""
    src, poses, receptor, out = world
    _write_sdf(poses / "ARM2" / "ligand.sdf", [(0.0, 216.0, 0.0), (1.0, 216.0, 0.0)])
    with pytest.raises(OutOfFrameError) as exc:
        build_arm_set(src, poses, receptor, out, max_centroid_distance=25.0)
    assert "ARM2" in str(exc.value)


def test_the_default_limit_also_catches_an_out_of_frame_pose(world):
    """The CLI passes no limit, so the DEFAULT is the one that runs in anger.

    Every other test pins it explicitly, which left the default free to drift to any value without a
    test noticing -- a surviving mutant in a mutation check.
    """
    src, poses, receptor, out = world
    _write_sdf(poses / "ARM2" / "ligand.sdf", [(0.0, 216.0, 0.0), (1.0, 216.0, 0.0)])
    with pytest.raises(OutOfFrameError):
        build_arm_set(src, poses, receptor, out)   # no max_centroid_distance


def test_a_missing_pose_is_refused_rather_than_skipped(world):
    """Quietly dropping an arm shrinks the pool and nobody notices."""
    src, poses, receptor, out = world
    (poses / "ARM2" / "ligand.sdf").unlink()
    with pytest.raises(FileNotFoundError) as exc:
        build_arm_set(src, poses, receptor, out, max_centroid_distance=25.0)
    assert "ARM2" in str(exc.value)


def test_the_manifest_stays_machine_readable(world):
    """A `#` provenance header makes csv.DictReader take the comment as the column row --
    ArmPool._load_manifest then dies with KeyError: 'id'. Provenance goes in a sidecar."""
    import csv

    src, poses, receptor, out = world
    build_arm_set(src, poses, receptor, out, max_centroid_distance=25.0)
    with open(out / "manifest.csv") as fh:
        rows = list(csv.DictReader(fh))
    assert [r["id"] for r in rows] == ["ARM1", "ARM2"]


def test_a_sidecar_records_that_pose_columns_are_stale(world):
    """vina_docking and n_clashes were measured in the OLD pocket; carrying them over unmarked is a lie."""
    src, poses, receptor, out = world
    build_arm_set(src, poses, receptor, out, max_centroid_distance=25.0)
    text = (out / "PROVENANCE.md").read_text()
    assert "stale" in text.lower()
    assert "vina_docking" in text and "n_clashes" in text
    assert str(receptor) in text, "the sidecar does not say which frame these poses are in"


def test_nothing_is_written_when_the_build_fails(world):
    """A half-built arm directory is worse than none: the run would start on a smaller pool."""
    src, poses, receptor, out = world
    _write_sdf(poses / "ARM2" / "ligand.sdf", [(0.0, 216.0, 0.0), (1.0, 216.0, 0.0)])
    with pytest.raises(OutOfFrameError):
        build_arm_set(src, poses, receptor, out, max_centroid_distance=25.0)
    assert not (out / "ARM1.sdf").exists(), "ARM1 was left behind from a failed build"
