"""Verify the raw-tree builder preserves split membership and drops only failed docks.

The builder reads existing split id lists, keeps an id only when its re-dock produced a pose, and reports
every drop without inventing ligand files, duplicating ids across splits, or overwriting an existing dataset folder.
"""
import csv
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipelines.data.docking.build_pdbbind_layout_from_redock import build_tree, folder_ids_docked


def _redock(tmp_path, rows):
    """rows: {csv_id: (status, write_sdf)} -> a redock root shaped like autodock_gpu_redock's output."""
    root = tmp_path / "redock"
    root.mkdir()
    with open(root / "redock_summary.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "status", "reason", "dG", "run", "n_runs"])
        for cid, (status, write) in rows.items():
            w.writerow([cid, status, "", -7.0 if status != "failed" else "", 1, 10])
            if write:
                d = root / f"CHEMBL{cid}"
                d.mkdir()
                (d / "ligand.sdf").write_text(f"pose of {cid}\n")
    (root / "RUN_INFO.json").write_text(json.dumps({"receptor_fld_md5": "abc"}))
    return root


def _splits(tmp_path, train, val, test):
    d = tmp_path / "splits"
    d.mkdir()
    (d / "timesplit_no_lig_overlap_train").write_text("\n".join(train) + "\n")
    (d / "timesplit_no_lig_overlap_val").write_text("\n".join(val) + "\n")
    (d / "timesplit_test").write_text("\n".join(test) + "\n")
    return d


@pytest.fixture
def receptor(tmp_path):
    p = tmp_path / "receptor.pdb"
    p.write_text("ATOM      1  N   ALA A 697       0.000   0.000   0.000  1.00  0.00           N\n")
    return p


def test_only_ligands_with_a_pose_are_docked_ids(tmp_path):
    root = _redock(tmp_path, {"1": ("ok", True), "2": ("failed", False), "3": ("cached", True)})
    assert folder_ids_docked(root) == {"CHEMBL1", "CHEMBL3"}


def test_a_failed_row_is_not_docked_even_if_a_stale_sdf_is_on_disk(tmp_path):
    root = _redock(tmp_path, {"5": ("failed", True)})         # e.g. left over from an earlier run
    assert folder_ids_docked(root) == set()


def test_a_summary_row_without_its_sdf_is_not_docked(tmp_path):
    root = _redock(tmp_path, {"1": ("ok", False)})           # summary says ok, file is gone
    assert folder_ids_docked(root) == set()


def test_the_tree_keeps_split_membership_and_drops_only_failures(tmp_path, receptor):
    root = _redock(tmp_path, {"1": ("ok", True), "2": ("failed", False), "3": ("ok", True), "4": ("ok", True)})
    splits = _splits(tmp_path, train=["CHEMBL1", "CHEMBL2"], val=["CHEMBL3"], test=["CHEMBL4", "CHEMBL9"])
    out = tmp_path / "ds"
    report = build_tree(root, receptor, splits, out)

    raw = out / "raw"
    assert (raw / "timesplit_no_lig_overlap_train").read_text().split() == ["CHEMBL1"]
    assert (raw / "timesplit_no_lig_overlap_val").read_text().split() == ["CHEMBL3"]
    assert (raw / "timesplit_test").read_text().split() == ["CHEMBL4"]
    assert report["dropped"] == {"train": ["CHEMBL2"], "val": [], "test": ["CHEMBL9"]}
    assert report["kept"] == {"train": 1, "val": 1, "test": 1}
    assert (raw / "v2020-other-PL").is_dir()                  # PDBBindDataset requires the folder to exist


def test_each_complex_has_the_pdbbind_file_names(tmp_path, receptor):
    root = _redock(tmp_path, {"1": ("ok", True)})
    splits = _splits(tmp_path, ["CHEMBL1"], [], [])
    out = tmp_path / "ds"
    build_tree(root, receptor, splits, out)
    cdir = out / "raw" / "refined-set" / "CHEMBL1"
    assert (cdir / "CHEMBL1_ligand.sdf").read_text() == "pose of 1\n"
    assert (cdir / "CHEMBL1_protein.pdb").read_text() == receptor.read_text()


def test_an_id_in_two_splits_is_refused(tmp_path, receptor):
    root = _redock(tmp_path, {"1": ("ok", True)})
    splits = _splits(tmp_path, ["CHEMBL1"], ["CHEMBL1"], [])
    with pytest.raises(ValueError, match="more than one split"):
        build_tree(root, receptor, splits, tmp_path / "ds")


def test_an_existing_dataset_folder_is_never_reused(tmp_path, receptor):
    root = _redock(tmp_path, {"1": ("ok", True)})
    splits = _splits(tmp_path, ["CHEMBL1"], [], [])
    out = tmp_path / "ds"
    out.mkdir()
    with pytest.raises(FileExistsError):
        build_tree(root, receptor, splits, out)


def test_a_failed_build_leaves_no_dataset_folder(tmp_path):
    root = _redock(tmp_path, {"1": ("ok", True)})
    splits = _splits(tmp_path, ["CHEMBL1"], [], [])
    out = tmp_path / "ds"
    with pytest.raises(FileNotFoundError):
        build_tree(root, tmp_path / "no_such_receptor.pdb", splits, out)
    assert not out.exists() and not Path(str(out) + ".partial").exists()


def test_a_failure_after_the_partial_folder_exists_cleans_it_up(tmp_path, receptor):
    root = _redock(tmp_path, {"1": ("ok", True)})
    (root / "RUN_INFO.json").unlink()                         # read only after the tree has been written
    splits = _splits(tmp_path, ["CHEMBL1"], [], [])
    out = tmp_path / "ds"
    with pytest.raises(FileNotFoundError):
        build_tree(root, receptor, splits, out)
    assert not out.exists() and not Path(str(out) + ".partial").exists()


def test_build_info_records_what_a_reader_needs_to_trust_the_set(tmp_path, receptor):
    root = _redock(tmp_path, {"1": ("ok", True)})
    splits = _splits(tmp_path, ["CHEMBL1"], [], [])
    out = tmp_path / "ds"
    build_tree(root, receptor, splits, out)
    info = json.loads((out / "BUILD_INFO.json").read_text())
    assert info["receptor_md5"] and info["redock_receptor_fld_md5"] == "abc"
    assert info["kept"]["train"] == 1
