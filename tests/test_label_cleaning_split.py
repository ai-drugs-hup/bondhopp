"""The label cleaning of the regressor's data and the check that compares its replay with the archive.

`lightgbm_cleanlab_sweep.py` turns the raw EGFR table into the 80/20 split that the regressor is trained on, and
`check_split.py` compares such a replay with the archive's `train.csv` and `test.csv`. These tests run both on a small
synthetic table, so they need neither the archive nor a GPU.
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SWEEP = ROOT / "pipelines/reward_model/cleanlab/lightgbm_cleanlab_sweep.py"
CHECK = ROOT / "pipelines/reproduce/check_split.py"


def synthetic_table(n=160, seed=0):
    """Molecules that differ in a few fragments, and a pIC50 that depends on them plus noise."""
    rng = np.random.default_rng(seed)
    heads = ["c1ccccc1", "c1ccncc1", "c1ccsc1", "C1CCCCC1"]
    tails = ["C", "CC", "CCC", "CO", "CCO", "CN", "CCN", "C(=O)O"]
    rows = []
    for i in range(n):
        head, tail = heads[i % len(heads)], tails[(i // len(heads)) % len(tails)]
        smiles = f"{head}{'C' * (i % 3)}{tail}"
        rows.append({"id": f"CHEMBL{1000 + i}", "smiles": smiles,
                     "pIC50": 5.0 + (i % len(heads)) + 0.3 * ((i // len(heads)) % len(tails)) + rng.normal(0, 0.4),
                     "vina_score": -7.0})
    return pd.DataFrame(rows)


def run_sweep(table_csv, out_dir, thresholds="0.5"):
    return subprocess.run([sys.executable, str(SWEEP), "--input_csv", str(table_csv), "--out_dir", str(out_dir),
                           "--thresholds", thresholds, "--n_jobs", "1"], capture_output=True, text=True)


@pytest.fixture(scope="module")
def replay(tmp_path_factory):
    root = tmp_path_factory.mktemp("sweep")
    table = root / "raw.csv"
    synthetic_table().to_csv(table, index=False)
    result = run_sweep(table, root / "out")
    assert result.returncode == 0, result.stdout + result.stderr
    return root


def test_the_split_is_80_20_of_the_kept_compounds(replay):
    folder = replay / "out" / "thresh_0.50"
    train, test = pd.read_csv(folder / "train.csv"), pd.read_csv(folder / "test.csv")
    kept = len(train) + len(test)
    assert 0 < kept <= 160
    assert len(test) == int(np.ceil(0.2 * kept))
    assert set(train["split"]) == {"train"} and set(test["split"]) == {"test"}
    assert not set(train["id"]) & set(test["id"])


def test_every_kept_compound_is_within_the_threshold(replay):
    folder = replay / "out" / "thresh_0.50"
    kept = pd.concat([pd.read_csv(folder / "train.csv"), pd.read_csv(folder / "test.csv")])
    assert (kept["residual"] <= 0.5).all()
    assert np.allclose(kept["residual"], (kept["pIC50"] - kept["oof_pred"]).abs())


def test_a_stricter_threshold_keeps_fewer_compounds(tmp_path):
    table = tmp_path / "raw.csv"
    synthetic_table().to_csv(table, index=False)
    assert run_sweep(table, tmp_path / "out", thresholds="0.3,inf").returncode == 0
    metrics = pd.read_csv(tmp_path / "out" / "threshold_sweep_metrics.csv").set_index("threshold")
    assert metrics.loc["thresh_0.30", "kept"] < metrics.loc["no_filter", "kept"] == 160


def test_two_replays_are_identical(replay, tmp_path):
    table = replay / "raw.csv"
    assert run_sweep(table, tmp_path / "again").returncode == 0
    for name in ("train", "test"):
        first = pd.read_csv(replay / "out" / "thresh_0.50" / f"{name}.csv")
        second = pd.read_csv(tmp_path / "again" / "thresh_0.50" / f"{name}.csv")
        pd.testing.assert_frame_equal(first, second)


def copy_split(source, destination):
    destination.mkdir()
    for name in ("train", "test"):
        pd.read_csv(source / f"{name}.csv").to_csv(destination / f"{name}.csv", index=False)


def check(replay_dir, reference_dir):
    """Exit status and the whole report. A crash also exits with 1, so every test reads the report as well."""
    result = subprocess.run([sys.executable, str(CHECK), "--replay", str(replay_dir), "--reference", str(reference_dir)],
                            capture_output=True, text=True)
    assert "Traceback" not in result.stderr, result.stderr
    return result.returncode, result.stdout + result.stderr


def test_check_split_accepts_an_identical_replay(replay, tmp_path):
    folder = replay / "out" / "thresh_0.50"
    copy_split(folder, tmp_path / "reference")
    status, report = check(folder, tmp_path / "reference")
    assert status == 0
    assert report.count("PASS") == 2 and "MISMATCH" not in report


def test_check_split_rejects_a_compound_moved_between_the_files(replay, tmp_path):
    folder = replay / "out" / "thresh_0.50"
    copy_split(folder, tmp_path / "reference")
    test = pd.read_csv(tmp_path / "reference" / "test.csv")
    test.loc[0, "split"] = "train"
    test.to_csv(tmp_path / "reference" / "test.csv", index=False)
    status, report = check(folder, tmp_path / "reference")
    assert status == 1
    assert "split False" in report and "MISMATCH" in report


def test_check_split_rejects_a_changed_prediction(replay, tmp_path):
    folder = replay / "out" / "thresh_0.50"
    copy_split(folder, tmp_path / "reference")
    train = pd.read_csv(tmp_path / "reference" / "train.csv")
    train.loc[3, "oof_pred"] += 1e-3
    train.to_csv(tmp_path / "reference" / "train.csv", index=False)
    status, report = check(folder, tmp_path / "reference")
    assert status == 1
    assert "max |d oof_pred| 1.0e-03" in report and "MISMATCH" in report


def test_check_split_rejects_a_missing_row(replay, tmp_path):
    folder = replay / "out" / "thresh_0.50"
    copy_split(folder, tmp_path / "reference")
    train = pd.read_csv(tmp_path / "reference" / "train.csv").iloc[1:]
    train.to_csv(tmp_path / "reference" / "train.csv", index=False)
    status, report = check(folder, tmp_path / "reference")
    assert status == 1
    assert "differs from the reference" in report
