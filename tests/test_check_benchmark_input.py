"""pipelines/reproduce/check_benchmark.py scores a run only if its molecule table is the one that its summary was computed from.

The table feeds several printed metrics (validity, connectivity, diversity, SA, QED) and the summary feeds the others, so a table that
was cut after the run could pass every other check and still be scored. The merge of the shards checks the table against its shards;
this is the check at the point of use.
"""
import csv
import json
import logging
import sys

import pytest

from pipelines.reproduce import check_benchmark, run_identity


def _run(folder, rows, counted="absent"):
    metrics = {} if counted == "absent" else {"n_generated": counted}
    (folder / "summary.json").write_text(json.dumps({"config": {}, "metrics": metrics}))
    lines = ["rep,pocket,smiles,valid"] + [f"{i // 3},p{i % 3},CCO,1" for i in range(rows)]
    (folder / "per_molecule.csv").write_text("\n".join(lines) + "\n")
    return folder


def test_a_table_with_the_counted_attempts_is_read(tmp_path):
    summary, pockets = check_benchmark.read_run(_run(tmp_path, 6, 6))
    assert summary["n_generated"] == 6 and sorted(pockets) == ["p0", "p1", "p2"]
    assert sum(pocket["attempts"] for pocket in pockets.values()) == 6


def test_a_table_that_was_cut_after_the_run_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="per_molecule.csv has 5 rows and summary.json counts 6 attempts"):
        check_benchmark.read_run(_run(tmp_path, 5, 6))


def test_a_table_with_more_rows_than_counted_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="has 7 rows and summary.json counts 6 attempts"):
        check_benchmark.read_run(_run(tmp_path, 7, 6))


def test_a_summary_that_does_not_count_its_attempts_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="counts None attempts"):
        check_benchmark.read_run(_run(tmp_path, 6))


# --- the Vina column is the energies of whatever docked the molecules ---------------------------------------------------------------

def _docked_run(folder, **config):
    """Three pockets with two attempts each, every attempt a valid molecule with the docking energy -7.92 in `dock_dG`."""
    folder.mkdir()
    (folder / "summary.json").write_text(json.dumps({"config": config, "metrics": {"n_generated": 6, "Novelty": 1.0}}))
    lines = ["rep,pocket,smiles,valid,dock_dG"] + [f"{i // 3},p{i % 3},CCO,1,-7.92" for i in range(6)]
    (folder / "per_molecule.csv").write_text("\n".join(lines) + "\n")
    return folder


def _score_vina(tmp_path, monkeypatch, **config):
    """check_benchmark.py on one docked run against a table that holds only the Vina row. Returns the exit status and the rows."""
    run = _docked_run(tmp_path / "run", **config)
    expected = tmp_path / "expected.csv"
    expected.write_text("metric,printed,half_unit\ndock_vina,-7.92,0.005\n")
    out = tmp_path / "check.csv"
    monkeypatch.setattr(sys, "argv", ["check_benchmark.py", "--expected", str(expected), "--run", str(run), "--out", str(out)])
    status = check_benchmark.main()
    return status, {row["metric"]: row for row in csv.DictReader(open(out, newline=""))}


def test_the_vina_column_is_scored_from_a_run_docked_with_the_benchmarks_protocol(tmp_path, monkeypatch):
    status, rows = _score_vina(tmp_path, monkeypatch, dock=True, **run_identity.DOCKING)
    assert status == 0 and rows["dock_vina"]["verdict"] == "PASS" and rows["dock_vina"]["n_scored"] == "6"


@pytest.mark.parametrize("config", [
    {"dock": True, **{**run_identity.DOCKING, "dock_engine": "autodock_gpu"}},
    {"dock": True, **{**run_identity.DOCKING, "dock_nrun": 20}},
    {"dock": True, **{**run_identity.DOCKING, "dock_exhaustiveness": 32}},
    {"dock": False, **run_identity.DOCKING},
    {"dock": True},
    {},
], ids=["another engine", "another number of poses", "another exhaustiveness", "no docking recorded", "no protocol recorded",
        "no config at all"])
def test_the_vina_column_is_not_scored_from_energies_that_the_benchmarks_protocol_did_not_make(tmp_path, monkeypatch, caplog, config):
    """The evaluator writes the energies of any engine to the same dock_dG column. A docked run is accepted for a call that does not
    ask for the docking, so the scorer has to refuse to read that column as the printed Vina value on its own."""
    with caplog.at_level(logging.INFO, logger="check_benchmark"):
        status, rows = _score_vina(tmp_path, monkeypatch, **config)
    assert rows["dock_vina"]["verdict"] == "NOT COMPUTED" and rows["dock_vina"]["n_scored"] == ""
    assert status == 3
    assert "dock_vina is not scored" in caplog.text
