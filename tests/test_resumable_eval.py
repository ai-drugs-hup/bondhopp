"""Evaluation stages must survive a power cut: nothing already computed is recomputed, nothing is half-written.

Two of our workstations lost power four times in one week. A generation + docking evaluation of one checkpoint
takes hours and used to write its results only at the end, so each cut cost the whole run. These tests pin the
contract of the three building blocks (`pipelines/consistency/resumable_io.py`):

  * a file is either the old complete version or the new complete version, never a torn one;
  * an append-only journal survives a cut in the middle of a line, and refuses a journal made for other inputs;
  * a chunk cache recomputes only the chunks that are missing, and refuses a cache made for other inputs;
"""
import json
import os
import pickle
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipelines.consistency import resumable_io as rio  # noqa: E402


# --------------------------------------------------------------------------- atomic writes

def test_atomic_write_replaces_a_file_whole(tmp_path):
    target = tmp_path / "summary.json"
    target.write_text("old")
    rio.atomic_write_text(target, "new")
    assert target.read_text() == "new"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["summary.json"], "a temporary file was left behind"


def test_a_failed_write_leaves_the_old_file_intact(tmp_path, monkeypatch):
    target = tmp_path / "summary.json"
    target.write_text("old")

    def power_cut(*_a, **_k):
        raise OSError("power cut between writing and renaming")

    monkeypatch.setattr(os, "replace", power_cut)
    with pytest.raises(OSError):
        rio.atomic_write_text(target, "new")
    assert target.read_text() == "old", "the target must never hold a half-written replacement"


def test_atomic_write_forces_the_data_to_disk_before_renaming(tmp_path, monkeypatch):
    """Rename without fsync is how a cut leaves a zero-byte file under the final name (seen on one of our workstations)."""
    order = []
    real_fsync, real_replace = os.fsync, os.replace
    monkeypatch.setattr(os, "fsync", lambda fd: (order.append("fsync"), real_fsync(fd))[1])
    monkeypatch.setattr(os, "replace", lambda a, b: (order.append("replace"), real_replace(a, b))[1])
    rio.atomic_write_text(tmp_path / "x.txt", "data")
    assert order.index("fsync") < order.index("replace")


# --------------------------------------------------------------------------- journal

def test_journal_round_trips_records(tmp_path):
    j = rio.Journal(tmp_path / "j.jsonl", {"run": "a"})
    j.append({"i": 0, "ok": True})
    j.append({"i": 1, "ok": False})
    again = rio.Journal(tmp_path / "j.jsonl", {"run": "a"})
    assert again.records == [{"i": 0, "ok": True}, {"i": 1, "ok": False}]


def test_journal_syncs_every_append(tmp_path, monkeypatch):
    calls = []
    real = os.fsync
    monkeypatch.setattr(os, "fsync", lambda fd: (calls.append(1), real(fd))[1])
    j = rio.Journal(tmp_path / "j.jsonl", {"run": "a"})
    before = len(calls)
    j.append({"i": 0})
    j.append({"i": 1})
    assert len(calls) - before == 2


def test_journal_drops_a_line_torn_by_a_power_cut_and_stays_appendable(tmp_path):
    path = tmp_path / "j.jsonl"
    j = rio.Journal(path, {"run": "a"})
    j.append({"i": 0})
    j.append({"i": 1})
    with open(path, "a", encoding="utf-8") as fh:
        fh.write('{"i": 2, "ok"')                                   # the cut: no closing brace, no newline
    again = rio.Journal(path, {"run": "a"})
    assert again.records == [{"i": 0}, {"i": 1}]
    again.append({"i": 2})
    assert rio.Journal(path, {"run": "a"}).records == [{"i": 0}, {"i": 1}, {"i": 2}], \
        "the torn bytes must be removed, or the next append is glued onto them"


def test_journal_refuses_corruption_that_is_not_the_tail(tmp_path):
    path = tmp_path / "j.jsonl"
    j = rio.Journal(path, {"run": "a"})
    j.append({"i": 0})
    j.append({"i": 1})
    lines = path.read_text().splitlines()
    lines[1] = "{not json"
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(rio.JournalCorrupt):
        rio.Journal(path, {"run": "a"})


def test_journal_refuses_a_header_made_for_other_inputs(tmp_path):
    rio.Journal(tmp_path / "j.jsonl", {"run": "a"}).append({"i": 0})
    with pytest.raises(rio.ResumeMismatch):
        rio.Journal(tmp_path / "j.jsonl", {"run": "b"})


# --------------------------------------------------------------------------- chunk cache

def test_chunk_cache_round_trip_and_miss(tmp_path):
    c = rio.ChunkCache(tmp_path / "cache", "fp1")
    assert c.get("a") is None
    c.put("a", {"x": [1, 2, 3]})
    assert rio.ChunkCache(tmp_path / "cache", "fp1").get("a") == {"x": [1, 2, 3]}


def test_chunk_cache_refuses_a_fingerprint_for_other_inputs(tmp_path):
    rio.ChunkCache(tmp_path / "cache", "fp1").put("a", 1)
    with pytest.raises(rio.ResumeMismatch):
        rio.ChunkCache(tmp_path / "cache", "fp2")


def test_chunk_cache_treats_an_unreadable_chunk_as_missing(tmp_path):
    c = rio.ChunkCache(tmp_path / "cache", "fp1")
    c.put("a", list(range(1000)))
    p = next(q for q in (tmp_path / "cache").iterdir() if q.name != "manifest.json")
    p.write_bytes(p.read_bytes()[:10])                               # truncated
    assert c.get("a") is None


def test_cached_map_chunks_matches_a_plain_map(tmp_path):
    items = list(range(23))
    out = rio.cached_map_chunks(rio.ChunkCache(tmp_path / "c", "f"), "dock", items, lambda ch: [i * 2 for i in ch], 5)
    assert out == [i * 2 for i in items]


def test_cached_map_chunks_recomputes_only_the_missing_chunks(tmp_path):
    items = list(range(23))
    cache = rio.ChunkCache(tmp_path / "c", "f")
    seen = []

    def work(chunk):
        if chunk[0] == 15 and not seen_cut:
            raise KeyboardInterrupt("power cut")
        seen.append(tuple(chunk))
        return [i * 2 for i in chunk]

    seen_cut = False
    with pytest.raises(KeyboardInterrupt):
        rio.cached_map_chunks(cache, "dock", items, work, 5)
    assert seen == [(0, 1, 2, 3, 4), (5, 6, 7, 8, 9), (10, 11, 12, 13, 14)]

    seen.clear()
    seen_cut = True
    out = rio.cached_map_chunks(rio.ChunkCache(tmp_path / "c", "f"), "dock", items, work, 5)
    assert out == [i * 2 for i in items]
    assert seen == [(15, 16, 17, 18, 19), (20, 21, 22)], "finished chunks were recomputed"


def test_cached_map_chunks_rejects_a_worker_that_returns_the_wrong_count(tmp_path):
    with pytest.raises(ValueError):
        rio.cached_map_chunks(rio.ChunkCache(tmp_path / "c", "f"), "d", [1, 2, 3], lambda ch: ch[:-1], 3)


def test_fingerprint_depends_on_content_not_on_key_order():
    assert rio.fingerprint({"a": 1, "b": [1, 2]}) == rio.fingerprint({"b": [1, 2], "a": 1})
    assert rio.fingerprint({"a": 1}) != rio.fingerprint({"a": 2})


def test_rdkit_molecules_survive_the_cache_with_their_properties(tmp_path):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    m = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    AllChem.EmbedMolecule(m, randomSeed=1)
    m.SetProp("tag", "kept")
    m.GetAtomWithIdx(0).SetProp("name", "C1")
    c = rio.ChunkCache(tmp_path / "c", "f")
    c.put("m", {"mols": [m, None]})
    back = c.get("m")["mols"]
    assert back[1] is None
    assert back[0].GetProp("tag") == "kept" and back[0].GetAtomWithIdx(0).GetProp("name") == "C1"
    assert back[0].GetNumConformers() == 1
    assert Chem.MolToSmiles(back[0]) == Chem.MolToSmiles(m)


def test_cached_molecules_keep_their_coordinates_bit_for_bit(tmp_path):
    """RDKit pickles coordinates as float32 unless told otherwise. A replayed batch then differs from the generated one
    in the 7th digit, which changes any digest of the pose (the docking cache fingerprint did exactly that)."""
    import numpy as np
    from rdkit import Chem
    from rdkit.Chem import AllChem
    m = Chem.AddHs(Chem.MolFromSmiles("CCOC(=O)c1ccccc1N"))
    AllChem.EmbedMolecule(m, randomSeed=3)

    def pos(mol):
        c = mol.GetConformer()
        return np.array([[c.GetAtomPosition(i).x, c.GetAtomPosition(i).y, c.GetAtomPosition(i).z]
                         for i in range(mol.GetNumAtoms())])

    c = rio.ChunkCache(tmp_path / "c", "f")
    c.put("m", {"mols": [m]})
    back = c.get("m")["mols"][0]
    assert np.array_equal(pos(m), pos(back)), f"max drift {np.abs(pos(m) - pos(back)).max():.2e} A"
