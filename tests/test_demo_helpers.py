"""The offline helpers behind demo/BondHopp_demo.ipynb: pocket preparation, weight checks and the viewer page.

Nothing here needs the network, a GPU or a weight file. The model path of the demo (loading a generator, the traced
sampler and its agreement with the paper's sampler) is run by the notebook itself, with `RUN_CHECK`.
"""
import io
import json
from pathlib import Path

import numpy as np
import pytest

from demo import bondhopp_demo as bd


def _atom(rec, serial, name, res, chain, resi, xyz, element, alt=" "):
    return (f"{rec:<6}{serial:>5} {name:<4}{alt}{res:>3} {chain}{resi:>4}    "
            f"{xyz[0]:>8.3f}{xyz[1]:>8.3f}{xyz[2]:>8.3f}  1.00 20.00          {element:>2}")


def _pdb(tmp_path):
    lines = []
    for i, name in enumerate(["N", "CA", "C", "O"]):
        lines.append(_atom("ATOM", i + 1, name, "GLY", "A", 1, (float(i), 0.0, 0.0), name[0]))
    lines.append(_atom("ATOM", 5, "CB", "ALA", "A", 2, (0.0, 3.0, 0.0), "C", alt="A"))
    lines.append(_atom("ATOM", 6, "CB", "ALA", "A", 2, (9.0, 9.0, 9.0), "C", alt="B"))     # second alternate location
    lines.append(_atom("ATOM", 7, "H", "GLY", "A", 1, (0.0, 1.0, 0.0), "H"))              # hydrogen
    lines.append(_atom("ATOM", 8, "CA", "GLY", "B", 1, (30.0, 0.0, 0.0), "C"))            # another chain
    for i in range(8):                                                                    # a ligand of 8 atoms, a 3-atom additive
        lines.append(_atom("HETATM", 20 + i, f"C{i + 1}", "LIG", "A", 100, (1.5 * i, 2.0, 1.0), "C"))
    for i in range(3):
        lines.append(_atom("HETATM", 40 + i, f"O{i + 1}", "GOL", "A", 101, (5.0, 5.0 + i, 5.0), "O"))
    lines.append(_atom("HETATM", 50, "O", "HOH", "A", 200, (2.0, 2.0, 2.0), "O"))
    lines.append("ENDMDL")
    lines.append(_atom("ATOM", 60, "CA", "GLY", "A", 3, (50.0, 0.0, 0.0), "C"))           # after ENDMDL: second model, ignored
    path = tmp_path / "toy.pdb"
    path.write_text("\n".join(lines) + "\n")
    return path


def test_prepare_pocket_keeps_one_chain_and_the_first_alternate_location(tmp_path):
    pocket = bd.prepare_pocket(_pdb(tmp_path), chain="A", out_dir=tmp_path / "out", pdb_id="toy")
    atoms = [l for l in pocket.receptor_pdb.read_text().splitlines() if l.startswith("ATOM")]
    assert len(atoms) == 5                                    # four glycine atoms and one alanine CB, no H, no chain B, no 2nd model
    assert not any(l[21] == "B" for l in atoms)
    assert not any("9.000" in l[30:54] for l in atoms)        # the B alternate location is gone
    assert pocket.donor_name.startswith("LIG") and pocket.n_donor_atoms == 8       # the larger group, not the 3-atom additive
    assert np.allclose(pocket.center[1:], [2.0, 1.0])


def test_prepare_pocket_names_the_ligand_it_is_asked_for(tmp_path):
    with pytest.raises(ValueError, match="no ligand XYZ"):
        bd.prepare_pocket(_pdb(tmp_path), chain="A", ligand_resname="XYZ", out_dir=tmp_path / "out")


def test_prepare_pocket_without_a_ligand_needs_a_centre(tmp_path):
    path = _pdb(tmp_path)
    text = "\n".join(l for l in path.read_text().splitlines() if not l.startswith("HETATM")) + "\n"
    path.write_text(text)
    with pytest.raises(ValueError, match="center"):
        bd.prepare_pocket(path, chain="A", out_dir=tmp_path / "out")
    pocket = bd.prepare_pocket(path, chain="A", center=(1.0, 2.0, 3.0), out_dir=tmp_path / "out2")
    assert pocket.n_donor_atoms == 16 and pocket.donor_name == "pseudo-atoms"
    assert np.linalg.norm(pocket.center - np.array([1.0, 2.0, 3.0])) < 2.5


def test_prepare_pocket_refuses_a_chain_without_protein(tmp_path):
    with pytest.raises(ValueError, match="no protein atoms of chain Z"):
        bd.prepare_pocket(_pdb(tmp_path), chain="Z", out_dir=tmp_path / "out")


def test_connected_from_bonds():
    assert bd.connected_from_bonds(3, [(0, 1, 1), (1, 2, 2)])
    assert not bd.connected_from_bonds(4, [(0, 1, 1), (2, 3, 1)])
    assert not bd.connected_from_bonds(0, [])
    assert bd.connected_from_bonds(1, [])


def test_get_weight_checks_the_md5_and_the_name(tmp_path):
    name = "pretrain_pdbbind"
    folder = tmp_path / "w" / name
    folder.mkdir(parents=True)
    (folder / f"bondhopp_{name}.pt").write_bytes(b"not a checkpoint")
    with pytest.raises(ValueError, match="differs from the released"):
        bd.get_weight(name, weights_dir=tmp_path / "w")
    with pytest.raises(KeyError):
        bd.get_weight("pic50_regressor", weights_dir=tmp_path / "w")
    with pytest.raises(FileNotFoundError):
        bd.get_weight("rl_phase2_round100", weights_dir=tmp_path / "w")


def test_get_weight_finds_the_file_in_the_weights_folder_or_in_a_local_one(tmp_path, monkeypatch):
    import hashlib
    monkeypatch.setitem(bd.GENERATORS, "pretrain_pdbbind", hashlib.md5(b"weights").hexdigest())
    for root in ("w", "mine"):
        folder = tmp_path / root / "pretrain_pdbbind"
        folder.mkdir(parents=True)
        (folder / "bondhopp_pretrain_pdbbind.pt").write_bytes(b"weights")
    path = bd.get_weight("pretrain_pdbbind", weights_dir=tmp_path / "w")
    assert path == tmp_path / "w" / "pretrain_pdbbind" / "bondhopp_pretrain_pdbbind.pt"
    assert bd.get_weight("pretrain_pdbbind", weights_dir=tmp_path / "w", local_dir=tmp_path / "mine").parts[-3] == "mine"


def test_get_weight_names_the_way_back_when_the_file_is_missing_or_damaged(tmp_path):
    with pytest.raises(FileNotFoundError, match="git checkout -- weights.*LOCAL_WEIGHTS_DIR"):
        bd.get_weight("pretrain_pdbbind", weights_dir=tmp_path / "absent")
    folder = tmp_path / "w" / "pretrain_pdbbind"
    folder.mkdir(parents=True)
    (folder / "bondhopp_pretrain_pdbbind.pt").write_bytes(b"an html error page")
    with pytest.raises(ValueError, match="differs from the released.*git checkout -- weights"):
        bd.get_weight("pretrain_pdbbind", weights_dir=tmp_path / "w")


def test_fetch_pdb_rejects_a_page_that_is_not_a_pdb_file(tmp_path, monkeypatch):
    monkeypatch.setattr(bd.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(b"<html>rate limited</html>"))
    with pytest.raises(ValueError, match="not a PDB file"):
        bd.fetch_pdb("1ABC", tmp_path)
    assert not (tmp_path / "1ABC.pdb").exists()


def test_viewer_html_embeds_the_payload_and_leaves_no_placeholder():
    payload = {"pdb": "ATOM\nEND\n", "hinge": None, "colours": {"C": "#000000"}, "sigmas": [80.0, 0.002],
               "mols": [{"label": "molecule 1", "elements": ["C"], "pos": [[0, 0, 0]], "bonds_pred": [], "bonds_obabel": None}]}
    html = bd.viewer_html(payload, trajectory=False, uid="t1")
    assert "__" not in html.replace("__proto__", "")
    assert json.dumps(payload) in html and 'id="t1view"' in html
    assert 'display:none' in html                              # no trajectory controls without a trajectory
    assert 'display:block' in bd.viewer_html(payload, trajectory=True, uid="t2")


def test_compare_table_reports_rates_over_all_molecules_and_means_over_valid_ones():
    import pandas as pd
    tb = pd.DataFrame({"valid": [True, True, False, True], "single_fragment": [True, False, False, True],
                       "bonds_connected": [True, True, False, False], "QED": [0.5, 0.3, np.nan, 0.7],
                       "SA": [3.0, 4.0, np.nan, 5.0], "min_dist_to_protein_A": [2.0, 3.0, 2.5, 2.5]})
    out = bd.compare_table({"a": tb, "b": tb.iloc[:2]})
    assert out.loc["molecules", "a"] == 4 and out.loc["valid, %", "a"] == 75.0
    assert out.loc["single fragment, %", "a"] == 50.0 and out.loc["bond head connects all atoms, %", "a"] == 50.0
    assert np.isclose(out.loc["QED, mean of valid", "a"], 0.5) and np.isclose(out.loc["SA score, mean of valid", "a"], 4.0)
    assert np.isclose(out.loc["normalised SA, mean of valid", "a"], (7 / 9 + 6 / 9 + 5 / 9) / 3)
    assert out.loc["valid, %", "b"] == 100.0 and list(out.columns) == ["a", "b"]
