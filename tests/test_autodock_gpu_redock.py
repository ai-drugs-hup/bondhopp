"""Verify the redock script fails cleanly instead of fabricating fallback poses.

Tests cover missing grids, unparseable docking logs, explicit receptor grid selection, and non-silent
resume behaviour. Docking itself is injected so these tests need neither AutoDock-GPU nor a GPU.
"""
import csv
import json
import sys
from pathlib import Path

import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipelines.data.docking.autodock_gpu_redock import (
    Config,
    DockingError,
    claim_output_root,
    folder_name,
    process_ligand,
    select_best_pose,
    write_summary,
)


def _cfg(tmp_path, **kw):
    fld = tmp_path / "receptor.maps.fld"
    fld.write_text("# grid\n")
    return Config(receptor_fld=str(fld), output_root=str(tmp_path / "out"), nrun=10, seed=42,
                  devnums=(1,), timeout=60, **kw)


def _posed_mol(smiles="CCO"):
    """A stand-in for a docked pose: a 3D molecule carrying the SD properties the script writes."""
    m = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(m, randomSeed=1) == 0
    return Chem.RemoveHs(m)


def _fake_dock(mol_3d, cfg, devnum):
    return _posed_mol(), -8.38, 12, 20


def _failing_dock(mol_3d, cfg, devnum):
    raise DockingError("autodock_gpu exited 1: no CUDA device")


# --- pose selection -------------------------------------------------------------------------------

def test_best_pose_is_the_lowest_energy_not_the_first():
    # Meeko returns poses in RUN order, so index 0 is run 1 -- here the fourth best of six.
    energies = [-8.33, -8.32, -8.36, -8.38, -8.34, -8.38]
    assert select_best_pose(energies) == 3          # ties go to the earlier run


def test_best_pose_rejects_empty_and_non_finite():
    with pytest.raises(DockingError):
        select_best_pose([])
    with pytest.raises(DockingError):
        select_best_pose([-8.0, float("nan")])      # argmin would silently return the NaN


# --- the output-folder guard ----------------------------------------------------------------------

def test_a_fresh_output_root_is_claimed_and_reusable_with_the_same_receptor(tmp_path):
    cfg = _cfg(tmp_path)
    claim_output_root(cfg)
    info = json.loads((Path(cfg.output_root) / "RUN_INFO.json").read_text())
    assert info["receptor_fld"] == cfg.receptor_fld
    claim_output_root(cfg)                           # resuming the same run is fine


def test_an_output_root_from_another_receptor_is_refused(tmp_path):
    cfg = _cfg(tmp_path)
    claim_output_root(cfg)
    Path(cfg.receptor_fld).write_text("# a different grid\n")
    with pytest.raises(SystemExit):
        claim_output_root(cfg)


def test_a_missing_grid_is_an_error_not_a_fallback(tmp_path):
    cfg = _cfg(tmp_path)
    Path(cfg.receptor_fld).unlink()
    with pytest.raises(FileNotFoundError):
        claim_output_root(cfg)


# --- no invented poses ----------------------------------------------------------------------------

def test_success_writes_the_pose_with_its_energy_and_run(tmp_path):
    cfg = _cfg(tmp_path)
    claim_output_root(cfg)
    out = process_ligand("1714", "CCO", cfg, dock=_fake_dock)
    assert out.status == "ok" and out.dG == -8.38 and out.run == 12
    sdf = Path(cfg.output_root) / "CHEMBL1714" / "ligand.sdf"
    m = next(iter(Chem.SDMolSupplier(str(sdf))))
    assert float(m.GetProp("autodock_dG")) == -8.38 and int(m.GetProp("autodock_run")) == 12


def test_a_docking_failure_writes_no_ligand_file(tmp_path):
    cfg = _cfg(tmp_path)
    claim_output_root(cfg)
    out = process_ligand("1714", "CCO", cfg, dock=_failing_dock)
    assert out.status == "failed" and "no CUDA device" in out.reason
    assert not (Path(cfg.output_root) / "CHEMBL1714" / "ligand.sdf").exists()


def test_an_unparseable_smiles_is_a_recorded_failure_not_a_skip(tmp_path):
    cfg = _cfg(tmp_path)
    claim_output_root(cfg)
    out = process_ligand("7", "this is not smiles", cfg, dock=_fake_dock)
    assert out.status == "failed" and out.reason.startswith("invalid_smiles")
    assert not (Path(cfg.output_root) / "CHEMBL7" / "ligand.sdf").exists()


def test_a_pose_already_on_disk_is_reported_as_cached_with_its_energy(tmp_path):
    cfg = _cfg(tmp_path)
    claim_output_root(cfg)
    process_ligand("1714", "CCO", cfg, dock=_fake_dock)
    again = process_ligand("1714", "CCO", cfg, dock=_failing_dock)   # would fail if it re-docked
    assert again.status == "cached" and again.dG == -8.38


# --- bookkeeping ----------------------------------------------------------------------------------

def test_folder_name_keeps_the_chembl_convention():
    assert folder_name("1714") == "CHEMBL1714"
    assert folder_name("CHEMBL25") == "CHEMBL25"


def test_summary_records_every_ligand_and_the_failure_rate(tmp_path):
    cfg = _cfg(tmp_path)
    claim_output_root(cfg)
    outs = [process_ligand("1", "CCO", cfg, dock=_fake_dock),
            process_ligand("2", "CCN", cfg, dock=_failing_dock),
            process_ligand("3", "bad smiles", cfg, dock=_fake_dock)]
    rate = write_summary(cfg, outs)
    assert rate == pytest.approx(2 / 3)
    rows = list(csv.DictReader(open(Path(cfg.output_root) / "redock_summary.csv")))
    assert [r["status"] for r in rows] == ["ok", "failed", "failed"]
    assert {r["id"] for r in rows} == {"1", "2", "3"}
