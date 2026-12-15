"""Re-dock a CSV of (id, smiles, ...) into ONE receptor grid with AutoDock-GPU.

Per ligand: ETKDG embedding (seed 42) -> MMFF94 -> Meeko PDBQT -> AutoDock-GPU -> the LOWEST-ENERGY
pose, written to ``<output-root>/<CHEMBL id>/ligand.sdf`` with ``autodock_dG`` and ``autodock_run``.

A ligand that cannot be embedded, prepared, docked or parsed is a recorded failure in ``redock_summary.csv`` 
and gets no ``ligand.sdf``. (The first version copied the
undocked RDKit conformer to ``ligand.sdf`` whenever the grid was missing or the log did not parse.)

Meeko returns DLG poses in RUN order, so pose 0 is run 1, not the best one; the first version wrote
that. Here the pose is chosen by free energy.

    python pipelines/data/docking/autodock_gpu_redock.py \
        --csv .../regression_dataset.csv --receptor-fld .../receptor_grids_5cav/receptor.maps.fld \
        --output-root .../autodock_dataset_5cav/raw --devnums 1,2

Run it from the ``bondhopp`` conda env (or with that env's bin first on PATH): the ligand is prepared
with the ``mk_prepare_ligand.py`` that sits next to the running interpreter, so the Meeko version is
the env's pinned one and not whatever a system install provides.
"""
import argparse
import hashlib
import json
import logging
import multiprocessing as mp
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from utils.docking_backends import autodock_gpu_bin, require_meeko  # noqa: E402

LOG = logging.getLogger("autodock_gpu_redock")


class DockingError(RuntimeError):
    """One ligand could not be turned into a docked pose. The reason is kept, never swallowed."""


@dataclass(frozen=True)
class Config:
    receptor_fld: str
    output_root: str
    nrun: int = 10
    seed: int = 42
    devnums: Sequence[int] = (1,)
    timeout: int = 300


@dataclass
class Outcome:
    lig_id: str
    status: str                       # ok | cached | failed
    reason: str = ""
    dG: Optional[float] = None
    run: Optional[int] = None
    n_runs: Optional[int] = None


def folder_name(lig_id: str) -> str:
    lig_id = str(lig_id)
    return f"CHEMBL{lig_id}" if lig_id.isdigit() else lig_id


def select_best_pose(free_energies: Sequence[float]) -> int:
    """Index of the lowest free energy; ties go to the earlier run."""
    e = np.asarray(free_energies, dtype=float)
    if e.size == 0:
        raise DockingError("no_poses")
    if not np.isfinite(e).all():
        raise DockingError("non_finite_free_energy")
    return int(np.argmin(e))


def claim_output_root(cfg: Config) -> None:
    """Bind the output folder to one grid, so a rerun against another receptor cannot skip everything."""
    fld = Path(cfg.receptor_fld)
    if not fld.is_file():
        raise FileNotFoundError(f"receptor grid not found: {fld}")
    root = Path(cfg.output_root)
    root.mkdir(parents=True, exist_ok=True)
    md5 = hashlib.md5(fld.read_bytes()).hexdigest()
    info_path = root / "RUN_INFO.json"
    if info_path.exists():
        old = json.loads(info_path.read_text())
        if old.get("receptor_fld_md5") != md5:
            raise SystemExit(
                f"{root} was docked against a different grid (md5 {old.get('receptor_fld_md5')}, "
                f"now {md5}). Use a new --output-root; reusing it would skip every existing pose.")
        return
    info_path.write_text(json.dumps({
        "receptor_fld": str(fld), "receptor_fld_md5": md5, "nrun": cfg.nrun, "seed": cfg.seed,
        "selection": "lowest free energy of the runs",
    }, indent=2))


def _mk_prepare_ligand() -> str:
    """The env's own mk_prepare_ligand.py: keeps Meeko at the pinned version, whatever PATH says."""
    beside = Path(sys.executable).parent / "mk_prepare_ligand.py"
    found = str(beside) if beside.exists() else shutil.which("mk_prepare_ligand.py")
    if not found:
        raise RuntimeError("mk_prepare_ligand.py not found next to the interpreter or on PATH")
    return found


def _run(cmd: list, cwd: Path, timeout: int, what: str) -> None:
    try:
        proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise DockingError(f"{what} timed out after {timeout}s") from exc
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-1:]
        raise DockingError(f"{what} exited {proc.returncode}: {tail[0] if tail else 'no output'}")


def embed_ligand(smiles: str, seed: int):
    """(mol_with_Hs_and_3D, mmff_note). Raises DockingError('invalid_smiles' | 'embed_failed')."""
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        raise DockingError(f"invalid_smiles: {smiles!r}")
    mol = Chem.AddHs(mol)
    if AllChem.EmbedMolecule(mol, randomSeed=seed) != 0:
        raise DockingError("embed_failed")
    note = ""
    try:
        if AllChem.MMFFOptimizeMolecule(mol, maxIters=1000) != 0:
            note = "mmff_not_converged"
    except (ValueError, RuntimeError) as exc:
        note = f"mmff_unavailable: {exc}"      # AutoDock-GPU samples torsions, so this is not fatal
    return mol, note


def dock_with_autodock_gpu(mol_3d, cfg: Config, devnum: int):
    """(mol_with_best_pose, dG, run_number, n_runs) from a real AutoDock-GPU run."""
    require_meeko()
    from meeko import PDBQTMolecule, RDKitMolCreate

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        sdf, pdbqt = tmp / "ligand.sdf", tmp / "ligand.pdbqt"
        writer = Chem.SDWriter(str(sdf))
        writer.write(mol_3d)
        writer.close()
        _run([_mk_prepare_ligand(), "-i", str(sdf), "-o", str(pdbqt)], tmp, cfg.timeout, "mk_prepare_ligand")
        if not pdbqt.exists():
            raise DockingError("mk_prepare_ligand wrote no pdbqt")
        _run([autodock_gpu_bin(), "-ffile", cfg.receptor_fld, "-lfile", str(pdbqt),
              "-nrun", str(cfg.nrun), "-devnum", str(devnum), "-resnam", str(tmp / "docked")],
             tmp, cfg.timeout, "autodock_gpu")
        dlg = tmp / "docked.dlg"
        if not dlg.exists():
            raise DockingError("autodock_gpu wrote no dlg")
        try:
            pm = PDBQTMolecule(dlg.read_text(encoding="latin-1"), is_dlg=True)
            mols = RDKitMolCreate.from_pdbqt_mol(pm)
        except Exception as exc:                    # Meeko raises assorted types; keep the reason
            raise DockingError(f"meeko_parse: {type(exc).__name__}: {exc}") from exc
        if not mols or mols[0] is None:
            raise DockingError("meeko_returned_no_molecule")
        posed = mols[0]
        confs = list(posed.GetConformers())
        energies = [pm[i].score for i in range(len(confs))]
        best = select_best_pose(energies)
        out = Chem.Mol(posed)
        out.RemoveAllConformers()
        out.AddConformer(Chem.Conformer(confs[best]), assignId=True)
        return out, float(energies[best]), best + 1, len(confs)


def _read_cached(sdf: Path) -> Outcome:
    mol = next(iter(Chem.SDMolSupplier(str(sdf), removeHs=False)), None)
    if mol is None or not mol.HasProp("autodock_dG"):
        return Outcome(sdf.parent.name, "cached", "no autodock_dG in file")
    return Outcome(sdf.parent.name, "cached", "", float(mol.GetProp("autodock_dG")),
                   int(mol.GetProp("autodock_run")))


def process_ligand(lig_id: str, smiles: str, cfg: Config, devnum: int = 1,
                   dock: Callable = dock_with_autodock_gpu) -> Outcome:
    lig_id = str(lig_id)
    out_dir = Path(cfg.output_root) / folder_name(lig_id)
    final = out_dir / "ligand.sdf"
    if final.exists():
        cached = _read_cached(final)
        cached.lig_id = lig_id
        return cached
    try:
        mol_3d, note = embed_ligand(smiles, cfg.seed)
        posed, dG, run, n_runs = dock(mol_3d, cfg, devnum)
    except DockingError as exc:
        return Outcome(lig_id, "failed", str(exc))
    out_dir.mkdir(parents=True, exist_ok=True)
    posed.SetProp("_Name", lig_id)
    posed.SetProp("autodock_dG", f"{dG:.3f}")
    posed.SetProp("autodock_run", str(run))
    partial = out_dir / "ligand.sdf.partial"
    writer = Chem.SDWriter(str(partial))
    writer.write(posed)
    writer.close()
    partial.replace(final)
    return Outcome(lig_id, "ok", note, dG, run, n_runs)


def write_summary(cfg: Config, outcomes: Sequence[Outcome]) -> float:
    """Write redock_summary.csv; return the failure rate."""
    path = Path(cfg.output_root) / "redock_summary.csv"
    df = pd.DataFrame([o.__dict__ for o in outcomes]).rename(columns={"lig_id": "id"})
    df.to_csv(path, index=False)
    return float((df["status"] == "failed").mean()) if len(df) else 1.0


def _worker(job):
    i, lig_id, smiles, cfg = job
    devnum = cfg.devnums[i % len(cfg.devnums)]
    try:
        return process_ligand(lig_id, smiles, cfg, devnum)
    except Exception as exc:                        # a bug must fail ONE row loudly, not the pool silently
        LOG.exception("unexpected error on %s", lig_id)
        return Outcome(str(lig_id), "failed", f"unexpected: {type(exc).__name__}: {exc}")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", required=True, help="CSV with columns id, smiles")
    p.add_argument("--receptor-fld", required=True, help="AutoGrid receptor.maps.fld")
    p.add_argument("--output-root", required=True, help="one folder per receptor; bound to the grid by md5")
    p.add_argument("--nrun", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 4))
    p.add_argument("--devnums", default="1", help="comma-separated 1-based GPU numbers to spread over")
    p.add_argument("--limit", type=int, default=None, help="dock only the first N rows (smoke test)")
    p.add_argument("--timeout", type=int, default=300, help="seconds per external command")
    p.add_argument("--max-failure-rate", type=float, default=0.10)
    return p.parse_args(argv)


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    cfg = Config(receptor_fld=str(Path(args.receptor_fld).resolve()), output_root=str(Path(args.output_root).resolve()),
                 nrun=args.nrun, seed=args.seed, devnums=tuple(int(x) for x in args.devnums.split(",")),
                 timeout=args.timeout)
    claim_output_root(cfg)
    autodock_gpu_bin()                              # raises now, not once per ligand
    _mk_prepare_ligand()

    df = pd.read_csv(args.csv)
    if args.limit:
        df = df.head(args.limit)
    jobs = [(i, r.id, r.smiles, cfg) for i, r in enumerate(df.itertuples(index=False))]
    LOG.info("docking %d ligands into %s on %d workers, GPUs %s", len(jobs), cfg.receptor_fld,
             args.workers, cfg.devnums)

    outcomes = []
    with mp.Pool(args.workers) as pool:
        for k, out in enumerate(pool.imap(_worker, jobs, chunksize=4), 1):
            outcomes.append(out)
            if k % 250 == 0 or k == len(jobs):
                bad = sum(o.status == "failed" for o in outcomes)
                LOG.info("%d/%d done, %d failed", k, len(jobs), bad)

    rate = write_summary(cfg, outcomes)
    n_fail = sum(o.status == "failed" for o in outcomes)
    LOG.info("finished: %d ok/cached, %d failed (rate %.4f); summary %s", len(outcomes) - n_fail,
             n_fail, rate, Path(cfg.output_root) / "redock_summary.csv")
    if rate > args.max_failure_rate:
        LOG.error("failure rate %.4f exceeds --max-failure-rate %.4f", rate, args.max_failure_rate)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
