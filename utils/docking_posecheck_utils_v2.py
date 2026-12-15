import os
import shlex
import subprocess
import uuid
from pathlib import Path
from queue import Empty, Queue
from threading import Lock, Thread
from typing import Any, List, Optional

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from tqdm import tqdm


def cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    try:
        return cfg[key]
    except Exception:
        return getattr(cfg, key, default)


def _run_commands(commands: List[str], cwd: Optional[str] = None) -> str:
    commands_str = " && ".join(commands)
    proc = subprocess.run(
        ["/bin/bash", "-lc", commands_str],
        text=True,
        capture_output=True,
        cwd=cwd,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed with return code {proc.returncode}\n"
            f"Command: {commands_str}\n"
            f"STDOUT:\n{proc.stdout}\n"
            f"STDERR:\n{proc.stderr}"
        )
    return proc.stdout


def calculate_center_of_mass(mol: Chem.Mol) -> np.ndarray:
    conf = mol.GetConformer()
    coords = conf.GetPositions()
    weights = [atom.GetMass() for atom in mol.GetAtoms()]
    return np.average(coords, axis=0, weights=weights)


def translate_molecule(mol: Chem.Mol, translation_vector: np.ndarray) -> None:
    conf = mol.GetConformer()
    for i in range(mol.GetNumAtoms()):
        x, y, z = conf.GetAtomPosition(i)
        conf.SetAtomPosition(i, (x + translation_vector[0], y + translation_vector[1], z + translation_vector[2]))


def minimally_modify_molecule(mol: Chem.Mol) -> tuple[Chem.Mol, Chem.Mol]:
    original_mol = Chem.Mol(mol)
    mol_with_hs = Chem.AddHs(mol)
    AllChem.EmbedMolecule(mol_with_hs, AllChem.ETKDGv3())
    AllChem.UFFOptimizeMolecule(mol_with_hs)

    original_center = calculate_center_of_mass(original_mol)
    modified_center = calculate_center_of_mass(mol_with_hs)
    translate_molecule(mol_with_hs, original_center - modified_center)
    return mol_with_hs, original_mol


def create_sdf_from_mols(molecules: list[Optional[Chem.Mol]], cfg: Any) -> list[str]:
    gen_mol_dir = cfg_get(cfg, "gen_mol_dir")
    if not gen_mol_dir:
        raise ValueError("Missing required config key: gen_mol_dir")
    os.makedirs(gen_mol_dir, exist_ok=True)

    run_tag = cfg_get(cfg, "run_tag", uuid.uuid4().hex[:8])
    sdf_files: list[str] = []
    for idx, mol in enumerate(molecules):
        output_path = os.path.join(gen_mol_dir, f"molecule_{run_tag}_{idx + 1}.sdf")
        if mol is None:
            sdf_files.append("")
            continue

        writer = Chem.SDWriter(output_path)
        writer.write(Chem.AddHs(mol))
        writer.close()
        sdf_files.append(output_path)
    return sdf_files


def prepare_pdbqt_from_sdf(sdf_path: str, output_path: str) -> Optional[str]:
    try:
        from utils.docking_backends import require_meeko
        require_meeko()
        from meeko import MoleculePreparation, PDBQTWriterLegacy  # type: ignore
    except ImportError:
        return None

    mol_supplier = Chem.SDMolSupplier(sdf_path, removeHs=False)
    mol = mol_supplier[0] if mol_supplier else None
    if mol is None:
        return None

    try:
        # Always run UFF geometry relaxation on every generated molecule to
        # resolve steric clashes introduced by the diffusion model before
        # handing the structure to Meeko for PDBQT preparation.
        mol_with_hs, _ = minimally_modify_molecule(mol)

        preparator = MoleculePreparation(rigid_macrocycles=True)
        prepared_mol = preparator.prepare(mol_with_hs)[0]
        pdbqt_string = PDBQTWriterLegacy.write_string(prepared_mol)

        with open(output_path, "w", encoding="utf-8") as f:
            f.write(pdbqt_string[0])
        return output_path
    except Exception:
        return None


# Physically meaningful AutoDock binding energies are virtually always
# negative (favourable binding) or at most a few kcal/mol positive.
# Values above this threshold indicate a catastrophic steric clash in the
# docked pose and should be treated as a failed generation so they do not
# corrupt mean / std metrics.
_DOCKING_SCORE_UPPER_BOUND: float = 10.0  # kcal/mol


def find_rank1_energy(file_path: str) -> Optional[float]:
    try:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as file:
            for line in file:
                line = line.strip()
                if line.startswith("DOCKED: USER    Estimated Free Energy of Binding"):
                    energy = float(line.split("=")[1].strip().split(" ")[0])
                    return None if energy > _DOCKING_SCORE_UPPER_BOUND else energy
                if line.startswith("RANKING"):
                    parts = line.split()
                    if len(parts) >= 3 and parts[1] == "1":
                        energy = float(parts[2])
                        return None if energy > _DOCKING_SCORE_UPPER_BOUND else energy
    except Exception:
        return None
    return None


def _resolve_autodock_path(cfg: Any) -> str:
    autodock_path = cfg_get(cfg, "autodock_path")
    if not autodock_path:
        raise ValueError("Missing required config key: autodock_path")
    if not Path(autodock_path).exists():
        raise FileNotFoundError(f"AutoDock-GPU binary not found: {autodock_path}")
    return autodock_path


def dock_molecule_on_gpu(
    protein_maps: str,
    ligand_pdbqt_path: str,
    output_path: str,
    gpu_id: int,
    autodock_path: str,
    timeout_s: int = 300,
) -> Optional[float]:
    dlg_file = output_path + ".dlg"
    cmd = [
        autodock_path,
        "--ffile",
        protein_maps,
        "--lfile",
        ligand_pdbqt_path,
        "--resnam",
        output_path,
        "--devnum",
        str(gpu_id + 1),
    ]

    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout_s,
    )
    if proc.returncode != 0 or not Path(dlg_file).exists():
        return None
    return find_rank1_energy(dlg_file)


def multi_gpu_docking_custom(new_testdataset: list[dict[str, Any]], cfg: Any, mol_dir_path: str, num_gpus: Optional[int] = None) -> list[Optional[float]]:
    if num_gpus is None:
        num_gpus = int(cfg_get(cfg, "num_gpus", 8))
    num_gpus = max(1, num_gpus)

    autodock_path = _resolve_autodock_path(cfg)
    timeout_s = int(cfg_get(cfg, "docking_timeout_s", 300))
    cleanup = bool(cfg_get(cfg, "cleanup_docking_artifacts", False))

    scores: list[Optional[float]] = [None] * len(new_testdataset)
    data_queue: Queue[tuple[int, dict[str, Any]]] = Queue()
    lock = Lock()

    for i, data in enumerate(new_testdataset):
        data_queue.put((i, data))

    progress = tqdm(total=len(new_testdataset), desc="Docking custom ligands")

    def worker(gpu_id: int) -> None:
        while True:
            try:
                index, data = data_queue.get_nowait()
            except Empty:
                break

            try:
                identifier = data["identifier"]
                ref_protein_dir = os.path.join(cfg_get(cfg, "ref_pocket_dir"), identifier)
                mol_dir = os.path.join(mol_dir_path, identifier)
                os.makedirs(mol_dir, exist_ok=True)

                ref_pocket_maps_path = os.path.join(ref_protein_dir, "ref_prot.maps.fld")
                ref_lig_pdbqt_path = os.path.join(mol_dir, "ref_mol.pdbqt")
                out_tag = uuid.uuid4().hex[:8]
                output_path = os.path.join(mol_dir, f"docking_results_gpu{gpu_id}_{out_tag}")

                if not os.path.exists(ref_pocket_maps_path) or not os.path.exists(ref_lig_pdbqt_path):
                    score = None
                else:
                    score = dock_molecule_on_gpu(
                        ref_pocket_maps_path,
                        ref_lig_pdbqt_path,
                        output_path,
                        gpu_id,
                        autodock_path,
                        timeout_s=timeout_s,
                    )

                if cleanup:
                    for suffix in [".dlg", ".xml", ".fld", ".map"]:
                        p = Path(output_path + suffix)
                        if p.exists():
                            p.unlink()

                with lock:
                    scores[index] = score
                    progress.update(1)
            except Exception:
                with lock:
                    scores[index] = None
                    progress.update(1)
            finally:
                data_queue.task_done()

    threads = [Thread(target=worker, args=(gpu_id,), daemon=True) for gpu_id in range(num_gpus)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    progress.close()
    return scores


def prepare_protein_pdbqt_v2(
    pdb_path: str,
    output_path: str,
    prepare_receptor4_py: str,
    mgltools_python: str,
    conda_env: Optional[str] = None,
) -> None:
    if os.path.exists(output_path):
        return

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    if conda_env:
        cmd = [
            'eval "$(conda shell.bash hook)"',
            f"conda activate {conda_env}",
            f"{shlex.quote(mgltools_python)} {shlex.quote(prepare_receptor4_py)} -r {shlex.quote(pdb_path)} -o {shlex.quote(output_path)}",
        ]
    else:
        cmd = [
            f"{shlex.quote(mgltools_python)} {shlex.quote(prepare_receptor4_py)} -r {shlex.quote(pdb_path)} -o {shlex.quote(output_path)}",
        ]

    _run_commands(cmd)
    if not os.path.exists(output_path):
        raise FileNotFoundError(f"Receptor PDBQT was not created: {output_path}")
