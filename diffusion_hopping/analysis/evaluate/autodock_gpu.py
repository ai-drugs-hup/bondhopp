import re
import subprocess
import tempfile
import threading
from pathlib import Path
from rdkit import Chem

from utils.docking_backends import autodock_gpu_bin, autogrid4_bin


# AD4 ligand atom-type superset for the per-pocket cached grid: one grid serves (almost)
# every generated ligand. Ligands whose atom types fall outside this set fall back to a
# per-molecule grid, so correctness is preserved.
# NOTE: autogrid4 caps a single grid parameter file at 14 atom-map types (the "map"/"ligand_types"
# counts must match and may not exceed 14). We therefore keep the 14 types that cover essentially every
# generated drug-like molecule; the rarer types (NS, Si, B) are handled by the per-molecule fallback.
_CACHE_LIGAND_TYPES = [
    "HD", "C", "A", "N", "NA", "OA", "OS", "SA", "S", "P",
    "F", "Cl", "Br", "I",
]

# Thread-safe per-pocket grid cache (docking runs under thread_map). Each pocket's autogrid
# maps are built once (fixed reference-ligand center) and reused across its molecules.
_GRID_CACHE = {}
_GRID_LOCKS = {}
_GRID_MASTER_LOCK = threading.Lock()


def _grid_lock(key):
    with _GRID_MASTER_LOCK:
        return _GRID_LOCKS.setdefault(key, threading.Lock())


def autodock_gpu_score(row, size=20.0, nrun=1, exhaustiveness=8, autodock_gpu_path=None,
                       cache_grids=False, grid_cache_dir=None):
    """
    Calculate AutoDock-GPU docking score for a molecule.

    Args:
        row: DataFrame row containing molecule and protein information
        size: Box size for docking (Angstroms)
        nrun: Number of docking runs (default 1 for speed)
        exhaustiveness: Search exhaustiveness parameter (mapped to nev)
        autodock_gpu_path: Path to autodock_gpu binary (if None, uses default)
        cache_grids: If True, reuse one autogrid per pocket centered on the reference
            (crystal) ligand centroid instead of rebuilding it per molecule (~much faster).
        grid_cache_dir: Directory to store the cached per-pocket grid maps (required when
            cache_grids=True).

    Returns:
        float: AutoDock-GPU docking score (binding energy in kcal/mol)
    """
    try:
        if row["molecule"] is None:
            return None

        protein_path = Path(row["test_set_item"]["protein"].path)
        
        # If path doesn't exist, try to resolve it relative to DATA_ROOT
        if not protein_path.exists():
            from config import DATA_ROOT
            # Extract the relative path from 'data/' onwards
            path_parts = protein_path.parts
            if 'data' in path_parts:
                data_idx = path_parts.index('data')
                relative_path = Path(*path_parts[data_idx + 1:])
                protein_path = DATA_ROOT / relative_path
                
                # If still doesn't exist, raise error with helpful message
                if not protein_path.exists():
                    raise FileNotFoundError(
                        f"Could not find protein file: {protein_path}\n"
                        f"Original path: {row['test_set_item']['protein'].path}\n"
                        f"DATA_ROOT: {DATA_ROOT}"
                    )
        
        ligand_path = row["molecule_path"]

        # When caching, fix the grid center on the reference (crystal) ligand centroid so one
        # grid serves all of a pocket's molecules. Key the cache by the pocket identifier.
        reference_center = None
        cache_key = None
        if cache_grids and grid_cache_dir is not None:
            try:
                ref_pos = row["test_set_item"]["ligand"].pos
                reference_center = ref_pos.detach().cpu().numpy().mean(axis=0)
                cache_key = str(row.get("identifier") or protein_path)
            except Exception as e:
                print(f"[grid-cache] could not derive reference center ({e}); using per-molecule grid")
                reference_center = None

        return _calculate_autodock_gpu_score(
            protein_path,
            ligand_path,
            row["molecule"],
            size=size,
            nrun=nrun,
            exhaustiveness=exhaustiveness,
            autodock_gpu_path=autodock_gpu_path,
            reference_center=reference_center,
            cache_key=cache_key,
            grid_cache_dir=grid_cache_dir,
        )
    except Exception as e:
        print(f"Error calculating AutoDock-GPU score: {e}")
        return None


def _prepare_protein_pdbqt(protein_path) -> Path:
    """
    Prepare protein PDBQT file using obabel.
    
    Args:
        protein_path: Path to protein PDB file
        
    Returns:
        Path to protein PDBQT file
    """
    protein_folder = protein_path.parent.resolve()
    protein_pdbqt = protein_folder / f"{protein_path.stem}.pdbqt"

    # Reuse a previously prepared receptor only if it is NON-EMPTY. A stale 0-atom pdbqt
    # (see the gasteiger/Mg failure below) must not be cached and silently reused.
    if protein_pdbqt.exists() and _pdbqt_atom_count(protein_pdbqt) > 0:
        return protein_pdbqt

    def _run(src):
        subprocess.run(
            ["obabel", str(src), "-O", str(protein_pdbqt),
             "-xr", "--partialcharge", "gasteiger", "-p", "7.4"],
            check=True, capture_output=True, text=True,
        )

    try:
        _run(protein_path)
    except subprocess.CalledProcessError as e:
        print(f"Obabel protein preparation failed: {e.stderr}")
        raise e

    # Gasteiger has no parameters for some HETATM atoms (e.g. a catalytic Mg2+ ion): it then
    # aborts the WHOLE conversion -> "0 molecules converted" -> empty pdbqt -> autogrid runs over
    # 0 receptor atoms -> AutoDock-GPU returns 255. Fall back to a protein-only receptor (drop
    # HETATM waters/ions, which do not belong in the rigid receptor anyway) and retry.
    if _pdbqt_atom_count(protein_pdbqt) == 0:
        protein_only = protein_folder / f"{protein_path.stem}_protonly.pdb"
        with open(protein_path) as fin, open(protein_only, "w") as fout:
            fout.writelines(L for L in fin if L.startswith(("ATOM", "TER")))
        _run(protein_only)
        if _pdbqt_atom_count(protein_pdbqt) == 0:
            raise RuntimeError(
                f"Receptor PDBQT still empty after protein-only fallback: {protein_path}")

    return protein_pdbqt


def _pdbqt_atom_count(pdbqt_path) -> int:
    """Number of ATOM/HETATM records in a PDBQT (0 => the obabel conversion produced nothing)."""
    try:
        with open(pdbqt_path) as f:
            return sum(1 for L in f if L.startswith(("ATOM", "HETATM")))
    except OSError:
        return 0


def _prepare_ligand_pdbqt(ligand_path) -> Path:
    """
    Prepare ligand PDBQT file using obabel.
    
    Args:
        ligand_path: Path to ligand SDF/PDB file
        
    Returns:
        Path to ligand PDBQT file
    """
    ligand_folder = ligand_path.parent.resolve()
    ligand_pdbqt = ligand_folder / f"{ligand_path.stem}.pdbqt"
    
    # Check if already exists
    if ligand_pdbqt.exists():
        return ligand_pdbqt

    # Use obabel to convert to PDBQT
    command = [
        "obabel",
        str(ligand_path),
        "-O",
        str(ligand_pdbqt),
        "--partialcharge", "gasteiger",
        "-p", "7.4"
    ]
    
    try:
        subprocess.run(
            command, 
            check=True, 
            capture_output=True, 
            text=True
        )
    except subprocess.CalledProcessError as e:
        print(f"Obabel ligand preparation failed: {e.stderr}")
        raise e
        
    return ligand_pdbqt


def _get_atom_types(pdbqt_path):
    """Extract unique atom types from a PDBQT file."""
    atom_types = set()
    with open(pdbqt_path, 'r') as f:
        for line in f:
            if line.startswith("ATOM") or line.startswith("HETATM"):
                # Atom type is usually the last column (ignoring charge)
                # PDBQT format: ... charge atom_type
                parts = line.split()
                if len(parts) >= 2:
                     # Check if last part is a valid atom type (usually 1-2 chars)
                    candidate = parts[-1]
                    # Sometimes the last column is charge if type is missing, but PDBQT should have type.
                    # MGLTools/AutoDock usually puts type at the end.
                    # Let's assume the last whitespace-separated token is the type.
                    atom_types.add(candidate)
    return sorted(list(atom_types))

def _prepare_grid_parameter_file(protein_pdbqt, ligand_pdbqt, center, size, output_dir,
                                 ligand_types=None) -> Path:
    """
    Create AutoDock grid parameter file (.gpf).

    Args:
        protein_pdbqt: Path to protein PDBQT file
        ligand_pdbqt: Path to ligand PDBQT file (may be None if ligand_types is given)
        center: Center coordinates [x, y, z]
        size: Box size
        output_dir: Directory to save GPF file
        ligand_types: Explicit list of ligand atom types. If None, they are read from
            ligand_pdbqt. Pass a superset to build one cached grid for many ligands.

    Returns:
        Path to GPF file
    """
    gpf_path = output_dir / f"{protein_pdbqt.stem}.gpf"

    # Get atom types present in receptor and ligand
    receptor_types = _get_atom_types(protein_pdbqt)
    if ligand_types is None:
        ligand_types = _get_atom_types(ligand_pdbqt)
    
    # Filter valid AutoDock atom types (sometimes non-standard ones appear)
    # Standard AD4 types: C A N O S P H NA MG MN FE ZN BR I CL F
    # HD is H donor, OA is O acceptor, SA is S acceptor
    # Maps needed: one for each ligand atom type + electrostatics + desolvation
    
    map_lines = []
    for atom_type in ligand_types:
        map_lines.append(f"map {protein_pdbqt.stem}.{atom_type}.map")

    # Format lists for GPF
    receptor_types_str = " ".join(receptor_types)
    ligand_types_str = " ".join(ligand_types)
    
    map_lines_str = ''.join(line + '\n' for line in map_lines)
    
    # AutoDock grid parameter file content
    gpf_content = f"""npts 40 40 40
gridfld {protein_pdbqt.stem}.maps.fld
spacing 0.375
receptor_types {receptor_types_str}
ligand_types {ligand_types_str}
receptor {protein_pdbqt.name}
gridcenter {center[0]:.3f} {center[1]:.3f} {center[2]:.3f}
smooth 0.5
{map_lines_str}elecmap {protein_pdbqt.stem}.e.map
dsolvmap {protein_pdbqt.stem}.d.map
dielectric -0.1465
"""
    
    gpf_path.write_text(gpf_content)
    return gpf_path


def _run_autogrid(gpf_path, protein_pdbqt_dir):
    """
    Run autogrid to generate map files.
    
    Args:
        gpf_path: Path to grid parameter file
        protein_pdbqt_dir: Directory containing protein PDBQT
    """
    autogrid_cmd = autogrid4_bin()

    # Run autogrid
    command = [autogrid_cmd, "-p", str(gpf_path), "-l", str(protein_pdbqt_dir / f"{gpf_path.stem}.glg")]
    
    result = subprocess.run(
        command,
        cwd=str(protein_pdbqt_dir),
        capture_output=True,
        text=True
    )
    
    if result.returncode != 0:
        raise RuntimeError(f"autogrid4 failed: {result.stderr}")


def _resolve_autodock_cmd(autodock_gpu_path=None) -> str:
    """Resolve the AutoDock-GPU executable (explicit path, ~/Software, or PATH)."""
    return autodock_gpu_bin(autodock_gpu_path)


def _parse_best_energy(dlg_file) -> float | None:
    """Parse the lowest binding energy from an AutoDock-GPU DLG file."""
    best_energy = None
    with open(dlg_file, 'r') as f:
        for line in f:
            if line.strip().startswith("RANKING"):
                parts = line.split()
                if len(parts) >= 3 and parts[1] == "1":
                    best_energy = float(parts[2])
                    break
            elif "Estimated Free Energy of Binding" in line:
                parts = line.split("=")
                if len(parts) >= 2:
                    energy_str = parts[1].strip().split()[0]
                    best_energy = float(energy_str)
    return best_energy


def _run_autodock_gpu(fld_file, ligand_pdbqt, work_dir, nrun, nev, autodock_cmd) -> float | None:
    """Run AutoDock-GPU against a prebuilt grid (.fld) and return the best binding energy."""
    output_name = work_dir / "docking_result"
    command = [
        autodock_cmd,
        "--ffile", str(fld_file),
        "--lfile", str(ligand_pdbqt),
        "--nrun", str(nrun),
        "--nev", str(nev),
        "--resnam", str(output_name),
        "--dlgoutput", "1",
        "--xmloutput", "0",
    ]
    result = subprocess.run(command, capture_output=True, text=True, cwd=str(work_dir))
    if result.returncode != 0:
        raise RuntimeError(
            f"AutoDock-GPU returned non-zero return code {result.returncode}\n"
            f"stderr: {result.stderr}"
        )
    dlg_file = work_dir / f"{output_name.name}.dlg"
    if not dlg_file.exists():
        raise RuntimeError(f"AutoDock-GPU did not produce expected output file: {dlg_file}")
    best_energy = _parse_best_energy(dlg_file)
    if best_energy is None:
        raise RuntimeError(f"Could not parse binding energy from AutoDock-GPU output: {dlg_file}")
    return best_energy


def _get_or_build_cached_grid(cache_key, protein_pdbqt, center, size, grid_cache_dir) -> dict:
    """Build (once) and return the cached per-pocket autogrid for a fixed reference center.
    Thread-safe: only the first thread per pocket runs autogrid; the rest reuse the maps."""
    cached = _GRID_CACHE.get(cache_key)
    if cached is not None:
        return cached
    with _grid_lock(cache_key):
        cached = _GRID_CACHE.get(cache_key)
        if cached is not None:
            return cached
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", str(cache_key))
        out_dir = Path(grid_cache_dir) / safe
        out_dir.mkdir(parents=True, exist_ok=True)
        temp_protein = out_dir / protein_pdbqt.name
        # Self-heal a stale cache: an earlier run may have cached an EMPTY receptor pdbqt (the
        # gasteiger/Mg failure) and its degenerate maps. Detect that, refresh the receptor from
        # the now-fixed pdbqt, and purge the stale grid so autogrid rebuilds it.
        if (not temp_protein.exists()) or _pdbqt_atom_count(temp_protein) == 0:
            temp_protein.write_bytes(protein_pdbqt.read_bytes())
            for stale in out_dir.glob(f"{temp_protein.stem}.*"):
                if stale.name != temp_protein.name:
                    stale.unlink()
        fld = out_dir / f"{temp_protein.stem}.maps.fld"
        if not fld.exists():
            gpf = _prepare_grid_parameter_file(
                temp_protein, None, center, size, out_dir, ligand_types=_CACHE_LIGAND_TYPES
            )
            _run_autogrid(gpf, out_dir)
        cached = {"fld": fld, "types": set(_CACHE_LIGAND_TYPES)}
        _GRID_CACHE[cache_key] = cached
        return cached


def _calculate_autodock_gpu_score(
    protein_path,
    ligand_path,
    mol,
    size=20.0,
    nrun=1,
    exhaustiveness=8,
    autodock_gpu_path=None,
    reference_center=None,
    cache_key=None,
    grid_cache_dir=None,
) -> float | None:
    """
    Run AutoDock-GPU to calculate docking score.

    When reference_center, cache_key and grid_cache_dir are all provided AND the ligand's
    atom types are covered by the cached grid, the per-pocket grid (built once at the fixed
    reference-ligand center) is reused -- skipping the per-molecule autogrid step. Otherwise
    the original per-molecule behaviour (box recentered on the molecule) is used.
    """
    protein_pdbqt = _prepare_protein_pdbqt(protein_path)
    ligand_pdbqt = _prepare_ligand_pdbqt(ligand_path)
    autodock_cmd = _resolve_autodock_cmd(autodock_gpu_path)
    nev = exhaustiveness * 312500  # map exhaustiveness to number of evaluations (Vina-like)

    use_cache = (
        reference_center is not None and cache_key is not None and grid_cache_dir is not None
    )
    if use_cache:
        # Safety: a ligand with atom types outside the cached superset would be missing a map
        # -> fall back to a per-molecule grid for that ligand.
        ligand_types = set(_get_atom_types(ligand_pdbqt))
        if not ligand_types.issubset(set(_CACHE_LIGAND_TYPES)):
            use_cache = False

    if use_cache:
        try:
            grid = _get_or_build_cached_grid(cache_key, protein_pdbqt, reference_center, size, grid_cache_dir)
        except RuntimeError as e:
            print(f"Warning (cached grid build): {e}")
            return None
        with tempfile.TemporaryDirectory() as tmpdir:
            return _run_autodock_gpu(grid["fld"], ligand_pdbqt, Path(tmpdir), nrun, nev, autodock_cmd)

    # --- per-molecule path (box centered on this molecule) ---
    center = mol.GetConformer().GetPositions().mean(axis=0)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        temp_protein_pdbqt = tmpdir_path / protein_pdbqt.name
        temp_protein_pdbqt.write_bytes(protein_pdbqt.read_bytes())
        gpf_path = _prepare_grid_parameter_file(temp_protein_pdbqt, ligand_pdbqt, center, size, tmpdir_path)
        try:
            _run_autogrid(gpf_path, tmpdir_path)
        except RuntimeError as e:
            print(f"Warning: {e}")
            return None
        fld_file = tmpdir_path / f"{temp_protein_pdbqt.stem}.maps.fld"
        return _run_autodock_gpu(fld_file, ligand_pdbqt, tmpdir_path, nrun, nev, autodock_cmd)
