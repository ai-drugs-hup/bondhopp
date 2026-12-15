"""Which docking backend is available, where its binaries live, and what to do
when one is missing.

Two routes exist in this project and they need different toolchains:

* **Vina** -- ``obabel`` on PATH plus the ``vina`` Python bindings. This is the
  canonical CrossDocked leaderboard engine.
  Entry point: ``diffusion_hopping/analysis/evaluate/vina_dock.py``.
* **AutoDock-GPU** -- the ``autodock_gpu_*wi`` binary plus ``autogrid4`` for the
  grids, and ``meeko`` (``mk_prepare_ligand.py``) for PDBQT prep.

Both work locally: ``environment.yml`` pins ``vina==1.2.7``, ``meeko==0.7.1`` and
``gemmi==0.7.5``. meeko must stay **>=0.6** -- 0.5.0 imports ``rdkit.six``, which
modern RDKit removed, and that broke both ``import meeko`` and the CLI.

Call :func:`require_meeko` before touching the AutoDock-GPU path so the failure
names the cause instead of surfacing as ``No module named 'rdkit.six'``.

**GNINA is not a backend here.** It was used once to dock the EGFR/ChEMBL set and
is retired; nothing in the repo shells out to it.
"""
import os
from pathlib import Path
from shutil import which

MEEKO_MISSING = (
    "meeko is not available in this environment.\n"
    "It is needed by the AutoDock-GPU docking route. environment.yml pins "
    "meeko==0.7.1 and gemmi==0.7.5, so a missing meeko means the env is out of "
    "date -- rebuild it, or `pip install -c constraints.txt meeko gemmi`.\n"
    "The Vina route (diffusion_hopping/analysis/evaluate/vina_dock.py, obabel + "
    "the vina bindings) does not need meeko and is the canonical CrossDocked engine.\n"
    "Never pin meeko 0.5.x: it imports rdkit.six, which modern RDKit removed."
)

# The docking binaries are neither conda packages nor part of the repo, so they
# live outside both, under ~/Software/<tool>. Override per host with
# $BONDHOPP_TOOLS (a directory holding the tool trees). A cluster launch script can
# pass its own paths explicitly and then never falls through to these defaults.
_DEFAULT_TOOLS_ROOT = "Software"


def tools_root() -> Path:
    """Directory holding the externally-installed docking tool trees."""
    env = os.environ.get("BONDHOPP_TOOLS")
    return Path(env) if env else Path.home() / _DEFAULT_TOOLS_ROOT


def autodock_gpu_bin(explicit=None, required: bool = True) -> str:
    """Resolve the AutoDock-GPU executable.

    Order: *explicit* -> ``$AUTODOCK_GPU_BIN`` -> ``$BONDHOPP_TOOLS/AutoDock-GPU/bin``
    -> PATH.

    ``required=False`` returns the preferred path even when nothing exists, so a
    module-level default cannot make its module unimportable on a host without the
    toolchain -- the failure then comes from the run, naming the path it tried.
    """
    if explicit:
        return str(explicit)
    env = os.environ.get("AUTODOCK_GPU_BIN")
    if env:
        return env

    bin_dir = tools_root() / "AutoDock-GPU" / "bin"
    names = ("autodock_gpu_64wi", "autodock_gpu_128wi")
    for name in names:
        candidate = bin_dir / name
        if candidate.exists():
            return str(candidate)
    for name in names:
        found = which(name)
        if found:
            return found

    preferred = bin_dir / names[0]
    if not required:
        return str(preferred)
    raise RuntimeError(
        f"AutoDock-GPU binary not found. Looked for {preferred} (and the 128wi "
        f"variant), then {', '.join(names)} on PATH.\n"
        "Point $AUTODOCK_GPU_BIN at the binary, or $BONDHOPP_TOOLS at the "
        "directory holding the AutoDock-GPU tree."
    )


def autogrid4_bin() -> str:
    """Resolve ``autogrid4``, which builds the grid maps AutoDock-GPU consumes.

    Order: ``$AUTOGRID4_BIN`` -> PATH -> ``$BONDHOPP_TOOLS/AutoDock-GPU/bin``.
    PATH comes first here because autogrid4 is usually a distro or MGLTools
    install rather than part of the AutoDock-GPU tree.
    """
    env = os.environ.get("AUTOGRID4_BIN")
    if env:
        return env
    found = which("autogrid4")
    if found:
        return found
    candidate = tools_root() / "AutoDock-GPU" / "bin" / "autogrid4"
    if candidate.exists():
        return str(candidate)
    raise RuntimeError(
        f"autogrid4 not found on PATH or at {candidate}. AutoDock-GPU cannot dock "
        "without grid maps. Install AutoDock4 or MGLTools, or point "
        "$AUTOGRID4_BIN at the binary."
    )


def require_meeko():
    """Import and return the meeko module, or raise a RuntimeError explaining why not."""
    try:
        import meeko
    except ImportError as exc:  # ImportError covers the rdkit.six ModuleNotFoundError too
        raise RuntimeError(MEEKO_MISSING) from exc
    return meeko
