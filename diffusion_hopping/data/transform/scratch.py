import os
import tempfile
from pathlib import Path

# Local scratch for dataset builds.
#
# Dataset builds leave every converted protein/ligand behind: PDBProvider wraps each
# converted file in a Ligand/Protein whose backing store IS the temp path, so nothing can
# unlink it inline -- the file has to survive the whole build, so the directory grows with every
# build (tens of GB for a large dataset). Point $BONDHOPP_TMP at a disk with room. The default is a
# folder in the system temp directory, which can be wiped between builds.
DEFAULT_SCRATCH = os.path.join(tempfile.gettempdir(), "bondhopp-scratch")


def resolve_scratch_dir(name: str, tmp_dir: str = None) -> Path:
    """Return a writable scratch directory named `name`, creating it.

    Tried in order: an explicit `tmp_dir` (the training configs pass one), `$BONDHOPP_TMP`,
    the default above, then `$TMPDIR` / the system temp dir. Falling through keeps
    other hosts working where an earlier candidate does not exist.
    """
    candidates = []
    if tmp_dir is not None:
        candidates.append(Path(tmp_dir))
    if os.environ.get("BONDHOPP_TMP"):
        candidates.append(Path(os.environ["BONDHOPP_TMP"]))
    candidates.append(Path(DEFAULT_SCRATCH))
    candidates.append(Path(os.environ.get("TMPDIR", tempfile.gettempdir())))

    last_error = None
    for base in candidates:
        path = base / name
        try:
            path.mkdir(parents=True, exist_ok=True)
            return path
        except OSError as e:
            last_error = e
    raise OSError(f"No writable scratch directory for {name!r}; last error: {last_error}")
