import os
import tempfile
import shutil
import subprocess
from pathlib import Path

from diffusion_hopping.data.transform.scratch import resolve_scratch_dir


class ObabelCLITransform:
    """Explicit executable backend for hosts without OpenBabel Python bindings."""

    def __init__(self, executable, from_format="xyz", to_format="sdf", tmp_dir=None):
        self.executable = shutil.which(executable)
        if self.executable is None:
            raise FileNotFoundError(f"OpenBabel executable not found: {executable}")
        self.from_format = from_format
        self.to_format = to_format
        self.tmpdir = resolve_scratch_dir("obabel", tmp_dir)

    def __call__(self, path: Path) -> Path:
        fd, output = tempfile.mkstemp(suffix=f"_obabel.{self.to_format}", dir=self.tmpdir)
        os.close(fd)
        output = Path(output)
        try:
            result = subprocess.run(
                [self.executable, f"-i{self.from_format}", str(path),
                 f"-o{self.to_format}", "-O", str(output)],
                capture_output=True, text=True, timeout=60, check=False,
            )
            if result.returncode != 0:
                raise RuntimeError(f"OpenBabel conversion failed: {result.stderr.strip()}")
            if not output.stat().st_size:
                raise ValueError(f"OpenBabel produced no molecule from {path}")
            return output
        except (OSError, subprocess.SubprocessError, RuntimeError, ValueError):
            output.unlink(missing_ok=True)
            raise

# openbabel is imported lazily, inside the constructor, NOT at module scope.
#
# `diffusion_hopping/data/transform/__init__.py` imports this module, and that package sits on the
# import path of every dataset -- so a top-level `from openbabel import openbabel` made the Python
# bindings a hard requirement of simply calling get_datamodule(), including for PDBBind, which
# never converts a file. On some hosts openbabel is installed as C++ libraries and binaries only, with
# no Python bindings in the environment, and none can be installed. That turned an unused
# optional dependency into a wall: measured, a PDBBind smoke job died at
# `ModuleNotFoundError: No module named 'openbabel'` before reaching a single training step.
#
# Deferring the import costs nothing where openbabel IS present and lets every code path that does
# not convert files run where it is not. Anything that actually constructs an ObabelTransform still
# fails, immediately and with a clear message.


class ObabelTransform:
    def __init__(self, from_format="pdb", to_format="pdb", tmp_dir: str = None) -> None:
        try:
            from openbabel import openbabel
        except ImportError as exc:
            raise ImportError(
                "ObabelTransform needs the openbabel Python bindings, which are not installed in "
                "this environment. The CrossDocked pipeline requires them; PDBBind does not. If "
                "you reached here from a PDBBind run, something imported the CrossDocked dataset "
                "that should not have."
            ) from exc
        self._openbabel = openbabel
        self.tmpdir = resolve_scratch_dir("obabel", tmp_dir)
        self.obConversion = openbabel.OBConversion()
        self.to_format = to_format
        self.obConversion.SetInAndOutFormats(from_format, to_format)

    def __call__(self, path: Path) -> Path:
        mol = self._openbabel.OBMol()
        read_ok = self.obConversion.ReadFile(mol, str(path))
        if not read_ok:
            raise ValueError(f"OpenBabel failed to read input file: {path}")

        fd, out_path = tempfile.mkstemp(
            suffix=f"_obabel.{self.to_format}",
            dir=str(self.tmpdir),
        )
        os.close(fd)
        output_location = Path(out_path)

        write_ok = self.obConversion.WriteFile(mol, str(output_location))
        if not write_ok or not output_location.exists():
            raise FileNotFoundError(
                f"OpenBabel failed to create output file at {output_location} from {path}"
            )

        return output_location
