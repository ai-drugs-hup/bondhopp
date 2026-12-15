"""Lazy stand-in for `from openbabel import openbabel`.

openbabel is used for file-format conversion and for perceiving bonds when building molecules from
coordinates, which are not needed during training.

This proxy defers the import to first ATTRIBUTE access. Modules that merely import it keep working;
anything that actually calls into openbabel fails then, with a message saying what is missing.
"""


class _LazyOpenBabel:
    __slots__ = ("_mod",)

    def __init__(self):
        self._mod = None

    def _load(self):
        if self._mod is None:
            try:
                from openbabel import openbabel as _real
            except ImportError as exc:
                raise ImportError(
                    "openbabel's Python bindings are not installed in this environment. They are "
                    "needed for file-format conversion and OpenBabel bond perception; PDBBind "
                    "training does not use either. On some hosts only the C++ build is present."
                ) from exc
            self._mod = _real
        return self._mod

    def __getattr__(self, name):
        return getattr(self._load(), name)


openbabel = _LazyOpenBabel()
