"""Crash-safe building blocks for long evaluation runs: atomic files, an append-only journal, a chunk cache.

A run is a sequence of units of work (a generation batch, a docking chunk, one scored molecule). Each finished
unit is put on disk, forced to the platter, before the next starts, so a power cut costs at most the unit in flight.
Re-running the identical command picks the finished units up and computes only the rest.

Two rules keep a resumed run honest:
  * every journal and cache carries a fingerprint of the inputs it was made for, and a mismatch raises
    `ResumeMismatch` instead of silently mixing results of two different runs;
  * a unit is stored whole or not at all (write to a temporary name, fsync, rename), so a reader never sees half of
    one. Rename without fsync is not enough: after a cut the final name can hold zero bytes.

Standard library only apart from the optional RDKit pickle setting.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import pickle
from pathlib import Path

LOG = logging.getLogger("resumable_io")


class ResumeMismatch(RuntimeError):
    """The journal or cache on disk was made for different inputs than the ones now requested."""


class JournalCorrupt(RuntimeError):
    """A journal line other than the last is unreadable, which a power cut cannot explain."""


def _fsync_dir(directory: Path) -> None:
    fd = os.open(str(directory), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@contextlib.contextmanager
def atomic_path(path):
    """Yield a temporary path next to `path`; on clean exit fsync it and rename it over `path`.

    On any error the temporary file is removed and `path` is left exactly as it was.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    try:
        yield tmp
        fd = os.open(str(tmp), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(tmp, path)
        _fsync_dir(path.parent)
    finally:
        if tmp.exists():
            tmp.unlink()


def atomic_write_bytes(path, data: bytes) -> None:
    with atomic_path(path) as tmp:
        tmp.write_bytes(data)


def atomic_write_text(path, text: str) -> None:
    with atomic_path(path) as tmp:
        tmp.write_text(text, encoding="utf-8")


def fingerprint(obj) -> str:
    """Stable digest of JSON-able content, independent of dict key order."""
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class Journal:
    """Append-only JSON-lines file: one header line, then one record per line, each synced when appended.

    Opening an existing journal reloads its records. A last line cut short by a power cut is dropped and the file is
    truncated back to the last complete line, so the next append is not glued onto torn bytes. A header that differs
    from the one requested raises `ResumeMismatch`; an unreadable line anywhere but the end raises `JournalCorrupt`.
    """

    def __init__(self, path, header: dict):
        self.path = Path(path)
        self.header = header
        self.records: list[dict] = []
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists() and self.path.stat().st_size > 0:
            self._load()
        else:
            self._append_line({"__header__": header})

    def _load(self) -> None:
        raw = self.path.read_bytes()
        good_end = 0
        parsed: list[dict] = []
        pos = 0
        lines = raw.split(b"\n")
        for n, line in enumerate(lines):
            is_last = n == len(lines) - 1
            if is_last:
                if line == b"":
                    break                                   # the file ended on a newline: nothing torn
                try:
                    parsed.append(json.loads(line))
                    good_end = pos + len(line)
                except json.JSONDecodeError:
                    LOG.warning("%s: dropping a partial last line (%d bytes)", self.path, len(line))
                break
            try:
                parsed.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise JournalCorrupt(f"{self.path}: line {n + 1} is unreadable ({exc}); not a power-cut tail") from exc
            pos += len(line) + 1
            good_end = pos
        if not parsed or "__header__" not in parsed[0]:
            raise JournalCorrupt(f"{self.path}: no header line")
        if parsed[0]["__header__"] != self.header:
            raise ResumeMismatch(
                f"{self.path} was made for different inputs.\n  on disk : {parsed[0]['__header__']}\n"
                f"  requested: {self.header}\nUse a new output directory, or delete the journal to start over.")
        self.records = parsed[1:]
        unterminated = good_end > 0 and raw[good_end - 1:good_end] != b"\n"
        if good_end < len(raw) or unterminated:
            with open(self.path, "r+b") as fh:
                fh.truncate(good_end)
                if unterminated:
                    fh.seek(good_end)
                    fh.write(b"\n")
                fh.flush()
                os.fsync(fh.fileno())

    def _append_line(self, obj: dict) -> None:
        with open(self.path, "ab") as fh:
            fh.write(json.dumps(obj, separators=(",", ":")).encode("utf-8") + b"\n")
            fh.flush()
            os.fsync(fh.fileno())

    def append(self, record: dict) -> None:
        self._append_line(record)
        self.records.append(record)


class ChunkCache:
    """Directory of pickled units, one file per name, valid only for the inputs whose fingerprint it was made with."""

    def __init__(self, directory, fp: str):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        manifest = self.dir / "manifest.json"
        if manifest.exists():
            on_disk = json.loads(manifest.read_text(encoding="utf-8")).get("fingerprint")
            if on_disk != fp:
                raise ResumeMismatch(
                    f"{self.dir} was made for different inputs (fingerprint {on_disk} != {fp}). "
                    "Use a new output directory, or delete the cache to start over.")
        else:
            if any(self.dir.glob("*.pkl")):
                raise ResumeMismatch(
                    f"{self.dir} holds cached units and no manifest, so it cannot be tied to any inputs. "
                    "Use a new output directory, or delete the cache to start over.")
            atomic_write_text(manifest, json.dumps({"fingerprint": fp}) + "\n")

    def _file(self, name: str) -> Path:
        return self.dir / f"{name}.pkl"

    def get(self, name: str):
        p = self._file(name)
        if not p.exists():
            return None
        try:
            with open(p, "rb") as fh:
                return pickle.load(fh)
        except (EOFError, pickle.UnpicklingError) as exc:
            LOG.warning("%s unreadable (%s); it will be recomputed", p, exc)
            return None

    def put(self, name: str, obj) -> None:
        try:
            from rdkit import Chem
        except ImportError:
            Chem = None
        if Chem is not None:
            # Keep atom and molecule properties, and coordinates as doubles: RDKit's default pickle stores them as
            # float32, so a replayed molecule would differ from the generated one in the 7th digit.
            opts = Chem.PropertyPickleOptions
            if not hasattr(opts, "CoordsAsDouble"):
                raise RuntimeError("this RDKit cannot pickle coordinates as doubles; a replayed run would not be "
                                   "identical to the original (needs RDKit 2022.09 or newer)")
            Chem.SetDefaultPickleProperties(opts.AllProps | opts.CoordsAsDouble)
        atomic_write_bytes(self._file(name), pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL))


def cached_map_chunks(cache: ChunkCache, prefix: str, items, fn, chunk_size: int) -> list:
    """`fn` over consecutive chunks of `items`; each finished chunk is cached, finished chunks are not recomputed.

    `fn(chunk)` must return one result per element of the chunk, in order.
    """
    if chunk_size < 1:
        raise ValueError("chunk_size must be at least 1")
    items = list(items)
    out: list = []
    for start in range(0, len(items), chunk_size):
        chunk = items[start:start + chunk_size]
        name = f"{prefix}_{start:07d}"
        got = cache.get(name)
        if got is None or len(got) != len(chunk):
            got = fn(chunk)
            if len(got) != len(chunk):
                raise ValueError(f"{prefix} chunk at {start}: worker returned {len(got)} results for {len(chunk)} items")
            cache.put(name, got)
        out.extend(got)
    return out
