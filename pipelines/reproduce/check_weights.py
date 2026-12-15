"""Check the weight files of an unpacked archive.

    python pipelines/reproduce/check_weights.py --weights_dir weights [--require_all]

For every folder weights/<name>/ the script checks, in this order:

  1. the md5 sum and the size of bondhopp_<name>.pt equal the ones in provenance.json, so a truncated or damaged download
     fails here;
  2. the number of tensors and of parameters equal provenance.json, and so do the epoch, step or round stored in the file;
  3. the file loads completely. A generator is built with the evaluator's own loader, which loads with strict=False and so
     reports a partial load only through the line "Loaded N/M student tensors (K left at init)". That line is read here and
     must say N = M = the tensor count and K = 0. The regressor is loaded with strict=True, which raises on any missing or
     unexpected tensor.

A folder that is not in the archive is reported as absent and does not fail the check, unless --require_all is given. Exit
status 0 only if every file that is present passes every check.
"""
import argparse
import contextlib
import hashlib
import io
import json
import logging
import re
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "pipelines" / "consistency"))
sys.path.insert(0, str(REPO / "consistency"))
from train_rlcm import build_consistency_student_from_checkpoint  # noqa: E402
from pipelines.consistency.evaluate_consistency_target import (  # noqa: E402
    _extract_reward_state_dict,
    _infer_reward_kwargs,
)
from reward_model.model.gvp_reward_regressor import GVPRewardRegressor  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("check_weights")

GENERATORS = ("pretrain_pdbbind", "pretrain_crossdocked", "finetune_egfr5cav", "rl_phase1_round100", "rl_phase2_round100")
REGRESSOR = "pic50_regressor"
LOADED = re.compile(r"Loaded (\d+)/(\d+) student tensors \((\d+) left at init\)")


def md5(path: Path) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def kept_tensors(obj: dict, name: str) -> dict:
    """The tensors a release file keeps: the student network of a generator, or the whole regressor."""
    if name == REGRESSOR:
        return obj["state_dict"]
    if "state_dict" in obj:
        return {k: v for k, v in obj["state_dict"].items() if k.startswith("student_model.")}
    return obj["model"]


def load_generator(path: Path, horizon: int = 100):
    """Build the student the way the evaluator does and return (loaded, total, left_at_init) from the loader's own report."""
    captured = io.StringIO()
    with contextlib.redirect_stdout(captured):
        build_consistency_student_from_checkpoint(str(path), T=horizon, edge_cutoff=(None, 5, 5))
    match = LOADED.search(captured.getvalue())
    if match is None:
        raise RuntimeError(f"the loader's coverage line was not found in its output:\n{captured.getvalue()}")
    return tuple(int(g) for g in match.groups())


def check_one(folder: Path, name: str) -> list:
    """Return the list of problems found for one weight folder (empty when it passes)."""
    problems = []
    provenance = json.loads((folder / "provenance.json").read_text())
    weight = folder / provenance["exported_file"]
    if not weight.is_file():
        return [f"{weight.name} is missing"]
    if weight.stat().st_size != provenance["exported_bytes"]:
        problems.append(f"size {weight.stat().st_size} != {provenance['exported_bytes']}")
    got = md5(weight)
    if got != provenance["exported_md5"]:
        problems.append(f"md5 {got} != {provenance['exported_md5']}")
    if problems:
        return problems  # a damaged file is not worth loading

    obj = torch.load(weight, map_location="cpu", weights_only=False)
    tensors = kept_tensors(obj, name)
    n_parameters = sum(int(t.numel()) for t in tensors.values())
    if len(tensors) != provenance["tensors"]:
        problems.append(f"{len(tensors)} tensors != {provenance['tensors']}")
    if n_parameters != provenance["parameters"]:
        problems.append(f"{n_parameters} parameters != {provenance['parameters']}")
    for key in ("epoch", "global_step", "round"):
        if key in provenance and int(obj.get(key, -1)) != provenance[key]:
            problems.append(f"{key} {obj.get(key)} != {provenance[key]}")

    if name == REGRESSOR:
        state = _extract_reward_state_dict(obj)
        model = GVPRewardRegressor(**_infer_reward_kwargs(state, obj))
        try:
            model.load_state_dict(state, strict=True)
        except RuntimeError as exc:
            problems.append(f"strict load failed: {str(exc).splitlines()[0]}")
    else:
        try:
            loaded, total, left = load_generator(weight)
        except (RuntimeError, ValueError, KeyError) as exc:
            problems.append(f"the loader failed: {str(exc).splitlines()[0]}")
        else:
            if not (loaded == total == provenance["tensors"] and left == 0):
                problems.append(f"loaded {loaded}/{total} tensors, {left} left at init, expected {provenance['tensors']}/0")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--weights_dir", type=Path, required=True)
    ap.add_argument("--require_all", action="store_true", help="fail when one of the six weight folders is absent")
    args = ap.parse_args()

    failed, absent = [], []
    for name in (*GENERATORS, REGRESSOR):
        folder = args.weights_dir / name
        if not folder.is_dir():
            absent.append(name)
            log.info("%-22s absent from the archive", name)
            continue
        problems = check_one(folder, name)
        log.info("%-22s %s", name, "PASS" if not problems else "FAIL: " + "; ".join(problems))
        if problems:
            failed.append(name)
    present = len(GENERATORS) + 1 - len(absent)
    log.info("%d of 6 weight folders present, %d failed, %d absent", present, len(failed), len(absent))
    if absent and args.require_all:
        failed.extend(absent)
    return 1 if failed or present == 0 else 0


if __name__ == "__main__":
    sys.exit(main())
