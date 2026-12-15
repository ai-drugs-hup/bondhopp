"""Say whether a finished benchmark run is the run that a call of scripts/reproduce_all.sh asks for.

    python pipelines/reproduce/run_identity.py --summary reproduction_output/runs/pdbbind/r1/samples/r1/summary.json \
        --kind pdbbind [--ckpt-md5 <md5 of the weight file>] [--resample-seed 1001] [--dock]

Run it from the repository root. Exit status 0 when the run is the one asked for and 1 when it is not, with every reason on
stderr. A run is the one asked for when its evaluator summary says that

  * it is the benchmark of the kind that is asked for: its dataset, the test split with no --limit_pockets, so that the panel
    that was evaluated is the whole split and has the benchmark's number of pockets, the benchmark's attempts per pocket, every
    one of those attempts counted, and a novelty reference of the size that the printed row used (the number of training SMILES
    that the novelty metric was given; a summary does not record a --max_train_smiles cap, so a cap that happens to equal the
    benchmark's number cannot be seen);
  * it was sampled with the settings of the launcher and the evaluator's defaults: the steps, the horizon, the batch size,
    the edge cutoffs, the sigma schedule and rho, because arguments after the tag could override any of them;
  * it was sampled with the resample seed that was asked for, or with none when none was asked for, as an integer, and under
    the seed derivation this code has when a seed was asked for;
  * it was made with the weight file that is in place, when its md5 is given; and
  * with --dock, it docked its molecules with the benchmark's Vina protocol (the engine, the poses and the exhaustiveness).
    check_benchmark.py applies the same protocol before it scores the Vina column of a run, whatever the call asked for.

A summary that does not record one of these things is refused as well: this is an acceptance check, and what is unknown is not
accepted. The exception is the resample seed, which an older summary does not have because it was made without the option.

What this does not establish: that the processed store holds the same molecules as the one that printed the rows (the pockets
are identified by their paths, and the novelty reference by its size), that the molecule table is the one the summary was
computed from, or that nothing was edited after the run. The merge of the shards compares the order of the pocket paths and the
attempt numbers in the tables with the panel that the shards recorded. It never compares a molecule with the store or with another
table, and nothing here can check that the table was not edited after the run.
"""
import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

# The two benchmarks of the paper. tests/test_run_identity.py pins the dataset, the attempts per pocket and the settings below
# against scripts/run_benchmark.sh and the evaluator's defaults. The sizes of the novelty reference are what every summary of
# the released archive records (a run capped with --max_train_smiles records the cap instead).
BENCHMARKS = {
    "pdbbind": {"pockets": 138, "mols": 100, "dataset": "pdbbind_filtered_clean_recovered_allatom8", "n_train_smiles": 10807},
    "crossdocked": {"pockets": 100, "mols": 100, "dataset": "crossdocked_allatom8", "n_train_smiles": 99653},
}

# What scripts/run_benchmark.sh gives the evaluator for every benchmark, and the evaluator's own defaults for the rest.
PROTOCOL = {"split": "test", "eval_sampling_steps": 100, "horizon_T": 100, "batch_size": 64, "edge_cutoff": "none,5,5",
            "rho": 7.0, "sigma_min": 0.002, "sigma_max": 80.0, "sigma_data": 0.5}

# The Vina protocol of the CrossDocked row, which --dock asks for. dock_nrun is the number of poses that Vina keeps.
DOCKING = {"dock_engine": "vina", "dock_nrun": 10, "dock_exhaustiveness": 8}

NOT_RECORDED = object()


def current_derivation():
    """The seed derivation of this code. It is read from the evaluator, so that there is one definition, and only when a seed
    is asked for, because importing the evaluator takes seconds and a default run does not need it."""
    sys.path.insert(0, str(REPO_ROOT))
    from pipelines.consistency.evaluate_pretrain_testset import RESAMPLE_DERIVATION
    return RESAMPLE_DERIVATION


def comparable_edge_cutoff(value):
    """The edge cutoffs by their value, as the evaluator reads them: 'none,5,5' and 'None,5.0,5.0' are one setting. A value
    that is not three cutoffs is returned as it is, and so never equals one."""
    if not isinstance(value, str):
        return value
    parts = [part.strip() for part in value.split(",")]
    if len(parts) != 3:
        return value
    out = []
    for part in parts:
        if part.lower() in ("none", "null", ""):
            out.append(None)
            continue
        try:
            out.append(float(part))
        except ValueError:
            return value
    return out


def _expect(config, key, wanted, reasons, what=None):
    """Record a reason unless the summary says `key` is `wanted`. A summary that does not say anything is a reason too."""
    have = config.get(key, NOT_RECORDED)
    if have is NOT_RECORDED:
        reasons.append(f"it does not record {key}, and the benchmark has {what or wanted!r}")
        return
    if key == "edge_cutoff":
        same = comparable_edge_cutoff(have) == comparable_edge_cutoff(wanted)
    else:
        same = have == wanted
    if not same:
        reasons.append(f"it was sampled with {key}={have!r} and the benchmark uses {wanted!r}")


def docking_mismatches(config):
    """The reasons why a summary's config does not describe the benchmark's Vina docking. An empty list means that it does.
    mismatches() uses it for a call that asks for the docking, and check_benchmark.py before it scores the Vina column."""
    if config.get("dock") is not True:
        return ["it did not dock its molecules"]
    reasons = []
    for key, wanted in DOCKING.items():
        _expect(config, key, wanted, reasons)
    return reasons


def mismatches(summary, kind, ckpt_md5=None, resample_seed=None, dock=False):
    """The reasons why the run that `summary` describes is not the run asked for. An empty list means that it is."""
    config, metrics = summary.get("config"), summary.get("metrics")
    if not isinstance(config, dict) or not isinstance(metrics, dict):
        return ["summary.json has no config and metrics"]
    benchmark = BENCHMARKS[kind]
    pockets, mols = benchmark["pockets"], benchmark["mols"]
    reasons = []

    _expect(config, "dataset", benchmark["dataset"], reasons)
    _expect(config, "n_train_smiles_for_novelty", benchmark["n_train_smiles"], reasons,
            what=f"the novelty reference of {benchmark['n_train_smiles']} training SMILES")

    n_pockets, n_generated = metrics.get("n_pockets"), metrics.get("n_generated")
    if n_pockets != pockets:
        reasons.append(f"it covers {n_pockets!r} pockets and the benchmark has {pockets}")
    panel = config.get("n_panel")
    if panel is None:
        reasons.append(f"it does not record the size of its test split (n_panel), and the benchmark has {pockets} pockets")
    elif panel != pockets:
        reasons.append(f"its test split holds {panel!r} pockets and the benchmark has {pockets}")
    limit = config.get("limit_pockets", NOT_RECORDED)
    if limit is NOT_RECORDED:
        reasons.append("it does not record limit_pockets, so it cannot be shown to cover the whole test split")
    elif limit is not None:
        reasons.append(f"it was limited to {limit!r} pockets (--limit_pockets) and the benchmark runs the whole test split")
    if config.get("mols_per_pocket") != mols:
        reasons.append(f"it has {config.get('mols_per_pocket')!r} attempts per pocket and the benchmark has {mols}")
    elif n_generated != (n_pockets or 0) * mols:
        reasons.append(f"it counts {n_generated!r} attempts for {n_pockets!r} pockets of {mols}")

    for key, wanted in PROTOCOL.items():
        _expect(config, key, wanted, reasons)

    have = config.get("resample_seed")
    if have != resample_seed or (have is not None and type(have) is not int):
        reasons.append(f"it was sampled with resample_seed={have!r} and the call asks for {resample_seed!r}")
    elif resample_seed is not None:
        try:
            wanted = current_derivation()
        except ImportError as error:
            reasons.append(f"the seed derivation of this code cannot be read ({error})")
        else:
            if config.get("resample_derivation") != wanted:
                reasons.append(f"its seed derivation is {config.get('resample_derivation')!r} and this code has {wanted!r}")

    if ckpt_md5:
        recorded = config.get("ckpt_md5")
        if not recorded:
            reasons.append(f"it records no weight md5, so it cannot be tied to the weight file in place (md5 {ckpt_md5})")
        elif recorded != ckpt_md5:
            reasons.append(f"it was made with a weight file of md5 {recorded} and the one in place has {ckpt_md5}")

    if dock:
        reasons.extend(docking_mismatches(config))
    return reasons


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--summary", type=Path, required=True)
    ap.add_argument("--kind", choices=sorted(BENCHMARKS), required=True, help="the benchmark that the run is asked to be")
    ap.add_argument("--ckpt-md5", default=None, help="md5 of the weight file in place; leave out when there is none")
    ap.add_argument("--resample-seed", type=int, default=None)
    ap.add_argument("--dock", action="store_true", help="the call asks for the docking of the molecules")
    args = ap.parse_args(argv)
    try:
        summary = json.loads(args.summary.read_text())
    except (OSError, ValueError) as error:
        print(f"{args.summary}: cannot be read ({error})", file=sys.stderr)
        return 1
    reasons = mismatches(summary, args.kind, args.ckpt_md5, args.resample_seed, args.dock)
    for reason in reasons:
        print(f"{args.summary}: {reason}", file=sys.stderr)
    return 1 if reasons else 0


if __name__ == "__main__":
    sys.exit(main())
