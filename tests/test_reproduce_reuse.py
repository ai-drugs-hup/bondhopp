"""scripts/reproduce_all.sh scores a run against the printed row only if it is the run that the call asks for.

A run is a tag under reproduction_output/runs, and an interrupted reproduction is restarted by running the script again. A run
that did not finish (no RUN_DONE), one taken with another resample seed or with none, one of another split or another store, one
that covers a smoke test's few pockets, one made with another weight file, or one without a measurement that is asked for is not
the sample that was asked for, and accepting it would pass the check on the wrong run. The same acceptance applies to a run
that the launcher has just made and to one that was found, because arguments after the tag reach the evaluator last and can
turn a launch into something else. With BONDHOPP_RESAMPLE_SEED set, run k is sampled with --resample_seed <seed + k - 1>.
"""
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from pipelines.consistency.evaluate_pretrain_testset import RESAMPLE_DERIVATION
from pipelines.reproduce import run_identity

REPO = Path(__file__).resolve().parents[1]
BENCHMARKS = run_identity.BENCHMARKS
# the stand-in table of a whole run has 2 valid molecules among the attempts of every pocket, so its validity follows the budget
PDBBIND_VALIDITY = 100 * 2 / BENCHMARKS["pdbbind"]["mols"]


def _table(kind, energy=None, valid_per_pocket=2):
    """The molecule table of a whole benchmark run, which check_benchmark.py can score: one row per attempt, the first attempts of
    every pocket valid molecules, and with `energy` each of those with that docking energy in the dock_dG column."""
    benchmark = BENCHMARKS[kind]
    lines = ["rep,pocket,smiles,valid,dock_dG"]
    for rep in range(benchmark["mols"]):
        for pocket in range(benchmark["pockets"]):
            valid = rep < valid_per_pocket
            smiles = ("CCO" if rep % 2 == 0 else "CCN") if valid else ""
            docking = energy if valid and energy is not None else ""
            lines.append(f"{rep},data/p{pocket}/protein.pdb,{smiles},{int(valid)},{docking}")
    return "\n".join(lines) + "\n"


def _check_table(root, kind):
    """The rows that check_benchmark.py wrote for a part, by metric. Empty when the part never got as far as scoring."""
    path = Path(root) / f"{kind}_check.csv"
    if not path.exists():
        return {}
    with open(path, newline="") as handle:
        return {row["metric"]: row for row in csv.DictReader(handle)}


def _finished_run(root, tag, kind="pdbbind", done=True, clash=False, pockets=None, mols=None, metrics=None, drop=(), table=None,
                  **config):
    """A run directory as scripts/run_benchmark.sh leaves it, with the summary of the whole benchmark unless told otherwise.
    `drop` names settings that the summary does not record. A whole benchmark comes with a complete molecule table, so that a
    run that is accepted is scored, and a smaller one with an empty table, because it is refused before anything reads it."""
    benchmark = BENCHMARKS[kind]
    full_pockets, full_mols = benchmark["pockets"], benchmark["mols"]
    whole = pockets is None and mols is None
    pockets = full_pockets if pockets is None else pockets
    mols = full_mols if mols is None else mols
    run = root / "runs" / kind / tag
    samples = run / "samples" / tag
    samples.mkdir(parents=True)
    config = {"dataset": benchmark["dataset"], "n_train_smiles_for_novelty": benchmark["n_train_smiles"],
              "mols_per_pocket": mols, "n_panel": full_pockets, "limit_pockets": None, **run_identity.PROTOCOL, **config}
    if config.get("dock"):
        config = {**run_identity.DOCKING, **config}
    for key in drop:
        del config[key]
    metrics = {"n_pockets": pockets, "n_generated": pockets * mols, "Novelty": 1.0, **(metrics or {})}
    (samples / "summary.json").write_text(json.dumps({"config": config, "metrics": metrics}))
    (samples / "per_molecule.csv").write_text((_table(kind) if whole else "rep,pocket,smiles,valid\n") if table is None else table)
    (run / "RUN_RECORD.txt").write_text(f"shards=1 extra_arguments=\"{config}\"\n")
    if clash:
        (run / "clash" / tag).mkdir(parents=True)
        (run / "clash" / tag / "summary.json").write_text(json.dumps({"generated": {"n_molecules": 100, "clash_rate_vdw": 0.25}}))
    if done:
        (run / "RUN_DONE").write_text("finished\n")


def _seeded(seed, **config):
    return {"resample_seed": seed, "resample_derivation": RESAMPLE_DERIVATION, **config}


def _weights(tmp_path, kind="pdbbind"):
    """A stand-in weight file where the scripts look for it. Returns the weights directory and the md5 of the file."""
    name = {"pdbbind": "pretrain_pdbbind", "crossdocked": "pretrain_crossdocked"}[kind]
    path = tmp_path / "weights" / name / f"bondhopp_{name}.pt"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"a stand-in for a weight file")
    return tmp_path / "weights", hashlib.md5(path.read_bytes()).hexdigest()


def _reproduce(root, seed=None, runs=1, repo=REPO, part="pdbbind", **extra_env):
    # WEIGHTS_DIR names a folder that does not exist unless a test sets it. Otherwise the result would depend on whether the machine
    # has the released weights under weights/ (a reader who followed the README has), because a run whose summary records no weight
    # md5 is refused when a weight file is in place.
    env = {**os.environ, "REPRODUCTION_DIR": str(root), "WEIGHTS_DIR": f"{root}-no-weights", "BONDHOPP_PYTHON": sys.executable,
           "SKIP_CLASH": "1", "BONDHOPP_RUNS": str(runs), "PYTHONDONTWRITEBYTECODE": "1", **extra_env}
    env.pop("BONDHOPP_RESAMPLE_SEED", None)
    if seed is not None:
        env["BONDHOPP_RESAMPLE_SEED"] = str(seed)
    return subprocess.run(["bash", str(repo / "scripts" / "reproduce_all.sh"), part], env=env, capture_output=True, text=True,
                          timeout=300, cwd=repo)


def _repo_with_a_stand_in_launcher(tmp_path):
    """The scripts under test and the real pipelines folder, beside a scripts/run_benchmark.sh that records the arguments it is
    called with and then puts in place the run directory that the test prepared for that tag under $PREPARED, which is what the
    real launcher leaves behind. A tag with nothing prepared leaves nothing behind."""
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    for name in ("config.sh", "reproduce_all.sh"):
        shutil.copy(REPO / "scripts" / name, repo / "scripts" / name)
    (repo / "pipelines").symlink_to(REPO / "pipelines")
    stand_in = repo / "scripts" / "run_benchmark.sh"
    stand_in.write_text('#!/bin/bash\n'
                        'echo "$@" >> "$LAUNCH_LOG"\n'
                        'prepared="${PREPARED:-/nonexistent}/runs/$1/$2"\n'
                        '[ ! -d "$prepared" ] || { mkdir -p "$REPRODUCTION_DIR/runs/$1"; cp -r "$prepared" "$REPRODUCTION_DIR/runs/$1/$2"; }\n')
    stand_in.chmod(0o755)
    return repo


def _launch_env(tmp_path):
    return {"LAUNCH_LOG": str(tmp_path / "launches.txt"), "PREPARED": str(tmp_path / "prepared")}


def _launches(tmp_path):
    log = tmp_path / "launches.txt"
    return log.read_text().splitlines() if log.exists() else []


# --- a finished run is reused only if it is the run that is asked for ----------------------------------------------------------

def test_a_default_run_is_not_reused_for_a_seeded_call(tmp_path):
    _finished_run(tmp_path, "r1")
    done = _reproduce(tmp_path, seed=5)
    assert "resample_seed=None and the call asks for 5" in done.stderr
    assert "holds a run that is not the one this call asks for" in done.stderr
    assert "reusing the finished run" not in done.stdout and done.returncode == 1


def test_a_seeded_run_is_not_reused_for_a_default_call(tmp_path):
    _finished_run(tmp_path, "r1", **_seeded(5))
    done = _reproduce(tmp_path)
    assert "resample_seed=5 and the call asks for None" in done.stderr
    assert "reusing the finished run" not in done.stdout


def test_a_run_with_the_seed_that_is_asked_for_is_reused(tmp_path):
    _finished_run(tmp_path, "r1", **_seeded(5))
    done = _reproduce(tmp_path, seed=5)
    assert "reusing the finished run" in done.stdout
    assert "not the one this call asks for" not in done.stderr
    assert float(_check_table(tmp_path, "pdbbind")["validity"]["mean"]) == pytest.approx(PDBBIND_VALIDITY)      # it was scored


def test_a_run_from_before_the_option_existed_counts_as_a_default_run(tmp_path):
    _finished_run(tmp_path, "r1", drop=())                # no resample_seed in its summary at all
    done = _reproduce(tmp_path)
    assert "reusing the finished run" in done.stdout
    assert "not the one this call asks for" not in done.stderr
    assert _check_table(tmp_path, "pdbbind")["validity"]["K"] == "1"


def test_run_k_is_sampled_with_the_seed_plus_k_minus_one(tmp_path):
    _finished_run(tmp_path, "r1", **_seeded(5))
    _finished_run(tmp_path, "r2", **_seeded(6))
    done = _reproduce(tmp_path, seed=5, runs=2)
    assert done.stdout.count("reusing the finished run") == 2
    assert "not the one this call asks for" not in done.stderr
    assert _check_table(tmp_path, "pdbbind")["validity"]["K"] == "2"


def test_a_second_run_with_the_first_runs_seed_is_refused(tmp_path):
    _finished_run(tmp_path, "r1", **_seeded(5))
    _finished_run(tmp_path, "r2", **_seeded(5))           # one sample twice
    done = _reproduce(tmp_path, seed=5, runs=2)
    assert "resample_seed=5 and the call asks for 6" in done.stderr


def test_a_run_that_did_not_finish_is_not_reused_and_not_started_over(tmp_path):
    _finished_run(tmp_path, "r1", done=False)
    done = _reproduce(tmp_path)
    assert "has no RUN_DONE: its run did not finish, or a launcher is still writing it" in done.stderr
    assert "reusing the finished run" not in done.stdout
    assert done.returncode == 1


def test_a_run_over_a_smoke_tests_few_pockets_is_not_reused(tmp_path):
    _finished_run(tmp_path, "r1", pockets=5)
    done = _reproduce(tmp_path)
    assert "covers 5 pockets and the benchmark has 138" in done.stderr
    assert "reusing the finished run" not in done.stdout


def test_a_run_sampled_with_other_settings_than_the_launchers_is_not_reused(tmp_path):
    _finished_run(tmp_path, "r1", eval_sampling_steps=50)
    done = _reproduce(tmp_path)
    assert "eval_sampling_steps=50 and the benchmark uses 100" in done.stderr
    assert "reusing the finished run" not in done.stdout


def test_a_run_with_one_attempt_per_pocket_is_not_reused(tmp_path):
    _finished_run(tmp_path, "r1", mols=1)
    done = _reproduce(tmp_path)
    assert f"1 attempts per pocket and the benchmark has {BENCHMARKS['pdbbind']['mols']}" in done.stderr


@pytest.mark.parametrize("label, kind, config, expected", [
    ("the training split, with the counts of the whole benchmark", "crossdocked", {"split": "train"}, "split='train'"),
    ("the store of the other benchmark", "crossdocked", {"dataset": "pdbbind_filtered_clean_recovered_allatom8"}, "dataset="),
    ("a novelty reference capped for speed", "crossdocked", {"n_train_smiles_for_novelty": 200}, "n_train_smiles_for_novelty=200"),
    ("another sigma schedule", "pdbbind", {"sigma_max": 40.0}, "sigma_max=40.0"),
    ("another rho", "pdbbind", {"rho": 4.0}, "rho=4.0"),
])
def test_a_run_of_another_split_store_or_schedule_is_not_reused(tmp_path, label, kind, config, expected):
    _finished_run(tmp_path, "r1", kind=kind, **config)
    done = _reproduce(tmp_path, part=kind)
    assert expected in done.stderr, label
    assert "reusing the finished run" not in done.stdout and done.returncode == 1


@pytest.mark.parametrize("key", ["dataset", "n_train_smiles_for_novelty", "n_panel", "batch_size", "edge_cutoff", "rho", "split"])
def test_a_run_whose_summary_does_not_say_how_it_was_made_is_not_reused(tmp_path, key):
    _finished_run(tmp_path, "r1", drop=(key,))
    done = _reproduce(tmp_path)
    assert "reusing the finished run" not in done.stdout and done.returncode == 1
    assert "does not record" in done.stderr


# --- the weight --------------------------------------------------------------------------------------------------------------

def test_a_run_made_with_another_weight_file_is_not_reused_and_the_same_one_is(tmp_path):
    weights, md5 = _weights(tmp_path)
    _finished_run(tmp_path / "other", "r1", ckpt_md5="0" * 32)
    done = _reproduce(tmp_path / "other", WEIGHTS_DIR=str(weights))
    assert "made with a weight file of md5" in done.stderr
    _finished_run(tmp_path / "same", "r1", ckpt_md5=md5)
    done = _reproduce(tmp_path / "same", WEIGHTS_DIR=str(weights))
    assert "reusing the finished run" in done.stdout


def test_a_run_that_records_no_weight_is_not_reused_when_a_weight_is_in_place(tmp_path):
    weights, _ = _weights(tmp_path)
    _finished_run(tmp_path / "run", "r1")                 # no ckpt_md5 in its summary
    done = _reproduce(tmp_path / "run", WEIGHTS_DIR=str(weights))
    assert "records no weight md5" in done.stderr and "reusing the finished run" not in done.stdout


def test_without_a_weight_file_the_script_says_that_the_weight_of_a_run_is_not_checked(tmp_path):
    _finished_run(tmp_path / "run", "r1")
    done = _reproduce(tmp_path / "run", WEIGHTS_DIR=str(tmp_path / "no_weights"))
    assert "NOTE: the weight file" in done.stderr and "is not in place" in done.stderr
    assert "reusing the finished run" in done.stdout


def test_a_weight_file_whose_md5_cannot_be_read_stops_the_part_and_is_not_taken_for_an_absent_one(tmp_path):
    weights, md5 = _weights(tmp_path)
    broken = tmp_path / "broken_bin"
    broken.mkdir()
    (broken / "md5sum").write_text("#!/bin/bash\necho 'md5sum: unreadable' >&2\nexit 1\n")
    (broken / "md5sum").chmod(0o755)
    _finished_run(tmp_path / "run", "r1", ckpt_md5="0" * 32)       # a run of another weight: it would be refused anyway if checked
    done = _reproduce(tmp_path / "run", WEIGHTS_DIR=str(weights), PATH=f"{broken}{os.pathsep}{os.environ['PATH']}")
    assert done.returncode == 1
    assert "cannot read the md5 of" in done.stderr
    assert "NOTE: the weight file" not in done.stderr and "reusing the finished run" not in done.stdout


# --- the clash measurement and the docking -------------------------------------------------------------------------------------

def test_a_run_made_without_the_clash_measurement_is_not_reused_when_it_is_asked_for(tmp_path):
    _finished_run(tmp_path / "without", "r1", clash=False)
    done = _reproduce(tmp_path / "without", SKIP_CLASH="0")
    assert "was made without the clash measurement" in done.stderr
    assert "reusing the finished run" not in done.stdout
    _finished_run(tmp_path / "with", "r1", clash=True)
    done = _reproduce(tmp_path / "with", SKIP_CLASH="0")
    assert "reusing the finished run" in done.stdout
    assert _check_table(tmp_path / "with", "pdbbind")["clash_vdw"]["verdict"] in ("PASS", "MISMATCH")      # the clash was scored


def test_the_crossdocked_benchmark_is_checked_the_same_way(tmp_path):
    _finished_run(tmp_path / "whole", "r1", kind="crossdocked")
    done = _reproduce(tmp_path / "whole", part="crossdocked")
    assert "reusing the finished run" in done.stdout
    assert float(_check_table(tmp_path / "whole", "crossdocked")["validity"]["mean"]) == pytest.approx(2.0)      # 2 of 100 attempts
    _finished_run(tmp_path / "short", "r1", kind="crossdocked", pockets=10)
    done = _reproduce(tmp_path / "short", part="crossdocked")
    assert "covers 10 pockets and the benchmark has 100" in done.stderr
    _finished_run(tmp_path / "undocked", "r1", kind="crossdocked", dock=False)
    done = _reproduce(tmp_path / "undocked", part="crossdocked", DOCK="1")
    assert "did not dock its molecules" in done.stderr
    _finished_run(tmp_path / "docked", "r1", kind="crossdocked", dock=True, table=_table("crossdocked", energy=-7.92))
    done = _reproduce(tmp_path / "docked", part="crossdocked", DOCK="1")
    assert "reusing the finished run" in done.stdout
    assert _check_table(tmp_path / "docked", "crossdocked")["dock_vina"]["verdict"] == "PASS"


def test_a_run_docked_with_another_engine_is_not_reused_for_the_docking_that_is_asked(tmp_path):
    _finished_run(tmp_path, "r1", kind="crossdocked", dock=True, dock_engine="autodock_gpu")
    done = _reproduce(tmp_path, part="crossdocked", DOCK="1")
    assert "dock_engine='autodock_gpu' and the benchmark uses 'vina'" in done.stderr
    assert "reusing the finished run" not in done.stdout


def test_the_vina_column_is_scored_from_a_run_docked_with_the_benchmarks_protocol_whether_or_not_docking_is_asked(tmp_path):
    _finished_run(tmp_path, "r1", kind="crossdocked", dock=True, table=_table("crossdocked", energy=-7.92))
    done = _reproduce(tmp_path, part="crossdocked")                 # DOCK is not set
    assert "reusing the finished run" in done.stdout
    row = _check_table(tmp_path, "crossdocked")["dock_vina"]
    assert row["verdict"] == "PASS" and row["n_scored"] == "200"


@pytest.mark.parametrize("settings", [{"dock_engine": "autodock_gpu"}, {"dock_nrun": 20}, {"dock_exhaustiveness": 32}],
                         ids=["another engine", "another number of poses", "another exhaustiveness"])
def test_the_vina_column_is_not_scored_from_a_run_docked_with_another_engine_or_protocol_when_docking_is_not_asked(tmp_path, settings):
    """A docked run is accepted for a call that does not ask for the docking, and its generation metrics are scored. The energies
    in its docking column are those of whatever docked it, and must not be read as the printed Vina value."""
    _finished_run(tmp_path, "r1", kind="crossdocked", dock=True, table=_table("crossdocked", energy=-7.92), **settings)
    done = _reproduce(tmp_path, part="crossdocked")                 # DOCK is not set
    scored = _check_table(tmp_path, "crossdocked")
    assert scored["dock_vina"]["verdict"] == "NOT COMPUTED"
    assert scored["validity"]["K"] == "1"
    assert "dock_vina is not scored" in done.stderr


# --- a run that the launcher has just made is accepted in the same way ----------------------------------------------------------

def test_a_run_that_the_launcher_made_is_the_benchmark_and_is_scored(tmp_path):
    repo = _repo_with_a_stand_in_launcher(tmp_path)
    _finished_run(tmp_path / "prepared", "r1")
    done = _reproduce(tmp_path / "out", repo=repo, EXPECTED_DIR=str(REPO / "expected_results"), **_launch_env(tmp_path))
    assert _launches(tmp_path) == ["pdbbind r1"]
    assert "not the one this call asks for" not in done.stderr and "reusing the finished run" not in done.stdout
    scored = _check_table(tmp_path / "out", "pdbbind")          # the run that the launcher made reached the checker
    assert scored["validity"]["K"] == "1" and float(scored["validity"]["mean"]) == pytest.approx(PDBBIND_VALIDITY)


def test_a_run_that_the_launcher_made_of_another_split_is_refused(tmp_path):
    """The counts are those of the whole benchmark: only the recorded split tells the run apart."""
    repo = _repo_with_a_stand_in_launcher(tmp_path)
    _finished_run(tmp_path / "prepared", "r1", split="train")
    done = _reproduce(tmp_path / "out", repo=repo, **_launch_env(tmp_path))
    assert done.returncode == 1 and "split='train'" in done.stderr
    assert "holds a run that is not the one this call asks for" in done.stderr


def test_a_run_that_the_launcher_made_with_another_seed_than_asked_is_refused(tmp_path):
    repo = _repo_with_a_stand_in_launcher(tmp_path)
    _finished_run(tmp_path / "prepared", "r1", **_seeded(99))
    done = _reproduce(tmp_path / "out", seed=5, repo=repo, **_launch_env(tmp_path))
    assert done.returncode == 1 and "resample_seed=99 and the call asks for 5" in done.stderr


def test_a_launcher_that_returns_without_marking_the_run_done_is_refused(tmp_path):
    repo = _repo_with_a_stand_in_launcher(tmp_path)
    _finished_run(tmp_path / "prepared", "r1", done=False)
    done = _reproduce(tmp_path / "out", repo=repo, **_launch_env(tmp_path))
    assert done.returncode == 1 and "returned without writing" in done.stderr and "RUN_DONE" in done.stderr


def test_a_launcher_that_makes_no_run_is_refused(tmp_path):
    repo = _repo_with_a_stand_in_launcher(tmp_path)
    done = _reproduce(tmp_path / "out", repo=repo, **_launch_env(tmp_path))
    assert done.returncode == 1 and "returned without writing" in done.stderr


# --- the number and the seeds of the runs --------------------------------------------------------------------------------------

def test_a_seed_that_is_not_an_integer_stops_the_script(tmp_path):
    for bad in ("abc", "-1", "1.5", "1" * 16):
        done = _reproduce(tmp_path, seed=bad)
        assert done.returncode == 2, bad
        assert "BONDHOPP_RESAMPLE_SEED must be a non-negative integer of at most 15 digits" in done.stderr


def test_a_number_of_runs_that_is_not_1_to_999_in_plain_decimal_stops_the_script(tmp_path):
    for bad in ("0", "abc", "-1", "1.5", "1000", "01", "007", "+1", " 1"):     # an empty value is an unset one: it gets the default 1
        done = _reproduce(tmp_path, runs=bad)
        assert done.returncode == 2, bad
        assert "BONDHOPP_RUNS must be a whole number from 1 to 999 in plain decimal" in done.stderr


@pytest.mark.parametrize("good", ["1", "9", "10", "999"])
def test_a_number_of_runs_in_plain_decimal_is_taken(good):
    done = subprocess.run(["bash", "-c", 'source scripts/config.sh && echo "$BONDHOPP_RUNS"'], capture_output=True, text=True,
                          cwd=REPO, env={**os.environ, "BONDHOPP_RUNS": good})
    assert done.returncode == 0 and done.stdout.strip() == good, done.stderr


def test_the_launcher_is_called_with_the_seed_of_each_run(tmp_path):
    repo = _repo_with_a_stand_in_launcher(tmp_path)
    for k, seed in enumerate((5, 6, 7), 1):
        _finished_run(tmp_path / "prepared", f"r{k}", **_seeded(seed))
    _reproduce(tmp_path / "out", seed=5, runs=3, repo=repo, **_launch_env(tmp_path))
    assert _launches(tmp_path) == ["pdbbind r1 --resample_seed 5", "pdbbind r2 --resample_seed 6", "pdbbind r3 --resample_seed 7"]


def test_the_launcher_gets_no_seed_by_default_and_zero_is_a_seed(tmp_path):
    repo = _repo_with_a_stand_in_launcher(tmp_path)
    for k in (1, 2):
        _finished_run(tmp_path / "prepared_default", f"r{k}")
    _reproduce(tmp_path / "default", runs=2, repo=repo, LAUNCH_LOG=str(tmp_path / "launches.txt"),
               PREPARED=str(tmp_path / "prepared_default"))
    assert _launches(tmp_path) == ["pdbbind r1", "pdbbind r2"]
    (tmp_path / "launches.txt").unlink()
    for k, seed in enumerate((0, 1), 1):
        _finished_run(tmp_path / "prepared_zero", f"r{k}", **_seeded(seed))
    _reproduce(tmp_path / "zero", seed=0, runs=2, repo=repo, LAUNCH_LOG=str(tmp_path / "launches.txt"),
               PREPARED=str(tmp_path / "prepared_zero"))
    assert _launches(tmp_path) == ["pdbbind r1 --resample_seed 0", "pdbbind r2 --resample_seed 1"]


def test_a_seed_with_a_leading_zero_is_read_as_decimal(tmp_path):
    repo = _repo_with_a_stand_in_launcher(tmp_path)
    for k, seed in enumerate((8, 9), 1):
        _finished_run(tmp_path / "prepared", f"r{k}", **_seeded(seed))
    _reproduce(tmp_path / "out", seed="08", runs=2, repo=repo, **_launch_env(tmp_path))
    assert _launches(tmp_path) == ["pdbbind r1 --resample_seed 8", "pdbbind r2 --resample_seed 9"]
