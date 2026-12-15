"""scripts/run_benchmark.sh: what it passes to the evaluator, and when it calls a run finished.

The launcher is the real one. The evaluator is a stand-in that only records the arguments it is called with (and the GPU it is
given), and fails when it is told to, so these tests cover the part that no evaluator test can: that the arguments after the tag
reach every shard, and that RUN_DONE, which scripts/reproduce_all.sh trusts when it reuses a run, exists only after every step.
"""
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATASET = "pdbbind_filtered_clean_recovered_allatom8"

STAND_IN_EVALUATOR = '''\
import os
import sys

with open(os.environ["ARGV_LOG"], "a") as log:
    log.write(os.environ.get("CUDA_VISIBLE_DEVICES", "-") + " | " + " ".join(sys.argv[1:]) + "\\n")
if "--merge" in sys.argv:
    sys.exit(int(os.environ.get("MERGE_EXIT", "0")))
if os.environ.get("FAIL_SHARD") == sys.argv[sys.argv.index("--shard") + 1]:
    sys.exit(1)
'''

STAND_IN_CLASH = '''\
import os
import sys
from pathlib import Path

argv = sys.argv[1:]
run = Path(argv[argv.index("--run") + 1])              # <run directory>/samples/<tag>
done = (run.parents[1] / "RUN_DONE").exists()
with open(os.environ["CLASH_LOG"], "a") as log:
    log.write(" ".join(argv) + " | run_done_present=" + str(done) + "\\n")
sys.exit(int(os.environ.get("CLASH_EXIT", "0")))
'''


def _launcher_repo(tmp_path):
    """The real config.sh and run_benchmark.sh around a stand-in evaluator, a stand-in weight file and an empty store."""
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    for name in ("config.sh", "run_benchmark.sh"):
        shutil.copy(REPO / "scripts" / name, repo / "scripts" / name)
    evaluator = repo / "pipelines" / "consistency" / "evaluate_pretrain_testset.py"
    evaluator.parent.mkdir(parents=True)
    evaluator.write_text(STAND_IN_EVALUATOR)
    (evaluator.parent / "measure_pose_clashes.py").write_text(STAND_IN_CLASH)
    (repo / "data" / "pretrain_generative").mkdir(parents=True)
    weight = repo / "weights" / "pretrain_pdbbind" / "bondhopp_pretrain_pdbbind.pt"
    weight.parent.mkdir(parents=True)
    weight.write_bytes(b"a stand-in for a weight file")
    (repo / "data" / "processed" / DATASET).mkdir(parents=True)
    return repo, hashlib.md5(weight.read_bytes()).hexdigest()


def _launch(repo, tmp_path, *arguments, **env):
    log = tmp_path / "evaluator_calls.txt"
    full_env = {**os.environ, "REPRODUCTION_DIR": str(tmp_path / "out"), "BONDHOPP_PYTHON": "python3", "SKIP_CLASH": "1",
                "ARGV_LOG": str(log), "CLASH_LOG": str(tmp_path / "clash_calls.txt"), "PYTHONDONTWRITEBYTECODE": "1", **env}
    done = subprocess.run(["bash", str(repo / "scripts" / "run_benchmark.sh"), "pdbbind", "r1", *arguments], env=full_env,
                          capture_output=True, text=True, timeout=120, cwd=repo)
    calls = log.read_text().splitlines() if log.exists() else []
    return done, calls, tmp_path / "out" / "runs" / "pdbbind" / "r1"


def test_one_gpu_runs_the_evaluator_once_with_the_benchmark_settings_and_marks_the_run_done(tmp_path):
    repo, md5 = _launcher_repo(tmp_path)
    done, calls, run = _launch(repo, tmp_path)
    assert done.returncode == 0, done.stderr
    assert len(calls) == 1
    gpu, arguments = calls[0].split(" | ")
    assert gpu == "0"
    for expected in ("--mols_per_pocket 100", "--eval_sampling_steps 100", "--horizon 100", "--edge_cutoff none,5,5",
                     "--batch_size 64", "--num_shards 1", "--shard 0", "--exp r1", "--split test"):
        assert expected in arguments, expected
    assert "--resample_seed" not in arguments
    assert (run / "RUN_DONE").is_file()
    record = (run / "RUN_RECORD.txt").read_text()
    assert 'extra_arguments=""' in record and f"weight_md5={md5}" in record


def test_arguments_after_the_tag_reach_the_evaluator_and_are_recorded(tmp_path):
    repo, _ = _launcher_repo(tmp_path)
    done, calls, run = _launch(repo, tmp_path, "--resample_seed", "11")
    assert done.returncode == 0, done.stderr
    assert calls[0].endswith("--resample_seed 11")
    assert 'extra_arguments="--resample_seed 11"' in (run / "RUN_RECORD.txt").read_text()


def test_arguments_after_the_tag_reach_every_shard_of_a_run_on_two_gpus(tmp_path):
    repo, _ = _launcher_repo(tmp_path)
    done, calls, run = _launch(repo, tmp_path, "--resample_seed", "11", BONDHOPP_GPUS="0,1", MERGE_EXIT="1")
    shards = sorted(call for call in calls if "--merge" not in call)
    assert len(shards) == 2 and len(calls) == 3                  # two shards, then the merge that this test makes fail
    assert shards[0].startswith("0 | ") and "--num_shards 2 --shard 0" in shards[0]
    assert shards[1].startswith("1 | ") and "--num_shards 2 --shard 1" in shards[1]
    assert all(call.endswith("--resample_seed 11") for call in shards)
    assert done.returncode != 0 and not (run / "RUN_DONE").exists()     # the merge failed, so the run is not finished


def test_a_failing_shard_stops_the_merge_and_leaves_no_run_done(tmp_path):
    repo, _ = _launcher_repo(tmp_path)
    done, calls, run = _launch(repo, tmp_path, BONDHOPP_GPUS="0,1", FAIL_SHARD="1")
    assert done.returncode == 1
    assert "refusing to merge a partial test split" in done.stderr
    assert not any("--merge" in call for call in calls)
    assert not (run / "RUN_DONE").exists()


def test_a_failing_single_shard_leaves_no_run_done(tmp_path):
    repo, _ = _launcher_repo(tmp_path)
    done, calls, run = _launch(repo, tmp_path, FAIL_SHARD="0")
    assert done.returncode != 0 and len(calls) == 1
    assert not (run / "RUN_DONE").exists()


def test_the_launcher_does_not_overwrite_an_existing_run(tmp_path):
    repo, _ = _launcher_repo(tmp_path)
    (tmp_path / "out" / "runs" / "pdbbind" / "r1").mkdir(parents=True)
    done, calls, _ = _launch(repo, tmp_path)
    assert done.returncode == 1 and "already exists, refusing to overwrite" in done.stderr
    assert calls == []


# --- the clash measurement is the last step, so a run is done only after it --------------------------------------------------

def _clash_calls(tmp_path):
    log = tmp_path / "clash_calls.txt"
    return log.read_text().splitlines() if log.exists() else []


def test_the_pdbbind_run_ends_with_the_clash_measurement_and_is_marked_done_after_it(tmp_path):
    repo, _ = _launcher_repo(tmp_path)
    done, _, run = _launch(repo, tmp_path, SKIP_CLASH="0")
    assert done.returncode == 0, done.stderr
    (call,) = _clash_calls(tmp_path)
    assert f"--run {run}/samples/r1" in call and f"--out {run}/clash/r1" in call
    assert call.endswith("run_done_present=False")       # the marker did not exist while the last step ran
    assert (run / "RUN_DONE").is_file()


def test_a_failing_clash_measurement_leaves_no_run_done(tmp_path):
    repo, _ = _launcher_repo(tmp_path)
    done, calls, run = _launch(repo, tmp_path, SKIP_CLASH="0", CLASH_EXIT="1")
    assert done.returncode != 0 and len(_clash_calls(tmp_path)) == 1
    assert len(calls) == 1                               # the evaluator had finished: only the last step failed
    assert not (run / "RUN_DONE").exists() and not (run / "RUN_DONE.partial").exists()


def test_a_failing_clash_measurement_after_two_shards_and_a_merge_leaves_no_run_done(tmp_path):
    repo, _ = _launcher_repo(tmp_path)
    done, calls, run = _launch(repo, tmp_path, BONDHOPP_GPUS="0,1", SKIP_CLASH="0", CLASH_EXIT="1")
    assert done.returncode != 0 and any("--merge" in call for call in calls)
    assert not (run / "RUN_DONE").exists()


def test_the_clash_measurement_is_left_out_when_it_is_not_asked_for(tmp_path):
    repo, _ = _launcher_repo(tmp_path)
    done, _, run = _launch(repo, tmp_path, SKIP_CLASH="1")
    assert done.returncode == 0 and _clash_calls(tmp_path) == [] and (run / "RUN_DONE").is_file()


# --- the tag is claimed in one step ------------------------------------------------------------------------------------------

def _slow_mkdir(tmp_path):
    """A mkdir that waits before it creates a run directory, so that two launches of one tag are both past any test for it
    when the first is still creating it. A launcher that tests and then creates lets both through, one that creates does not."""
    folder = tmp_path / "slow_bin"
    folder.mkdir()
    stand_in = folder / "mkdir"
    stand_in.write_text('''#!/bin/bash
case "${@: -1}" in */runs/pdbbind/r1|*/runs/pdbbind/r1/samples) sleep 0.6 ;; esac
exec /bin/mkdir "$@"
''')
    stand_in.chmod(0o755)
    return f"{folder}{os.pathsep}{os.environ['PATH']}"


def test_two_launches_of_the_same_tag_started_together_cannot_both_run(tmp_path):
    repo, _ = _launcher_repo(tmp_path)
    env = {**os.environ, "REPRODUCTION_DIR": str(tmp_path / "out"), "BONDHOPP_PYTHON": "python3", "SKIP_CLASH": "1",
           "ARGV_LOG": str(tmp_path / "evaluator_calls.txt"), "PYTHONDONTWRITEBYTECODE": "1", "PATH": _slow_mkdir(tmp_path)}
    command = ["bash", str(repo / "scripts" / "run_benchmark.sh"), "pdbbind", "r1"]
    launches = [subprocess.Popen(command, env=env, cwd=repo, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                for _ in range(2)]
    results = [(launch.wait(timeout=120), launch.stderr.read()) for launch in launches]
    assert sorted(code for code, _ in results) == [0, 1], results
    assert any("already exists, refusing to overwrite" in error for _, error in results)
    assert len((tmp_path / "evaluator_calls.txt").read_text().splitlines()) == 1     # the evaluator ran once


def test_an_output_folder_that_cannot_be_made_stops_the_launcher_before_any_sampling(tmp_path):
    repo, _ = _launcher_repo(tmp_path)
    (tmp_path / "out").write_text("a file where the output folder should be")
    done, calls, _ = _launch(repo, tmp_path)
    assert done.returncode != 0 and calls == []
    assert "already exists" not in done.stderr


def test_a_run_directory_that_cannot_be_created_is_not_reported_as_existing(tmp_path):
    """Only the creation of the run's own directory fails, as it does when a disk is full, so the launcher is past its parent."""
    repo, _ = _launcher_repo(tmp_path)
    folder = tmp_path / "failing_bin"
    folder.mkdir()
    (folder / "mkdir").write_text('''#!/bin/bash
case "${@: -1}" in */runs/pdbbind/r1) echo "mkdir: cannot create directory: Disk quota exceeded" >&2; exit 1 ;; esac
exec /bin/mkdir "$@"
''')
    (folder / "mkdir").chmod(0o755)
    done, calls, run = _launch(repo, tmp_path, PATH=f"{folder}{os.pathsep}{os.environ['PATH']}")
    assert done.returncode == 1 and calls == [] and not run.exists()
    assert "already exists" not in done.stderr
    assert "cannot create" in done.stderr and "Disk quota exceeded" in done.stderr
