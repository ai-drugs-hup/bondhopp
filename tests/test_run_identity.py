"""pipelines/reproduce/run_identity.py: is a finished run the one that a call of scripts/reproduce_all.sh asks for?

Scoring a run against the printed row is only meaningful if the run is that benchmark. A run is accepted only if its own summary
says so: the dataset and the split, the whole test split (no --limit_pockets) with the benchmark's attempts, a novelty reference
of the printed row's size, the launcher's and the evaluator's sampler settings, the seed that was asked for, the weight in place,
and with --dock the Vina protocol. What a summary does not say is not accepted. Arguments after the tag of scripts/run_benchmark.sh reach the evaluator
last, so a direct launch can make an honestly labelled run of another split or another docking engine, and the counts alone
would not tell.
"""
import json
import re
import sys
from pathlib import Path

import pytest

from pipelines.consistency import evaluate_pretrain_testset as E
from pipelines.consistency.evaluate_pretrain_testset import RESAMPLE_DERIVATION
from pipelines.reproduce import run_identity

REPO = Path(__file__).resolve().parents[1]
MD5 = "a" * 32


def summary(kind="pdbbind", metrics=None, **config):
    """The summary of a finished default run of the benchmark `kind`, with the fields of `config` replaced."""
    benchmark = run_identity.BENCHMARKS[kind]
    pockets, mols = benchmark["pockets"], benchmark["mols"]
    config = {"dataset": benchmark["dataset"], "n_train_smiles_for_novelty": benchmark["n_train_smiles"],
              "mols_per_pocket": mols, "n_panel": pockets, "resample_seed": None, "resample_derivation": None,
              "ckpt_md5": MD5, "dock": False, "limit_pockets": None, **run_identity.PROTOCOL, **config}
    return {"config": config, "metrics": {"n_pockets": pockets, "n_generated": pockets * mols, **(metrics or {})}}


def docked(kind="crossdocked", **config):
    return summary(kind, **{"dock": True, **run_identity.DOCKING, **config})


def reasons(summary_, kind="pdbbind", **asked):
    return run_identity.mismatches(summary_, kind, **asked)


# --- the run that is asked for -----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("kind", ["pdbbind", "crossdocked"])
def test_a_default_run_of_the_whole_benchmark_is_the_run_asked_for(kind):
    assert reasons(summary(kind), kind) == []
    assert reasons(summary(kind), kind, ckpt_md5=MD5) == []


def test_a_seeded_run_is_the_run_asked_for_when_seed_and_derivation_agree():
    seeded = summary(resample_seed=5, resample_derivation=RESAMPLE_DERIVATION)
    assert reasons(seeded, resample_seed=5) == []


def test_zero_is_a_seed_and_not_the_absence_of_one():
    seeded = summary(resample_seed=0, resample_derivation=RESAMPLE_DERIVATION)
    assert reasons(seeded, resample_seed=0) == []
    assert "resample_seed=0 and the call asks for None" in reasons(seeded)[0]
    assert "resample_seed=None and the call asks for 0" in reasons(summary(), resample_seed=0)[0]


def test_a_summary_from_before_the_option_existed_is_read_as_a_default_run():
    old = summary()
    del old["config"]["resample_seed"], old["config"]["resample_derivation"]
    assert reasons(old) == []


def test_a_run_that_docked_is_accepted_for_a_call_that_does_not_ask_for_the_docking():
    assert reasons(docked(), "crossdocked") == []


def test_a_docked_run_with_the_vina_protocol_of_the_benchmark_is_the_run_asked_for():
    assert reasons(docked(), "crossdocked", dock=True) == []


# --- what the summary does not say is not accepted ---------------------------------------------------------------------------

@pytest.mark.parametrize("key", ["dataset", "n_train_smiles_for_novelty", *run_identity.PROTOCOL])
def test_a_summary_that_does_not_record_a_setting_is_refused(key):
    unknown = summary()
    del unknown["config"][key]
    found = reasons(unknown)
    assert any(f"does not record {key}" in reason for reason in found), found


def test_a_summary_that_does_not_record_its_test_split_size_is_refused():
    unknown = summary()
    del unknown["config"]["n_panel"]
    assert any("does not record the size of its test split" in reason for reason in reasons(unknown))


@pytest.mark.parametrize("key", run_identity.DOCKING)
def test_a_docked_run_that_does_not_record_how_it_docked_is_refused(key):
    unknown = docked()
    del unknown["config"][key]
    assert any(f"does not record {key}" in reason for reason in reasons(unknown, "crossdocked", dock=True))


def test_a_summary_from_before_the_weights_md5_was_recorded_cannot_be_tied_to_the_weight_in_place():
    old = summary()
    del old["config"]["ckpt_md5"]
    assert any("records no weight md5" in reason for reason in reasons(old, ckpt_md5="b" * 32))
    assert reasons(old) == []            # nothing in place to compare with: the script says so, and asks nothing of the run


# --- a run of another benchmark, or sampled with other settings, is refused with the reason ----------------------------------

@pytest.mark.parametrize("label, kind, run, asked, expected", [
    ("a smoke run over a few pockets", "pdbbind", summary(metrics={"n_pockets": 5, "n_generated": 100}), {}, "covers 5 pockets"),
    ("a test split of another size", "pdbbind", summary(n_panel=140), {}, "its test split holds 140 pockets"),
    ("other attempts per pocket", "pdbbind", summary(mols_per_pocket=1, metrics={"n_generated": 138}), {}, "1 attempts per pocket"),
    ("attempts that are not all counted", "pdbbind", summary(metrics={"n_generated": 138 * 20 - 1}), {}, "counts 2759 attempts"),
    ("the training split, in the right size", "crossdocked", summary("crossdocked", split="train"), {}, "split='train'"),
    ("the validation split", "pdbbind", summary(split="val"), {}, "split='val'"),
    ("the other benchmark's store", "crossdocked", summary("crossdocked", dataset="pdbbind_filtered_clean_recovered_allatom8"), {},
     "dataset='pdbbind_filtered_clean_recovered_allatom8'"),
    ("a novelty reference capped for speed", "crossdocked", summary("crossdocked", n_train_smiles_for_novelty=200), {},
     "n_train_smiles_for_novelty=200 and the benchmark uses 99653"),
    ("another rho", "crossdocked", summary("crossdocked", rho=4.0), {}, "rho=4.0 and the benchmark uses 7.0"),
    ("another sigma_max", "pdbbind", summary(sigma_max=40.0), {}, "sigma_max=40.0"),
    ("another sigma_min", "pdbbind", summary(sigma_min=0.01), {}, "sigma_min=0.01"),
    ("another sigma_data", "pdbbind", summary(sigma_data=1.0), {}, "sigma_data=1.0"),
    ("another number of sampling steps", "pdbbind", summary(eval_sampling_steps=50), {}, "eval_sampling_steps=50"),
    ("another horizon", "pdbbind", summary(horizon_T=50), {}, "horizon_T=50"),
    ("another batch size", "pdbbind", summary(batch_size=32), {}, "batch_size=32"),
    ("other edge cutoffs", "pdbbind", summary(edge_cutoff="none,5,8"), {}, "edge_cutoff='none,5,8'"),
    ("a default run, when a seed is asked", "pdbbind", summary(), {"resample_seed": 5}, "resample_seed=None and the call asks for 5"),
    ("a seeded run, when none is asked", "pdbbind", summary(resample_seed=5, resample_derivation=RESAMPLE_DERIVATION), {},
     "resample_seed=5 and the call asks for None"),
    ("another seed", "pdbbind", summary(resample_seed=6, resample_derivation=RESAMPLE_DERIVATION), {"resample_seed": 5},
     "resample_seed=6 and the call asks for 5"),
    ("a seed written as text", "pdbbind", summary(resample_seed="5", resample_derivation=RESAMPLE_DERIVATION),
     {"resample_seed": 5}, "resample_seed='5'"),
    ("a seed written as true", "pdbbind", summary(resample_seed=True, resample_derivation=RESAMPLE_DERIVATION),
     {"resample_seed": 1}, "resample_seed=True"),
    ("another derivation", "pdbbind", summary(resample_seed=5, resample_derivation="bondhopp-resample/v0"),
     {"resample_seed": 5}, "its seed derivation is 'bondhopp-resample/v0'"),
    ("a seeded run without a derivation", "pdbbind", summary(resample_seed=5), {"resample_seed": 5},
     "its seed derivation is None"),
    ("another weight file", "pdbbind", summary(), {"ckpt_md5": "b" * 32}, "made with a weight file of md5"),
    ("a run that did not dock, when docking is asked", "crossdocked", summary("crossdocked"), {"dock": True},
     "did not dock its molecules"),
    ("another docking engine", "crossdocked", docked(dock_engine="autodock_gpu"), {"dock": True},
     "dock_engine='autodock_gpu' and the benchmark uses 'vina'"),
    ("fewer poses", "crossdocked", docked(dock_nrun=1), {"dock": True}, "dock_nrun=1 and the benchmark uses 10"),
    ("a lower exhaustiveness", "crossdocked", docked(dock_exhaustiveness=1), {"dock": True}, "dock_exhaustiveness=1"),
])
def test_a_run_that_is_not_the_one_asked_for_is_refused_with_the_reason(label, kind, run, asked, expected):
    found = reasons(run, kind, **asked)
    assert found, label
    assert any(expected in reason for reason in found), (label, found)


def test_the_counterexamples_that_have_the_right_counts_are_refused():
    """A direct launch can add --split train --limit_pockets 100 or --dock_engine autodock_gpu: the counts of the whole benchmark,
    the weight and every launcher setting still match, and only the recorded protocol tells the run apart."""
    assert reasons(summary("crossdocked", split="train"), "crossdocked", ckpt_md5=MD5) != []
    assert reasons(docked(dock_engine="autodock_gpu"), "crossdocked", ckpt_md5=MD5, dock=True) != []


def test_every_reason_is_reported_not_only_the_first():
    both = reasons(summary(metrics={"n_pockets": 5, "n_generated": 100}, mols_per_pocket=1, split="train"), resample_seed=3)
    assert len(both) >= 4


def test_a_summary_without_config_and_metrics_is_refused():
    assert reasons({}) == ["summary.json has no config and metrics"]
    assert reasons({"config": {}, "metrics": "x"}) == ["summary.json has no config and metrics"]


# --- edge cutoffs are compared by value, as the evaluator reads them ---------------------------------------------------------

@pytest.mark.parametrize("spelling", ["none,5,5", "None,5.0,5.0", " none , 5 , 5 ", "null,5,5", ",5,5"])
def test_edge_cutoffs_written_differently_but_equal_are_the_same_setting(spelling):
    assert reasons(summary(edge_cutoff=spelling)) == []


@pytest.mark.parametrize("spelling", ["none,5,5", "None,5.0,5.0", "null,5,5", ",5,5", "none,5,8", "6,5,5", " none , 5 , 8 "])
def test_the_comparison_reads_a_cutoff_as_the_evaluator_does(spelling):
    assert tuple(run_identity.comparable_edge_cutoff(spelling)) == E._parse_edge_cutoff(spelling)


@pytest.mark.parametrize("spelling", ["none,5", "five", None, 5, ["none", 5, 5]])
def test_a_cutoff_that_is_not_three_values_is_not_the_launchers(spelling):
    assert any("edge_cutoff" in reason for reason in reasons(summary(edge_cutoff=spelling)))


# --- the numbers that are checked are the ones the launcher and the evaluator use ---------------------------------------------

def test_the_benchmarks_are_the_ones_the_launcher_runs():
    script = (REPO / "scripts" / "run_benchmark.sh").read_text()
    for kind, benchmark in run_identity.BENCHMARKS.items():
        block = re.search(rf"\n\s*{kind}\)(.*?);;", script, re.S).group(1)
        assert f"DATASET={benchmark['dataset']}\n" in block, kind
        assert f"MOLS={benchmark['mols']} " in block + " ", kind


def test_the_settings_that_are_checked_are_the_ones_the_launcher_passes():
    script = (REPO / "scripts" / "run_benchmark.sh").read_text()
    settings = run_identity.PROTOCOL
    assert f"--split {settings['split']}" in script
    assert (f"--eval_sampling_steps {settings['eval_sampling_steps']} --horizon {settings['horizon_T']} "
            f"--edge_cutoff {settings['edge_cutoff']}") in script
    assert f"BATCH_SIZE={settings['batch_size']}\n" in script
    assert "--dock --dock_engine {engine} --dock_nrun {nrun}".format(
        engine=run_identity.DOCKING["dock_engine"], nrun=run_identity.DOCKING["dock_nrun"]) in script


def test_the_sampler_settings_that_the_launcher_leaves_alone_are_the_evaluators_defaults(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["evaluate_pretrain_testset.py", "--ckpt", "w.pt", "--dataset", "d"])
    defaults = vars(E.parse_args())
    for key, wanted in run_identity.PROTOCOL.items():
        if key in ("rho", "sigma_min", "sigma_max", "sigma_data"):
            assert defaults[key] == wanted, key
    assert defaults["dock_exhaustiveness"] == run_identity.DOCKING["dock_exhaustiveness"]
    assert defaults["dock_nrun"] == run_identity.DOCKING["dock_nrun"]


# --- the command line ----------------------------------------------------------------------------------------------------------

def test_the_command_line_answers_with_the_exit_status_and_says_why_on_stderr(tmp_path, capsys):
    path = tmp_path / "summary.json"
    path.write_text(json.dumps(summary()))
    base = ["--summary", str(path), "--kind", "pdbbind"]
    assert run_identity.main(base) == 0
    assert capsys.readouterr().err == ""
    assert run_identity.main(base + ["--resample-seed", "5"]) == 1
    assert "resample_seed=None and the call asks for 5" in capsys.readouterr().err
    assert run_identity.main(base + ["--ckpt-md5", "b" * 32]) == 1
    assert run_identity.main(base + ["--dock"]) == 1
    capsys.readouterr()
    assert run_identity.main(["--summary", str(path), "--kind", "crossdocked"]) == 1       # the PDBBind run is not a CrossDocked one
    assert "dataset='pdbbind_filtered_clean_recovered_allatom8' and the benchmark uses 'crossdocked_allatom8'" in capsys.readouterr().err


def test_a_kind_that_is_not_a_benchmark_is_refused(tmp_path):
    path = tmp_path / "summary.json"
    path.write_text(json.dumps(summary()))
    with pytest.raises(SystemExit) as refused:
        run_identity.main(["--summary", str(path), "--kind", "tiny"])
    assert refused.value.code == 2


def test_an_unreadable_summary_is_refused_and_not_a_crash(tmp_path, capsys):
    base = ["--kind", "pdbbind"]
    assert run_identity.main(["--summary", str(tmp_path / "missing.json"), *base]) == 1
    assert "cannot be read" in capsys.readouterr().err
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    assert run_identity.main(["--summary", str(bad), *base]) == 1
    assert "cannot be read" in capsys.readouterr().err


# --- the whole split, and a number that is off by one in either direction ---------------------------------------------------------

def test_a_run_that_used_a_pocket_limit_is_not_the_whole_split_even_when_the_limit_equals_the_panel():
    """The summary records the panel after the limit. A store of 101 pockets with --limit_pockets 100 records n_panel=100, which
    only the limit tells apart from a store that has 100 pockets."""
    found = reasons(summary("crossdocked", limit_pockets=100), "crossdocked")
    assert any("limited to 100 pockets (--limit_pockets)" in reason for reason in found), found
    assert reasons(summary("crossdocked", limit_pockets=None), "crossdocked") == []


def test_a_summary_that_does_not_record_its_pocket_limit_is_refused():
    unknown = summary()
    del unknown["config"]["limit_pockets"]
    assert any("does not record limit_pockets" in reason for reason in reasons(unknown))


@pytest.mark.parametrize("kind", ["pdbbind", "crossdocked"])
@pytest.mark.parametrize("delta", [-1, 1])
@pytest.mark.parametrize("key, phrase", [
    ("n_panel", "its test split holds"),
    ("n_train_smiles_for_novelty", "n_train_smiles_for_novelty="),
    ("eval_sampling_steps", "eval_sampling_steps="),
    ("horizon_T", "horizon_T="),
    ("batch_size", "batch_size="),
])
def test_a_pinned_whole_number_that_is_off_by_one_in_either_direction_is_refused(kind, delta, key, phrase):
    run = summary(kind)
    run["config"][key] += delta
    found = reasons(run, kind)
    assert any(phrase in reason for reason in found), (key, delta, found)


@pytest.mark.parametrize("kind", ["pdbbind", "crossdocked"])
@pytest.mark.parametrize("delta", [-1, 1])
def test_a_count_of_pockets_or_attempts_that_is_off_by_one_in_either_direction_is_refused(kind, delta):
    benchmark = run_identity.BENCHMARKS[kind]
    pockets, mols = benchmark["pockets"], benchmark["mols"]
    assert any("covers" in reason for reason in reasons(summary(kind, metrics={"n_pockets": pockets + delta,
                                                                              "n_generated": (pockets + delta) * mols}), kind))
    assert any("attempts per pocket" in reason for reason in reasons(summary(kind, mols_per_pocket=mols + delta), kind))
    assert any("counts" in reason for reason in reasons(summary(kind, metrics={"n_generated": pockets * mols + delta}), kind))


@pytest.mark.parametrize("factor", [0.9, 1.1])
@pytest.mark.parametrize("key", ["rho", "sigma_min", "sigma_max", "sigma_data"])
def test_a_pinned_sigma_setting_that_is_a_little_off_in_either_direction_is_refused(key, factor):
    run = summary()
    run["config"][key] = run["config"][key] * factor
    assert any(f"{key}=" in reason for reason in reasons(run)), key


@pytest.mark.parametrize("delta", [-1, 1])
@pytest.mark.parametrize("key", ["dock_nrun", "dock_exhaustiveness"])
def test_a_vina_setting_that_is_off_by_one_in_either_direction_is_refused(key, delta):
    run = docked()
    run["config"][key] += delta
    assert any(f"{key}=" in reason for reason in reasons(run, "crossdocked", dock=True)), key


# --- the docking protocol is one function for the call that asks for it and for the scorer ----------------------------------------

def test_the_docking_protocol_of_a_summary_is_judged_by_one_function():
    assert run_identity.docking_mismatches(docked()["config"]) == []
    assert run_identity.docking_mismatches(summary("crossdocked")["config"]) == ["it did not dock its molecules"]
    found = run_identity.docking_mismatches(docked(dock_engine="autodock_gpu", dock_nrun=20)["config"])
    assert any("dock_engine='autodock_gpu'" in reason for reason in found) and any("dock_nrun=20" in reason for reason in found)
    missing = docked()["config"]
    del missing["dock_exhaustiveness"]
    assert any("does not record dock_exhaustiveness" in reason for reason in run_identity.docking_mismatches(missing))
