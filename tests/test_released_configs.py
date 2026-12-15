"""The six configs of the released models must be readable by the code that uses them.

A config that parses can still miss a key the trainer subscripts (a KeyError at launch) or carry a misspelt optional key
(silently ignored, the default used instead). These tests need neither data nor weights, except the last one, which compares
the generator configs with the released weight files when `weights/` is present and is skipped otherwise.
"""
import re
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CONFIGS = ROOT / "configs"
GENERATORS = ("pretrain_pdbbind", "pretrain_crossdocked", "finetune_egfr5cav")
TRAINERS = {
    "pretrain_pdbbind": ROOT / "pipelines/consistency/pretrain_consistency.py",
    "pretrain_crossdocked": ROOT / "pipelines/consistency/pretrain_consistency.py",
    "finetune_egfr5cav": ROOT / "pipelines/consistency/finetune_consistency.py",
}
RL = ("rl_phase1", "rl_phase2")


def load(name):
    return yaml.safe_load((CONFIGS / f"{name}.yaml").read_text())


def test_the_release_has_exactly_the_six_configs():
    assert sorted(p.stem for p in CONFIGS.glob("*.yaml")) == sorted(
        [*GENERATORS, *RL, "pic50_regressor"])


@pytest.mark.parametrize("name", [*GENERATORS, *RL, "pic50_regressor"])
def test_no_config_names_a_cluster_or_home_path(name):
    text = (CONFIGS / f"{name}.yaml").read_text()
    for needle in ("/scratch", "/software", "/home/", "/mnt/", "pawsey", "~/"):
        assert needle not in text, f"{name}.yaml mentions {needle}"


@pytest.mark.parametrize("name", GENERATORS)
def test_every_key_the_trainer_subscripts_is_in_the_config(name):
    """`yaml_config['a']` and `yaml_config['a']['b']` raise KeyError when absent; `.get` has a default and is optional."""
    cfg = load(name)
    source = TRAINERS[name].read_text()
    missing = []
    for top, sub in re.findall(r"yaml_config\[['\"](\w+)['\"]\](?:\[['\"](\w+)['\"]\])?", source):
        if top not in cfg:
            missing.append(top)
        elif sub and (not isinstance(cfg[top], dict) or sub not in cfg[top]):
            missing.append(f"{top}.{sub}")
    assert not missing, f"{name}.yaml lacks keys read by {TRAINERS[name].name}: {sorted(set(missing))}"


@pytest.mark.parametrize("name", GENERATORS)
def test_the_result_and_temporary_folders_sit_inside_the_repository_results_folder(name):
    cfg = load(name)
    assert cfg["result_dir"].startswith("results/"), cfg["result_dir"]
    assert cfg["model_config"]["data_dir"] == "data/processed"
    assert cfg["report_dir"].startswith("$(result_dir)") and cfg["tmp_dir"].startswith("$(result_dir)")


def test_the_three_generators_share_one_architecture():
    """The five released generators have one set of tensor shapes, so these keys must agree across the three configs."""
    keys = ("num_layers", "hidden_features", "joint_features", "attention", "ligand_features", "protein_features",
            "edge_cutoff", "condition_on_fg")
    values = {name: {k: load(name)["model_config"].get(k) for k in keys} for name in GENERATORS}
    first = values[GENERATORS[0]]
    for name in GENERATORS[1:]:
        assert values[name] == first, f"{name}: {values[name]} differs from {GENERATORS[0]}: {first}"


@pytest.mark.parametrize("name", RL)
def test_rl_configs_go_through_the_trainers_own_parser(name, monkeypatch, tmp_path):
    """Every key must be one the trainer accepts (a typo is otherwise ignored), and every value must reach `args` unchanged."""
    from pipelines.reinforcement_learning import rl_denovo_train as T

    monkeypatch.chdir(tmp_path)          # the parser makes <out_root>/exp_1_rlcm, and out_root is relative: keep it out of the repository
    cfg = load(name)
    allowed = set(T.DEFAULTS) | {"with_clash", "noise_to_next"}
    assert set(cfg) <= allowed, f"{name}.yaml has keys the trainer does not read: {sorted(set(cfg) - allowed)}"
    monkeypatch.setattr(sys, "argv", ["rl_denovo_train.py", "--config", str(CONFIGS / f"{name}.yaml"),
                                      "--experiment_id", "1"])
    args = T.parse_args()
    for key, value in cfg.items():
        assert getattr(args, key) == value, f"{name}: {key} is {getattr(args, key)!r} in the trainer, {value!r} in the file"


def test_the_two_rl_phases_differ_in_three_keys_only():
    p1, p2 = load("rl_phase1"), load("rl_phase2")
    assert sorted(k for k in set(p1) | set(p2) if p1.get(k) != p2.get(k)) == ["advantage", "ckpt", "rounds"]
    assert (p1["advantage"], p2["advantage"]) == ("size_std", "gate")
    assert p2["ckpt"].endswith("bondhopp_rl_phase1_round100.pt")


def test_the_regressor_config_has_the_keys_its_trainer_reads():
    cfg = load("pic50_regressor")
    source = (ROOT / "pipelines/reward_model/gvp/train_reward_model.py").read_text()
    for key in re.findall(r"config\[['\"](\w+)['\"]\](?!\[)", source):
        assert key in cfg, f"pic50_regressor.yaml lacks {key}"
    for top, sub in re.findall(r"config\[['\"](\w+)['\"]\]\[['\"](\w+)['\"]\]", source):
        assert sub in cfg[top], f"pic50_regressor.yaml lacks {top}.{sub}"
    assert cfg["model"]["use_ecfp"] is True


WEIGHTS = ROOT / "weights"


@pytest.mark.skipif(not WEIGHTS.is_dir(), reason="weights/ not present; see ARCHIVE.md")
@pytest.mark.parametrize("name", GENERATORS)
def test_the_generator_configs_describe_the_released_weights(name):
    """The architecture the loader infers from the tensor shapes of each released file must equal the config's model_config."""
    import torch

    from pipelines.consistency.evaluate_consistency_target import _infer_consistency_params_from_state_dict

    obj = torch.load(WEIGHTS / name / f"bondhopp_{name}.pt", map_location="cpu", weights_only=False)
    inferred = _infer_consistency_params_from_state_dict(obj["state_dict"])
    assert set(inferred) == {"attention", "joint_features", "hidden_features", "num_layers"}, inferred
    cfg = load(name)["model_config"]
    for key, value in inferred.items():
        assert cfg[key] == value, f"{name}: the weights have {key}={value}, the config says {cfg[key]}"
