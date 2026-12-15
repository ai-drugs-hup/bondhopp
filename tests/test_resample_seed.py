"""The opt-in --resample_seed of the evaluator, and what it must never change.

Without the option the evaluator sets no seed, draws nothing extra, and fingerprints its cache as it always did. With it, every
sampling batch is seeded from its own position, so runs with different seeds are separately seeded replicates, one seed gives one noise,
and a batch that is redrawn after a restart gets the noise it would have had. The evaluator's main() is run here on a stand-in
for the network and the data, which are not part of the repository, and the noise is whatever the sampler draws first.
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from rdkit import Chem

from pipelines.consistency import evaluate_pretrain_testset as E
from pipelines.consistency import resumable_io as rio
from pipelines.reproduce import check_benchmark

DATASET = "toy_store"
N_POCKETS = 5       # with --batch_size 2 the batches hold 2, 2 and 1 pockets
PASSES = 2          # --mols_per_pocket
N_UNITS = 6         # 2 passes x 3 batches

# The seed of one unit under derivation v1. If this fails, the rule that turns a seed into noise has changed and every run
# made with --resample_seed would differ from the ones made before: change RESAMPLE_DERIVATION, never this number alone.
PINNED = {
    (0, "ds", "test", 1, 64, 0, 0, 0): 7532565473940103747,
    (7, "pdbbind_filtered_clean_recovered_allatom8", "test", 2, 64, 1, 3, 128): 1887031310695740285,
}


# --- the derivation --------------------------------------------------------------------------------------------------------

def test_the_unit_seed_is_pinned_and_follows_the_stated_rule():
    for key, expected in PINNED.items():
        assert E.resample_unit_seed(*key) == expected
    text = "bondhopp-resample/v1|ds|test|0|1|64|0|0|0"
    assert E.RESAMPLE_DERIVATION == "bondhopp-resample/v1"
    assert E.resample_unit_seed(0, "ds", "test", 1, 64, 0, 0, 0) == int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")


def test_every_part_of_the_key_changes_the_seed():
    base = [5, "ds", "test", 2, 64, 1, 3, 128]
    changed = [[6, "ds", "test", 2, 64, 1, 3, 128], [5, "other", "test", 2, 64, 1, 3, 128], [5, "ds", "val", 2, 64, 1, 3, 128],
               [5, "ds", "test", 1, 64, 1, 3, 128], [5, "ds", "test", 2, 32, 1, 3, 128], [5, "ds", "test", 2, 64, 0, 3, 128],
               [5, "ds", "test", 2, 64, 1, 4, 128], [5, "ds", "test", 2, 64, 1, 3, 192]]
    seeds = {E.resample_unit_seed(*base)} | {E.resample_unit_seed(*key) for key in changed}
    assert len(seeds) == 1 + len(changed)


def test_neighbouring_master_seeds_and_shards_never_share_a_stream():
    seeds = [E.resample_unit_seed(master, DATASET, "test", 4, 64, shard, rep, start)
             for master in range(60) for shard in range(4) for rep in range(5) for start in (0, 64)]
    assert len(set(seeds)) == len(seeds)
    # the trap of adding the shard to the master seed: master 101 shard 1 and master 102 shard 0
    assert E.resample_unit_seed(101, DATASET, "test", 2, 64, 1, 0, 0) != E.resample_unit_seed(102, DATASET, "test", 2, 64, 0, 0, 0)


def _benchmark_units(dataset, pockets, attempts, num_shards, batch_size=64):
    """Every (shard, rep, start) the evaluator visits for one benchmark: pockets are dealt round-robin over the shards."""
    return [(shard, rep, start)
            for shard in range(num_shards)
            for rep in range(attempts)
            for start in range(0, len(range(shard, pockets, num_shards)), batch_size)]


def test_the_registered_master_seeds_start_no_two_units_on_the_same_cpu_stream():
    """The CPU generator keeps 32 bits of its seed, so two different unit seeds can start one stream. The master seeds of the
    README's example, 1001 to 1003, are checked at the dimensions of both benchmarks."""
    low_bits = []
    for dataset, pockets, attempts in (("pdbbind_filtered_clean_recovered_allatom8", 138, 20), ("crossdocked_allatom8", 100, 100)):
        for num_shards in (1, 2):
            for master in (1001, 1002, 1003):
                for shard, rep, start in _benchmark_units(dataset, pockets, attempts, num_shards):
                    low_bits.append(E.resample_unit_seed(master, dataset, "test", num_shards, 64, shard, rep, start) & 0xFFFFFFFF)
    assert len(low_bits) == 1620
    assert len(set(low_bits)) == len(low_bits)


def test_two_different_unit_seeds_can_start_the_same_cpu_stream():
    """Master seeds 41579 and 91545 give different 64-bit seeds for the first unit of the single-shard PDBBind
    benchmark, and the same 32-bit-truncated CPU noise (CUDA generators retain all 64 bits)."""
    pdbbind = "pdbbind_filtered_clean_recovered_allatom8"
    first, second = (E.resample_unit_seed(master, pdbbind, "test", 1, 64, 0, 0, 0) for master in (41579, 91545))
    assert first != second and first & 0xFFFFFFFF == second & 0xFFFFFFFF
    assert _noise_of(first) == _noise_of(second)


def test_zero_is_a_seed_and_the_largest_value_is_one_that_torch_takes():
    seed = E.resample_unit_seed(0, DATASET, "test", 1, 64, 0, 0, 0)
    assert 0 <= seed < 2 ** 64
    torch.random.manual_seed(seed)
    first = torch.randn(3)
    torch.random.manual_seed(seed)
    assert torch.equal(first, torch.randn(3))
    torch.random.manual_seed(2 ** 64 - 1)          # the top of the range a 64-bit hash can reach


# --- the argument ----------------------------------------------------------------------------------------------------------

def _parse(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["evaluate_pretrain_testset.py", "--ckpt", "w.pt", "--dataset", DATASET, *argv])
    return E.parse_args()


def test_the_option_is_off_by_default_and_zero_is_a_valid_seed(monkeypatch):
    assert _parse(monkeypatch).resample_seed is None
    assert _parse(monkeypatch, "--resample_seed", "0").resample_seed == 0
    assert _parse(monkeypatch, "--resample_seed", "123").resample_seed == 123


@pytest.mark.parametrize("bad", ["-1", "1.5", "seed"])
def test_a_seed_that_is_not_a_non_negative_integer_is_refused(monkeypatch, bad):
    with pytest.raises(SystemExit) as refused:
        _parse(monkeypatch, "--resample_seed", bad)
    assert refused.value.code == 2


def test_without_the_option_seeding_a_unit_draws_nothing_and_sets_nothing():
    args = SimpleNamespace(resample_seed=None)
    before = torch.get_rng_state()
    assert E.seed_sampling_unit(args, 0, 0) is None
    assert torch.equal(before, torch.get_rng_state())


def test_the_noise_of_a_unit_depends_on_the_unit_and_on_nothing_drawn_before_it():
    args = SimpleNamespace(resample_seed=9, dataset=DATASET, split="test", num_shards=1, batch_size=64, shard=0)

    def noise(unit, before):
        torch.random.manual_seed(42)               # what building the network does
        torch.randn(before)                        # whatever was drawn earlier in this process
        E.seed_sampling_unit(args, *unit)
        return torch.randn(4)

    assert torch.equal(noise((1, 64), before=0), noise((1, 64), before=777))
    assert not torch.equal(noise((1, 64), before=0), noise((1, 0), before=0))
    assert not torch.equal(noise((1, 64), before=0), noise((2, 64), before=0))


# --- the fingerprint -------------------------------------------------------------------------------------------------------

def test_the_default_fingerprint_inputs_are_empty_and_a_seed_adds_a_keyed_block():
    base = {"ckpt_md5": "a", "n_pockets": 3}
    assert E.resample_cache_inputs(None, "digest") == {}
    assert rio.fingerprint({**base, **E.resample_cache_inputs(None, "digest")}) == rio.fingerprint(base)
    on = E.resample_cache_inputs(0, "digest")
    assert on == {"resample": {"derivation": E.RESAMPLE_DERIVATION, "master_seed": 0, "panel_digest": "digest"}}
    prints = {rio.fingerprint({**base, **E.resample_cache_inputs(seed, digest)})
              for seed in (0, 1) for digest in ("d1", "d2")} | {rio.fingerprint(base)}
    assert len(prints) == 5


# --- the evaluator, end to end, on a stand-in for the network and the data -----------------------------------------------------

class FakeItem:
    def __init__(self, name):
        self._parts = {"protein": SimpleNamespace(path=f"data/{name}/protein.pdb"),
                       "ligand": SimpleNamespace(ref=Chem.MolFromSmiles("CCO"))}

    def __getitem__(self, key):
        return self._parts[key]


class FakeBatch:
    def __init__(self, items):
        self.num_graphs = len(items)
        self._parts = {"ligand": SimpleNamespace(x=torch.zeros(1), pos=torch.zeros(1))}

    @classmethod
    def from_data_list(cls, items):
        return cls(items)

    def to(self, device):
        return self

    def __getitem__(self, key):
        return self._parts[key]


class FakeDataModule:
    def __init__(self):
        self.train_dataset = [FakeItem("train0")]
        self.test_dataset = [FakeItem(f"pocket{i}") for i in range(N_POCKETS)]

    def setup(self, stage):
        pass


@pytest.fixture
def evaluator(monkeypatch, tmp_path):
    """E.main() with the network, the data and the sampler replaced. Building the 'network' resets the generator to 42, as the GVP
    layers do, and the 'sampler' draws three numbers and builds one molecule per pocket. Returns run(), which gives the noise of
    every sampler call and every seed passed to torch.manual_seed during the run, the building of the network included."""
    ckpt = tmp_path / "weights.pt"
    ckpt.write_bytes(b"not a weight file, only its checksum is read")
    noise, seeds = [], []

    def build_model(path, T, edge_cutoff):
        torch.manual_seed(42)
        model = SimpleNamespace(consistency_model=SimpleNamespace(estimator=SimpleNamespace(predict_bonds=False)),
                                molecule_builder=lambda final: [Chem.MolFromSmiles("CCO") for _ in range(final)])
        model.to = lambda device: model
        model.eval = lambda: model
        return model

    class Sampler:
        def __init__(self, **kwargs):
            pass

        def __call__(self, model, batch, sigmas, return_bonds=False):
            noise.append(torch.randn(3).tolist())
            return [batch.num_graphs]

    real_manual_seed = torch.manual_seed

    def spy(seed):
        seeds.append(seed)
        return real_manual_seed(seed)

    monkeypatch.setattr(E, "get_datamodule", lambda *args, **kwargs: FakeDataModule())
    monkeypatch.setattr(E, "build_consistency_student_from_checkpoint", build_model)
    monkeypatch.setattr(E, "ConsistencySamplingAndEditing_DiffHopp", Sampler)
    monkeypatch.setattr(E, "karras_schedule", lambda *args, **kwargs: [1.0, 0.5])
    monkeypatch.setattr(E, "build_metrics", lambda train_smiles: {})
    monkeypatch.setattr(E, "Batch", FakeBatch)
    monkeypatch.setattr(torch, "manual_seed", spy)

    def run(out_base, *extra, exp="run", shard=0, num_shards=1):
        noise.clear()
        seeds.clear()
        monkeypatch.setattr(sys, "argv", [
            "evaluate_pretrain_testset.py", "--ckpt", str(ckpt), "--dataset", DATASET, "--data_dir", str(tmp_path),
            "--mols_per_pocket", str(PASSES), "--batch_size", "2", "--eval_sampling_steps", "3", "--device", "cpu",
            "--num_workers", "0", "--out_base", str(out_base), "--exp", exp, "--shard", str(shard),
            "--num_shards", str(num_shards), *extra])
        E.main()
        return list(noise), list(seeds)

    run.ckpt = ckpt
    return run


def _stream_after_reset(count):
    """The noise the sampler draws when nothing reseeds the generator after the network is built."""
    torch.random.manual_seed(42)
    return [torch.randn(3).tolist() for _ in range(count)]


def _noise_of(seed):
    torch.random.manual_seed(seed)
    return torch.randn(3).tolist()


def test_by_default_nothing_but_the_network_seeds_the_generator(evaluator, tmp_path):
    noise, seeds = evaluator(tmp_path / "out")
    assert seeds == [42]
    assert noise == _stream_after_reset(N_UNITS)       # one continuous stream, as the unmodified evaluator drew it


def test_with_the_option_every_batch_is_seeded_from_its_position(evaluator, tmp_path):
    noise, seeds = evaluator(tmp_path / "out", "--resample_seed", "5")
    expected = [E.resample_unit_seed(5, DATASET, "test", 1, 2, 0, rep, start) for rep in range(PASSES) for start in (0, 2, 4)]
    assert seeds == [42] + expected
    assert noise == [_noise_of(seed) for seed in expected]


def test_one_seed_repeats_the_noise_and_another_seed_changes_all_of_it(evaluator, tmp_path):
    first, _ = evaluator(tmp_path / "a", "--resample_seed", "5")
    again, _ = evaluator(tmp_path / "b", "--resample_seed", "5")
    other, _ = evaluator(tmp_path / "c", "--resample_seed", "6")
    assert first == again
    assert all(a != b for a, b in zip(first, other))


def test_a_batch_redrawn_after_a_restart_gets_the_noise_it_would_have_had(evaluator, tmp_path):
    out = tmp_path / "out"
    clean, _ = evaluator(out, "--resample_seed", "5")
    rows = (out / "run" / "per_molecule.csv").read_text()
    (out / "run" / "gen_cache" / "rep0001_start000002.pkl").unlink()      # the fifth batch is lost
    resumed, seeds = evaluator(out, "--resample_seed", "5")
    assert resumed == [clean[4]]
    assert seeds == [42, E.resample_unit_seed(5, DATASET, "test", 1, 2, 0, 1, 2)]
    assert (out / "run" / "per_molecule.csv").read_text() == rows


def test_by_default_a_lost_batch_is_redrawn_from_the_start_of_the_stream(evaluator, tmp_path):
    """The behaviour that the README states for the default path, and the reason --resample_seed keys every batch."""
    out = tmp_path / "out"
    clean, _ = evaluator(out)
    (out / "run" / "gen_cache" / "rep0001_start000002.pkl").unlink()
    resumed, _ = evaluator(out)
    assert resumed == [clean[0]] and resumed != [clean[4]]


def test_the_default_cache_fingerprint_is_the_one_it_always_had(evaluator, tmp_path):
    out = tmp_path / "out"
    evaluator(out)
    md5 = hashlib.md5(evaluator.ckpt.read_bytes()).hexdigest()
    always = {"ckpt_md5": md5, "dataset": DATASET, "split": "test", "shard": 0, "num_shards": 1, "mols_per_pocket": PASSES,
              "limit_pockets": None, "batch_size": 2, "eval_sampling_steps": 3, "horizon": 100, "edge_cutoff": None,
              "sigma_min": 0.002, "sigma_max": 80.0, "rho": 7.0, "sigma_data": 0.5, "has_bonds": False, "n_pockets": N_POCKETS}
    on_disk = json.loads((out / "run" / "gen_cache" / "manifest.json").read_text())["fingerprint"]
    assert on_disk == rio.fingerprint(always)


def test_a_cache_made_in_another_mode_or_for_another_seed_is_refused(evaluator, tmp_path):
    out = tmp_path / "out"
    evaluator(out, "--resample_seed", "5")
    for extra in (("--resample_seed", "6"), ()):
        with pytest.raises(rio.ResumeMismatch):
            evaluator(out, *extra)
    default = tmp_path / "default"
    evaluator(default)
    with pytest.raises(rio.ResumeMismatch):
        evaluator(default, "--resample_seed", "5")


def test_the_summary_records_how_the_run_was_sampled(evaluator, tmp_path):
    evaluator(tmp_path / "plain")
    evaluator(tmp_path / "seeded", "--resample_seed", "0")
    plain = json.loads((tmp_path / "plain" / "run" / "summary.json").read_text())["config"]
    seeded = json.loads((tmp_path / "seeded" / "run" / "summary.json").read_text())["config"]
    assert plain["resample_seed"] is None and plain["resample_derivation"] is None
    assert seeded["resample_seed"] == 0 and seeded["resample_derivation"] == E.RESAMPLE_DERIVATION
    md5 = hashlib.md5(evaluator.ckpt.read_bytes()).hexdigest()
    for config in (plain, seeded):
        assert config["ckpt_md5"] == md5 and config["batch_size"] == 2 and (config["shard"], config["num_shards"]) == (0, 1)
        assert config["n_panel"] == N_POCKETS and len(config["panel_digest"]) == 64
        assert config["dock_exhaustiveness"] is None and config["dock_size"] is None
    assert plain["panel_digest"] == seeded["panel_digest"]


# --- merging the shards of one run -----------------------------------------------------------------------------------------

def _two_shards(evaluator, out_base, *extra):
    for shard in (0, 1):
        evaluator(out_base, *extra, shard=shard, num_shards=2)
    return out_base / "run"


def test_shards_of_one_seeded_run_merge_and_keep_the_seed(evaluator, tmp_path):
    base = _two_shards(evaluator, tmp_path / "out", "--resample_seed", "5")
    E.merge_shards(str(base))
    config = json.loads((base / "summary.json").read_text())["config"]
    assert config["resample_seed"] == 5 and config["resample_derivation"] == E.RESAMPLE_DERIVATION
    assert config["num_shards"] == 2 and config["merged"] is True and "shard" not in config
    assert config["n_panel"] == N_POCKETS and config["n_pockets"] == N_POCKETS


def test_the_shards_of_one_run_draw_different_noise(evaluator, tmp_path):
    first, _ = evaluator(tmp_path / "out", "--resample_seed", "5", shard=0, num_shards=2)
    second, _ = evaluator(tmp_path / "out", "--resample_seed", "5", shard=1, num_shards=2)
    assert all(a != b for a, b in zip(first, second))


def test_a_merge_refuses_shards_taken_with_different_seeds(evaluator, tmp_path):
    base = _two_shards(evaluator, tmp_path / "out", "--resample_seed", "5")
    shutil.rmtree(base / "shard_1")
    evaluator(tmp_path / "out", "--resample_seed", "6", shard=1, num_shards=2)
    with pytest.raises(SystemExit, match="disagree on resample_seed"):
        E.merge_shards(str(base))


def test_a_merge_refuses_a_seeded_shard_beside_a_default_one(evaluator, tmp_path):
    base = _two_shards(evaluator, tmp_path / "out")
    shutil.rmtree(base / "shard_1")
    evaluator(tmp_path / "out", "--resample_seed", "5", shard=1, num_shards=2)
    with pytest.raises(SystemExit, match="disagree on resample_seed"):
        E.merge_shards(str(base))


def test_a_merge_refuses_an_incomplete_set_of_shards(evaluator, tmp_path):
    base = _two_shards(evaluator, tmp_path / "out", "--resample_seed", "5")
    shutil.rmtree(base / "shard_1")
    with pytest.raises(SystemExit, match="expected the shards 0..1"):
        E.merge_shards(str(base))


def test_a_merge_refuses_a_shard_that_is_listed_twice(evaluator, tmp_path):
    base = _two_shards(evaluator, tmp_path / "out", "--resample_seed", "5")
    shutil.rmtree(base / "shard_1")
    shutil.copytree(base / "shard_0", base / "shard_1")
    with pytest.raises(SystemExit, match="expected the shards 0..1"):
        E.merge_shards(str(base))


def test_a_merge_refuses_shards_made_for_other_weights(evaluator, tmp_path):
    base = _two_shards(evaluator, tmp_path / "out", "--resample_seed", "5")
    path = base / "shard_1" / "summary.json"
    summary = json.loads(path.read_text())
    summary["config"]["ckpt_md5"] = "0" * 32
    path.write_text(json.dumps(summary))
    with pytest.raises(SystemExit, match="disagree on ckpt_md5"):
        E.merge_shards(str(base))


def _legacy_shard(base, index, rows=4, pockets=2, with_csv=True, **config):
    """A shard summary as an older evaluator wrote it: none of the keys that came with --resample_seed."""
    directory = base / f"shard_{index}"
    directory.mkdir(parents=True)
    metrics = {"n_generated": 4, "n_pockets": pockets, "validity": 0.5}
    config = {"exp": "run", "dataset": DATASET, "mols_per_pocket": 2, **config}
    (directory / "summary.json").write_text(json.dumps({"config": config, "metrics": metrics}))
    if with_csv:
        held = max(rows // 2, 1)                     # the pockets of the table: attempt 0 of each of them, then attempt 1
        lines = ["rep,pocket,smiles,valid"] + [f"{row // held},p{index}_{row % held},CCO,1" for row in range(rows)]
        (directory / "per_molecule.csv").write_text("\n".join(lines) + "\n")


def test_summaries_from_before_these_keys_existed_still_merge(tmp_path):
    base = tmp_path / "legacy"
    _legacy_shard(base, 0)
    _legacy_shard(base, 1)
    E.merge_shards(str(base))
    merged = json.loads((base / "summary.json").read_text())
    assert merged["metrics"]["n_generated"] == 8 and merged["config"]["num_shards"] == 2


def test_an_old_summary_beside_a_new_one_is_not_merged(tmp_path):
    base = tmp_path / "mixed"
    _legacy_shard(base, 0)
    _legacy_shard(base, 1, num_shards=2, shard=1, resample_seed=None)
    with pytest.raises(SystemExit, match="disagree on num_shards"):
        E.merge_shards(str(base))


# --- a merge refuses shards that are not whole, or not the pieces of one run -----------------------------------------------------

@pytest.mark.parametrize("key", E.SHARD_AGREE_KEYS)
def test_a_merge_refuses_shards_that_disagree_on_any_agreed_setting(evaluator, tmp_path, key):
    base = _two_shards(evaluator, tmp_path / "out", "--resample_seed", "5")
    path = base / "shard_1" / "summary.json"
    summary = json.loads(path.read_text())
    summary["config"][key] = "none,5,8" if key == "edge_cutoff" else {"other": key}
    path.write_text(json.dumps(summary))
    with pytest.raises(SystemExit, match=f"disagree on {key}"):
        E.merge_shards(str(base))


# What a shard's summary records that is allowed to differ between the shards of one run: the checkpoint's path (its md5 is
# compared instead), which shard it is, and where and when it ran.
PER_SHARD_KEYS = {"ckpt", "shard", "device", "timestamp"}


def test_every_setting_a_shard_records_is_either_agreed_on_by_the_merge_or_listed_as_per_shard(evaluator, tmp_path):
    """A key added to the run configuration later must be decided: shards of one run agree on it, or it belongs to the shard.
    The other direction catches a name in SHARD_AGREE_KEYS that no shard writes, which would compare None with None."""
    evaluator(tmp_path / "out")
    config = json.loads((tmp_path / "out" / "run" / "summary.json").read_text())["config"]
    assert set(config) == set(E.SHARD_AGREE_KEYS) | PER_SHARD_KEYS


def _spell(base, shard, **config):
    path = base / f"shard_{shard}" / "summary.json"
    summary = json.loads(path.read_text())
    summary["config"].update(config)
    path.write_text(json.dumps(summary))


def test_edge_cutoffs_that_are_written_differently_but_are_equal_still_merge(evaluator, tmp_path):
    base = _two_shards(evaluator, tmp_path / "out")
    _spell(base, 0, edge_cutoff="none,5,5")
    _spell(base, 1, edge_cutoff="None,5.0,5.0")
    E.merge_shards(str(base))


def test_the_checkpoint_is_compared_by_its_content_where_the_summaries_have_it(evaluator, tmp_path):
    base = _two_shards(evaluator, tmp_path / "out")
    _spell(base, 0, ckpt="weight.pt")
    _spell(base, 1, ckpt="./weight.pt")
    E.merge_shards(str(base))


def test_summaries_of_an_older_evaluator_are_compared_by_the_checkpoint_path(tmp_path):
    base = tmp_path / "legacy"
    _legacy_shard(base, 0, ckpt="a.pt")
    _legacy_shard(base, 1, ckpt="b.pt")
    with pytest.raises(SystemExit, match="disagree on ckpt"):
        E.merge_shards(str(base))


def test_a_merge_refuses_a_shard_without_its_molecule_table_and_publishes_nothing(evaluator, tmp_path):
    base = _two_shards(evaluator, tmp_path / "out")
    (base / "shard_1" / "per_molecule.csv").unlink()
    with pytest.raises(SystemExit, match="no per_molecule.csv"):
        E.merge_shards(str(base))
    assert not (base / "summary.json").exists()


def test_a_merge_refuses_a_molecule_table_that_does_not_hold_the_counted_attempts(evaluator, tmp_path):
    base = _two_shards(evaluator, tmp_path / "out")
    path = base / "shard_1" / "per_molecule.csv"
    path.write_text("\n".join(path.read_text().splitlines()[:-1]) + "\n")         # one attempt lost
    with pytest.raises(SystemExit, match="rows and summary.json counts"):
        E.merge_shards(str(base))


def test_a_merge_refuses_attempts_that_do_not_fill_the_pockets(tmp_path):
    base = tmp_path / "legacy"
    _legacy_shard(base, 0)
    _legacy_shard(base, 1, pockets=3)                   # 4 attempts for 3 pockets of 2 each
    with pytest.raises(SystemExit, match="attempts for 3 pockets of 2 each"):
        E.merge_shards(str(base))


def test_a_merge_refuses_shards_that_do_not_hold_the_whole_panel(tmp_path):
    base = tmp_path / "panel"
    _legacy_shard(base, 0, num_shards=2, shard=0, n_panel=5)
    _legacy_shard(base, 1, num_shards=2, shard=1, n_panel=5)       # 2 + 2 pockets for a panel of 5
    with pytest.raises(SystemExit, match="hold 4 pockets and the panel has 5"):
        E.merge_shards(str(base))


def test_the_shards_of_a_smoke_run_with_a_pocket_limit_merge(evaluator, tmp_path):
    """--limit_pockets cuts the panel before it is dealt to the shards, so the panel the shards must add up to is the limited one."""
    base = _two_shards(evaluator, tmp_path / "out", "--limit_pockets", "3")
    E.merge_shards(str(base))
    summary = json.loads((base / "summary.json").read_text())
    assert summary["config"]["limit_pockets"] == 3 and summary["config"]["n_panel"] == 3
    assert summary["metrics"]["n_pockets"] == 3 and summary["metrics"]["n_generated"] == 3 * PASSES


def test_an_empty_protein_path_is_no_path_in_the_panel_digest_and_the_merge_accepts_it(evaluator, tmp_path, monkeypatch):
    """The molecule table writes a missing pocket key as an empty field and the merge reads an empty field back as none, so the
    digest has to say the same of a protein whose path is the empty string, or an honest run would be refused."""
    class Datamodule(FakeDataModule):
        def __init__(self):
            super().__init__()
            self.test_dataset[0]["protein"].path = ""

    monkeypatch.setattr(E, "get_datamodule", lambda *args, **kwargs: Datamodule())
    base = _two_shards(evaluator, tmp_path / "out")
    keys = [None] + [f"data/pocket{i}/protein.pdb" for i in range(1, N_POCKETS)]
    assert json.loads((base / "shard_0" / "summary.json").read_text())["config"]["panel_digest"] == rio.fingerprint(keys)
    E.merge_shards(str(base))


def test_shards_are_merged_in_numeric_order(tmp_path):
    base = tmp_path / "ten"
    _legacy_shard(base, 2)
    _legacy_shard(base, 10)
    E.merge_shards(str(base))
    first_row = (base / "per_molecule.csv").read_text().splitlines()[1]
    assert first_row.split(",")[1].startswith("p2_")    # a lexical order would put shard_10 first


@pytest.mark.parametrize("later", [(), ("--resample_seed", "5")])
@pytest.mark.parametrize("first", [(), ("--resample_seed", "5")])
def test_a_cache_with_units_and_no_manifest_is_refused(evaluator, tmp_path, first, later):
    out = tmp_path / "out"
    evaluator(out, *first)
    (out / "run" / "gen_cache" / "manifest.json").unlink()
    with pytest.raises(rio.ResumeMismatch, match="no manifest"):
        evaluator(out, *later)


# --- a merge checks which pockets and attempts the tables hold, and not only how many -------------------------------------------

@pytest.mark.parametrize("bad", ["0", "-3", "1.5", "all"])
def test_a_pocket_limit_below_one_is_refused(monkeypatch, bad):
    with pytest.raises(SystemExit) as refused:
        _parse(monkeypatch, "--limit_pockets", bad)
    assert refused.value.code == 2


def test_a_pocket_limit_of_one_or_more_is_taken(monkeypatch):
    assert _parse(monkeypatch).limit_pockets is None
    assert _parse(monkeypatch, "--limit_pockets", "1").limit_pockets == 1


@pytest.mark.parametrize("shard, num_shards", [(-1, -1), (-1, 2), (0, -1), (2, 2), (3, 2), (0, 0)])
def test_a_shard_outside_its_deal_is_refused(monkeypatch, shard, num_shards):
    """The deal is list[shard::num_shards], so --shard -1 --num_shards -1 selects every pocket in reverse order and records values
    that look like a run on one GPU."""
    with pytest.raises(SystemExit) as refused:
        _parse(monkeypatch, "--shard", str(shard), "--num_shards", str(num_shards))
    assert refused.value.code == 2


def test_every_shard_of_a_deal_is_taken_and_a_merge_needs_none(monkeypatch):
    for shard in range(3):
        assert _parse(monkeypatch, "--shard", str(shard), "--num_shards", "3").shard == shard
    assert _parse(monkeypatch).shard == 0 and _parse(monkeypatch).num_shards == 1
    assert _parse(monkeypatch, "--merge", "--shard", "-1").merge          # a merge reads no shard


def test_a_negative_shard_pair_stops_the_evaluator_before_it_writes_anything(evaluator, tmp_path):
    with pytest.raises(SystemExit) as refused:
        evaluator(tmp_path / "out", "--shard", "-1", "--num_shards", "-1")
    assert refused.value.code == 2 and not (tmp_path / "out").exists()


def _edit_table(base, shard, change):
    path = base / f"shard_{shard}" / "per_molecule.csv"
    path.write_text(change(path.read_text()))


def test_a_merge_refuses_two_shards_that_list_the_same_pockets(evaluator, tmp_path):
    """The totals add up (2 + 2 pockets, 2 attempts each) and every table is whole, but the shards do not hold the panel."""
    base = _two_shards(evaluator, tmp_path / "out", "--limit_pockets", "4")              # shard 0: pockets 0, 2; shard 1: 1, 3
    _edit_table(base, 1, lambda text: text.replace("pocket1", "pocket0").replace("pocket3", "pocket2"))
    with pytest.raises(SystemExit, match="panel_digest"):
        E.merge_shards(str(base))
    assert not (base / "summary.json").exists()


def test_a_merge_refuses_a_pocket_that_was_replaced_by_another(evaluator, tmp_path):
    base = _two_shards(evaluator, tmp_path / "out")
    _edit_table(base, 1, lambda text: text.replace("pocket3", "elsewhere"))
    with pytest.raises(SystemExit, match="panel_digest"):
        E.merge_shards(str(base))


def test_a_merge_refuses_pockets_that_were_moved_within_a_shard(evaluator, tmp_path):
    base = _two_shards(evaluator, tmp_path / "out")                                       # shard 1 holds pockets 1 and 3
    _edit_table(base, 1, lambda text: text.replace("pocket1", "tmp").replace("pocket3", "pocket1").replace("tmp", "pocket3"))
    with pytest.raises(SystemExit, match="panel_digest"):
        E.merge_shards(str(base))


def test_a_merge_refuses_an_attempt_that_is_repeated_and_so_another_is_missing(evaluator, tmp_path):
    """Same number of rows, same pockets: one pocket has the attempt 0 twice and no attempt 1."""
    base = _two_shards(evaluator, tmp_path / "out")
    def repeat_first_attempt_one(text):
        lines = text.splitlines()
        index = next(i for i, line in enumerate(lines[1:], 1) if line.startswith("1,"))
        lines[index] = "0," + lines[index].split(",", 1)[1]
        return "\n".join(lines) + "\n"
    _edit_table(base, 1, repeat_first_attempt_one)
    with pytest.raises(SystemExit, match="is attempt 0 of the pocket .* writes attempt 1 of the pocket"):
        E.merge_shards(str(base))


def test_a_merge_refuses_a_row_whose_attempt_is_not_a_whole_number(evaluator, tmp_path):
    base = _two_shards(evaluator, tmp_path / "out")
    _edit_table(base, 0, lambda text: text.replace("\n0,", "\nx,", 1))
    with pytest.raises(SystemExit, match="no whole-number rep"):
        E.merge_shards(str(base))


def test_a_merge_refuses_a_pocket_that_stands_where_another_pocket_of_the_panel_belongs(evaluator, tmp_path):
    """Right number of rows, and the table has the order of the evaluator: but two pockets of the shard became one pocket."""
    base = _two_shards(evaluator, tmp_path / "out")                                       # shard 1 holds pockets 1 and 3
    _edit_table(base, 1, lambda text: text.replace("pocket3", "pocket1"))
    with pytest.raises(SystemExit, match="panel_digest"):
        E.merge_shards(str(base))


def test_a_merge_refuses_two_attempts_of_a_pocket_that_traded_places(evaluator, tmp_path):
    """Every pocket and every attempt is still there, only two rows of one pocket changed places: the length, the pockets and
    the attempts of each pocket all agree, and the molecule file would no longer pair with the table."""
    base = _two_shards(evaluator, tmp_path / "out")                                       # shard 0 holds pockets 0, 2 and 4
    def trade_first_pocket(text):
        lines = text.splitlines()
        lines[1], lines[4] = lines[4], lines[1]                                           # attempt 0 and attempt 1 of the first pocket
        return "\n".join(lines) + "\n"
    _edit_table(base, 0, trade_first_pocket)
    with pytest.raises(SystemExit, match="row 2 of per_molecule.csv is attempt 1 of the pocket"):
        E.merge_shards(str(base))
    assert not (base / "summary.json").exists()


def test_a_merge_refuses_a_pocket_that_was_replaced_in_a_later_attempt_only(evaluator, tmp_path):
    """Attempt 0 of the shard is intact, so the panel that its first rows give is the recorded one: only the comparison of every
    row with the pocket that holds its position finds the later attempt of the pocket that points somewhere else."""
    base = _two_shards(evaluator, tmp_path / "out")                                       # shard 1 holds pockets 1 and 3
    def replace_in_attempt_one(text):
        lines = text.splitlines()
        return "\n".join(line.replace("pocket3", "pocket1") if line.startswith("1,") else line for line in lines) + "\n"
    _edit_table(base, 1, replace_in_attempt_one)
    with pytest.raises(SystemExit, match="is attempt 1 of the pocket .*pocket1.* writes attempt 1 of the pocket .*pocket3"):
        E.merge_shards(str(base))
    assert not (base / "summary.json").exists()


def test_two_pockets_that_share_a_protein_file_are_two_pockets_and_merge(evaluator, tmp_path, monkeypatch):
    """The key of a pocket is the path of its protein, and two complexes can share one: only the position tells them apart."""
    class SharedProteins(FakeDataModule):
        def __init__(self):
            super().__init__()
            self.test_dataset = [FakeItem(name) for name in ("proteinA", "proteinB", "proteinA", "proteinC", "proteinD")]
    monkeypatch.setattr(E, "get_datamodule", lambda *args, **kwargs: SharedProteins())
    base = _two_shards(evaluator, tmp_path / "out")                                       # shard 0: A, A, D. shard 1: B, C
    E.merge_shards(str(base))
    summary = json.loads((base / "summary.json").read_text())
    assert summary["metrics"]["n_pockets"] == N_POCKETS and summary["metrics"]["n_generated"] == N_POCKETS * PASSES


def test_a_merge_of_shared_protein_files_still_refuses_a_pocket_that_changed_places(evaluator, tmp_path, monkeypatch):
    class SharedProteins(FakeDataModule):
        def __init__(self):
            super().__init__()
            self.test_dataset = [FakeItem(name) for name in ("proteinA", "proteinB", "proteinA", "proteinC", "proteinD")]
    monkeypatch.setattr(E, "get_datamodule", lambda *args, **kwargs: SharedProteins())
    base = _two_shards(evaluator, tmp_path / "out")
    _edit_table(base, 0, lambda text: text.replace("proteinD", "proteinC"))               # shard 0 now holds A, A, C: the panel has A, B, A, C, C
    with pytest.raises(SystemExit, match="panel_digest"):
        E.merge_shards(str(base))


def test_a_merge_refuses_shards_that_hold_the_right_total_in_the_wrong_places(evaluator, tmp_path):
    """3 pockets over 2 shards are dealt 2 + 1. The totals of a 1 + 2 split add up as well, but cannot come from the deal."""
    base = _two_shards(evaluator, tmp_path / "out", "--limit_pockets", "3")
    for shard, pockets in ((0, 1), (1, 2)):
        path = base / f"shard_{shard}" / "summary.json"
        summary = json.loads(path.read_text())
        summary["metrics"]["n_pockets"] = pockets
        summary["metrics"]["n_generated"] = pockets * PASSES
        path.write_text(json.dumps(summary))
    with pytest.raises(SystemExit, match="round-robin deal of 3 pockets over 2 shards gives it 2"):
        E.merge_shards(str(base))


def test_a_pocket_limit_of_one_on_two_shards_leaves_one_shard_empty_and_still_merges(evaluator, tmp_path):
    base = _two_shards(evaluator, tmp_path / "out", "--limit_pockets", "1")               # 1 + 0
    E.merge_shards(str(base))
    summary = json.loads((base / "summary.json").read_text())
    assert summary["config"]["n_panel"] == 1
    assert summary["metrics"]["n_pockets"] == 1 and summary["metrics"]["n_generated"] == PASSES
    assert len((base / "per_molecule.csv").read_text().splitlines()) == 1 + PASSES


def test_a_limit_that_is_not_a_multiple_of_the_shards_merges(evaluator, tmp_path):
    base = _two_shards(evaluator, tmp_path / "out", "--limit_pockets", "3")               # 2 + 1, the uneven case
    E.merge_shards(str(base))
    assert json.loads((base / "summary.json").read_text())["metrics"]["n_pockets"] == 3


# --- what the checker says about the runs ----------------------------------------------------------------------------------

def test_the_checker_says_how_the_runs_were_sampled():
    describe = check_benchmark.describe_sampling
    assert "repeats of one stream" in describe([None, None, None])
    assert "separately seeded replicates, resample seeds [1001, 1002, 1003]" in describe([1001, 1002, 1003])
    assert "treated here as independent samples" in describe([0]) and "resample seeds [0]" in describe([0])
    assert "mixed" in describe([None, 1001]) and "not independent" in describe([None, 1001])
    assert "more than once" in describe([7, 7, 8])


def test_the_checker_reads_the_seed_from_each_runs_summary(tmp_path):
    runs = []
    for name, config in (("a", {"resample_seed": 11}), ("b", {"resample_seed": 12}), ("old", {})):
        (tmp_path / name).mkdir()
        (tmp_path / name / "summary.json").write_text(json.dumps({"config": config, "metrics": {}}))
        runs.append(tmp_path / name)
    assert check_benchmark.sampling_seeds(runs) == [11, 12, None]
