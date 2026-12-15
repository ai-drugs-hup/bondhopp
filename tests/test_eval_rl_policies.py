"""Unit tests for the post-hoc RL policy evaluator (`eval_rl_policies.py`).

Verifies that all arms are evaluated in a single crystal frame with consistent metrics:
  * Clean yield is computed over all requested molecules (valid, connected, and clash-free).
  * Molecules outside the receptor coordinate frame raise an error before clash scoring.
  * Predicted pIC50 is optional (`--pic50`) and recorded under `pic50_diag`.
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Geometry import Point3D

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "pipelines" / "consistency"))
from pipelines.reinforcement_learning import eval_rl_policies as E
from pipelines.reinforcement_learning.reward import RewardFunction


# --- fixtures ------------------------------------------------------------------------------------------

def _mol(symbols, coords, bonds=()):
    """A sanitised molecule with an explicit conformer (the evaluator reads 3D coordinates)."""
    rw = Chem.RWMol()
    for s in symbols:
        rw.AddAtom(Chem.Atom(s))
    for a, b in bonds:
        rw.AddBond(a, b, Chem.BondType.SINGLE)
    m = rw.GetMol()
    Chem.SanitizeMol(m)
    conf = Chem.Conformer(m.GetNumAtoms())
    for i, c in enumerate(coords):
        conf.SetAtomPosition(i, Point3D(*c))
    m.AddConformer(conf)
    return m


def _pdb_line(i, el, x, y, z):
    return f"ATOM  {i:5d} {el:<4s} GLY A{i:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {el:>2s}\n"


@pytest.fixture
def pdb(tmp_path):
    """A protein of two heavy atoms: carbon at the origin, nitrogen 10 A away on x."""
    p = tmp_path / "receptor.pdb"
    p.write_text(_pdb_line(1, "C", 0, 0, 0) + _pdb_line(2, "N", 10, 0, 0) + "END\n")
    return p


@pytest.fixture
def probe(pdb):
    return E.make_probe(str(pdb), clash_tol=0.5)


# --- the scorer is the TRAINER'S scorer ---------------------------------------------------------------

def test_a_carbon_inside_the_vdw_overlap_clashes_and_a_distant_one_does_not(probe):
    """C-C overlap threshold is 1.70 + 1.70 - 0.5 = 2.9 A."""
    assert probe.clash(_mol(["C"], [(2.0, 0, 0)])) == 1
    assert probe.clash(_mol(["C"], [(3.5, 0, 0)])) == 0


def test_the_probe_scores_exactly_as_the_trainers_reward_function_does(pdb, probe):
    """The comparison is only fair if arms are scored by the SAME clash function the reward used.
    RewardFunction needs a reward model checkpoint to construct, so build the bare object and set only
    what `clash` reads -- if the trainer's definition changes, this fails and the evaluator follows."""
    ref = object.__new__(RewardFunction)
    ref.pxyz, ref.prad = E.protein_atoms(str(pdb))
    ref.clash_tol = 0.5
    for xyz in [(2.0, 0, 0), (2.8, 0, 0), (3.0, 0, 0), (9.0, 0, 0), (0.5, 0.5, 0.5)]:
        m = _mol(["C"], [xyz])
        assert probe.clash(m) == ref.clash(m), xyz


def test_min_distance_is_to_the_nearest_protein_heavy_atom(probe):
    assert probe.min_dist(_mol(["C"], [(2.0, 0, 0)])) == pytest.approx(2.0)
    assert probe.min_dist(_mol(["C"], [(8.0, 0, 0)])) == pytest.approx(2.0)     # nearer the nitrogen at x=10


# --- per-molecule metrics ------------------------------------------------------------------------------

def test_an_unbuildable_molecule_is_a_row_not_a_crash(probe):
    row = E.molecule_metrics(None, probe, ad=None)
    assert row["valid"] is False
    assert row["smiles"] == ""


def test_connectivity_is_the_largest_fragment_share(probe):
    one = E.molecule_metrics(_mol(["C", "C"], [(2, 0, 0), (3.5, 0, 0)], [(0, 1)]), probe, ad=None)
    split = E.molecule_metrics(_mol(["C", "C", "C"], [(2, 0, 0), (3.5, 0, 0), (6, 0, 0)], [(0, 1)]), probe, ad=None)
    assert one["conn"] == pytest.approx(1.0)
    assert split["conn"] == pytest.approx(2 / 3)


def test_applicability_domain_columns_appear_only_when_an_ad_is_supplied(probe):
    m = _mol(["C"], [(2, 0, 0)])
    assert "ad_w" not in E.molecule_metrics(m, probe, ad=None)
    ad = SimpleNamespace(score_full=lambda mol: (0.3, 0.8, 0.3))
    assert E.molecule_metrics(m, probe, ad=ad)["ad_w"] == pytest.approx(0.8)


def test_no_row_carries_a_potency_unless_one_was_scored(probe):
    """pIC50 costs a reward-model forward pass, so it is opt-in. Absent by default, and absent entirely."""
    row = E.molecule_metrics(_mol(["C"], [(2, 0, 0)]), probe, ad=None)
    assert not [k for k in row if "pic50" in k.lower()]


def test_a_scored_potency_lands_only_in_an_explicitly_diagnostic_column(probe):
    """The name carries the caveat. `pic50_diag` survives a copy-paste into a table; `pic50` would not."""
    row = E.molecule_metrics(_mol(["C"], [(2, 0, 0)]), probe, ad=None, pic50=7.1)
    assert row["pic50_diag"] == pytest.approx(7.1)
    assert "pic50" not in row                       # never under the name a reportable metric would have


def test_an_unbuildable_molecule_gets_no_potency_even_when_one_is_offered(probe):
    """A None molecule has no pIC50 to report; writing 0.0 there would drag every arm mean down."""
    row = E.molecule_metrics(None, probe, ad=None, pic50=7.1)
    assert not row["valid"]
    assert "pic50_diag" not in row or not np.isfinite(row["pic50_diag"])


def test_score_arm_takes_a_potency_per_molecule_in_order(probe):
    mols = [_mol(["C"], [(2, 0, 0)]), _mol(["C"], [(3, 0, 0)])]
    rows = E.score_arm("a", mols, sizes=[1, 1], probe=probe, ad=None, pic50s=[6.0, 8.0])
    assert [r["pic50_diag"] for r in rows] == pytest.approx([6.0, 8.0])


def test_a_molecule_the_scorer_could_not_score_keeps_the_column_as_nan(probe):
    """predict_pic50_batch returns None per molecule. Omitting the key instead would make the column ragged,
    and summarise decides the column exists from the FIRST valid row -- so a None in any later position
    would raise KeyError mid-summary rather than producing a number."""
    mols = [_mol(["C"], [(2, 0, 0)]), _mol(["C"], [(3, 0, 0)])]
    rows = E.score_arm("a", mols, sizes=[1, 1], probe=probe, ad=None, pic50s=[6.0, None])
    assert np.isnan(rows[1]["pic50_diag"])
    s = E.summarise(rows, conn_min=0.9, seed=0)
    assert s["pic50_diag_mean"]["value"] == pytest.approx(6.0)      # the unscorable one is not counted as 0


# --- the headline cannot be gamed ---------------------------------------------------------------------

def _row(valid=True, clash=0, conn=1.0, min_dist=3.0, **kw):
    r = dict(valid=valid, clash=clash, conn=conn, min_dist=min_dist, qed=0.5, sa=3.0, logp=3.0,
             smiles="CC" if valid else "", scaffold="")
    r.update(kw)
    return r


def test_the_joint_yield_counts_every_requested_molecule():
    """4 requested, 3 built, 2 of those clean -> 0.5, NOT 2/3. The denominator is what was asked for."""
    rows = [_row(), _row(), _row(clash=4), _row(valid=False)]
    s = E.summarise(rows, conn_min=0.9, seed=0)
    assert s["n_requested"] == 4 and s["n_valid"] == 3
    assert s["clean_yield"]["value"] == pytest.approx(0.5)


def test_failing_more_often_cannot_improve_the_headline():
    """Same clash among the molecules that were built; one policy just builds half as many.
    On clash-among-valid they tie. On the yield the one that fails more must lose."""
    honest = E.summarise([_row() for _ in range(8)], conn_min=0.9, seed=0)
    failing = E.summarise([_row() for _ in range(4)] + [_row(valid=False) for _ in range(4)], conn_min=0.9, seed=0)
    assert honest["clash_mean"]["value"] == failing["clash_mean"]["value"] == 0.0
    assert failing["clean_yield"]["value"] < honest["clean_yield"]["value"]


def test_a_fragmented_molecule_is_not_clean_even_with_zero_clash():
    s = E.summarise([_row(conn=0.5), _row()], conn_min=0.9, seed=0)
    assert s["clean_yield"]["value"] == pytest.approx(0.5)


def test_statistics_over_valid_molecules_ignore_the_invalid_ones():
    s = E.summarise([_row(clash=2), _row(clash=4), _row(valid=False)], conn_min=0.9, seed=0)
    assert s["clash_mean"]["value"] == pytest.approx(3.0)
    assert s["frac_clash_free"]["value"] == pytest.approx(0.0)


def test_diversity_counts_distinct_molecules_and_scaffolds_among_valid():
    rows = [_row(smiles="CC", scaffold=""), _row(smiles="CC", scaffold=""),
            _row(smiles="c1ccccc1C", scaffold="c1ccccc1"), _row(valid=False)]
    s = E.summarise(rows, conn_min=0.9, seed=0)
    assert s["n_unique_smiles"] == 2 and s["n_scaffolds"] == 2


def test_an_all_invalid_arm_summarises_without_dividing_by_zero():
    s = E.summarise([_row(valid=False), _row(valid=False)], conn_min=0.9, seed=0)
    assert s["n_valid"] == 0 and s["clean_yield"]["value"] == 0.0
    assert np.isnan(s["clash_mean"]["value"])


# --- uncertainty ---------------------------------------------------------------------------------------

def test_the_interval_is_deterministic_given_the_seed_and_brackets_the_mean():
    v = np.array([0, 1, 4, 2, 7, 3, 3, 5, 0, 6], dtype=float)
    a, b = E.bootstrap_ci(v, seed=3), E.bootstrap_ci(v, seed=3)
    assert a == b
    assert a[0] <= v.mean() <= a[1]


def test_an_interval_on_constant_data_collapses_and_on_empty_data_is_nan():
    assert E.bootstrap_ci(np.full(6, 2.0), seed=0) == (2.0, 2.0)
    lo, hi = E.bootstrap_ci(np.array([]), seed=0)
    assert np.isnan(lo) and np.isnan(hi)


# --- the frame guard -----------------------------------------------------------------------------------

def test_molecules_floating_far_from_the_receptor_stop_the_report():
    """The silent-zero trap: not in the protein frame -> every clash 0 -> a 'perfect' policy."""
    floating = [_row(min_dist=190.0) for _ in range(6)]
    with pytest.raises(ValueError, match="frame"):
        E.require_in_pocket("seed", floating)


def test_molecules_in_the_pocket_pass_the_frame_guard():
    E.require_in_pocket("seed", [_row(min_dist=3.2) for _ in range(6)])


def test_the_frame_guard_ignores_unbuildable_molecules():
    E.require_in_pocket("seed", [_row(min_dist=3.0)] * 4 + [_row(valid=False, min_dist=float("nan"))] * 4)


def test_an_arm_with_nothing_buildable_is_not_called_in_or_out_of_the_pocket():
    """No evidence either way: the guard must not pass it as healthy, nor raise a misleading frame error."""
    E.require_in_pocket("seed", [_row(valid=False, min_dist=float("nan"))] * 4)


# --- arguments -----------------------------------------------------------------------------------------

def test_arms_parse_as_label_equals_path():
    assert E.parse_arms(["seed=/a/b.ckpt", "base=/c/d.ckpt"]) == [("seed", "/a/b.ckpt"), ("base", "/c/d.ckpt")]


@pytest.mark.parametrize("bad", [["nolabel"], ["=x.ckpt"], ["a=x", "a=y"], ["a/b=x.ckpt"], ["a=" ]])
def test_malformed_or_duplicate_arms_are_refused(bad):
    """A label becomes a directory name; a duplicate would have two arms overwrite one another."""
    with pytest.raises(ValueError):
        E.parse_arms(bad)


def test_at_least_one_arm_is_required():
    with pytest.raises(ValueError):
        E.parse_arms([])


# --- atomic writes and resume --------------------------------------------------------------------------

def test_an_atomic_write_lands_complete_and_leaves_no_temp_file(tmp_path):
    p = tmp_path / "x.csv"
    E.atomic_write(p, lambda f: f.write("a,b\n1,2\n"))
    assert p.read_text() == "a,b\n1,2\n"
    assert [q.name for q in tmp_path.iterdir()] == ["x.csv"]


def test_a_failed_write_leaves_the_previous_file_intact(tmp_path):
    """A crash mid-write must not replace a good result with half of one."""
    p = tmp_path / "x.csv"
    p.write_text("good\n")

    def boom(f):
        f.write("half")
        raise RuntimeError("disk full")

    with pytest.raises(RuntimeError):
        E.atomic_write(p, boom)
    assert p.read_text() == "good\n"
    assert [q.name for q in tmp_path.iterdir()] == ["x.csv"]


def _fp(**kw):
    base = dict(ckpt_md5="abc", n_mols=64, batch=16, seed=0, horizon=100, n_min=18, n_max=48,
                protein_pdb="/r.pdb", arms_dir="/a", size_csv="/s.csv", clash_tol=0.5, schema=E.SCHEMA)
    base.update(kw)
    return base


def test_turning_potency_scoring_on_invalidates_a_finished_arm(tmp_path):
    """Otherwise re-running with --pic50 skips every arm already on disk and reports no potency at all --
    a silent empty answer to the one question the re-run was asked."""
    args = E.parse_args(["--config", "c", "--arm", "a=b", "--out_dir", "o", "--sampler", "legacy"])
    cfg = dict(horizon=100, n_min=18, n_max=48, protein_pdb="/r.pdb", arms_dir="/a", size_csv="/s.csv")
    off = E.make_fingerprint(__file__, args, cfg)
    on = E.make_fingerprint(__file__, E.parse_args(
        ["--config", "c", "--arm", "a=b", "--out_dir", "o", "--sampler", "legacy", "--pic50"]), cfg)
    assert off != on
    (tmp_path / "summary.json").write_text(json.dumps({"fingerprint": off}))
    assert E.is_current(tmp_path / "summary.json", on) is False


def test_a_finished_arm_with_the_same_inputs_is_skipped(tmp_path):
    (tmp_path / "summary.json").write_text(json.dumps({"fingerprint": _fp()}))
    assert E.is_current(tmp_path / "summary.json", _fp()) is True


@pytest.mark.parametrize("changed", [dict(ckpt_md5="zzz"), dict(n_mols=128), dict(seed=1), dict(batch=8)])
def test_any_changed_input_forces_a_rerun(tmp_path, changed):
    """The checkpoint md5 matters most: latest.ckpt is rewritten every round while a job runs, and a
    stale evaluation of it would otherwise be reused as if it were the final policy."""
    (tmp_path / "summary.json").write_text(json.dumps({"fingerprint": _fp()}))
    assert E.is_current(tmp_path / "summary.json", _fp(**changed)) is False


def test_a_missing_summary_means_not_yet_run(tmp_path):
    assert E.is_current(tmp_path / "summary.json", _fp()) is False


def test_a_corrupt_summary_is_an_error_not_a_silent_rerun(tmp_path):
    """Distinct failures stay distinct: 'never ran' and 'ran and left garbage' are not the same."""
    (tmp_path / "summary.json").write_text("{not json")
    with pytest.raises(ValueError, match="summary"):
        E.is_current(tmp_path / "summary.json", _fp())


# --- the written arm -----------------------------------------------------------------------------------

def test_an_arm_writes_its_rows_molecules_and_summary_and_the_summary_comes_last(tmp_path, probe):
    mols = [_mol(["C"], [(3.5, 0, 0)]), None, _mol(["C"], [(2.0, 0, 0)])]
    rows = E.score_arm("seed", mols, sizes=[10, 11, 12], probe=probe, ad=None)
    summary = E.summarise(rows, conn_min=0.9, seed=0)
    E.write_arm(tmp_path, "seed", rows, mols, summary, _fp())
    d = tmp_path / "seed"
    assert {p.name for p in d.iterdir()} == {"per_molecule.csv", "molecules.sdf", "summary.json"}
    assert json.loads((d / "summary.json").read_text())["fingerprint"] == _fp()
    assert len(Chem.SDMolSupplier(str(d / "molecules.sdf"))) == 2          # only the two that were built
    assert len((d / "per_molecule.csv").read_text().strip().splitlines()) == 4   # header + all 3 requested


def test_an_interrupted_arm_leaves_no_summary_so_it_is_rerun_not_trusted(tmp_path, probe):
    """summary.json is the commit marker: if writing the molecules dies, the arm must not look finished.
    Here the SDF writer fails (a row says valid but its molecule is missing); resume must see no summary."""
    mols = [_mol(["C"], [(3.5, 0, 0)])]
    rows = E.score_arm("seed", mols, sizes=[10], probe=probe, ad=None)
    summary = E.summarise(rows, conn_min=0.9, seed=0)
    with pytest.raises(Exception):
        E.write_arm(tmp_path, "seed", rows, [None], summary, _fp())      # valid row, no molecule -> SDF write fails
    assert not (tmp_path / "seed" / "summary.json").exists()
    assert E.is_current(tmp_path / "seed" / "summary.json", _fp()) is False


def test_a_column_that_is_not_in_the_schema_cannot_reach_the_csv(tmp_path, probe):
    """Verify that predicted pIC50 is stored under `pic50_diag` rather than a bare `pic50` column."""
    mols = [_mol(["C"], [(3.5, 0, 0)])]
    rows = E.score_arm("seed", mols, sizes=[10], probe=probe, ad=None)
    rows[0]["pic50"] = 7.1
    with pytest.raises(ValueError):
        E.write_arm(tmp_path, "seed", rows, mols, E.summarise(rows, 0.9, 0), _fp())
    assert not (tmp_path / "seed" / "summary.json").exists()


def test_the_diagnostic_potency_column_does_reach_the_csv(tmp_path, probe):
    mols = [_mol(["C"], [(3.5, 0, 0)])]
    rows = E.score_arm("seed", mols, sizes=[10], probe=probe, ad=None, pic50s=[7.1])
    E.write_arm(tmp_path, "seed", rows, mols, E.summarise(rows, 0.9, 0), _fp())
    text = (tmp_path / "seed" / "per_molecule.csv").read_text()
    assert "pic50_diag" in text.splitlines()[0] and "7.1" in text


def test_the_comparison_table_lists_every_arm_with_intervals():
    rows = [_row(clash=c) for c in (0, 0, 3, 5)]
    sa = E.summarise(rows, conn_min=0.9, seed=0)
    table = E.comparison_markdown({"seed": sa, "defects_s0": sa})
    assert "seed" in table and "defects_s0" in table
    assert "clean yield" in table.lower() and "[" in table                  # an interval is printed
    assert "pic50" not in table.lower()                                     # nothing scored -> no column


def test_the_table_prints_predicted_pic50_when_scored():
    rows = [_row(pic50_diag=p) for p in (6.0, 7.0, 8.0)]
    sa = E.summarise(rows, conn_min=0.9, seed=0)
    table = E.comparison_markdown({"seed": sa})
    assert "Predicted pIC50" in table


def test_the_potency_summary_covers_only_built_molecules():
    """An unbuilt molecule has no potency. Counting it as 0 would make a failing policy look selective."""
    rows = [_row(pic50_diag=6.0), _row(pic50_diag=8.0), _row(valid=False, pic50_diag=float("nan"))]
    s = E.summarise(rows, conn_min=0.9, seed=0)
    assert s["pic50_diag_mean"]["value"] == pytest.approx(7.0)
    assert s["pic50_diag_max"] == pytest.approx(8.0)
    assert s["pic50_diag_min"] == pytest.approx(6.0)


def test_the_potency_summary_is_absent_when_nothing_was_scored():
    s = E.summarise([_row(), _row()], conn_min=0.9, seed=0)
    assert not [k for k in s if "pic50" in k]


def test_the_sampler_must_be_named_and_is_part_of_the_fingerprint():
    """The two samplers give different molecules from the same weights and seed, so there is no default and a
    finished arm is never reused across them."""
    with pytest.raises(SystemExit):
        E.parse_args(["--config", "c", "--arm", "a=b", "--out_dir", "o"])
    cfg = dict(horizon=100, n_min=18, n_max=48, protein_pdb="/r.pdb", arms_dir="/a", size_csv="/s.csv")
    base = ["--config", "c", "--arm", "a=b", "--out_dir", "o"]
    legacy = E.make_fingerprint(__file__, E.parse_args(base + ["--sampler", "legacy"]), cfg)
    new = E.make_fingerprint(__file__, E.parse_args(base + ["--sampler", "eval"]), cfg)
    assert legacy["sampler"] == "legacy" and new["sampler"] == "eval" and legacy != new
    assert new["noise_to_next"] is None
