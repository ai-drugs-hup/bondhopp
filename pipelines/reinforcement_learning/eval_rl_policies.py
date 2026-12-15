"""Post-hoc evaluation of RL policies: generate from each checkpoint and score every arm in one crystal frame.

All policies are sampled with matched ligand sizes and seeds, shifted into the receptor crystal frame, and
scored under identical metrics so checkpoints trained under different configurations can be compared directly.

What it does, per arm (`--arm LABEL=CKPT`, repeatable):
  1. loads the policy exactly as rl_denovo_train.py does, and rolls out `--n_mols` molecules with the SAME
     sizes and the SAME seed for every arm, so arms are matched on ligand size (clash scales with it);
  2. moves each molecule back into the receptor's crystal frame -- always, whatever frame the arm TRAINED in;
  3. scores validity, connectivity, clash, drug-likeness, logP, applicability domain and diversity, using the
     trainer's own clash function (RewardFunction.clash) so the definition cannot drift;
  4. writes per_molecule.csv, molecules.sdf (valid molecules, crystal frame) and summary.json -- the summary
     last, as the commit marker -- each atomically, so an interrupted run resumes and a finished arm is skipped.
Then comparison.md / comparison.json across every arm in the output directory.

Key safeguards (covered in tests/test_eval_rl_policies.py):
  * `clean yield` reports the fraction of requested molecules that are valid, connected, and clash-free.
  * Frame validation checks that evaluated molecules sit in the receptor coordinate frame before clash scoring.
  * Predicted pIC50 is scored when `--pic50` is enabled and recorded under `pic50_diag`.

Evaluate a finished checkpoint (`latest.ckpt` is overwritten during live training; the checkpoint MD5 is part of
the resume fingerprint).

Run from the repository root on the released weights (after running `scripts/prepare_rl_arms.sh` once):
  python pipelines/reinforcement_learning/eval_rl_policies.py --config configs/rl_phase2.yaml --sampler eval \
      --arm finetune=weights/finetune_egfr5cav/bondhopp_finetune_egfr5cav.pt \
      --arm phase1=weights/rl_phase1_round100/bondhopp_rl_phase1_round100.pt \
      --arm phase2=weights/rl_phase2_round100/bondhopp_rl_phase2_round100.pt \
      --n_mols 256 --out_dir <new directory>
"""
import argparse
import csv
import hashlib
import json
import logging
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml
from rdkit import Chem, RDLogger
from rdkit.Chem import QED, Crippen, RDConfig
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")
sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score")); import sascorer  # noqa: E402

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _REPO)
sys.path.insert(0, os.path.join(_REPO, "pipelines", "consistency"))

from pipelines.reinforcement_learning.reward import RewardFunction, protein_atoms  # noqa: E402

log = logging.getLogger("eval_rl_policies")

SAMPLERS = ("eval", "legacy")   # --sampler has no default: see generate_arm
SCHEMA = 2                      # bump when a column or definition changes: invalidates every stored summary
MAX_MEDIAN_MIN_DIST = 6.0       # A. A ligand in the pocket sits ~2.5-4 A from its nearest protein atom
POT_GATE_W = 0.10               # the reward's trust gate; "in gate" = ad_w >= this, as in --advantage gate
LOGP_GUARD = 5.0                # the logP guard's knee (--logp_max 5.0); reported as a fraction above it

CSV_FIELDS = ["arm", "idx", "n_requested", "valid", "error", "smiles", "scaffold", "n_heavy",
              "conn", "clash", "min_dist", "qed", "sa", "logp", "ad_w", "pic50_diag"]
# Predicted pIC50 is recorded under `pic50_diag`.
_LABEL = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


# --- the scorer -----------------------------------------------------------------------------------------

def make_probe(protein_pdb, clash_tol=0.5):
    """Clash and nearest-protein distance against one receptor.

    `clash` IS RewardFunction.clash, called with a stand-in for `self` carrying only the three attributes it
    reads. RewardFunction cannot be built here without a reward-model checkpoint, and reimplementing the
    eight lines would let this evaluator's definition drift from the one the policies were trained against.
    """
    pxyz, prad = protein_atoms(protein_pdb)
    if len(pxyz) == 0:
        raise ValueError(f"no protein heavy atoms read from {protein_pdb}")
    stub = SimpleNamespace(pxyz=pxyz, prad=prad, clash_tol=clash_tol)

    def clash(mol):
        return RewardFunction.clash(stub, mol)

    def min_dist(mol):
        conf = mol.GetConformer()
        lxyz = np.array([[conf.GetAtomPosition(a.GetIdx()).x, conf.GetAtomPosition(a.GetIdx()).y,
                          conf.GetAtomPosition(a.GetIdx()).z] for a in mol.GetAtoms() if a.GetAtomicNum() > 1])
        return float(np.linalg.norm(lxyz[:, None, :] - pxyz[None, :, :], axis=2).min())

    return SimpleNamespace(clash=clash, min_dist=min_dist, clash_tol=clash_tol, pxyz=pxyz)


def build_size_pool(cfg, probe, c_alpha_only, seed):
    """The pool that conditions the rollouts, refused unless its donor sits in the frame the probe scores in.

    The pool reads `protein_pdb` to build the pocket and the probe reads it to score clashes, through separate
    objects. Comparing the two (donor ligand against the probe's protein atoms) is what makes "same pocket" a
    measurement instead of a matter of both being handed the same string.
    """
    from pipelines.reinforcement_learning import size_pool       # module attribute, so a test can stand in for it
    pool = size_pool.SizePool(protein_pdb=cfg["protein_pdb"], ligands_dir=cfg["arms_dir"],
                              size_csv=cfg["size_csv"], n_min=cfg["n_min"], n_max=cfg["n_max"],
                              seed=seed, c_alpha_only=c_alpha_only)
    pool.assert_in_frame_of(probe.pxyz)
    return pool


def molecule_metrics(mol, probe, ad, pic50=None):
    """One molecule's row. None (unbuildable) is a row, not a crash.

    A scoring exception is recorded in `error` rather than swallowed into 'invalid': an evaluator that
    crashes on every molecule would otherwise print a policy that fails everything, and that is a bug in
    this file, not a finding about the policy. `summarise` counts them and `run` refuses an arm they sink.
    """
    nan = float("nan")
    row = {"valid": False, "error": "", "smiles": "", "scaffold": "", "n_heavy": 0,
           "conn": nan, "clash": nan, "min_dist": nan, "qed": nan, "sa": nan, "logp": nan}
    if mol is None:
        return row
    try:
        frags = Chem.GetMolFrags(mol)
        row.update(
            n_heavy=int(mol.GetNumHeavyAtoms()),
            conn=max(len(f) for f in frags) / mol.GetNumAtoms(),
            clash=int(probe.clash(mol)),
            min_dist=probe.min_dist(mol),
            qed=float(QED.qed(mol)),
            sa=float(sascorer.calculateScore(mol)),
            logp=float(Crippen.MolLogP(mol)),
            smiles=Chem.MolToSmiles(mol),
            scaffold=MurckoScaffold.MurckoScaffoldSmiles(mol=mol),
        )
        if ad is not None:
            row["ad_w"] = float(ad.score_full(mol)[1])
        if pic50 is not None:
            row["pic50_diag"] = float(pic50)
        row["valid"] = True
    except Exception as e:      # noqa: BLE001 -- recorded in the row and counted, never silently floored
        row["error"] = type(e).__name__
    return row


def score_arm(label, mols, sizes, probe, ad, pic50s=None):
    """Rows for every REQUESTED molecule, tagged with the arm and the size it was asked for.

    `pic50s` is parallel to `mols` (None entries allowed), as returned by RewardModelScorer in one batched
    forward -- the same call the trainer makes.
    """
    rows = []
    for i, (mol, n) in enumerate(zip(mols, sizes)):
        # None means "not scored at all"; nan means "scoring was asked for and this molecule has no score".
        # Collapsing the two would make the column ragged, and summarise reads its existence off row 0.
        p = None if pic50s is None else (float("nan") if pic50s[i] is None else pic50s[i])
        r = molecule_metrics(mol, probe, ad, pic50=p)
        r.update(arm=label, idx=i, n_requested=int(n))
        rows.append(r)
    return rows


# --- statistics -----------------------------------------------------------------------------------------

def bootstrap_ci(values, seed, n_boot=2000, alpha=0.05):
    """Percentile bootstrap interval of the mean. Deterministic given `seed`."""
    v = np.asarray(values, dtype=float)
    if v.size == 0:
        return float("nan"), float("nan")
    if np.all(v == v[0]):
        return float(v[0]), float(v[0])
    idx = np.random.default_rng(seed).integers(0, v.size, size=(n_boot, v.size))
    lo, hi = np.quantile(v[idx].mean(axis=1), [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def _stat(values, seed):
    v = np.asarray(values, dtype=float)
    lo, hi = bootstrap_ci(v, seed)
    return {"value": float(v.mean()) if v.size else float("nan"), "lo": lo, "hi": hi}


def summarise(rows, conn_min, seed, pot_gate_w=POT_GATE_W):
    """Per-arm summary. Rates over `valid` use the molecules that were built; the yield uses every request."""
    valid = [r for r in rows if r["valid"]]

    def col(key):
        return np.array([r[key] for r in valid], dtype=float)

    clean = np.array([r["valid"] and r["conn"] >= conn_min and r["clash"] == 0 for r in rows], dtype=float)
    clash = col("clash")
    out = {
        "n_requested": len(rows),
        "n_valid": len(valid),
        "n_scoring_errors": sum(1 for r in rows if r["error"]) if rows and "error" in rows[0] else 0,
        "valid_frac": _stat([float(r["valid"]) for r in rows], seed),
        "clean_yield": _stat(clean, seed),
        "clash_mean": _stat(clash, seed),
        "clash_median": float(np.median(clash)) if clash.size else float("nan"),
        "frac_clash_free": _stat(clash == 0, seed),
        "frac_conn_ok": _stat(col("conn") >= conn_min, seed),
        "qed_mean": _stat(col("qed"), seed),
        "sa_mean": _stat(col("sa"), seed),
        "logp_mean": _stat(col("logp"), seed),
        "frac_logp_gt5": _stat(col("logp") > LOGP_GUARD, seed),
        "min_dist_median": float(np.median(col("min_dist"))) if valid else float("nan"),
        "n_unique_smiles": len({r["smiles"] for r in valid}),
        "n_scaffolds": len({r["scaffold"] for r in valid}),
    }
    if valid and "ad_w" in valid[0]:
        out["ad_w_mean"] = _stat(col("ad_w"), seed)
        out["frac_in_gate"] = _stat(col("ad_w") >= pot_gate_w, seed)
    if valid and "pic50_diag" in valid[0]:
        # Built molecules only. An unbuilt one has no potency, and scoring it 0 would let a policy that
        # fails most of its requests print the lowest mean potency and read as the most selective.
        p = col("pic50_diag")
        p = p[np.isfinite(p)]
        out["pic50_diag_mean"] = _stat(p, seed)
        out["pic50_diag_max"] = float(p.max()) if p.size else float("nan")
        out["pic50_diag_min"] = float(p.min()) if p.size else float("nan")
    return out


def require_in_pocket(label, rows):
    """Verify that generated molecules lie within the receptor coordinate frame."""
    d = [r["min_dist"] for r in rows if r["valid"] and np.isfinite(r["min_dist"])]
    if not d:
        return                  # nothing built: no evidence either way, and not a frame error to report
    med = float(np.median(d))
    if med > MAX_MEDIAN_MIN_DIST:
        raise ValueError(
            f"arm '{label}': median nearest-protein distance is {med:.1f} A (limit {MAX_MEDIAN_MIN_DIST} A). "
            "The molecules are not in the receptor's frame, so every clash would read 0 and the arm would "
            "look perfect. Check that the pocket offsets were added back and protein_pdb is the training "
            "pocket's receptor.")


# --- arguments, files, resume ---------------------------------------------------------------------------

def parse_arms(items):
    """['label=ckpt', ...] -> [(label, ckpt), ...]. A label becomes a directory name."""
    if not items:
        raise ValueError("give at least one --arm LABEL=CKPT")
    arms, seen = [], set()
    for it in items:
        label, sep, path = it.partition("=")
        if not sep or not path:
            raise ValueError(f"--arm must be LABEL=CKPT, got {it!r}")
        if not _LABEL.match(label):
            raise ValueError(f"arm label {label!r} must be letters, digits, '_', '.' or '-' (it names a directory)")
        if label in seen:
            raise ValueError(f"duplicate arm label {label!r}: the second would overwrite the first")
        seen.add(label)
        arms.append((label, path))
    return arms


def atomic_write(path, writer):
    """Write via `<path>.tmp` then os.replace: a crash leaves the previous file whole, never half a new one."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "w", newline="") as f:
            writer(f)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)     # our own temp file, never anyone else's data
        raise


def file_md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def is_current(summary_path, fingerprint):
    """True iff this arm was already evaluated with exactly these inputs. Missing -> False; corrupt -> error."""
    p = Path(summary_path)
    if not p.exists():
        return False
    try:
        stored = json.loads(p.read_text())
    except json.JSONDecodeError as e:
        raise ValueError(f"corrupt summary {p} ({e}); remove it to re-run this arm") from e
    return stored.get("fingerprint") == fingerprint


def _sdf_record(mol, label, row):
    m = Chem.Mol(mol)
    m.SetProp("_Name", f"{label}_{row['idx']}")
    block = Chem.MolToMolBlock(m)
    props = "".join(f">  <{k}>\n{row[k]}\n\n" for k in ("arm", "idx", "n_requested", "clash", "conn", "min_dist"))
    return block + props + "$$$$\n"


def write_arm(out_dir, label, rows, mols, summary, fingerprint):
    """per_molecule.csv, molecules.sdf, then summary.json LAST: its presence means the arm is complete."""
    d = Path(out_dir) / label
    d.mkdir(parents=True, exist_ok=True)

    def csv_writer(f):
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, restval="", extrasaction="raise")
        w.writeheader()
        w.writerows(rows)

    def sdf_writer(f):
        for mol, row in zip(mols, rows):
            if row["valid"]:
                f.write(_sdf_record(mol, label, row))

    atomic_write(d / "per_molecule.csv", csv_writer)
    atomic_write(d / "molecules.sdf", sdf_writer)
    atomic_write(d / "summary.json", lambda f: json.dump(
        {"label": label, "fingerprint": fingerprint, "summary": summary}, f, indent=2))


def make_fingerprint(ckpt, args, cfg):
    return {"ckpt_md5": file_md5(ckpt), "n_mols": args.n_mols, "batch": args.batch, "seed": args.seed,
            "horizon": cfg["horizon"], "n_min": cfg["n_min"], "n_max": cfg["n_max"],
            "noise_to_next": bool(cfg.get("noise_to_next", False)) if args.sampler == "legacy" else None,   # eval sampler has no such option
            "sampler": args.sampler,
            "protein_pdb": cfg["protein_pdb"], "arms_dir": cfg["arms_dir"], "size_csv": cfg["size_csv"],
            "clash_tol": 0.5, "schema": SCHEMA, "pic50": bool(getattr(args, "pic50", False))}


# --- the report -----------------------------------------------------------------------------------------

def _fmt(stat):
    if stat is None or not np.isfinite(stat["value"]):
        return "n/a"
    return f"{stat['value']:.3f} [{stat['lo']:.3f}, {stat['hi']:.3f}]"


def comparison_markdown(summaries):
    """One row per arm. Intervals are 95 % percentile bootstrap over molecules, seeded."""
    cols = ["arm", "built", "clean yield [95% CI]", "clash/mol, built [95% CI]", "clash-free, built",
            "connected", "QED", "SA", "logP", "logP > 5", "in AD gate", "unique", "scaffolds",
            "median min dist (A)"]
    potency = any("pic50_diag_mean" in s for s in summaries.values())
    if potency:
        cols.append("Predicted pIC50")
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for label, s in summaries.items():
        row = (f"| {label} | {s['n_valid']}/{s['n_requested']} | {_fmt(s['clean_yield'])} | "
               f"{_fmt(s['clash_mean'])} | {_fmt(s['frac_clash_free'])} | {_fmt(s['frac_conn_ok'])} | "
               f"{_fmt(s['qed_mean'])} | {_fmt(s['sa_mean'])} | {_fmt(s['logp_mean'])} | "
               f"{_fmt(s['frac_logp_gt5'])} | {_fmt(s.get('frac_in_gate'))} | {s['n_unique_smiles']} | "
               f"{s['n_scaffolds']} | {s['min_dist_median']:.2f} |")
        if potency:
            p = s.get("pic50_diag_mean")
            row += (" n/a |" if p is None else
                    f" {_fmt(p)}, max {s['pic50_diag_max']:.2f}, min {s['pic50_diag_min']:.2f} |")
        lines.append(row)
    if potency:
        lines.append("")
        lines.append("Predicted pIC50 is scored by the GVP reward model.")
    return "\n".join(lines) + "\n"


# --- generation (needs the policy and a GPU) ------------------------------------------------------------

def generate_arm(model, sp, sizes, batch, seed, sigmas, cfg, dev, noise_to_next, *, sampler, horizon=None):
    """Roll out one molecule per requested size, back in the receptor's crystal frame.

    `sampler` is "eval" (ConsistencySamplingAndEditing_DiffHopp, the sampler the paper describes) or "legacy"
    (utils.rl_training_utils.sample_from_cm, the RL trainer's rollout). It has no default on purpose: the two
    give different molecules from the same weights and the same seed.

    The legacy batch preparation mirrors rl_denovo_train.py's round loop line for line (pocket offsets,
    centring, normalising) -- it is not importable from there. sample_from_cm sets model.eval() and runs no_grad.
    The eval sampler centres and normalises by itself and returns molecules already in the crystal frame, so
    it gets the raw SizePool batch and no offsets.
    """
    import torch
    import diffusion_hopping.model.util as util
    from utils.rl_training_utils import sample_from_cm, shift_mols_to_frame

    if sampler not in SAMPLERS:
        raise ValueError(f"sampler must be one of {SAMPLERS}, got {sampler!r}")
    torch.manual_seed(seed)
    sp.rng = np.random.default_rng(seed + 1)        # same donor resizing for every arm
    mols = []
    for start in range(0, len(sizes), batch):
        chunk = sizes[start:start + batch]
        b = sp.batch(chunk, dev)
        if sampler == "eval":
            from utils.eval_sampling import sample_molecules
            gen = sample_molecules(model, b, sigmas, cfg, horizon)
            if len(gen) != len(chunk):
                raise RuntimeError(f"builder returned {len(gen)} molecules for {len(chunk)} requested")
            mols.extend(gen)
            log.info("  generated %d/%d", len(mols), len(sizes))
            continue
        mask = model.consistency_model.get_mask(b)
        offsets = util.scatter_mean(b["ligand"].pos[mask], b["ligand"].batch[mask], dim=0,
                                    dim_size=b.num_graphs).cpu().tolist()
        b = model.consistency_model.centered_complex(b, mask)
        b = model.consistency_model.normalize(b)
        sample = sample_from_cm(model, b, sigmas, mask, dev, cfg, noise_to_next=noise_to_next)
        gen = sample["generated_mols"]
        if len(gen) != len(chunk):      # zip() in shift_mols_to_frame would silently misalign the offsets
            raise RuntimeError(f"builder returned {len(gen)} molecules for {len(chunk)} requested")
        mols.extend(shift_mols_to_frame(gen, offsets))
        log.info("  generated %d/%d", len(mols), len(sizes))
    return mols


# --- entry point ----------------------------------------------------------------------------------------

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--config", required=True, help="the RL yaml the policies were trained with")
    p.add_argument("--arm", action="append", default=[], metavar="LABEL=CKPT")
    p.add_argument("--out_dir", required=True, help="a NEW directory; one run, one output directory")
    p.add_argument("--n_mols", type=int, default=256)
    p.add_argument("--batch", type=int, default=16, help="rollout batch; 16 fits a 12 GB card on the all-atom pocket")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--sampler", required=True, choices=SAMPLERS,
                   help="REQUIRED, no default. 'eval' = ConsistencySamplingAndEditing_DiffHopp (the sampler the "
                        "paper describes); 'legacy' = sample_from_cm (the RL trainer's rollout). Recorded in the "
                        "fingerprint, so an arm is never reused across samplers.")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--pic50", action="store_true",
                   help="score predicted pIC50 using the config's reward_ckpt and record it in pic50_diag.")
    for k in ("protein_pdb", "arms_dir", "size_csv", "ad_cache"):
        p.add_argument(f"--{k}", default=None, help=f"overrides {k} from the config (paths differ per host)")
    return p.parse_args(argv)


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    arms = parse_arms(args.arm)
    cfg = yaml.safe_load(Path(args.config).read_text())
    for k in ("protein_pdb", "arms_dir", "size_csv", "ad_cache"):
        if getattr(args, k) is not None:
            cfg[k] = getattr(args, k)
    for k in ("protein_pdb", "arms_dir", "size_csv"):
        if not cfg.get(k) or not os.path.exists(cfg[k]):
            raise FileNotFoundError(f"{k} not found: {cfg.get(k)!r} (set it in the config or pass --{k})")
    for label, ckpt in arms:
        if not os.path.isfile(ckpt):
            raise FileNotFoundError(f"checkpoint for arm '{label}' not found: {ckpt}")
    conn_min = float(cfg.get("conn_min", 0.9))
    noise_to_next = bool(cfg.get("noise_to_next", False))
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    import torch
    from types import SimpleNamespace as NS
    from pretrain_consistency import karras_schedule
    from train_rlcm import build_consistency_student_from_checkpoint
    from utils.rl_training_utils import c_alpha_only_for_protein_features, policy_protein_features
    from pipelines.reinforcement_learning.applicability_domain import ApplicabilityDomain

    dev = torch.device(args.device)
    mcfg = NS(sigma_min=0.002, sigma_max=80.0, rho=7.0, sigma_data=0.5)
    sigmas = list(reversed(karras_schedule(cfg["horizon"], mcfg.sigma_min, mcfg.sigma_max, mcfg.rho, dev)))
    probe = make_probe(cfg["protein_pdb"])
    ad = (ApplicabilityDomain(cache=cfg["ad_cache"],
                              pull_potency_quantile=cfg.get("pull_potency_quantile", 0.75))
          if cfg.get("ad_cache") else None)
    scorer = None
    if args.pic50:
        from pipelines.reinforcement_learning.reward import RewardModelScorer
        rc = cfg.get("reward_ckpt")
        if not rc or not os.path.isfile(rc):
            raise FileNotFoundError(f"--pic50 needs reward_ckpt in the config; got {rc!r}")
        scorer = RewardModelScorer(rc, device=args.device)
        log.warning("pIC50 scoring is ON. This is the model the policies were TRAINED AGAINST, so a higher "
                    "score across arms is not evidence of better molecules. Diagnostic only.")
    pools, sizes = {}, None

    for label, ckpt in arms:
        fp = make_fingerprint(ckpt, args, cfg)
        if is_current(out / label / "summary.json", fp):
            log.info("[SKIP] %s: already evaluated with these inputs", label)
            continue
        log.info("[ARM] %s <- %s", label, ckpt)
        model = build_consistency_student_from_checkpoint(ckpt, T=cfg["horizon"]).to(dev)
        pf = policy_protein_features(model)
        if args.sampler == "eval":
            from utils.eval_sampling import SAMPLER_NAME, forward_passes
            hb = bool(getattr(model.consistency_model.estimator, "predict_bonds", False))
            log.info("[SAMPLER] %s, %d levels, bond head %s -> %d forward passes per batch", SAMPLER_NAME,
                     cfg["horizon"], hb, forward_passes(cfg["horizon"], hb))
        else:
            log.warning("[SAMPLER] LEGACY sample_from_cm (the RL trainer's rollout), not the paper's sampler")
        if pf not in pools:         # one pool per pocket featurisation: arms need not share an encoder
            pools[pf] = build_size_pool(cfg, probe, c_alpha_only_for_protein_features(pf), args.seed)
        sp = pools[pf]
        if sizes is None:           # drawn once: every arm is asked for the same sizes
            sp.rng = np.random.default_rng(args.seed)
            sizes = sp.sample_sizes(args.n_mols)
        mols = generate_arm(model, sp, sizes, args.batch, args.seed, sigmas, mcfg, dev, noise_to_next,
                            sampler=args.sampler, horizon=cfg["horizon"])
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        pic50s = scorer.predict_pic50_batch(mols) if scorer is not None else None
        rows = score_arm(label, mols, sizes, probe, ad, pic50s=pic50s)
        n_err = sum(1 for r in rows if r["error"])
        if n_err and n_err == sum(1 for m in mols if m is not None):
            raise RuntimeError(f"arm '{label}': every built molecule raised while scoring "
                               f"({rows[0]['error']}) -- a bug in this evaluator, not a finding")
        if n_err:
            log.warning("arm '%s': %d molecule(s) raised while scoring and are counted invalid", label, n_err)
        require_in_pocket(label, rows)      # before anything is written: a wrong-frame arm leaves no summary
        summary = summarise(rows, conn_min, args.seed)
        write_arm(out, label, rows, mols, summary, fp)
        log.info("[DONE] %s: built %d/%d, clean yield %s, clash/mol %s", label, summary["n_valid"],
                 summary["n_requested"], _fmt(summary["clean_yield"]), _fmt(summary["clash_mean"]))

    summaries = {}
    for label, _ in arms:
        s = json.loads((out / label / "summary.json").read_text())
        summaries[label] = s["summary"]
    atomic_write(out / "comparison.md", lambda f: f.write(comparison_markdown(summaries)))
    atomic_write(out / "comparison.json", lambda f: json.dump(summaries, f, indent=2))
    print(comparison_markdown(summaries))


if __name__ == "__main__":
    main()
