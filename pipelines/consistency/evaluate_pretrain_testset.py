"""TurboHopp-style test-set evaluation of a pretrained pocket-conditioned consistency generator.

Generates N molecules per held-out TEST pocket and reports the standard SBDD generative metrics:

  validity, connectivity (OpenBabel single-fragment), connectivity_bonds (from the model's OWN bond
  head -- the Phase-2a payoff), uniqueness, novelty (vs train SMILES), diversity (RDKit topological fingerprint,
  Tanimoto distance, per pocket and pooled), QED, SA, logP, Lipinski pass-rate, mean nearest-neighbour distance,

alongside the same metrics on the reference (crystal/docked) ligands for context. This mirrors how
TurboHopp / TargetDiff / DecompDiff report on CrossDocked2020, but on our PDBBind test split.

It reuses the EXACT sampling path from pretrain_consistency.analyse_samples (the code that produces the
val_connectivity_bonds numbers), and the patched build_consistency_student_from_checkpoint, which now
loads the bond head so connectivity_bonds is available at eval time.

Example
-------
  python pipelines/consistency/evaluate_pretrain_testset.py \
      --ckpt weights/pretrain_pdbbind/bondhopp_pretrain_pdbbind.pt \
      --dataset pdbbind_filtered_clean_recovered_allatom8 \
      --data_dir data/processed \
      --mols_per_pocket 20 --eval_sampling_steps 100 \
      --out_base results/eval --exp pretrain_pdbbind

Docking (Vina) is intentionally NOT run here (it needs a receptor + pocket-frame poses per test target);
use --save_sdf to export the generated molecules for the existing docking pipeline.

Sampling noise. The layers of the network reset torch's random generator to a fixed state when they are built (see
README.md), so a seed set before the network exists never reaches the sampler, and by default every run draws the same
noise. --resample_seed N changes that and nothing else: before every sampling batch torch is seeded from a hash of N, the
benchmark, the shard layout and the position of the batch (resample_unit_seed). Runs with different N are separately
seeded replicates, the same N gives the same noise for the same layout and software, and a batch that is missing after a
restart is redrawn with the noise it would have had. The option governs the generator's noise only: docking keeps
its own seed, and the diversity is computed exactly and uses none. Without the option no seed is set, no extra number is drawn, and the cache
fingerprint is the one it always had.
"""
import argparse
import os
import sys
import csv
import re
import json
import datetime
import hashlib
import shutil
import tempfile
from pathlib import Path
import numpy as np
import torch
from torch_geometric.data import Batch
from rdkit import Chem, RDLogger, DataStructs
from rdkit.Chem import AllChem
RDLogger.DisableLog("rdApp.*")

# repo import paths (mirror rl_denovo_train.py / pretrain_consistency.py)
sys.path.insert(0, ".")
sys.path.insert(0, "pipelines/consistency")
sys.path.insert(0, "consistency")

from pipelines.consistency import resumable_io as rio                       # crash-safe caches and atomic files
from train_rlcm import build_consistency_student_from_checkpoint            # patched: loads the bond head
from utils._util_consistency import get_datamodule
from consistency.models_consistency import ConsistencySamplingAndEditing_DiffHopp, karras_schedule
from diffusion_hopping.analysis.metrics import (
    MolecularNovelty, MolecularValidity, MolecularConnectivity,
    MolecularLargestFragmentFraction, MolecularNumFragments, MolecularMeanNNDistance,
    MolecularLipinski, MolecularLogP, MolecularQEDValue, MolecularSAScore,
)


# --------------------------------------------------------------------------------------------------
# connectivity from the model's GENERATED bonds (verbatim logic from
# pretrain_consistency.ConsistencyDiffusionHoppingModelTraining._connectivity_from_bonds)
# --------------------------------------------------------------------------------------------------
def connectivity_from_bonds(bond_out, mol_idx):
    """bond_out=(logits[P,C], pairs[2,P]); mol_idx[M]=molecule index per masked atom.
    Returns (connectivity, conn_frac, bonds_per_atom): connectivity = fraction of molecules that are a
    single connected component from the predicted bonds; conn_frac = mean largest-component fraction."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    logits, pairs = bond_out
    has_bond = (logits.argmax(dim=-1) > 0)
    M = mol_idx.shape[0]
    bonds_per_atom = float(has_bond.sum()) / max(M, 1)
    ei = pairs[0][has_bond].cpu().numpy()
    ej = pairs[1][has_bond].cpu().numpy()
    mol = mol_idx.cpu().numpy()
    rows = np.concatenate([ei, ej]); cols = np.concatenate([ej, ei])
    g = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(M, M))
    _, labels = connected_components(g, directed=False)
    conns, fracs = [], []
    for gid in np.unique(mol):
        labs = labels[mol == gid]
        _, counts = np.unique(labs, return_counts=True)
        fracs.append(counts.max() / labs.shape[0])
        conns.append(1.0 if counts.shape[0] == 1 else 0.0)
    return float(np.mean(conns)), float(np.mean(fracs)), bonds_per_atom


def _rdkit_fingerprint(mol):
    return Chem.RDKFingerprint(mol) if mol is not None else None


def _group_by_pocket(mols_by_pocket):
    """dict pocket_key -> list[mol]  OR  iterable of (mol, pocket_key) pairs  ->  dict pocket_key -> list[mol]."""
    from collections import defaultdict
    if isinstance(mols_by_pocket, dict):
        return mols_by_pocket
    groups = defaultdict(list)
    for mol, pk in mols_by_pocket:
        groups[pk].append(mol)
    return groups


def pocket_pair_distances(mols):
    """1 - Tanimoto similarity of the RDKit topological fingerprint (`Chem.RDKFingerprint`, default settings) for every
    pair of valid molecules in one list. No random subsample and no deduplication."""
    fps = [f for f in (_rdkit_fingerprint(m) for m in mols) if f is not None]
    dists = []
    for i in range(len(fps) - 1):
        dists.extend(1.0 - s for s in DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1:]))
    return dists


def rdkit_diversity_perpocket(mols_by_pocket):
    """Diversity as DiffHopp and TurboHopp compute it (the PDBBind comparison table): for each pocket the mean of
    (1 - Tanimoto) over all pairs of its molecules, then the mean over pockets. A pocket with fewer than two valid
    molecules does not count.

    mols_by_pocket : dict pocket_key -> list[mol]  OR  iterable of (mol, pocket_key) pairs."""
    per_pocket = [d for d in (pocket_pair_distances(ms) for ms in _group_by_pocket(mols_by_pocket).values()) if d]
    return float(np.mean([np.mean(d) for d in per_pocket])) if per_pocket else float("nan")


def rdkit_diversity_pooled(mols_by_pocket):
    """Diversity as TargetDiff and MolPilot compute it (the CrossDocked2020 comparison table): the within-pocket pairs of
    every pocket pooled into one list and averaged, so a pocket weighs by its number of pairs.

    mols_by_pocket : dict pocket_key -> list[mol]  OR  iterable of (mol, pocket_key) pairs."""
    pooled = [x for ms in _group_by_pocket(mols_by_pocket).values() for x in pocket_pair_distances(ms)]
    return float(np.mean(pooled)) if pooled else float("nan")


def ref_property_baseline(ref_mols):
    """QED/SA/logP/validity on the reference ligands, for a 'generated vs reference' comparison."""
    from rdkit.Chem import QED, Descriptors
    from rdkit.Contrib.SA_Score import sascorer  # type: ignore
    qed, sa, logp = [], [], []
    for m in ref_mols:
        if m is None:
            continue
        try:
            qed.append(QED.qed(m)); sa.append(sascorer.calculateScore(m)); logp.append(Descriptors.MolLogP(m))
        except Exception:
            pass
    f = lambda v: (float(np.mean(v)) if v else float("nan"))
    return {"ref_QED": f(qed), "ref_SA": f(sa), "ref_logP": f(logp), "ref_n": len(qed)}


def _pocket_key(item):
    try:
        return str(item["protein"].path)
    except Exception:
        return None


def _resolve_receptor(item, data_dir):
    """Repoint item['protein'].path to an EXISTING receptor PDB. The path stored in the .pt was relative
    to a stale data root (autodock_gpu_score resolves it against config.DATA_ROOT = .../data/turbohopp,
    which no longer holds these files). The receptors actually live under --data_dir
    (.../data/generative_data/<dataset>/processed/processed_complexes/<id>/protein.pdb), so we re-resolve
    the post-'data/' tail against data_dir and keep it only if the file exists. No-op if already valid."""
    try:
        from pathlib import Path
        p = Path(str(item["protein"].path))
        if p.exists():
            return
        parts = p.parts
        if "data" in parts:
            cand = Path(data_dir) / Path(*parts[parts.index("data") + 1:])
            if cand.exists():
                item["protein"].path = str(cand)
    except Exception:
        pass


def run_docking(records, ref_items, out_dir, args):
    """Dock each generated molecule against ITS test pocket with AutoDock-GPU (reuses the tested
    autodock_gpu_score with per-pocket grid caching centered on the reference ligand).

    records   : list of (mol_or_None, test_set_item)  -- one per generated molecule
    ref_items : dict pocket_key -> (reference_mol, test_set_item)  -- crystal ligand per pocket
    Returns   : (gen_scores aligned to records, dock_summary dict).

    NOTE: needs the docking toolchain (AutoDock-GPU/autogrid/obabel/meeko) on PATH and the raw
    receptor PDBs reachable from each test_set_item['protein'].path (resolved via config.DATA_ROOT)."""
    from tqdm.contrib.concurrent import thread_map
    from diffusion_hopping.analysis.evaluate.autodock_gpu import autodock_gpu_score

    grid_cache = os.path.join(out_dir, "grid_cache")
    os.makedirs(grid_cache, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix="dock_eval_")

    # re-resolve each pocket's receptor PDB to an existing file under --data_dir (the stored path points
    # at a stale data root, so without this every dock fails with "Could not find protein file").
    for _, it in records:
        _resolve_receptor(it, args.data_dir)
    for _, it in ref_items.values():
        _resolve_receptor(it, args.data_dir)
    n_ok = sum(1 for _, it in records if it is not None and os.path.exists(str(_pocket_key(it) or "")))
    print(f"[INFO] receptor paths resolved: {n_ok}/{len(records)} generated point at an existing PDB", flush=True)

    def _write_row(mol, item, tag):
        if mol is None:
            return {"molecule": None}
        mp = Path(tmp) / f"{tag}.sdf"          # Path -- autodock_gpu_score does .parent/.stem on it
        try:
            w = Chem.SDWriter(str(mp)); w.write(mol); w.close()
        except Exception:
            return {"molecule": None}
        return {"molecule": mol, "molecule_path": mp, "test_set_item": item,
                "identifier": _pocket_key(item), "sample_num": tag}

    def _dock(row):
        if row.get("molecule") is None:
            return None
        s = autodock_gpu_score(row, size=args.dock_size, nrun=args.dock_nrun,
                               exhaustiveness=args.dock_exhaustiveness,
                               autodock_gpu_path=args.autodock_path,
                               cache_grids=True, grid_cache_dir=grid_cache)
        # AutoDock returns a large POSITIVE energy for clash / non-binding poses -> not a valid binder.
        return s if (s is not None and s < 0) else None

    gen_rows = [_write_row(m, it, f"g{k}") for k, (m, it) in enumerate(records)]
    gen_scores = thread_map(_dock, gen_rows, desc="Docking generated", max_workers=args.dock_workers)

    ref_keys = list(ref_items.keys())
    ref_rows = [_write_row(ref_items[k][0], ref_items[k][1], f"r{i}") for i, k in enumerate(ref_keys)]
    ref_scores = thread_map(_dock, ref_rows, desc="Docking references", max_workers=args.dock_workers)
    # Key by the RESOLVED receptor path (item['protein'].path was re-pointed in place by _resolve_receptor
    # above), so it matches _pocket_key(item) used for the generated lookup below. The ref_items DICT keys
    # were frozen at GENERATION time from the STALE pre-resolution path, so keying off them never matched the
    # post-resolution generated keys -> high_affinity_pct was always nan. Key off the live item instead.
    ref_by_pocket = {_pocket_key(ref_items[k][1]): s for k, s in zip(ref_keys, ref_scores) if s is not None}
    shutil.rmtree(tmp, ignore_errors=True)

    valid = [s for s in gen_scores if s is not None]
    ha = ha_tot = 0
    deltas = []                            # ΔΔG vs reference, per generated mol that has a docked reference
    for (mol, item), s in zip(records, gen_scores):
        rv = ref_by_pocket.get(_pocket_key(item))
        if s is not None and rv is not None:
            ha_tot += 1; ha += int(s <= rv)   # generated binds at least as well as the crystal ligand
            deltas.append(s - rv)             # negative => generated binds BETTER than the reference
    dock_summary = {
        "vina_mean": float(np.mean(valid)) if valid else float("nan"),
        "vina_median": float(np.median(valid)) if valid else float("nan"),
        "vina_best": float(np.min(valid)) if valid else float("nan"),
        "pct_docked": len(valid) / max(len(records), 1),
        "ref_vina_mean": float(np.mean(list(ref_by_pocket.values()))) if ref_by_pocket else float("nan"),
        "high_affinity_pct": (ha / ha_tot) if ha_tot else float("nan"),
        "vina_delta_vs_ref_mean": float(np.mean(deltas)) if deltas else float("nan"),
        "vina_delta_vs_ref_median": float(np.median(deltas)) if deltas else float("nan"),
        "n_docked": len(valid),
        "n_high_aff_eval": ha_tot,     # high-affinity / delta denominator (for shard merge weighting)
        "n_ref": len(ref_by_pocket),
    }
    return gen_scores, dock_summary


def run_docking_vina(records, ref_items, out_dir, args):
    """Vina Dock (AutoDock Vina python v1.2.x, TargetDiff protocol) for every generated molecule and the
    crystal-ligand references, so the docking score is comparable to the published CrossDocked leaderboard.

    Mirrors run_docking's interface/summary but swaps the engine: box centred on the reference (pocket)
    centroid, per-axis size = ligand bbox + 5 A, full redock (best pose). CPU + process-parallel.
    Returns (gen_scores aligned to records, dock_summary)."""
    from diffusion_hopping.analysis.evaluate import vina_dock as vd

    cache = os.path.join(out_dir, "vina_receptor_cache")
    os.makedirs(cache, exist_ok=True)
    for _, it in records:
        _resolve_receptor(it, args.data_dir)
    for _, it in ref_items.values():
        _resolve_receptor(it, args.data_dir)

    # pocket -> reference centroid (the box centre); skip pockets whose reference has no conformer.
    ref_centroid = {}
    for ref_mol, it in ref_items.values():
        try:
            ref_centroid[_pocket_key(it)] = vd.mol_coords(ref_mol).mean(axis=0)
        except Exception:
            pass

    opts = dict(receptor_cache_dir=cache, exhaustiveness=args.dock_exhaustiveness,
                n_poses=args.dock_nrun, obabel="obabel")

    def _gen_task(mol, item):
        c = ref_centroid.get(_pocket_key(item))
        if mol is None or c is None or mol.GetNumConformers() == 0:
            return {"mol": None}                       # -> vina_dock_one returns None
        return vd.make_task(mol, _pocket_key(item), c, vd.box_from_coords(vd.mol_coords(mol)), **opts)

    def _ident(mol, item):
        """What a docking result depends on: the pocket, the molecule, and its pose (coordinates to 1e-3 A)."""
        if mol is None or mol.GetNumConformers() == 0:
            return [_pocket_key(item), None, None]
        xyz = vd.mol_coords(mol)
        return [_pocket_key(item), Chem.MolToSmiles(mol), hashlib.sha1(np.round(xyz, 3).tobytes()).hexdigest()]

    # Docking dominates the run (hours), so every finished chunk of molecules is kept on disk: a power cut loses at
    # most one chunk, and rerunning the same command docks only what is missing. Chunks are ~10 rounds of the worker
    # pool, so the idle tail at the end of each chunk costs a few percent.
    dock_fp = {"engine": "vina", "exhaustiveness": args.dock_exhaustiveness, "n_poses": args.dock_nrun}
    chunk = args.dock_chunk or max(10 * args.dock_workers, 50)
    gen_cache = rio.ChunkCache(os.path.join(out_dir, "dock_cache", "gen"),
                               rio.fingerprint({**dock_fp, "items": [_ident(m, it) for m, it in records]}))
    gen_tasks = [_gen_task(m, it) for m, it in records]
    gen_scores = rio.cached_map_chunks(
        gen_cache, "gen", gen_tasks, lambda c: vd.vina_dock_batch(c, workers=args.dock_workers), chunk)

    ref_keys = list(ref_items.keys())
    ref_tasks = []
    for k in ref_keys:
        ref_mol, it = ref_items[k]
        c = ref_centroid.get(_pocket_key(it))
        if ref_mol is None or c is None:
            ref_tasks.append({"mol": None})
        else:
            ref_tasks.append(vd.make_task(ref_mol, _pocket_key(it), c,
                                          vd.box_from_coords(vd.mol_coords(ref_mol)), **opts))
    ref_cache = rio.ChunkCache(os.path.join(out_dir, "dock_cache", "ref"),
                               rio.fingerprint({**dock_fp, "items": [_ident(ref_items[k][0], ref_items[k][1])
                                                                     for k in ref_keys]}))
    ref_scores = rio.cached_map_chunks(
        ref_cache, "ref", ref_tasks, lambda c: vd.vina_dock_batch(c, workers=args.dock_workers), chunk)
    ref_by_pocket = {_pocket_key(ref_items[k][1]): s for k, s in zip(ref_keys, ref_scores) if s is not None}

    valid = [s for s in gen_scores if s is not None]
    ha = ha_tot = 0
    deltas = []
    for (mol, item), s in zip(records, gen_scores):
        rv = ref_by_pocket.get(_pocket_key(item))
        if s is not None and rv is not None:
            ha_tot += 1; ha += int(s <= rv)
            deltas.append(s - rv)
    dock_summary = {
        "vina_mean": float(np.mean(valid)) if valid else float("nan"),
        "vina_median": float(np.median(valid)) if valid else float("nan"),
        "vina_best": float(np.min(valid)) if valid else float("nan"),
        "pct_docked": len(valid) / max(len(records), 1),
        "ref_vina_mean": float(np.mean(list(ref_by_pocket.values()))) if ref_by_pocket else float("nan"),
        "high_affinity_pct": (ha / ha_tot) if ha_tot else float("nan"),
        "vina_delta_vs_ref_mean": float(np.mean(deltas)) if deltas else float("nan"),
        "vina_delta_vs_ref_median": float(np.median(deltas)) if deltas else float("nan"),
        "n_docked": len(valid),
        "n_high_aff_eval": ha_tot,
        "n_ref": len(ref_by_pocket),
        "dock_engine": "vina",
    }
    return gen_scores, dock_summary


def build_metrics(train_smiles):
    return {
        "Validity": MolecularValidity(),
        "Connectivity": MolecularConnectivity(),
        "LargestFragment": MolecularLargestFragmentFraction(),
        "NumFragments": MolecularNumFragments(),
        "MeanNNDistance": MolecularMeanNNDistance(),
        "Novelty": MolecularNovelty(train_smiles),
        "Lipinski": MolecularLipinski(),
        "LogP": MolecularLogP(),
        "QED": MolecularQEDValue(),
        "SAScore": MolecularSAScore(),
    }


def infer_exp_name(ckpt_path):
    """Pick an experiment subfolder name from the checkpoint path, e.g.
    .../exp_21_consistency_model/checkpoints/x.ckpt -> 'exp_21_consistency_model'.
    Falls back to the checkpoint's grandparent dir, then a generic timestamped name."""
    m = re.search(r"exp_[A-Za-z0-9]+_consistency_model", ckpt_path)
    if m:
        return m.group(0)
    parts = [p for p in ckpt_path.split(os.sep) if p and p != "checkpoints"]
    if len(parts) >= 2:
        return parts[-2]
    return "eval_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S")


# Version of the rule that turns --resample_seed into the seed of one sampling batch. It is part of the hash, of the cache
# fingerprint and of every summary, so a changed rule can never be mistaken for the old one.
RESAMPLE_DERIVATION = "bondhopp-resample/v1"


def _non_negative_int(text):
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError("must be a non-negative integer")
    return value


def _positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def resample_unit_seed(master_seed, dataset, split, num_shards, batch_size, shard, rep, start):
    """The torch seed of one sampling unit (one batch of one pass over one shard) when --resample_seed is given.

    It is the first 8 bytes of the SHA-256 of the whole key: the derivation version, the benchmark, the master seed, the
    shard layout, the shard, the pass and the position of the batch in the shard. So it depends on nothing else: not on the
    GPU, not on which batches were drawn before it or came from the cache, and not on how one master seed relates to the
    next (adding the shard number to the master seed would give master 101 shard 1 and master 102 shard 0 one stream).
    Two different seeds can still start the same CPU stream, because the CPU generator keeps 32 bits (about 2e-10 per pair
    of units); the CUDA generator keeps all 64.
    """
    key = "|".join(str(part) for part in (RESAMPLE_DERIVATION, dataset, split, int(master_seed), int(num_shards),
                                          int(batch_size), int(shard), int(rep), int(start)))
    return int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "big")


def seed_sampling_unit(args, rep, start):
    """Seed torch for one batch, just before the sampler draws its noise. Without --resample_seed it does nothing at all."""
    if args.resample_seed is None:
        return None
    seed = resample_unit_seed(args.resample_seed, args.dataset, args.split, args.num_shards, args.batch_size, args.shard,
                              rep, start)
    torch.manual_seed(seed)
    return seed


def resample_cache_inputs(resample_seed, panel_digest):
    """What the sampling cache is fingerprinted on beyond its default inputs. Without --resample_seed nothing is added, so
    a default run keeps the fingerprint it always had and its cache stays valid."""
    if resample_seed is None:
        return {}
    return {"resample": {"derivation": RESAMPLE_DERIVATION, "master_seed": int(resample_seed),
                         "panel_digest": panel_digest}}


def parse_args():
    p = argparse.ArgumentParser(description="TurboHopp-style test-set eval of a pretrain consistency generator.")
    p.add_argument("--ckpt", required=True, help="pretrain checkpoint (Lightning .ckpt or RL {'model':...}); bond head auto-loaded")
    p.add_argument("--dataset", default=None,
                   help="processed dataset folder under --data_dir, e.g. pdbbind_filtered_clean_recovered_allatom8 or "
                        "crossdocked_allatom8. Required except with --merge. There is no default: the C-alpha and "
                        "all-atom sets differ in feature width")
    p.add_argument("--data_dir", default=os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "processed"),
                   help="folder holding the processed dataset directories (default: <repository>/data/processed)")
    p.add_argument("--split", default="test", choices=["test", "val", "train"])
    p.add_argument("--mols_per_pocket", type=int, default=100, help="molecules generated per test pocket")
    p.add_argument("--limit_pockets", type=_positive_int, default=None, help="evaluate only the first K pockets (smoke tests)")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--eval_sampling_steps", type=int, default=100, help="consistency sampling steps (T_step)")
    p.add_argument("--horizon", type=int, default=100, help="model T (final_timesteps) used to build the student")
    # (ligand, protein, cross): controls graph edge construction and is not stored in the checkpoint.
    p.add_argument("--edge_cutoff", type=str, default=None,
                   help="comma-separated ligand,protein,cross (e.g. 'none,5,8'); omit for the "
                        "default (None,5,5). Must match the value used during training.")
    p.add_argument("--sigma_min", type=float, default=0.002)
    p.add_argument("--sigma_max", type=float, default=80.0)
    p.add_argument("--rho", type=float, default=7.0)
    p.add_argument("--sigma_data", type=float, default=0.5)
    p.add_argument("--max_train_smiles", type=int, default=None, help="cap train SMILES used for novelty (speed)")
    p.add_argument("--num_workers", type=int, default=2)
    # --- multi-GPU sharding: launch one process per GPU with --shard i --num_shards N, then --merge ---
    p.add_argument("--num_shards", type=int, default=1, help="total shards (= #GPUs for data-parallel eval)")
    p.add_argument("--shard", type=int, default=0, help="this process's shard index (0..num_shards-1)")
    p.add_argument("--merge", action="store_true", help="merge the per-shard outputs under <out_base>/<exp> into a final summary")
    p.add_argument("--out_base", default=os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "results", "eval"),
                   help="base output dir; results are written to <out_base>/<exp>")
    p.add_argument("--exp", default=None, help="experiment subfolder name (default: inferred from --ckpt path)")
    # Always writes summary.json/summary.csv + per_molecule.csv (SMILES + per-mol values).
    # The SDF (3D molecule structures) is NOT saved unless --save_sdf is passed.
    p.add_argument("--save_sdf", action="store_true", help="(opt-in) also export generated 3D structures to SDF")
    # --- AutoDock-GPU per-pocket docking (Vina-style) ---
    p.add_argument("--dock", action="store_true",
                   help="dock every generated molecule against its test pocket (needs the toolchain + raw receptor PDBs)")
    p.add_argument("--dock_engine", choices=["autodock_gpu", "vina"], default="autodock_gpu",
                   help="autodock_gpu (our default) or vina (AutoDock Vina python v1.2.x, TargetDiff-protocol "
                        "Vina Dock -- the canonical CrossDocked leaderboard engine; CPU, needs obabel+vina)")
    p.add_argument("--dock_nrun", type=int, default=10,
                   help="AutoDock-GPU runs per ligand. With --dock_engine vina it is the number of poses that Vina keeps")
    p.add_argument("--dock_size", type=float, default=20.0, help="docking box size (Angstrom)")
    p.add_argument("--dock_exhaustiveness", type=int, default=8)
    p.add_argument("--dock_workers", type=int, default=4, help="parallel docking workers")
    p.add_argument("--dock_chunk", type=int, default=None,
                   help="molecules per cached docking chunk (default: 10 rounds of the worker pool, at least 50)")
    p.add_argument("--autodock_path", default=None, help="autodock_gpu binary (None -> auto-resolve)")
    p.add_argument("--resample_seed", type=_non_negative_int, default=None,
                   help="(opt-in) take separately seeded replicates: before every sampling batch, seed torch from a hash of "
                        "this number, the benchmark, the shard layout and the position of the batch. Without it every run "
                        "repeats the same noise (README.md). Zero is a valid seed.")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    if args.dataset is None and not args.merge:
        p.error("--dataset is required (the processed dataset folder under --data_dir). Only --merge runs without it.")
    if not args.merge and not 0 <= args.shard < args.num_shards:
        p.error("--shard must be at least 0 and below --num_shards (a negative value would select pockets in reverse order)")
    return args


def _shard_sort_key(path):
    """Shards in numeric order, so that shard_10 follows shard_9 and not shard_1."""
    tail = os.path.basename(path).split("_", 1)[1]
    return (0, int(tail), "") if tail.isdigit() else (1, 0, tail)


# What the shards of one run must agree on. A key that a shard's summary lacks counts as None, so the summaries of runs made
# before these keys existed still merge with each other. The checkpoint is compared by its md5 where the summaries have it
# and by its path where they do not.
SHARD_AGREE_KEYS = ("exp", "ckpt_md5", "dataset", "split", "mols_per_pocket", "limit_pockets", "batch_size",
                    "eval_sampling_steps", "horizon_T", "edge_cutoff", "sigma_min", "sigma_max", "rho", "sigma_data",
                    "predict_bonds", "n_train_smiles_for_novelty", "num_shards", "n_panel", "panel_digest",
                    "dock", "dock_engine", "dock_nrun", "dock_exhaustiveness", "dock_size",
                    "resample_seed", "resample_derivation")


def _comparable(key, value):
    """A setting in the form in which shards are compared: the edge cutoff by its value and not by how it was written."""
    if key == "edge_cutoff" and value is not None:
        return list(_parse_edge_cutoff(value))
    return value


def check_shards_belong_together(shard_dirs, configs, metrics_list):
    """Stop a merge of shards that are not the pieces of one run: other weights, store, settings or sampling seed, a shard
    that is missing, one that is listed twice, pockets that do not add up to the panel, or a shard with more or fewer pockets
    than the round-robin deal gives it. Summaries from before these keys existed carry nothing to compare, and are merged as
    they always were."""
    keys = SHARD_AGREE_KEYS if any(c.get("ckpt_md5") for c in configs) else SHARD_AGREE_KEYS + ("ckpt",)
    for key in keys:
        if len({json.dumps(_comparable(key, c.get(key)), sort_keys=True) for c in configs}) > 1:
            found = ", ".join(f"{os.path.basename(d)}={c.get(key)!r}" for d, c in zip(shard_dirs, configs))
            raise SystemExit(f"[MERGE] the shards disagree on {key}: {found}")
    declared = configs[0].get("num_shards")
    if declared is not None:
        indices = [c.get("shard") for c in configs]
        if any(not isinstance(i, int) for i in indices) or sorted(indices) != list(range(declared)):
            raise SystemExit(f"[MERGE] expected the shards 0..{declared - 1}, once each, and found {indices}")
        for d, c in zip(shard_dirs, configs):
            if os.path.basename(d) != f"shard_{c['shard']}":
                raise SystemExit(f"[MERGE] {d} holds the output of shard {c['shard']}")
    panel = configs[0].get("n_panel")
    if panel is not None:
        held = sum(int(m.get("n_pockets") or 0) for m in metrics_list)
        if held != panel:
            raise SystemExit(f"[MERGE] the shards hold {held} pockets and the panel has {panel}")
        if declared is not None:
            # The panel is dealt round-robin: shard s holds the positions s, s + n, s + 2n, ..., so each count is fixed.
            for d, c, m in zip(shard_dirs, configs, metrics_list):
                dealt = len(range(c["shard"], panel, declared))
                if int(m.get("n_pockets") or 0) != dealt:
                    raise SystemExit(f"[MERGE] {os.path.basename(d)} holds {m.get('n_pockets')} pockets and the round-robin "
                                     f"deal of {panel} pockets over {declared} shards gives it {dealt}")


def check_shard_rows(shard_dir, config, metrics, rows):
    """A shard's molecule table must be the table that the evaluator writes for the pockets that the shard holds: attempt 0 of
    every pocket in the shard's order, then attempt 1 of every pocket in the same order, and so on. A table that only has the
    right length is not enough: a duplicated or replaced pocket, a repeated attempt and a reordered row all keep the length, and a
    reordered row breaks the pairing of the table with the molecule file. The pockets are compared by position, because a pocket
    key (the path of its protein) can repeat when two complexes share a protein file."""
    name = os.path.basename(shard_dir)
    n_generated = int(metrics.get("n_generated") or 0)
    if len(rows) != n_generated:
        raise SystemExit(f"[MERGE] {name}: per_molecule.csv has {len(rows)} rows and summary.json counts {n_generated} attempts")
    per_pocket = config.get("mols_per_pocket")
    if per_pocket is None:
        return
    n_pockets = int(metrics.get("n_pockets") or 0)
    if n_generated != n_pockets * int(per_pocket):
        raise SystemExit(f"[MERGE] {name}: {n_generated} attempts for {metrics.get('n_pockets')} pockets of {per_pocket} each")
    for index, row in enumerate(rows):
        try:
            attempt = int(row["rep"])
        except (KeyError, TypeError, ValueError):
            raise SystemExit(f"[MERGE] {name}: row {index + 2} of per_molecule.csv has no whole-number rep ({row.get('rep')!r})")
        pocket = row.get("pocket") or None
        want_attempt, want_pocket = index // n_pockets, rows[index % n_pockets].get("pocket") or None
        if attempt != want_attempt or pocket != want_pocket:
            raise SystemExit(f"[MERGE] {name}: row {index + 2} of per_molecule.csv is attempt {attempt} of the pocket {pocket!r}, "
                             f"and the evaluator writes attempt {want_attempt} of the pocket {want_pocket!r} there")


def check_panel_rebuilt(configs, metrics_list, rows_by_shard):
    """The pockets in the shards' molecule tables, dealt back as the evaluator dealt them, must be the panel that every shard
    recorded: the same pockets in the same order. This reads no dataset. A summary from before panel_digest existed has nothing
    to compare. It runs after check_shard_rows, so the first n_pockets rows of a table are attempt 0 of the shard's pockets."""
    digest, panel, declared = (configs[0].get(key) for key in ("panel_digest", "n_panel", "num_shards"))
    if digest is None or panel is None or declared is None:
        return
    dealt_back = [None] * panel
    for config, metrics, rows in zip(configs, metrics_list, rows_by_shard):
        for j, row in enumerate(rows[:int(metrics.get("n_pockets") or 0)]):
            position = config["shard"] + declared * j
            if position >= panel:
                raise SystemExit(f"[MERGE] shard {config['shard']} holds more pockets than the panel of {panel} gives it")
            dealt_back[position] = row.get("pocket") or None
    if rio.fingerprint(dealt_back) != digest:
        raise SystemExit("[MERGE] the pockets in the shards' molecule tables, dealt back in order, are not the panel that the "
                         "shards recorded (panel_digest): a pocket is repeated, missing, moved or replaced")


def merge_shards(base_out):
    """Combine per-shard summary.json files (<base_out>/shard_*/summary.json) into a final summary at
    <base_out>/. No molecules are read or written -- each shard already aggregated its own numbers, so the
    merge only re-weights them: per-valid metrics by n_valid, per-graph metrics by n_generated, reference
    metrics by n_pockets, and the docking metrics by their own denominators (n_docked / high-aff evals).
    (Uniqueness/diversity are n_valid-weighted shard means -- exact for additive metrics, a negligible
    approximation for these two given de-novo generations rarely collide across shards.)"""
    import glob
    shard_dirs = sorted(glob.glob(os.path.join(base_out, "shard_*")), key=_shard_sort_key)
    if not shard_dirs:
        raise SystemExit(f"[MERGE] no shard_* dirs under {base_out}")
    metrics_list, configs, pm_all = [], [], []
    for d in shard_dirs:
        with open(os.path.join(d, "summary.json")) as f:
            j = json.load(f)
        metrics_list.append(j["metrics"]); configs.append(j["config"])

    # The shards must be the pieces of one run before anything of them is read, so that a disagreement is reported as one.
    check_shards_belong_together(shard_dirs, configs, metrics_list)

    rows_by_shard = []
    for d, config, metrics in zip(shard_dirs, configs, metrics_list):
        pmp = os.path.join(d, "per_molecule.csv")
        if not os.path.exists(pmp):
            raise SystemExit(f"[MERGE] {d} has a summary.json and no per_molecule.csv")
        with open(pmp) as f:
            rows = list(csv.DictReader(f))
        check_shard_rows(d, config, metrics, rows)
        rows_by_shard.append(rows)
        pm_all.extend(rows)
    check_panel_rebuilt(configs, metrics_list, rows_by_shard)

    g = lambda m, k: float(m.get(k) or 0)
    n_gen = [g(m, "n_generated") for m in metrics_list]
    n_valid = [ng * g(m, "validity") for ng, m in zip(n_gen, metrics_list)]
    n_pock = [g(m, "n_pockets") for m in metrics_list]
    n_dock = [g(m, "n_docked") for m in metrics_list]
    n_ha = [g(m, "n_high_aff_eval") for m in metrics_list]
    n_ref = [g(m, "n_ref") for m in metrics_list]

    def wavg(key, weights):
        num = den = 0.0
        for m, w in zip(metrics_list, weights):
            v = m.get(key)
            if v is None or w <= 0 or (isinstance(v, float) and np.isnan(v)):
                continue
            num += v * w; den += w
        return (num / den) if den else float("nan")

    merged = {"n_generated": int(sum(n_gen)), "n_pockets": int(sum(n_pock))}
    merged["validity"] = sum(n_valid) / max(sum(n_gen), 1)
    for k in ["QED", "SAScore", "LogP", "Lipinski", "Connectivity", "Novelty",
              "LargestFragment", "NumFragments", "MeanNNDistance", "uniqueness", "diversity_rdkit_perpocket", "diversity_rdkit_pooled"]:
        merged[k] = wavg(k, n_valid)
    for k in ["connectivity_bonds", "conn_frac_bonds", "bonds_per_atom"]:
        merged[k] = wavg(k, n_gen)
    for k in ["ref_QED", "ref_SA", "ref_logP"]:
        merged[k] = wavg(k, n_pock)

    if any(d > 0 for d in n_dock):
        merged["vina_mean"] = wavg("vina_mean", n_dock)
        merged["vina_median"] = wavg("vina_median", n_dock)   # approximate (weighted mean of shard medians)
        bests = [m["vina_best"] for m in metrics_list
                 if m.get("vina_best") is not None and not (isinstance(m.get("vina_best"), float) and np.isnan(m["vina_best"]))]
        merged["vina_best"] = float(min(bests)) if bests else float("nan")
        merged["pct_docked"] = sum(n_dock) / max(sum(n_gen), 1)
        merged["ref_vina_mean"] = wavg("ref_vina_mean", n_ref)
        merged["high_affinity_pct"] = wavg("high_affinity_pct", n_ha)
        merged["vina_delta_vs_ref_mean"] = wavg("vina_delta_vs_ref_mean", n_ha)
        merged["vina_delta_vs_ref_median"] = wavg("vina_delta_vs_ref_median", n_ha)

    # exact recompute of the genuinely-global metrics from the concatenated per-molecule data, and write
    # the merged per_molecule.csv (the SMILES + per-mol values; no 3D structures).
    if pm_all:
        smis = [r["smiles"] for r in pm_all if r.get("smiles")]
        nvt = sum(int(r.get("valid", 0)) for r in pm_all)
        merged["uniqueness"] = len(set(smis)) / max(nvt, 1)
        pocket_mols = [(Chem.MolFromSmiles(r["smiles"]), r.get("pocket")) for r in pm_all if r.get("smiles")]
        merged["diversity_rdkit_perpocket"] = rdkit_diversity_perpocket(pocket_mols)
        merged["diversity_rdkit_pooled"] = rdkit_diversity_pooled(pocket_mols)
        dgs = [float(r["dock_dG"]) for r in pm_all if r.get("dock_dG") not in (None, "", "None")]
        if dgs:
            merged["vina_median"] = float(np.median(dgs))
        fields = list(pm_all[0].keys())
        with open(os.path.join(base_out, "per_molecule.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader(); w.writerows(pm_all)

    cfg = dict(configs[0]); cfg.update({"num_shards": len(shard_dirs), "merged": True, "n_pockets": int(sum(n_pock))})
    cfg.pop("shard", None)                  # the merged run is not one shard
    with open(os.path.join(base_out, "summary.json"), "w") as f:
        json.dump({"config": cfg, "metrics": {k: (None if isinstance(v, float) and np.isnan(v) else v)
                                              for k, v in merged.items()}}, f, indent=2)
    with open(os.path.join(base_out, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["metric", "value"])
        for k, v in merged.items():
            w.writerow([k, v])
    print(f"[MERGE] {len(shard_dirs)} shards -> {base_out}/summary.json  "
          f"({merged['n_generated']} mols over {merged['n_pockets']} pockets)")
    return merged


def _parse_edge_cutoff(spec):
    """'none,5,8' -> (None, 5.0, 8.0). None -> None (builder keeps its historical default).

    Raises on a malformed value rather than falling back: a silent fallback here reintroduces
    exactly the defect this argument exists to prevent.
    """
    if spec is None:
        return None
    parts = [t.strip() for t in str(spec).split(",")]
    if len(parts) != 3:
        raise ValueError(f"--edge_cutoff needs 3 comma-separated values (ligand,protein,cross), got {spec!r}")
    out = []
    for t in parts:
        if t.lower() in ("none", "null", ""):
            out.append(None)
        else:
            out.append(float(t))
    return tuple(out)


def main():
    args = parse_args()
    exp = args.exp or infer_exp_name(args.ckpt)
    base_out = os.path.join(args.out_base, exp)

    if args.merge:                       # merge-only mode: combine shard_* and exit
        os.makedirs(base_out, exist_ok=True)
        merge_shards(base_out)
        return

    out = os.path.join(base_out, f"shard_{args.shard}") if args.num_shards > 1 else base_out
    os.makedirs(out, exist_ok=True)
    dev = torch.device(args.device)
    print(f"[INFO] experiment='{exp}' shard {args.shard}/{args.num_shards}  ->  {out}", flush=True)
    if args.resample_seed is not None:
        print(f"[INFO] --resample_seed {args.resample_seed}: torch is seeded from a hash of it and of the position of the batch "
              f"before every sampling batch ({RESAMPLE_DERIVATION})", flush=True)

    # --- data ---
    dm = get_datamodule(args.dataset, batch_size=args.batch_size, data_dir=args.data_dir, num_workers=args.num_workers)
    # PDBBind's datamodule loads train+val+test under "fit"; CrossDocked's loads only train+val under
    # "fit" and needs a separate "test" stage. Handle both robustly.
    dm.setup("fit")
    if getattr(dm, f"{args.split}_dataset", None) is None:
        try:
            dm.setup("test")
        except ValueError:
            pass

    print(f"[INFO] train SMILES for novelty ...", flush=True)
    train_items = dm.train_dataset
    if args.max_train_smiles is not None:
        train_items = [train_items[i] for i in range(min(args.max_train_smiles, len(train_items)))]
    train_smiles = [Chem.MolToSmiles(it["ligand"].ref) for it in train_items]
    print(f"[INFO] novelty reference = {len(train_smiles)} train SMILES", flush=True)

    # --- model (bond head auto-loaded by the patched builder) ---
    edge_cutoff = _parse_edge_cutoff(args.edge_cutoff)
    model = build_consistency_student_from_checkpoint(
        args.ckpt, T=args.horizon, edge_cutoff=edge_cutoff).to(dev).eval()
    has_bonds = bool(getattr(model.consistency_model.estimator, "predict_bonds", False))
    print(f"[INFO] model loaded; predict_bonds={has_bonds}", flush=True)

    sampler = ConsistencySamplingAndEditing_DiffHopp(
        sigma_min=args.sigma_min, sigma_max=args.sigma_max, rho=args.rho,
        sigma_data=args.sigma_data, final_timesteps=args.horizon,
    )
    # decreasing-sigma schedule, exactly as pretrain analyse_samples (reversed karras); list -> indexable
    sigmas = list(reversed(karras_schedule(args.eval_sampling_steps, args.sigma_min, args.sigma_max, args.rho, dev)))

    metrics = build_metrics(train_smiles)
    all_mols, all_smiles, per_mol_rows = [], [], []
    ref_mols, conn_b_weighted, frac_b_weighted, bpa_weighted, n_graphs_total = [], 0.0, 0.0, 0.0, 0
    records = []        # (mol_or_None, test_set_item) per generated molecule -- for per-pocket docking
    ref_items = {}      # pocket_key -> (reference_mol, item) -- crystal ligand per pocket

    # drive generation directly from the dataset items (in order) so each generated molecule keeps a
    # handle on its source pocket (needed for docking against the correct receptor).
    eval_ds = getattr(dm, f"{args.split}_dataset")
    n_all = len(eval_ds) if args.limit_pockets is None else min(args.limit_pockets, len(eval_ds))
    shard_idx = list(range(n_all))[args.shard::args.num_shards]   # round-robin shard of pockets
    pocket_items = [eval_ds[i] for i in shard_idx]
    n_pockets = len(pocket_items)
    print(f"[INFO] shard {args.shard}/{args.num_shards}: {n_pockets}/{n_all} {args.split} pockets "
          f"x {args.mols_per_pocket} mols = {n_pockets * args.mols_per_pocket} generations", flush=True)

    # Each finished batch is kept on disk (pickled molecules + the bond-connectivity terms), so a power cut loses at
    # most one batch and rerunning the same command regenerates only the batches that are missing. By default sampling has
    # no seed of its own (building the network resets the generator, see README.md), so the saved batches ARE the sample,
    # and a batch that is missing after a restart is drawn from the start of the stream and not from where an uninterrupted
    # run would have been. With --resample_seed every batch is seeded from its own position, so a missing batch is redrawn
    # with the noise it would have had. The fingerprint pins everything that defines a batch.
    ckpt_md5 = hashlib.md5(Path(args.ckpt).read_bytes()).hexdigest()
    panel_digest = rio.fingerprint([_pocket_key(eval_ds[i]) or None for i in range(n_all)])   # which pockets, in which order, before sharding; an empty path counts as none, as in the table
    gen_cache = rio.ChunkCache(os.path.join(out, "gen_cache"), rio.fingerprint({
        "ckpt_md5": ckpt_md5,
        "dataset": args.dataset, "split": args.split, "shard": args.shard, "num_shards": args.num_shards,
        "mols_per_pocket": args.mols_per_pocket, "limit_pockets": args.limit_pockets, "batch_size": args.batch_size,
        "eval_sampling_steps": args.eval_sampling_steps, "horizon": args.horizon, "edge_cutoff": args.edge_cutoff,
        "sigma_min": args.sigma_min, "sigma_max": args.sigma_max, "rho": args.rho, "sigma_data": args.sigma_data,
        "has_bonds": has_bonds, "n_pockets": n_pockets,
        **resample_cache_inputs(args.resample_seed, panel_digest),
    }))

    for rep in range(args.mols_per_pocket):
        for start in range(0, n_pockets, args.batch_size):
            items = pocket_items[start:start + args.batch_size]
            unit_name = f"rep{rep:04d}_start{start:06d}"
            unit = gen_cache.get(unit_name)
            if unit is None:
                batch = Batch.from_data_list(items).to(dev)
                # defensive float cast (the sampler re-inits the ligand from noise; protein cast inside)
                batch["ligand"].x = batch["ligand"].x.float()
                batch["ligand"].pos = batch["ligand"].pos.float()
                seed_sampling_unit(args, rep, start)     # after the network and the batch exist, just before the noise is drawn
                with torch.no_grad():
                    samp = sampler(model, batch, sigmas, return_bonds=has_bonds)
                sample_results, bond_out = samp if has_bonds else (samp, None)
                final = sample_results[-1]
                mols = model.molecule_builder(final)             # 1 per graph, in items order
                bond_terms = None
                if bond_out is not None and bond_out[0] is not None:
                    bmask = model.consistency_model.get_mask(batch)
                    cb, fb, bpa = connectivity_from_bonds(bond_out, batch["ligand"].batch[bmask])
                    bond_terms = (cb, fb, bpa, batch.num_graphs)
                unit = {"mols": mols, "bond_terms": bond_terms}
                gen_cache.put(unit_name, unit)
            mols = unit["mols"]
            if len(mols) != len(items):
                raise rio.ResumeMismatch(f"{unit_name}: cached batch holds {len(mols)} molecules for {len(items)} pockets")

            for mk, mm in metrics.items():
                mm.update(mols)
            all_mols.extend(mols)

            if unit["bond_terms"] is not None:
                cb, fb, bpa, ng = unit["bond_terms"]
                conn_b_weighted += cb * ng; frac_b_weighted += fb * ng; bpa_weighted += bpa * ng
                n_graphs_total += ng

            for gi, m in enumerate(mols):
                smi = Chem.MolToSmiles(m) if m is not None else None
                if smi:
                    all_smiles.append(smi)
                per_mol_rows.append({"rep": rep, "pocket": _pocket_key(items[gi]),
                                     "smiles": smi, "valid": int(m is not None)})
                if args.dock:
                    records.append((m, items[gi]))

            if rep == 0:
                for it in items:
                    ref_mols.append(it["ligand"].ref)
                    if args.dock:
                        pk = _pocket_key(it)
                        if pk is not None and pk not in ref_items:
                            ref_items[pk] = (it["ligand"].ref, it)
        print(f"[INFO] generated pass {rep + 1}/{args.mols_per_pocket} "
              f"(cum {len(per_mol_rows)} mols)", flush=True)

    # --- aggregate ---
    n_total = len(per_mol_rows)
    n_valid = sum(r["valid"] for r in per_mol_rows)
    uniq = len(set(all_smiles))
    summary = {
        "n_generated": n_total,
        "n_pockets": n_pockets,
        "validity": n_valid / max(n_total, 1),
        "uniqueness": uniq / max(n_valid, 1),
        "diversity_rdkit_perpocket": rdkit_diversity_perpocket(
            [(Chem.MolFromSmiles(r["smiles"]), r["pocket"]) for r in per_mol_rows if r["smiles"]]),
        "diversity_rdkit_pooled": rdkit_diversity_pooled(
            [(Chem.MolFromSmiles(r["smiles"]), r["pocket"]) for r in per_mol_rows if r["smiles"]]),
    }
    for k, m in metrics.items():
        try:
            summary[k] = float(m.compute())
        except Exception:
            summary[k] = float("nan")
    if n_graphs_total:
        summary["connectivity_bonds"] = conn_b_weighted / n_graphs_total
        summary["conn_frac_bonds"] = frac_b_weighted / n_graphs_total
        summary["bonds_per_atom"] = bpa_weighted / n_graphs_total
    summary.update(ref_property_baseline(ref_mols))

    # --- per-pocket docking (optional; AutoDock-GPU) ---
    if args.dock:
        print(f"[INFO] docking {len(records)} generated + {len(ref_items)} reference molecules "
              f"({args.dock_engine}, nrun/exhaust={args.dock_nrun}/{args.dock_exhaustiveness}) ...", flush=True)
        _dock_fn = run_docking_vina if args.dock_engine == "vina" else run_docking
        gen_scores, dock_summary = _dock_fn(records, ref_items, out, args)
        for row, s in zip(per_mol_rows, gen_scores):
            row["dock_dG"] = s
        summary.update(dock_summary)

    # --- write outputs ---
    config_meta = {
        "exp": exp,
        "ckpt": args.ckpt,
        "dataset": args.dataset,
        "split": args.split,
        "mols_per_pocket": args.mols_per_pocket,
        "limit_pockets": args.limit_pockets,
        "eval_sampling_steps": args.eval_sampling_steps,
        "horizon_T": args.horizon,
        "predict_bonds": has_bonds,
        "ckpt_md5": ckpt_md5,
        "batch_size": args.batch_size,
        "edge_cutoff": args.edge_cutoff,
        "sigma_min": args.sigma_min, "sigma_max": args.sigma_max, "rho": args.rho, "sigma_data": args.sigma_data,
        "shard": args.shard,
        "num_shards": args.num_shards,
        "n_panel": n_all,
        "panel_digest": panel_digest,
        "resample_seed": args.resample_seed,
        "resample_derivation": RESAMPLE_DERIVATION if args.resample_seed is not None else None,
        "n_train_smiles_for_novelty": len(train_smiles),
        "dock": args.dock,
        "dock_engine": args.dock_engine if args.dock else None,
        "dock_nrun": args.dock_nrun if args.dock else None,
        "dock_exhaustiveness": args.dock_exhaustiveness if args.dock else None,
        "dock_size": args.dock_size if args.dock else None,
        "device": str(dev),
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    # Atomic, and summary.json LAST: a launcher treats its presence as "this shard is finished", so it must never be
    # newer than the files beside it. A cut mid-way leaves the old state; a rerun redoes only these cheap writes.
    pm_fields = ["rep", "pocket", "smiles", "valid"] + (["dock_dG"] if args.dock else [])
    if args.save_sdf:
        with rio.atomic_path(os.path.join(out, "generated.sdf")) as tmp:
            sw = Chem.SDWriter(str(tmp))
            for m in all_mols:
                if m is not None:
                    sw.write(m)
            sw.close()
    with rio.atomic_path(os.path.join(out, "per_molecule.csv")) as tmp:
        with open(tmp, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=pm_fields, extrasaction="ignore")
            w.writeheader(); w.writerows(per_mol_rows)
    with rio.atomic_path(os.path.join(out, "summary.csv")) as tmp:
        with open(tmp, "w", newline="") as f:
            w = csv.writer(f); w.writerow(["metric", "value"])
            for k, v in summary.items():
                w.writerow([k, v])
    # summary.json: overall metrics + run config in one machine-readable file
    rio.atomic_write_text(os.path.join(out, "summary.json"), json.dumps(
        {"config": config_meta, "metrics": {k: (None if isinstance(v, float) and np.isnan(v) else v)
                                            for k, v in summary.items()}}, indent=2))

    # --- print TurboHopp-style table ---
    print("\n" + "=" * 60)
    print(f"  TEST-SET EVAL  ({args.dataset}, split={args.split})")
    print(f"  pockets x {args.mols_per_pocket} mols  ->  {n_total} generated")
    print("=" * 60)
    order = ["validity", "Connectivity", "connectivity_bonds", "conn_frac_bonds", "bonds_per_atom",
             "uniqueness", "Novelty", "diversity_rdkit_perpocket", "diversity_rdkit_pooled", "QED", "SAScore", "LogP", "Lipinski",
             "LargestFragment", "NumFragments", "MeanNNDistance",
             "vina_mean", "vina_median", "vina_best", "pct_docked", "high_affinity_pct",
             "vina_delta_vs_ref_mean", "vina_delta_vs_ref_median", "ref_vina_mean",
             "ref_QED", "ref_SA", "ref_logP"]
    for k in order:
        if k in summary:
            print(f"  {k:22s} {summary[k]:.4f}")
    print("=" * 60)
    print(f"[INFO] wrote {out}/summary.json + summary.csv + per_molecule.csv"
          + (" + generated.sdf" if args.save_sdf else ""))


if __name__ == "__main__":
    main()
