"""De-novo reinforcement learning for pocket-conditioned consistency models (EGFR 5CAV).

Samples ligand heavy-atom counts N directly from the in-domain actives' size distribution
(size_pool.py) on a fixed pocket and optimizes the policy with:
  * gated pIC50 reward and applicability-domain pull (reward.py),
  * optional KL anchoring to the starting policy (kl_coef),
  * per-size advantage normalization (PerIDStatTracker keyed by N) or AD-gated advantage.

Run:
  PYTHONPATH=<repo> python pipelines/reinforcement_learning/rl_denovo_train.py --config <yaml> --experiment_id 1
"""
import os
import sys
import time
import argparse
import yaml
import numpy as np
import torch
from types import SimpleNamespace
from torch_geometric.data import Batch
from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _REPO)
sys.path.insert(0, os.path.join(_REPO, "pipelines", "consistency"))

from pretrain_consistency import karras_schedule
import diffusion_hopping.model.util as util
from utils.rl_training_utils import (sample_from_cm, PerIDStatTracker, log_normal_reduce, model_forward_wrapper_difsigma,
                                     gate_aware_advantages, gate_signal_report, shift_mols_to_frame,
                                     policy_protein_features, c_alpha_only_for_protein_features,
                                     micro_batches)
from train_rlcm import build_consistency_student_from_checkpoint
from pipelines.reinforcement_learning.reward import RewardFunction, REWARD_CKPT
from pipelines.reinforcement_learning.applicability_domain import ApplicabilityDomain
from pipelines.reinforcement_learning.size_pool import SizePool, DEFAULT_SIZE_CSV
from pipelines.reinforcement_learning.arm_pool import require_pocket_inputs

WS = _REPO
DEFAULT_SEED_CKPT = f"{WS}/weights/finetune_egfr5cav/bondhopp_finetune_egfr5cav.pt"

# CLI > config YAML > these fallbacks. arms_dir is the size-donor source (largest arm = pocket donor).
# protein_pdb / arms_dir have no default and must be provided explicitly (require_pocket_inputs).
DEFAULTS = {
    "ckpt": DEFAULT_SEED_CKPT, "protein_pdb": None, "arms_dir": None,
    "size_csv": DEFAULT_SIZE_CSV, "n_min": 18, "n_max": 50,
    "reward_ckpt": REWARD_CKPT, "ad_cache": None, "out_root": f"{WS}/results/rl_consistency_model",
    "rounds": 2000, "batch": 8, "horizon": 10, "lr": 5e-5, "clip_range": 1e-4, "max_grad_norm": 10.0,
    "save_every": 100, "device": "cuda:0", "seed": 0,
    # update_batch: molecules per backward pass. None = full batch. Set to micro-batch updates on limited VRAM.
    "update_batch": None,
    # Reward parameters (reward.py).
    "beta": 1.0, "gamma": 2.0, "delta": 0.2, "pull_gate_s": 0.25,
    "pull_potency_quantile": 0.75,
    "pot_gate_w": 0.5,
    "conn_min": 0.9,
    "kl_coef": 0.0, "kl_ref_ckpt": None,   # KL-to-seed regularization; 0 = off
    # Strided KL evaluation across sampling steps (kl_stride=1 computes exact full-T KL).
    "kl_stride": 1, "kl_verify_rounds": 0,
    # Optional reward/advantage controls.
    # clash_frame="crystal": restore pre-centring ligand centroid before clash scoring (legacy keeps centred frame).
    # logp_max: saturating logP gate in the guard (None = off). advantage="gate": z-score potency inside the
    # applicability-domain gate only, with fixed penalties (adv_ood / adv_invalid) outside it.
    "clash_frame": "legacy", "logp_max": None, "logp_span": 2.0,
    "advantage": "size_std", "adv_ood": 1.0, "adv_invalid": 2.0,
    # bond_bad_max: optional hard bond-length gate (reward.py), None = off.
    # advantage_switch_round: with advantage="gate", rounds before this use size_std and gate starts at this round (None = gate from round 0).
    "bond_bad_max": None, "advantage_switch_round": None,
}


def parse_args():
    p = argparse.ArgumentParser(description="DE-NOVO RLCM on a locked EGFR pocket (size sampler, no bandit).")
    p.add_argument("--config", default=None, help="YAML config; CLI overrides it")
    p.add_argument("--experiment_id", type=int, default=None, help="run id -> <out_root>/exp_<id>_rlcm/")
    for name in ["ckpt", "protein_pdb", "arms_dir", "size_csv", "reward_ckpt", "ad_cache",
                 "out_root", "device", "kl_ref_ckpt",
                 "clash_frame", "advantage"]:
        p.add_argument(f"--{name}", default=None)
    for name in ["rounds", "batch", "horizon", "save_every", "n_min", "n_max", "seed",
                 "kl_stride", "kl_verify_rounds", "update_batch", "advantage_switch_round"]:
        p.add_argument(f"--{name}", type=int, default=None)
    for name in ["lr", "clip_range", "max_grad_norm", "beta", "gamma", "delta",
                 "pull_gate_s", "pull_potency_quantile", "pot_gate_w", "kl_coef", "conn_min",
                 "logp_max", "logp_span", "adv_ood", "adv_invalid", "bond_bad_max"]:
        p.add_argument(f"--{name}", type=float, default=None)
    p.add_argument("--no_clash", action="store_true", default=None, help="drop the clash term (default ON)")
    p.add_argument("--noise_to_next", action="store_true", default=None, help="sampler fix: re-noise to NEXT sigma")
    p.add_argument("--no_resume", action="store_true", help="force a FRESH run (ignore any latest.ckpt in the exp dir)")
    p.add_argument("--log", default=None)
    p.add_argument("--ckpt_dir", default=None)
    args = p.parse_args()

    cfg = yaml.safe_load(open(args.config)) if args.config else {}
    for k, d in DEFAULTS.items():
        if getattr(args, k) is None:
            setattr(args, k, cfg.get(k, d))
    args.with_clash = False if args.no_clash else bool(cfg.get("with_clash", True))
    args.noise_to_next = True if args.noise_to_next else bool(cfg.get("noise_to_next", False))
    try:
        require_pocket_inputs(args.protein_pdb, args.arms_dir, "rl_denovo_train")
    except ValueError as exc:
        p.error(str(exc))
    if args.clash_frame not in ("legacy", "crystal"):
        p.error(f"--clash_frame must be legacy or crystal, got {args.clash_frame!r}")
    if args.advantage not in ("size_std", "gate"):
        p.error(f"--advantage must be size_std or gate, got {args.advantage!r}")
    if args.advantage_switch_round is not None and args.advantage != "gate":
        p.error("--advantage_switch_round only makes sense with --advantage gate")
    if args.bond_bad_max is not None and not 0.0 <= args.bond_bad_max < 1.0:
        p.error(f"--bond_bad_max is a share of bonds in [0, 1), got {args.bond_bad_max}")

    if args.experiment_id is not None:
        base = os.path.join(args.out_root, f"exp_{args.experiment_id}_rlcm")
        os.makedirs(base, exist_ok=True)
        args.log = os.path.join(base, "progress.csv")
        args.ckpt_dir = os.path.join(base, "checkpoints")
    else:
        args.log = args.log or f"{WS}/results/rl_denovo_progress.csv"
    return args


def save_policy(model, optimizer, path, rnd, ema, best_reward):
    """Save the RL policy ({'model': ...} = the format build_consistency_student_from_checkpoint reloads).
    Pass optimizer (Adam state) only for the rolling latest.ckpt -> a clean RESUME after a timeout; round_N
    / best snapshots pass optimizer=None (model-only, for generation)."""
    blob = {"model": model.state_dict(), "round": int(rnd),
            "ema": float(ema), "best_reward": float(best_reward), "mean_reward": float(ema)}
    if optimizer is not None:
        blob["optimizer"] = optimizer.state_dict()
    torch.save(blob, path)


# R = pot(β·w·pIC50) + pull(γ·gate(s)) + guard(QED+(10-SA)/9+conn) - clash_pen. Means over VALID mols only.
COMPONENT_KEYS = ["pot", "pull", "guard", "clash_pen", "pic50", "qed", "sa", "conn", "ad_w", "ad_spot",
                  "logp", "clash",   # logp and raw clash pair count
                  "bond_ratio", "bond_bad", "bond_close",   # ligand's own geometry (reward.bond_stats), means over valid molecules
                  "bond_rej"]        # share of ALL scored molecules floored by the bond gate (0 when the gate is off)

def component_means(scored):
    valid = [r for r in scored if r.get("valid")]
    vf = len(valid) / max(len(scored), 1)
    means = {k: (float(np.mean([r[k] for r in valid])) if valid else 0.0) for k in COMPONENT_KEYS if k != "bond_rej"}
    means["bond_rej"] = float(np.mean([bool(r.get("bond_rejected")) for r in scored])) if scored else 0.0
    return vf, means


def score_batch(rf, mols, offsets, clash_frame, with_clash):
    """Score a sampled batch. `offsets[i]` is the centroid centered_complex subtracted from graph i."""
    if clash_frame == "crystal":
        mols = shift_mols_to_frame(mols, offsets)
    return rf(mols, with_clash=with_clash)


def advantage_mode(args, rnd):
    """The advantage in force at round `rnd`: `gate` from advantage_switch_round on (from round 0 when it is None), size_std before."""
    if args.advantage == "gate" and args.advantage_switch_round is not None and rnd < args.advantage_switch_round:
        return "size_std"
    return args.advantage


def round_advantages(args, tracker, size_ids, rewards, scored, rnd=0):
    """This round's advantage vector. size_std = per-size z-score over the whole batch; gate = z-score
    inside the applicability-domain gate only, fixed penalties outside it (see gate_aware_advantages)."""
    if advantage_mode(args, rnd) == "gate":
        valid = np.array([bool(r.get("valid")) for r in scored])
        in_gate = np.array([bool(r.get("valid")) and r.get("ad_w", 0.0) >= args.pot_gate_w for r in scored])
        # The in-gate channel is the ONLY one carrying potency (out-of-domain molecules all get the same
        # constant), so print what it holds: n_gate=0, or no size reaching min_count, means this round
        # taught the policy nothing about potency. Visible in round 0 instead of after a day of GPU.
        n, n_valid, n_gate, n_sizes_ok = gate_signal_report(size_ids, valid, in_gate, tracker.min_count)
        print(f"[GATE] valid={n_valid}/{n} in_gate={n_gate} sizes_at_min_count={n_sizes_ok}", flush=True)
        adv = gate_aware_advantages(tracker, size_ids, torch.tensor(rewards), valid, in_gate,
                                    adv_ood=args.adv_ood, adv_invalid=args.adv_invalid)
    else:
        adv = tracker.update(size_ids, torch.tensor(rewards))
    return np.nan_to_num(np.asarray(adv, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def main():
    args = parse_args()
    dev = torch.device(args.device)
    torch.manual_seed(args.seed)
    cfg = SimpleNamespace(sigma_min=0.002, sigma_max=80.0, rho=7.0, sigma_data=0.5)
    with_clash = args.with_clash

    # --- resume anchor: a rolling latest.ckpt in the exp dir lets a timed-out 48h job pick up where it left ---
    ckpt_dir = args.ckpt_dir or os.path.join(os.path.dirname(os.path.abspath(args.log)), "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    latest_path = os.path.join(ckpt_dir, "latest.ckpt")
    resume = (not args.no_resume) and os.path.isfile(latest_path)

    # --- policy: RESUME from latest.ckpt if present, else warm-start from the EGFR-finetuned seed ---
    model = build_consistency_student_from_checkpoint(latest_path if resume else args.ckpt, T=args.horizon).to(dev)
    optimizer = torch.optim.Adam(model.consistency_model.estimator.parameters(), lr=args.lr)
    sigmas = list(reversed(karras_schedule(args.horizon, cfg.sigma_min, cfg.sigma_max, cfg.rho, dev)))
    start_round, start_ema, best_reward = 0, None, -1e9
    if resume:
        st = torch.load(latest_path, map_location=dev)
        if st.get("optimizer"):
            optimizer.load_state_dict(st["optimizer"])     # restore Adam moments -> seamless continuation
        start_round = int(st.get("round", -1)) + 1
        start_ema = st.get("ema", st.get("mean_reward"))
        best_reward = float(st.get("best_reward", -1e9))
        print(f"[RESUME] {latest_path}: continue at round {start_round} (ema={start_ema}, best={best_reward:+.3f})")

    # --- KL-to-seed reference policy (anti-collapse / diversity); off when kl_coef=0 ---
    # ALWAYS the original seed (args.ckpt / kl_ref_ckpt), NEVER the resumed policy -> the diverse anchor is fixed.
    ref_model = None
    if args.kl_coef and args.kl_coef > 0:
        ref_model = build_consistency_student_from_checkpoint(args.kl_ref_ckpt or args.ckpt, T=args.horizon).to(dev)
        ref_model.eval()
        for prm in ref_model.parameters():
            prm.requires_grad_(False)

    # --- reward ---
    ad = ApplicabilityDomain(cache=args.ad_cache, pull_potency_quantile=args.pull_potency_quantile) \
        if args.ad_cache else None
    rf = RewardFunction(args.protein_pdb, reward_ckpt=args.reward_ckpt, ad=ad,
                        beta=args.beta, gamma=args.gamma, delta=args.delta,
                        pull_gate_s=args.pull_gate_s, pot_gate_w=args.pot_gate_w,
                        conn_min=args.conn_min, logp_max=args.logp_max, logp_span=args.logp_span,
                        bond_bad_max=args.bond_bad_max, device=dev)

    # --- size sampler (replaces arm pool + bandit) ---
    # Match pocket featurisation to the policy encoder (20-dim C-alpha vs 10-dim all-atom).
    pf = policy_protein_features(model)
    c_alpha_only = c_alpha_only_for_protein_features(pf)
    print(f"[POCKET] policy protein_features={pf} -> c_alpha_only={c_alpha_only}")
    sp = SizePool(protein_pdb=args.protein_pdb, ligands_dir=args.arms_dir, size_csv=args.size_csv,
                  n_min=args.n_min, n_max=args.n_max, seed=args.seed, c_alpha_only=c_alpha_only)
    # --- per-SIZE advantage normalization (context = ligand size N) ---
    tracker = PerIDStatTracker(buffer_size=32, min_count=4)

    snap_path = os.path.join(os.path.dirname(os.path.abspath(args.log)), "config_snapshot.yaml")
    with open(snap_path, "w") as f:
        yaml.safe_dump({k: v for k, v in sorted(vars(args).items())}, f, sort_keys=False, default_flow_style=False)

    logf = open(args.log, "a" if resume else "w")   # APPEND on resume (don't truncate the prior progress.csv)
    if not resume:
        logf.write("round,secs,mean_reward,min_reward,max_reward,adv_abs,loss,n_sizes,mean_size,"
                   "valid_frac," + ",".join(COMPONENT_KEYS) + "\n")
        logf.flush()
    # P3 verify log: full-T vs strided-KL error per round (only written during the first kl_verify_rounds rounds).
    kverf_path = os.path.join(os.path.dirname(os.path.abspath(args.log)), "kl_verify.csv")
    kverf = open(kverf_path, "a" if resume else "w")
    if not resume:
        kverf.write("round,kl_stride,kl_full_sum,strided_est,rel_err\n"); kverf.flush()
    print(f"DE-NOVO RLCM: ckpt={os.path.basename(args.ckpt)}, {sp}, batch={args.batch}, "
          f"update_batch={args.update_batch}, horizon={args.horizon}, "
          f"lr={args.lr}, clip_range={args.clip_range}, clash={with_clash}, "
          f"pull_gate_s={args.pull_gate_s}, pot_gate_w={args.pot_gate_w}, beta={args.beta}, conn_min={args.conn_min}, "
          f"kl_coef={args.kl_coef}, kl_stride={args.kl_stride}, kl_verify_rounds={args.kl_verify_rounds}, "
          f"noise_to_next={args.noise_to_next}, clash_frame={args.clash_frame}, logp_max={args.logp_max}, "
          f"advantage={args.advantage} advantage_switch_round={args.advantage_switch_round} bond_bad_max={args.bond_bad_max}")
    print(f"config snapshot -> {snap_path}")

    ema, spr = start_ema, None   # restored EMA on resume; s/round EMA reinits (loop-local timing)
    for rnd in range(start_round, args.rounds):
        t_round = time.perf_counter()
        if args.advantage_switch_round is not None and rnd == args.advantage_switch_round:
            # the buffers hold whole-batch rewards from the size_std rounds; the gate advantage z-scores in-gate rewards only
            tracker = PerIDStatTracker(buffer_size=32, min_count=4)
            print(f"[ADVANTAGE] round {rnd}: switching size_std -> gate, tracker reset", flush=True)
        # sample sizes ~ actives; build a de-novo batch at those sizes
        sizes = sp.sample_sizes(args.batch)
        batch = sp.batch(sizes, dev)
        mask = model.consistency_model.get_mask(batch)
        # the centroid centered_complex is about to subtract (via tolist(): see PerIDStatTracker on .numpy())
        offsets = util.scatter_mean(batch["ligand"].pos[mask], batch["ligand"].batch[mask], dim=0,
                                    dim_size=batch.num_graphs).cpu().tolist()
        batch = model.consistency_model.centered_complex(batch, mask)
        batch = model.consistency_model.normalize(batch)

        # rollout (no grad) + reward
        sample = sample_from_cm(model, batch, sigmas, mask, dev, cfg, noise_to_next=args.noise_to_next)
        scored = score_batch(rf, sample["generated_mols"], offsets, args.clash_frame, with_clash)
        rewards = np.array([r["reward"] for r in scored], dtype=np.float32)
        valid_frac, comp = component_means(scored)

        # advantage normalized PER SIZE (context = N). Guard: an all-invalid round (all rewards == floor)
        # gives std=0 -> nan advantage -> nan gradient -> corrupts weights. nan_to_num it to 0 (no PG signal
        # this round; the KL term, if on, still anchors to the seed). skip_pg tracks fully-dead rounds.
        size_ids = torch.tensor(sizes, dtype=torch.long)
        adv_np = round_advantages(args, tracker, size_ids, rewards, scored, rnd)
        adv = torch.tensor(adv_np, dtype=torch.float32, device=dev)
        skip_pg = bool(np.all(adv_np == 0.0))   # no learning signal (e.g. all-invalid round)

        # PPO clipped policy-gradient over the consistency MDP timesteps (+ optional KL-to-seed)
        states, next_states, sig_TT = sample["states"], sample["next_states"], sample["sigmas"]
        noise_TT = sample["noise_stds"]
        n_mols, T = sample["log_probs"].shape
        model.train(); optimizer.zero_grad(); losses = []; kl_running = 0.0; n_kl_eval = 0
        # P3: strided-KL bookkeeping. `kl_offset` rotates with the round so consecutive rounds cover all phases
        # of the stride -> the gradient is unbiased across rounds. During verify rounds we also tally the FULL
        # (all-T) KL sum and the strided sum to report the per-round approximation error.
        kl_offset = rnd % args.kl_stride if args.kl_stride > 1 else 0
        kl_verify = (ref_model is not None) and (rnd < args.kl_verify_rounds)
        kl_full_sum = 0.0; kl_strided_sum = 0.0
        # dead round (no PG signal) AND no KL -> nothing to optimize; skip to avoid a stale-momentum Adam step
        if skip_pg and ref_model is None:
            losses = [0.0]
            T_iter = 0
        else:
            T_iter = T
        # The ROLLOUT above fits at batch sizes the UPDATE does not: it runs under no_grad, while this
        # loop retains the backward graph for every GVP layer. On the all-atom pocket that caps the
        # update near 16 molecules (measured, job 50290935) where the rollout is fine at 64+. Chunking
        # here keeps the rewards and per-size advantages computed over the WHOLE batch -- `adv` is
        # already fixed -- and only splits the backward. `w` is the chunk's share of the batch, so the
        # accumulated gradient equals the un-chunked one (tests/test_rl_micro_batch.py).
        loss_per_step = [0.0] * T                 # weighted across chunks -> same meaning as before
        for ci, (chunk, w) in enumerate(micro_batches(n_mols, args.update_batch)):
            adv_c = adv[chunk]
            for j in range(T_iter):
                state = Batch.from_data_list([states[i][j].to(dev) for i in chunk])
                nxt = Batch.from_data_list([next_states[i][j].to(dev) for i in chunk])
                sig = sig_TT[chunk, j]; nstd = noise_TT[chunk, j]; m2 = model.consistency_model.get_mask(state)
                x = state.clone()
                x["ligand"].x[m2], x["ligand"].pos[m2] = model_forward_wrapper_difsigma(
                    model, state, m2, sig.unsqueeze(-1), cfg.sigma_data, cfg.sigma_min)
                x["ligand"].pos[m2] = util.centered_batch(x["ligand"].pos[m2], x["ligand"].batch[m2], dim_size=x.num_graphs)
                kl_step = None
                # P3: only fire the (expensive) ref forward on strided steps — OR on every step during verify rounds.
                on_stride = (ref_model is not None) and ((j % args.kl_stride) == kl_offset)
                if ref_model is not None and (on_stride or kl_verify):
                    with torch.no_grad():
                        xr_x, xr_pos = model_forward_wrapper_difsigma(
                            ref_model, state, m2, sig.unsqueeze(-1), cfg.sigma_data, cfg.sigma_min)
                        xr_pos = util.centered_batch(xr_pos, state["ligand"].batch[m2], dim_size=state.num_graphs)
                    sq = ((x["ligand"].x[m2] - xr_x) ** 2).mean() + ((x["ligand"].pos[m2] - xr_pos) ** 2).mean()
                    if kl_verify:                   # tally ground-truth (all T) vs the subsample we'd actually use
                        kl_full_sum += float(sq.detach()) * w     # w-weighted: one full-batch value per timestep
                        if on_stride:
                            kl_strided_sum += float(sq.detach()) * w
                    if on_stride:
                        kl_step = sq                # only strided steps enter the gradient (scaled by kl_stride)
                lps = []
                for i, ns in enumerate(nstd):
                    msk = nxt["ligand"].batch == i
                    lp = log_normal_reduce(nxt["ligand"].x[msk], means=x["ligand"].x[msk], log_scales=torch.log(ns)) \
                       + log_normal_reduce(nxt["ligand"].pos[msk], means=x["ligand"].pos[msk], log_scales=torch.log(ns))
                    lps.append(lp)
                log_prob = torch.stack(lps)
                ratio = torch.exp(log_prob - log_prob.detach())
                pg = torch.mean(torch.maximum(-adv_c * ratio, -adv_c * torch.clamp(ratio, 1 - args.clip_range, 1 + args.clip_range)))
                loss = (pg * w) / T
                if kl_step is not None:
                    # scale the strided term by kl_stride so its expectation matches the full Sum_t (1/T)*kl
                    loss = loss + (args.kl_coef * args.kl_stride * kl_step * w) / T
                    kl_running += float(kl_step.detach()) * w
                    if ci == 0:                     # count TIMESTEPS, not chunk-steps, so kl_mean is per step
                        n_kl_eval += 1
                loss.backward()
                loss_per_step[j] += pg.item() * w
        if T_iter > 0:
            losses = loss_per_step[:T_iter]
            torch.nn.utils.clip_grad_norm_(model.consistency_model.parameters(), args.max_grad_norm)
            optimizer.step()
        kl_mean = kl_running / max(n_kl_eval, 1)   # mean per-evaluated-step KL (comparable across strides)
        # P3 verify: write the in-situ approximation error (strided estimate of the full-T KL sum) for this round.
        if kl_verify and kl_full_sum > 0.0:
            strided_est = args.kl_stride * kl_strided_sum   # unbiased estimate of the all-T sum
            rel_err = abs(strided_est - kl_full_sum) / kl_full_sum
            kverf.write(f"{rnd},{args.kl_stride},{kl_full_sum:.6f},{strided_est:.6f},{rel_err:.6f}\n"); kverf.flush()
            print(f"           [kl-verify] stride={args.kl_stride} full_sum={kl_full_sum:.4f} "
                  f"strided_est={strided_est:.4f} rel_err={rel_err:+.2%}")

        mr, mn, mx = rewards.mean(), rewards.min(), rewards.max()
        av, ls = np.abs(adv_np).mean(), float(np.mean(losses))   # adv_np == adv.cpu().numpy(), without the .numpy() bridge
        n_sizes, mean_size = len(set(sizes)), float(np.mean(sizes))
        ema = mr if ema is None else 0.95 * ema + 0.05 * mr
        dt = time.perf_counter() - t_round
        spr = dt if spr is None else 0.9 * spr + 0.1 * dt
        eta_h = spr * (args.rounds - 1 - rnd) / 3600.0
        kl_str = f" kl={kl_mean:.3f}" if ref_model is not None else ""
        print(f"round {rnd:3d}: reward={mr:+.3f} (min {mn:+.2f} max {mx:+.2f}) ema={ema:+.3f} adv|={av:.2f} "
              f"loss={ls:+.2e}{kl_str} | sizes{n_sizes} meanN={mean_size:.0f} | {dt:.1f}s (eta {eta_h:.1f}h)")
        print(f"           reward  - pot={comp['pot']:+.2f} pull={comp['pull']:+.2f} "
              f"guard={comp['guard']:+.2f} clash_pen={comp['clash_pen']:.2f}")
        print(f"           geometry - bond/cov={comp['bond_ratio']:.3f} bad_bonds={comp['bond_bad']:.3f} "
              f"close_pairs={comp['bond_close']:.1f} gate_rejected={comp['bond_rej']:.0%}")
        print(f"           metrics - pIC50={comp['pic50']:.2f} QED={comp['qed']:.2f} SA={comp['sa']:.2f} "
              f"conn={comp['conn']:.2f} ad_w={comp['ad_w']:.2f} valid={valid_frac:.0%}")
        logf.write(f"{rnd},{dt:.2f},{mr:.4f},{mn:.4f},{mx:.4f},{av:.4f},{ls:.4e},{n_sizes},{mean_size:.2f},"
                   f"{valid_frac:.4f}," + ",".join(f"{comp[k]:.4f}" for k in COMPONENT_KEYS) + "\n")
        logf.flush()

        if rnd >= 20 and ema > best_reward:
            best_reward = ema
            save_policy(model, None, os.path.join(ckpt_dir, "best.ckpt"), rnd, ema, best_reward)
        if rnd % args.save_every == 0 or rnd == args.rounds - 1:
            save_policy(model, None, os.path.join(ckpt_dir, f"round_{rnd}.ckpt"), rnd, ema, best_reward)
            save_policy(model, optimizer, latest_path, rnd, ema, best_reward)   # rolling RESUME anchor (incl. Adam)

    logf.close(); kverf.close()
    print(f"done. best smoothed reward={best_reward:+.3f} -> {ckpt_dir}/best.ckpt")


if __name__ == "__main__":
    main()
