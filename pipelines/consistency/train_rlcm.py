from accelerate import Accelerator
from accelerate.utils import ProjectConfiguration
import argparse
import os
from omegaconf import DictConfig, OmegaConf
import tqdm
from diffusion_hopping.compat.lazy_openbabel import openbabel  # lazy: see that module
from rdkit import RDLogger
from tqdm import tqdm
from consistency.models_consistency import *
from diffusion_hopping.model.enum import Architecture
from pretrain_consistency import *
from utils._util_consistency import *
from utils.rl_training_utils import *
import torch
from collections import defaultdict
from torch_geometric.data import Batch
from torch_geometric.loader import DataLoader
import pickle
from pathlib import Path

RDLogger.DisableLog("rdApp.*")
openbabel.obErrorLog.SetOutputLevel(0)
openbabel.obErrorLog.StopLogging()
message_handler = openbabel.OBMessageHandler()
message_handler.SetOutputLevel(0)

def inf_iterator(iterable):
    iterator = iterable.__iter__()
    while True:
        try:
            yield iterator.__next__()
        except StopIteration:
            iterator = iterable.__iter__()

def parse_args():
    parser = argparse.ArgumentParser(description="Train the BondHopp RL consistency model.")
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to the YAML config file.",
    )
    parser.add_argument(
        "overrides",
        nargs="*",
        help="Optional OmegaConf dotlist overrides, e.g. lr=1e-5 batch_size=16.",
    )
    return parser.parse_args()


def load_config(config_path: str, overrides: list[str]) -> DictConfig:
    config_file = Path(config_path)
    if not config_file.is_absolute():
        config_file = Path(__file__).resolve().parent / config_file

    cfg = OmegaConf.load(config_file)
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(overrides))
    return cfg


def load_data_create_pdbqt(cfg):
    """Retired. The docking-based entry point of this file is not part of the release.

    The reinforcement-learning stages of the release run through `pipelines/reinforcement_learning/rl_denovo_train.py`
    (`scripts/train_rl_phase1.sh` and `scripts/train_rl_phase2.sh`).
    """
    raise NotImplementedError(
        "load_data_create_pdbqt was retired: the docking-based entry point of train_rlcm.py is not part of the release. "
        "Use pipelines/reinforcement_learning/rl_denovo_train.py (scripts/train_rl_phase1.sh, scripts/train_rl_phase2.sh)."
    )


@dataclass
class TrainingConfig:
    model_config: None
    consistency_training: ConsistencyTraining_DiffHopp
    consistency_sampling: ConsistencySamplingAndEditing_DiffHopp
    lit_cm_config: LitConsistencyModelConfig
    seed: int = 42
    model_ckpt_path: str = ""
    resume_ckpt_path: Optional[str] = None
    device: Optional[int] = None
    check_val_every_n_epoch: Optional[int] = None

# --- Robust consistency-checkpoint loading -------------------------------------
# Mirrors the proven loader in evaluate_consistency_target.py so the RL stage can
# initialize from EITHER the Lightning pretraining checkpoint
# ({'state_dict': {'student_model.<...>': ...}}) or a resumed RL checkpoint
# ({'model': {'<...>': ...}}), with architecture inferred from the checkpoint.

def _strip_known_prefixes(key: str) -> str:
    prefixes = (
        "module.",
        "model.",
        "student_model.",
        "module.student_model.",
        "model.student_model.",
    )
    for prefix in prefixes:
        if key.startswith(prefix):
            return key[len(prefix):]
    return key

def _extract_state_dict(ckpt_obj):
    if isinstance(ckpt_obj, dict) and "state_dict" in ckpt_obj:
        return ckpt_obj["state_dict"]
    if isinstance(ckpt_obj, dict) and "model" in ckpt_obj:
        return ckpt_obj["model"]
    if isinstance(ckpt_obj, dict):
        return ckpt_obj
    raise ValueError("Unsupported checkpoint format: expected a dict-like checkpoint")

def _get_tensor_by_suffix(state_dict, suffix):
    if suffix in state_dict and isinstance(state_dict[suffix], torch.Tensor):
        return state_dict[suffix]
    for key, value in state_dict.items():
        if key.endswith(suffix) and isinstance(value, torch.Tensor):
            return value
    return None

def _infer_consistency_params_from_state_dict(raw_state_dict):
    inferred = {}
    inferred["attention"] = any("attention" in k or "attn" in k for k in raw_state_dict.keys())

    atom_encoder_bias = _get_tensor_by_suffix(
        raw_state_dict, "consistency_model.estimator.atom_encoder.2.bias"
    )
    if isinstance(atom_encoder_bias, torch.Tensor) and atom_encoder_bias.ndim == 1:
        inferred["joint_features"] = int(atom_encoder_bias.shape[0])

    sigma_embed_w = _get_tensor_by_suffix(
        raw_state_dict, "consistency_model.estimator.sigma_embed.0.weight"
    )
    if isinstance(sigma_embed_w, torch.Tensor) and sigma_embed_w.ndim == 2 and sigma_embed_w.shape[1] == 1:
        inferred["hidden_features"] = int(sigma_embed_w.shape[0] // 2)

    layer_ids = []
    for key in raw_state_dict.keys():
        if ".gvp.layers." in key:
            try:
                part = key.split(".gvp.layers.", 1)[1]
                layer_ids.append(int(part.split(".", 1)[0]))
            except Exception:
                pass
    if layer_ids:
        inferred["num_layers"] = max(layer_ids) + 1

    # The pocket featurisation decides this: 20 for the C-alpha residue one-hot, 10 for the
    # all-atom atom one-hot. It is the one architecture parameter that is NOT recoverable from a
    # config default, because every YAML that omits it silently inherits 20 -- and a checkpoint
    # trained the other way then loads with its whole protein encoder randomly initialised.
    residue_encoder_w = _get_tensor_by_suffix(
        raw_state_dict, "consistency_model.estimator.residue_encoder.0.weight"
    )
    if isinstance(residue_encoder_w, torch.Tensor) and residue_encoder_w.ndim == 2:
        inferred["protein_features"] = int(residue_encoder_w.shape[1])

    return inferred

def _build_loadable_state_dict(raw_state_dict, target_state_dict):
    target_set = set(target_state_dict.keys())
    remapped = {}
    overlap = 0
    for key, value in raw_state_dict.items():
        cleaned = _strip_known_prefixes(key)
        if cleaned in target_set:
            target_value = target_state_dict[cleaned]
            if isinstance(value, torch.Tensor) and isinstance(target_value, torch.Tensor) and value.shape != target_value.shape:
                # Skipping a mismatched tensor leaves it randomly initialised. For most tensors that
                # is a loud failure downstream; for the protein encoder it is silent -- it is ~4
                # tensors out of hundreds, so coverage checks still pass and the model samples from
                # a random pocket encoder. The usual cause is protein_features 20 (C-alpha) against
                # 10 (all-atom), which means the checkpoint and the config disagree about the
                # featurisation.
                if "residue_encoder" in cleaned or "protein" in cleaned:
                    raise ValueError(
                        f"refusing to load {cleaned}: checkpoint has {tuple(value.shape)} but the "
                        f"model expects {tuple(target_value.shape)}. This is a pocket-featurisation "
                        "mismatch (protein_features 20 = C-alpha, 10 = all-atom). Fix the config "
                        "rather than loading a randomly initialised protein encoder.")
                continue
            overlap += 1
            remapped[cleaned] = value
    # Fall back to raw dictionary when prefixes are already aligned.
    if overlap == 0:
        for key, value in raw_state_dict.items():
            if key in target_set:
                target_value = target_state_dict[key]
                if isinstance(value, torch.Tensor) and isinstance(target_value, torch.Tensor) and value.shape != target_value.shape:
                    continue
                remapped[key] = value
        overlap = len(remapped)
    return remapped, overlap

def build_consistency_student_from_checkpoint(ckpt_path, condition_on_fg=False, T=50, load_bond_head=True,
                                              edge_cutoff=None):
    """Build a ConsistencyDiffusionHoppingModel whose architecture MATCHES the
    checkpoint at ``ckpt_path`` and load its student weights into it.

    Accepts the Lightning pretraining checkpoint ({'state_dict': {'student_model.*'}})
    and the RL checkpoint ({'model': {...}}). num_layers / hidden / joint / attention
    are inferred from the checkpoint, so the pretrained depth (6 vs 8 layers) does not
    need to be hard-coded. Returns the loaded student model.

    The bond head (``*.estimator.bond_head.*``) is detected from the checkpoint and loaded when present
    (``load_bond_head=True`` by default).

    ``edge_cutoff`` is (ligand, protein, cross) and cannot be inferred from ``state_dict``: it governs graph
    edge construction and must be passed explicitly to match the checkpoint's training cutoff.
    ``None`` keeps the default ``(None, 5, 5)``.
    """
    ckpt_obj = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw_state_dict = _extract_state_dict(ckpt_obj)

    arch = _infer_consistency_params_from_state_dict(raw_state_dict)
    predict_bonds = bool(load_bond_head) and any("bond_head" in k for k in raw_state_dict)
    print(f"[INFO] Inferred consistency architecture from {ckpt_path}: {arch} (predict_bonds={predict_bonds})")
    _ec = "(None, 5, 5) [DEFAULT -- not from the checkpoint]" if edge_cutoff is None else tuple(edge_cutoff)
    print(f"[INFO] edge_cutoff = {_ec}")

    student_model, _, _ = get_consistency_models(
        hidden_features=int(arch.get("hidden_features", 256)),
        num_layers=int(arch.get("num_layers", 6)),
        joint_features=int(arch.get("joint_features", 128)),
        condition_on_fg=condition_on_fg,
        T=T,
        attention=bool(arch.get("attention", False)),
        # Inferred, never defaulted: 20 is the C-alpha residue one-hot and 10 the all-atom atom
        # one-hot. Taking the library default here pinned every caller to 20, so an all-atom
        # checkpoint could not be loaded by any of them.
        protein_features=int(arch.get("protein_features", 20)),
        predict_bonds=predict_bonds,
        **({} if edge_cutoff is None else {"edge_cutoff": tuple(edge_cutoff)}),
    )

    target_state_dict = student_model.state_dict()
    loadable, overlap = _build_loadable_state_dict(raw_state_dict, target_state_dict)
    if overlap == 0:
        raise RuntimeError(
            f"No overlapping weights between checkpoint {ckpt_path} and the student model "
            "(architecture/prefix mismatch)."
        )
    student_model.load_state_dict(loadable, strict=False)
    print(f"[INFO] Loaded {overlap}/{len(target_state_dict)} student tensors "
          f"({len(target_state_dict) - overlap} left at init) from {ckpt_path}")
    return student_model

def main(cfg: DictConfig) -> None:
    # accelerate stuff
    if not os.path.exists(cfg.ckpt_dir):
        os.makedirs(cfg.ckpt_dir)

    accelerator_config = ProjectConfiguration(
        project_dir=os.path.join(cfg.training_logdir, cfg.wandb_name),
        automatic_checkpoint_naming=True,
        total_limit=99999,
    )
    usable_testdataset, pocket_pdbqt_paths = load_data_create_pdbqt(cfg)
    # with open('./docking_testdataset_crossdocked.pkl', 'rb') as file:
        # usable_testdataset = pickle.load(file)

    identifiers = [a['identifier'] for a in usable_testdataset]
    ref_scores = {a['identifier']:a['ligand']['ref_score'] for a in usable_testdataset}
    accelerator = Accelerator(
        log_with="wandb",
        project_config=accelerator_config,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps
        * (cfg.num_inference_steps ),
        mixed_precision="fp16",
    )
    accelerator.init_trackers(
        project_name=cfg.wandb_project,
        config=OmegaConf.to_container(cfg),
        init_kwargs={"wandb": {"name": cfg.wandb_name, "entity": cfg.wandb_entity}},
    )

    model_config = SimpleNamespace(
        architecture=Architecture.GVP,
        seed=1,
        dataset_name="pdbbind_filtered",
        condition_on_fg=False,
        batch_size=1,
        T=cfg.num_inference_steps,
        lr=1e-4,
        num_layers=6,
        joint_features=128,
        hidden_features=256,
        edge_cutoff=(None, 5, 5),
    )

    config = TrainingConfig(
        model_config=model_config,
        consistency_training=ConsistencyTraining_DiffHopp(final_timesteps = cfg.num_inference_steps),
        consistency_sampling=ConsistencySamplingAndEditing_DiffHopp(final_timesteps = cfg.num_inference_steps),
        lit_cm_config=LitConsistencyModelConfig(),
        device=accelerator.device,
        check_val_every_n_epoch=300
    )

    # Initialize the RL student from the configured checkpoint. The architecture is
    # inferred from the checkpoint itself, so this loads a fresh consistency
    # *pretraining* .ckpt (6 or 8 layers, attention on/off) or a resumed RL .pth
    # without hard-coding the depth here.
    model = build_consistency_student_from_checkpoint(
        cfg.rl_trained_path,
        condition_on_fg=bool(cfg.get("condition_on_fg", False)),
        T=cfg.num_inference_steps,
    )
    model.to(accelerator.device)
    optimizer = torch.optim.Adam(model.consistency_model.estimator.parameters(), lr=cfg.lr)

    dataloader = inf_iterator(DataLoader(usable_testdataset, num_workers=cfg.num_workers, batch_size=cfg.batch_size))
    optimizer, model.consistency_model.estimator, dataloader = accelerator.prepare(optimizer, model.consistency_model.estimator, dataloader)
    sampling_sigmas = list(reversed(karras_schedule(cfg.num_inference_steps, cfg.sigma_min, cfg.sigma_max, cfg.rho, accelerator.device)))
    logging_step = 0

    print("==== DATA LOADED ====")

    ############################# TRAINING LOOP #############################

    per_id_stat_tracking = PerIDStatTracker(cfg.buffer_size, cfg.min_count)

    for epoch in range(cfg.num_epochs):
        # sampling loop

        for itr in range(cfg.batches_per_epoch):
            samples = []

            for itr in tqdm(range(cfg.sample_iters),disable=not accelerator.is_local_main_process):
                batch = next(iter(dataloader)).to(accelerator.device)
                mask = model.consistency_model.get_mask(batch)
                batch = model.consistency_model.centered_complex(batch, mask)
                batch = model.consistency_model.normalize(batch)
             
                sample = sample_from_cm(model, batch, sampling_sigmas, mask, accelerator.device, cfg)
                sample["rewards"], sample['connectivity'], sample['qed'], sample['sa'], sample['docking_scores'] = torch.tensor(reward_function_docking(sample["generated_mols"], identifiers, ref_scores, cfg))
                del sample["generated_mols"]
                samples.append(sample)
            
            samples = {k: [s[k] for s in samples] for k in samples[0].keys()}
            
            samples["rewards"] = torch.cat(samples["rewards"])
            samples["connectivity"] = torch.cat(samples["connectivity"])
            samples["qed"] = torch.cat(samples["qed"])
            samples["sa"] = torch.cat(samples["sa"])
            samples["docking_scores"] = torch.cat(samples["docking_scores"])

            samples["log_probs"] = torch.cat(samples["log_probs"])
            samples["id"] = [ x for xs in samples["id"] for x in xs]
            samples["states"] = [ x for xs in samples["states"] for x in xs]
            samples["next_states"] = [ x for xs in samples["next_states"] for x in xs]
            samples["sigmas"] = torch.cat(samples["sigmas"])
            
            gathered_rewards = accelerator.gather(samples["rewards"].to(accelerator.device))
            gathered_connectivity = accelerator.gather(samples["connectivity"].to(accelerator.device))
            gathered_qed = accelerator.gather(samples["qed"].to(accelerator.device))
            gathered_sa = accelerator.gather(samples["sa"].to(accelerator.device))
            gathered_docking_scores = accelerator.gather(samples["docking_scores"].to(accelerator.device))
            metrics = {
                "rewards": gathered_rewards,
                "mean_reward": gathered_rewards.mean(),
                "std_reward": gathered_rewards.std(),
                "mean_connectivity": gathered_connectivity.mean(),
                "mean_qed": gathered_qed.mean(),
                "mean_sa": gathered_sa.mean(),       
                "mean_docking_score": gathered_docking_scores.mean(),                    
                "epoch": epoch,
            }   
            # accelerator.print(metrics)

            if cfg.log_to_wandb:
                accelerator.log(
                metrics,
                step=logging_step,
                )
            gathered_ids = accelerator.gather(ids_to_torch(samples["id"]).to(accelerator.device))

            # compute advantages per prompt
            gathered_advantages = per_id_stat_tracking.update(gathered_ids, gathered_rewards)

            # shard advantages
            samples["advantages"] = (
                torch.as_tensor(gathered_advantages)
                .reshape(accelerator.num_processes, -1)[accelerator.process_index].to(accelerator.device)
            )
            del samples["rewards"]
            del samples["id"]
            del samples['connectivity']
            del samples['qed']
            del samples['sa']
            del samples['docking_scores']

            ## DO BATCHING
            total_batch_size, num_timesteps = samples["log_probs"].shape

            perm = torch.randperm(total_batch_size)
            samples = {k: [v[i] for i in perm] if isinstance(v, list) else v[perm] for k, v in samples.items()}
            # shuffle along time dimension independently for each sample
            perms = torch.stack(
                [torch.randperm(num_timesteps) for _ in range(total_batch_size)]
            )
            for key in [
                "sigmas",
                "log_probs",
            ]:
                samples[key] = samples[key][
                    torch.arange(total_batch_size)[:, None],
                    perms,
                ]

            for key in [
                "states",
                "next_states",
            ]:
                for i in range(total_batch_size):
                    samples[key][i] = [samples[key][i][j] for j in perms[i]]

            # rebatch for training
            samples_batched = {k: reshape(v, [int(total_batch_size*num_timesteps / cfg.train_batch_size_per_gpu), cfg.train_batch_size_per_gpu]) for k, v in samples.items()}
            samples_batched = [ dict(zip(samples_batched, x)) for x in zip(*samples_batched.values()) ]
            info = defaultdict(list)

            for k in range(cfg.num_inner_epochs):
                model.train()
                for i, sample in tqdm(
                        enumerate(samples_batched),
                        desc=f"Training, {epoch}.{itr}",
                        disable=not accelerator.is_local_main_process,
                    ):
                    entry_states = [s[0].to(accelerator.device) for s in sample["states"]]
                    ## convert HeteroData into HeteroBatch
                    entry_states = Batch.from_data_list(entry_states)
                    mask = model.consistency_model.get_mask(entry_states)

                    for j in tqdm(
                            range(num_timesteps),
                            desc="Timestep",
                            disable=not accelerator.is_local_main_process,
                        ):
                        state = Batch.from_data_list([ s[j].to(accelerator.device) for s in sample["states"] ])
                        next_state = Batch.from_data_list([ s[j].to(accelerator.device) for s in sample["next_states"] ])
                        sigma = sample["sigmas"][:,j]
                        old_lp  = sample["log_probs"][:,j]
                        advantage = sample["advantages"]

                        with accelerator.accumulate(model.consistency_model):
                            
                            # denoise
                            x = state.clone()
                            
                            x["ligand"].x[mask], x["ligand"].pos[mask] = model_forward_wrapper_difsigma(model, state, mask, sigma.unsqueeze(-1), cfg.sigma_data, cfg.sigma_min)
                            # y["ligand"].y[mask], y["ligand"].pos[mask] = model_forward_wrapper_difsigma(model, state, mask, sigma.unsqueeze(-1), cfg.sigma_data, cfg.sigma_min)
                            x["ligand"].pos[mask] = util.centered_batch(
                                x["ligand"].pos[mask], x["ligand"].batch[mask], dim_size=x.num_graphs
                            )

                            lps = []
                            for i, sig in enumerate(sigma):
                                msk = next_state["ligand"].batch == i  # Create a mask for the batch index
                                # log_prob_x = log_normal_reduce(next_state["ligand"].x[msk], means=x["ligand"].x[msk], log_scales=0.5 * torch.log(sig**2 - cfg.sigma_min**2))
                                # log_prob_pos = log_normal_reduce(next_state["ligand"].pos[msk], means=x["ligand"].pos[msk], log_scales= 0.5 * torch.log(sig**2 - cfg.sigma_min**2))
                                log_prob_x = log_normal_reduce(next_state["ligand"].x[msk], means=x["ligand"].x[msk], log_scales=torch.log(sig))
                                log_prob_pos = log_normal_reduce(next_state["ligand"].pos[msk], means=x["ligand"].pos[msk], log_scales= torch.log(sig))

                                lps.append(log_prob_x + log_prob_pos)

                            log_prob = torch.stack(lps)
                            old_lp = log_prob.detach()
                            ratio = torch.exp(log_prob - old_lp)
                            
                            unclipped_loss = - advantage * ratio
                            clipped_loss = - advantage * torch.clamp(
                                ratio,
                                # 1.0 - training_config.clip_range,
                                # 1.0 + training_config.clip_range,
                                1.0 - cfg.clip_range,
                                1.0 + cfg.clip_range,
                            )

                            loss = torch.mean(torch.maximum(unclipped_loss, clipped_loss))

                            info["approx_kl"].append(
                                0.5
                                * torch.mean((log_prob - old_lp) ** 2)
                            )
                            info["clipfrac"].append(
                                torch.mean(
                                    (
                                        torch.abs(ratio - 1.0) > cfg.clip_range
                                    ).float()
                                )
                            )
                            info["ratio"].append(torch.mean(ratio))
                            info["loss"].append(loss)

                            # backward pass
                            accelerator.backward(loss)
                            if accelerator.sync_gradients:
                                accelerator.clip_grad_norm_(
                                    model.consistency_model.parameters(), cfg.max_grad_norm
                                )
                            optimizer.step()
                            optimizer.zero_grad()

                        if accelerator.sync_gradients:
                            # print("j::::::::::::::::", j)
                            # print("i+1::::::::::::::::", i+1)
                            assert (j == num_timesteps - 1) and (
                                i + 1
                            ) % cfg.gradient_accumulation_steps == 0
                            # log training-related stuff
                            info = {k: torch.mean(torch.stack(v)) for k, v in info.items()}
                            info = accelerator.reduce(info, reduction="mean")
                            accelerator.log(info)
                            logging_step += 1
                            info = defaultdict(list)

        # Save the model at regular intervals, not just every epoch
        if epoch % 1 == 0 and accelerator.is_main_process:
            unwrapped_model = accelerator.unwrap_model(model)
            save_dir = os.path.join(cfg.ckpt_dir, f"{cfg.wandb_name}_epoch_{epoch}")
            if not os.path.exists(save_dir):
                os.makedirs(save_dir)
            save_path = os.path.join(save_dir, 'checkpoint.pth')
            try:
                accelerator.save({
                    "model": unwrapped_model.state_dict(),
                    "optimizer": optimizer.state_dict()
                }, save_path)
                print(f"Model saved successfully at {save_path}")
            except Exception as e:
                print(f"Failed to save model: {str(e)}")

def setup_seed(seed):
            
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)      
    torch.backends.cudnn.deterministic = True  
    torch.backends.cudnn.benchmark = False

if __name__ == "__main__":
    args = parse_args()
    main(load_config(args.config, args.overrides))