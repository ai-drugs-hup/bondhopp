from accelerate import Accelerator
from accelerate.utils import ProjectConfiguration
import logging
import os
import sys
import tqdm
from diffusion_hopping.compat.lazy_openbabel import openbabel  # lazy: see that module
from rdkit import RDLogger, RDConfig
from rdkit.Chem import QED
from tqdm import tqdm
from consistency.models_consistency import *
from pretrain_consistency import *
from utils._util_consistency import *
from diffusion_hopping.model.util import scatter_mean
from multiprocessing import Pool

#############
import numpy as np
from collections import deque

###########docking tools#############
from utils.docking_posecheck_utils_v2 import (
    create_sdf_from_mols,
    multi_gpu_docking_custom,
    prepare_pdbqt_from_sdf,
)
sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
from rdkit.Contrib.SA_Score import sascorer

# Pocket featurisation widths. `build_consistency_student_from_checkpoint` infers this for the MODEL
# from residue_encoder.0.weight (train_rlcm.py:162-166); the data side must agree or the pocket encoder
# is fed the wrong one-hot. 20 = C-alpha residue identity, 10 = all-atom element.
_PROTEIN_FEATURES_TO_C_ALPHA_ONLY = {20: True, 10: False}


def c_alpha_only_for_protein_features(protein_features):
    """Which featurisation a policy of this input width was trained with.

    Raises rather than guessing: an unrecognised width means the checkpoint and this table disagree,
    and defaulting either way silently feeds the pocket encoder a one-hot it never saw.
    """
    n = int(protein_features)
    try:
        return _PROTEIN_FEATURES_TO_C_ALPHA_ONLY[n]
    except KeyError:
        raise ValueError(
            f"unrecognised protein_features={n}: expected 20 (C-alpha residue one-hot) or "
            "10 (all-atom element one-hot). The RL pocket featurisation is chosen from the policy's "
            "residue_encoder input width, so this means the checkpoint is not one of ours."
        ) from None


def policy_protein_features(model):
    """The pocket-encoder input width of a built consistency student."""
    return int(model.consistency_model.estimator.residue_encoder[0].weight.shape[1])


def micro_batches(n, size):
    """Split range(n) into (indices, weight) chunks of at most `size` for the policy update.

    The rollout runs under no_grad, whereas the update re-forwards the same molecules with
    gradients and requires more memory on all-atom pockets.
    Shrinking the rollout to match would thin the per-size advantage statistics, so instead the
    update is chunked while the rewards and advantages stay computed over the whole batch.

    `weight` is each chunk's SHARE of the batch, because the loss is a MEAN over the chunk: summing
    raw chunk means would give n_chunks x the true mean and silently scale the learning rate. The
    weights reconstruct the full-batch mean exactly, including when the last chunk is short.

    size None (or >= n) returns one full-weight chunk, i.e. the original un-chunked behaviour.
    """
    if size is not None and size <= 0:
        raise ValueError(f"micro-batch size must be positive, got {size}")
    if size is None or size >= n:
        return [(list(range(n)), 1.0)]
    return [(list(range(s, min(s + size, n))), len(range(s, min(s + size, n))) / n)
            for s in range(0, n, size)]


class PerIDStatTracker:
    def __init__(self, buffer_size, min_count):
        self.buffer_size = buffer_size
        self.min_count = min_count
        self.stats = {}

    def update(self, ids, rewards):
        # via tolist(): where torch was built against numpy 2 but numpy 1.x is installed, a tensor's .numpy()
        # yields an array whose dtype breaks (np.unique, printing). Same dtypes and values as .numpy().
        ids = np.array(ids.detach().cpu().tolist(), dtype=np.int64)
        rewards = np.array(rewards.detach().cpu().tolist(), dtype=np.float32)
        unique_ids = np.unique(ids, axis=0)
        advantages = np.zeros_like(rewards)

        for identifier in unique_ids:
            tf_list = [(id == identifier).all() for id in ids]
            id_rewards = rewards[tf_list]
            if str(identifier.tolist()) not in self.stats:
                self.stats[str(identifier.tolist())] = deque(maxlen=self.buffer_size)
            self.stats[str(identifier.tolist())].extend(id_rewards)

            if len(self.stats[str(identifier.tolist())]) < self.min_count:
                # Calculate mean and std using all rewards if not enough samples for this identifier
                mean = np.mean(rewards) if len(rewards) > 0 else 0
                std = np.std(rewards) if len(rewards) > 0 else 1e-6
            else:
                mean = np.mean(self.stats[str(identifier.tolist())])
                std = np.std(self.stats[str(identifier.tolist())]) + 1e-6

            advantages[tf_list] = (id_rewards - mean) / std

        return advantages

    def get_stats(self):
        return {
            id: {"mean": np.mean(stats), "std": np.std(stats), "count": len(stats)}
            for id, stats in self.stats.items()
        }


def gate_aware_advantages(tracker, size_ids, rewards, valid, in_gate, adv_ood=1.0, adv_invalid=2.0):
    """Advantage with the potency signal normalised INSIDE the applicability-domain gate only.

    The reward is trimodal (invalid ~ -2, out-of-domain ~ 3, in-gate ~ 20), so a per-size z-score over the
    whole batch is dominated by the gaps between modes and shrinks the potency spread inside the gate.
    Here in-gate molecules are z-scored per size by `tracker` fed with in-gate rewards ONLY; out-of-domain
    and invalid molecules get fixed penalties in their own channel (-adv_ood, -adv_invalid). The result is
    centred on the batch, so a round with nothing in the gate carries no signal (all zeros) and the caller's
    skip rule still fires, instead of applying a constant penalty that is pure gradient noise.
    """
    valid = np.asarray(valid, dtype=bool)
    gate = np.asarray(in_gate, dtype=bool) & valid
    adv = np.zeros(len(valid), dtype=np.float32)
    adv[valid & ~gate] = -adv_ood
    adv[~valid] = -adv_invalid
    if gate.any():
        idx = torch.as_tensor(np.where(gate)[0])
        adv[gate] = tracker.update(size_ids[idx], rewards[idx])
    return adv - adv.mean()


def gate_signal_report(size_ids, valid, in_gate, min_count):
    """How much signal a gate-aware advantage round actually carries -> (n, n_valid, n_gate, n_sizes_ok).

    Out-of-domain molecules all receive the SAME constant advantage, so the in-gate channel is the only
    one carrying potency. Two ways it comes out empty, both of which look like "gateadv does not work":

      * n_gate == 0 -- no molecule has cleared `pot_gate_w`, so the round is a flat plateau with no
        gradient toward the gate either (the advantage cannot distinguish ad_w 0.001 from 0.099).
      * n_sizes_ok == 0 -- molecules ARE in the gate, but no single ligand size has `min_count` of them,
        so `PerIDStatTracker` falls back to that round's in-gate mean/std instead of a per-size one. A
        size holding exactly one in-gate molecule gives std 0 -> nan -> nan_to_num'd to no signal.

    Reported per round so a dead arm shows up in round 0 rather than after a day and a half of GPU.
    """
    valid = np.asarray(valid, dtype=bool)
    gate = np.asarray(in_gate, dtype=bool) & valid
    sizes = np.array(size_ids.detach().cpu().tolist() if hasattr(size_ids, "detach") else list(size_ids))
    _, counts = np.unique(sizes[gate], return_counts=True)
    return len(valid), int(valid.sum()), int(gate.sum()), int((counts >= min_count).sum())


def shift_mols_to_frame(mols, offsets):
    """Copies of `mols` translated by `offsets[i]` (None passes through).

    rl_denovo_train centres the complex on the ligand centroid before sampling, so molecules come out near
    the origin. Adding the pre-centring centroid back returns them to the frame of the protein PDB that the
    clash term reads; without it the ligand-protein distance is ~195 A and the term can never fire.
    """
    from rdkit import Chem
    from rdkit.Geometry import Point3D
    out = []
    for mol, off in zip(mols, offsets):
        if mol is None:
            out.append(None)
            continue
        moved = Chem.Mol(mol)
        conf = moved.GetConformer()
        for j in range(moved.GetNumAtoms()):
            p = conf.GetAtomPosition(j)
            conf.SetAtomPosition(j, Point3D(p.x + off[0], p.y + off[1], p.z + off[2]))
        out.append(moved)
    return out


# # Example usage
# tracker = PerIDStatTracker(buffer_size=32, min_count=16)
# ids = ['1abc', '2def', '1abc', '3ghi', '2def', '1abc']
# rewards = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
# advantages = tracker.update(ids, rewards)
# print("Advantages:", advantages)
# print("Statistics:", tracker.get_stats())

############################


def log_normal(values, means, log_scales):
    var = torch.exp(log_scales * 2)
    # log_prob = (
    #     -((values - means) ** 2) / (2 * var.unsqueeze(-1))
    #     - log_scales.unsqueeze(-1)
    #     - np.log(np.sqrt(2 * np.pi))
    # )

    norm_factor = np.log(np.sqrt(2 * np.pi))
    term1 = -((values - means) ** 2) / (2 * var.unsqueeze(-1))
    term2 = -log_scales.unsqueeze(-1)
    term3 = -norm_factor
    log_prob = term1 + term2 + term3
    # print("Term1:", term1)
    # print("Term2:", term2)
    # print("Term3:", term3)
    # print("Log probability components:", log_prob)
    return log_prob.mean(dim=tuple(range(1, log_prob.ndim)))

def log_normal_reduce(values, means, log_scales):
    var = torch.exp(log_scales * 2)
    log_prob = (
        -((values - means) ** 2) / (2 * var.unsqueeze(-1))
        - log_scales.unsqueeze(-1)
        - np.log(np.sqrt(2 * np.pi))
    )
    return log_prob.mean()


############################
def sample_from_cm(model, x_0, sampling_sigmas, mask, device, cfg, noise_to_next=False):
    # noise_to_next=True (the sampler fix): after denoising at sigma_i, re-noise the clean estimate UP to
    # the NEXT step's sigma_{i+1} (the level the next denoise expects) instead of back to sigma_i. This
    # matches the validated reference sampler (models_consistency.py). The policy std (log_prob scale) is
    # set to the ACTUAL noise std used each step, so the PPO importance ratio stays consistent (the PPO loop
    # must read sample["noise_stds"], not sample["sigmas"], for the log-prob scale). Default False = legacy.
    model.eval()
    
    with torch.no_grad():
        state_list = []
        log_prob_list = []
        step_scales = []   # per-step log-prob scale (= actual noise std); PPO reads this, not sampling_sigmas

        x = x_0.clone()
        

        x["protein"].x = x["protein"].x.to(dtype=torch.float)
        x["protein"].pos = x["protein"].pos.to(dtype=torch.float)
        x["ligand"].x[mask] = torch.randn_like(x_0["ligand"].x[mask], device=device)
        x["ligand"].pos[mask] = util.centered_batch(
            torch.randn_like(x["ligand"].pos[mask], device=device),
            x["ligand"].batch[mask],
            dim_size=x.num_graphs,
        )  

        x = x.to(device)

        state_list.append(x.clone())

    
        for i, sigma in tqdm(
            enumerate(sampling_sigmas),
            desc="Processing",
            total=len(sampling_sigmas),
        ):  
            
            # create list of shape (x["ligand"].x[mask].shape[0],)
            sigma_full = torch.full((x["ligand"].x[mask.cpu()].shape[0],), sigma, dtype=torch.float, device=device)
            # model.consistency_model.estimator = model.consistency_model.estimator.eval()

            # a1 = x.clone()
            # a3 = x.clone()

            
            # a0["ligand"].x[mask], a0["ligand"].pos[mask] = model_forward_wrapper_difsigma(model, a0, mask, sigma_full.unsqueeze(-1), cfg.sigma_data, cfg.sigma_min)
            # import pdb; pdb.set_trace()
            
            # a2["ligand"].x[mask], a2["ligand"].pos[mask] = model_forward_wrapper_difsigma(model, a2, mask, sigma_full.unsqueeze(-1), cfg.sigma_data, cfg.sigma_min)
            # import pdb; pdb.set_trace()

            # a1["ligand"].x[mask], a1["ligand"].pos[mask] = model_forward_wrapper(
            #     model, a1, mask, sigma_full.unsqueeze(-1), cfg.sigma_data, cfg.sigma_min
            # )
            # a3["ligand"].x[mask], a3["ligand"].pos[mask] = model_forward_wrapper(
            #     model, a3, mask, sigma_full.unsqueeze(-1), cfg.sigma_data, cfg.sigma_min
            # )
            # import pdb; pdb.set_trace()

            x["ligand"].x[mask], x["ligand"].pos[mask] = model_forward_wrapper_difsigma(
                model, x, mask, sigma_full.unsqueeze(-1), cfg.sigma_data, cfg.sigma_min
            )

            x["ligand"].pos[mask] = util.centered_batch(
                x["ligand"].pos[mask], x["ligand"].batch[mask], dim_size=x.num_graphs
            )
            no_noise_x = x.clone()
            # ADD NOISE

            x_eps = torch.randn_like(x["ligand"].x[mask.cpu()], device=device)
            pos_eps = util.centered_batch(
                torch.randn_like(x["ligand"].pos[mask.cpu()], device=device),
                x["ligand"].batch[mask.cpu()],
                dim_size=x.num_graphs,
            )

            if i == len(sampling_sigmas) - 1:
                sigma_diff = torch.zeros_like(sigma_full)
                scale = sigma_full                       # final step adds no noise; keep a finite log-prob scale
            elif noise_to_next:                          # FIX: re-noise UP to the NEXT step's sigma
                nxt = float(sampling_sigmas[i + 1])
                # clamp >=0: the last sigma is sigma_min in float32 (~1.99999e-3 < 2e-3), so at the penultimate
                # step nxt**2 - sigma_min**2 goes slightly NEGATIVE -> complex sqrt -> torch "overflow" crash.
                # 0 there = add no noise into the floor step (correct).
                sigma_diff = torch.full_like(sigma_full, max(nxt**2 - cfg.sigma_min**2, 0.0) ** 0.5)
                scale = torch.clamp(sigma_diff, min=cfg.sigma_min)  # log-prob scale must stay finite (diff->0 => log(0)=-inf)
            else:                                        # legacy: re-noise to the current sigma
                sigma_diff = ((sigma_full**2 - cfg.sigma_min**2) ** 0.5)
                scale = sigma_full
            x["ligand"].x[mask.cpu()] = (
                x["ligand"].x[mask.cpu()].to(dtype=torch.float)
                + pad_dims_like(
                    sigma_diff.unsqueeze(-1), x["ligand"].x[mask.cpu()].to(dtype=torch.float)
                )
                * x_eps
            )
            x["ligand"].pos[mask.cpu()] = (
                x["ligand"].pos[mask.cpu()].to(dtype=torch.float)
                + pad_dims_like(
                    sigma_diff.unsqueeze(-1), x["ligand"].pos[mask.cpu()].to(dtype=torch.float)
                )
                * pos_eps
            )

            log_prob_x = log_normal(
                no_noise_x["ligand"].x[mask.cpu()],
                means=x["ligand"].x[mask.cpu()],
                log_scales=torch.log(scale),
            )
            log_prob_pos = log_normal(
                no_noise_x["ligand"].pos[mask.cpu()],
                means=x["ligand"].pos[mask.cpu()],
                log_scales=torch.log(scale),)
            # )
            step_scales.append(float(scale.flatten()[0]))   # the log-prob scale used this step (per-step noise std)
            # print(scatter_mean(log_prob_x, x["ligand"].batch[mask], dim=0))
            # print(scatter_mean(log_prob_pos, x["ligand"].batch[mask], dim=0))
            # print('.')
            # if torch.any((scatter_mean(log_prob_x, x["ligand"].batch[mask], dim=0) + scatter_mean(log_prob_pos, x["ligand"].batch[mask], dim=0)) == 0):
            #     import pdb; pdb.set_trace()

            log_prob_list.append(
                scatter_mean(log_prob_x, x["ligand"].batch[mask], dim=0)
                + scatter_mean(log_prob_pos, x["ligand"].batch[mask], dim=0)
            )
            state_list.append(x.clone())

        lp_list = torch.stack(log_prob_list, dim=-1)

        # leave out last column
        state_list = [[j[i] for j in state_list] for i in range(len(state_list[0]))]
        state_list_but_last = [state_list[i][:-1] for i in range(len(state_list))]
        state_list_after_last = [state_list[i][1:] for i in range(len(state_list))]

        return {
            "id": x_0["identifier"],
            "log_probs": lp_list,
            "states": state_list_but_last,  # each entry is the molecule before timestep t
            "next_states": state_list_after_last,  # each entry is the molecule after timestep t
            "generated_mols": model.molecule_builder(no_noise_x),
            "sigmas": torch.tensor(sampling_sigmas[:]).repeat(len(state_list), 1).to(device),
            "noise_stds": torch.tensor(step_scales).repeat(len(state_list), 1).to(device),
        }

#############################

def calculate_unified_score_docking(qed_score, sa_raw_score, docking_score):
    """Normalize SA score and include docking score in the unified score."""
    if qed_score is None or sa_raw_score is None:
        return None  # Return a default score, such as 0
    sa_score_normalized = (10 - sa_raw_score) / 9
    return (qed_score + sa_score_normalized - docking_score) / 3  # Averaging and considering docking score as negative

def calculate_unified_score(qed_score, sa_raw_score):
    """Normalize SA score and calculate the unified score as an average of QED and normalized SA."""
    if qed_score is None or sa_raw_score is None:
        print("score is None")
        return None  # or return some default score, e.g., 0
    sa_score_normalized = (10 - sa_raw_score) / 9
    return (qed_score + sa_score_normalized) / 2

def connectivity_score(mol):
    """Return the number of fragments in the molecule."""
    if len(Chem.GetMolFrags(mol, asMols=True)) == 1:
        return 1  # Reward of 1 for a single, whole molecule
    else:
        return 0  # No reward for fragmented molecules

def mols_to_pdbqts(molecules, identifiers, cfg):
    valid_identifiers = []
  
    if not os.path.exists(os.path.join(cfg['gen_mol_dir'])):
        os.makedirs(os.path.join(cfg['gen_mol_dir']))  
    print("saving sdfs at :::", os.path.join(cfg['gen_mol_dir']))
    sdf_file_paths = create_sdf_from_mols(molecules, cfg)
    failed_pdbqt_attempts =0
    empty_mols = 0
    assert len(molecules) == len(sdf_file_paths)

    for idx, (sdf_file, identifier) in enumerate(zip(sdf_file_paths, identifiers)):
        if molecules[idx]:
            try:
                pdbqt_dir = os.path.join(cfg['gen_mol_dir'], identifier)
                if not os.path.exists(pdbqt_dir):
                    os.makedirs(pdbqt_dir)
                pdbqt_path = os.path.join(pdbqt_dir, "ref_mol.pdbqt")
                prepare_pdbqt_from_sdf(sdf_file, pdbqt_path)
                valid_identifiers.append(identifier)
            except Exception as exc:
                print(f"pdbqt preparation failed for {identifier}: {exc}")
                failed_pdbqt_attempts+=1
                continue
        else:
            empty_mols+=1
    print("failed converting pdbqts: ", failed_pdbqt_attempts)
    print("empty mols: ", empty_mols)

    return valid_identifiers

def reward_function_docking(mols, identifiers, ref_scores, cfg):
    """Calculate rewards for a list of molecules based on their docking, QED, and SA scores."""
    valid_identifiers = mols_to_pdbqts(mols, identifiers, cfg)
    new_testdataset = [{'identifier': identifier} for identifier in valid_identifiers]
    docking_scores = multi_gpu_docking_custom(new_testdataset, cfg, cfg['gen_mol_dir'], num_gpus=8)

    unified_scores = [0] * len(mols)
    connectivity_scores = [0] * len(mols)
    qed_scores = [0] * len(mols)
    sa_scores = [0] * len(mols)
    final_docking_scores = [0] * len(mols)

    docking_score_map = {identifier: score for identifier, score in zip(valid_identifiers, docking_scores)}

    for i, mol in enumerate(mols):
        if mol is not None and mol.GetNumAtoms() > 0:
            identifier = identifiers[i]
            if identifier in valid_identifiers:
                qed_value = QED.qed(mol)
                sa_raw_score = sascorer.calculateScore(mol)
                connectivity = connectivity_score(mol)
                docking_score = docking_score_map.get(identifier, 0)
                ref_score = ref_scores.get(identifier, 0)

                if ref_score == 0:  # Prevent division by zero
                    final_docking_score = 0
                elif docking_score is None:
                    final_docking_score = 0
                    docking_score = 0
                else:
                    final_docking_score = ((docking_score - ref_score) * 2)

                unified_score = calculate_unified_score(qed_value, sa_raw_score) + connectivity - final_docking_score
                unified_scores[i] = unified_score
                connectivity_scores[i] = connectivity
                qed_scores[i] = qed_value
                sa_scores[i] = sa_raw_score
                final_docking_scores[i] = docking_score
            else:
                # Default values for identifiers not found in valid_identifiers
                unified_scores[i] = 0
                connectivity_scores[i] = 0
                qed_scores[i] = 0
                sa_scores[i] = 0
                final_docking_scores[i] = 0

    return unified_scores, connectivity_scores, qed_scores, sa_scores, final_docking_scores

def process_wrapper(args):
    entry, ligand, posecheck_objects = args
    identifier = entry['identifier']
    pc = posecheck_objects[identifier]  # Assuming posecheck_objects pre-loaded with necessary data
    try:
        pc.load_ligands_from_mols([ligand])  # Pass the ligand as a list with one element
        clashes = pc.calculate_clashes()
        strain = pc.calculate_strain_energy()
        return identifier, {
            "clashes": clashes[0],
            "strain_energy": strain[0]
        }
    except Exception as e:
        logging.error(f"Failed to process {identifier}: {e}")
        return identifier, {"error": str(e)}

def reward_function_posecheck(mols, identifiers, posecheck_objects, ref_values, cfg):
    # Prepare the dataset for processing
    new_testdataset = [{'identifier': identifier} for identifier in identifiers]

    # Create a list of arguments for each molecule to be processed
    args_list = [(entry, mol, posecheck_objects) for entry, mol in zip(new_testdataset, mols)]

    # Optimize pool usage by defining the pool outside the function if this function is called multiple times
    with Pool(60) as pool:
        clash_strain_results = list(tqdm(pool.imap(process_wrapper, args_list), total=len(args_list)))

    # Convert results to a dictionary for quick access
    clash_strain_dict = dict(clash_strain_results)

    # Lists to store scores
    unified_scores = [0] * len(mols)
    connectivity_scores = [0] * len(mols)
    qed_scores = [0] * len(mols)
    sa_scores = [0] * len(mols)

    # Process each molecule
    for i, mol in enumerate(mols):
        identifier = identifiers[i]
        if mol is not None and mol.GetNumAtoms() > 0:
            qed_value = QED.qed(mol)
            sa_raw_score = sascorer.calculateScore(mol)
            connectivity = 1 if len(Chem.GetMolFrags(mol, asMols=True)) == 1 else 0

            result = clash_strain_dict.get(identifier, {})
            clashes = result.get("clashes", 0)
            strain_energy = result.get("strain_energy", 0)

            ref_clashes = ref_values.get(identifier, {}).get("clashes", 0)
            ref_strain_energy = ref_values.get(identifier, {}).get("strain_energy", 0)

            clash_reward = clashes - ref_clashes
            strain_reward = strain_energy - ref_strain_energy

            unified_score = qed_value + (10 - sa_raw_score) / 9 + clash_reward + strain_reward
            unified_scores[i] = unified_score
            connectivity_scores[i] = connectivity
            qed_scores[i] = qed_value
            sa_scores[i] = sa_raw_score
        else:
            unified_scores[i] = 0
            connectivity_scores[i] = 0
            qed_scores[i] = 0
            sa_scores[i] = 0

    return unified_scores, connectivity_scores, qed_scores, sa_scores

# def reward_function_docking(mols, prot_pdbqt_paths, cfg):
#     """Calculate rewards for a list of molecules based on their docking, QED, and SA scores."""
#     pdbqt_paths = mols_to_pdbqts(mols, cfg)
    
#     unified_scores = []
#     connectivity_scores = []
#     qed_scores = []
#     sa_scores = []
#     docking_scores = []

#     # Prepare tuples for docking
#     tasks = [(prot_path, lig_path, mol) for prot_path, lig_path, mol in zip(prot_pdbqt_paths, pdbqt_paths, pdbqt_mols) if mol is not None]

#     # Parallel docking computation
#     with Pool(processes=2) as pool:  # Adjust the number of processes based on your CPU
#         docking_results = list(tqdm(pool.imap(calculate_qvina_score_wrapper, tasks), total=len(tasks), desc="Docking Progress"))

#     # Preprocess docking results to handle NaNs and positive scores
#     docking_results = [0 if np.isnan(score) or score > 0 else score for score in docking_results]
#     print(docking_results)
#     # Map results back to molecules
#     docking_index = 0
#     for i, mol in enumerate(pdbqt_mols):
#         if mol is not None and mol.GetNumAtoms() > 0:
#             qed_value = QED.qed(mol)
#             sa_raw_score = sascorer.calculateScore(mol)
#             connectivity = connectivity_score(mol)

#             if pdbqt_paths[i]:  # There is a valid pdbqt path for docking
#                 docking_score = docking_results[docking_index]
#                 docking_index += 1
#             else:
#                 docking_score = 0  # Default score if docking failed

#             docking_scores.append(docking_score)
#             unified_score = calculate_unified_score(qed_value, sa_raw_score) + connectivity - docking_score

#             unified_scores.append(unified_score)
#             connectivity_scores.append(connectivity)
#             qed_scores.append(qed_value)
#             sa_scores.append(sa_raw_score)
#         else:
#             # Default values for invalid molecules
#             unified_scores.append(0)
#             connectivity_scores.append(0)
#             qed_scores.append(0)
#             sa_scores.append(0)
#             docking_scores.append(0)

#     return unified_scores, connectivity_scores, qed_scores, sa_scores, docking_scores

def connectivity_score(mol):
    """Evaluate connectivity of the molecule."""
    if len(Chem.GetMolFrags(mol, asMols=True)) == 1:
        return 1  # Reward for a single, connected molecule
    else:
        return 0  # Penalty for fragmented molecules

def reward_function(mols):
    """Calculate rewards for a list of molecules based on their QED and SA scores."""

    unified_scores = []
    connectivity_scores = []
    qed_scores= []
    sa_scores = []
    for mol in mols:
        if mol is not None:
            qed_value = QED.qed(mol)
            sa_raw_score = sascorer.calculateScore(mol)
            connectivity = connectivity_score(mol) 
            unified_score = calculate_unified_score(qed_value, sa_raw_score) + connectivity

            if unified_score is not None:
                unified_scores.append(unified_score)
                connectivity_scores.append(connectivity)
                qed_scores.append(qed_value)
                sa_scores.append(sa_raw_score)

            else:
                unified_scores.append(
                    0
                )  # Assign a default score for molecules with missing data
                connectivity_scores.append(0)
                qed_scores.append(0)
                sa_scores.append(0)

        else:
                unified_scores.append(
                    0
                )  # Assign a default score for molecules with missing data
                connectivity_scores.append(0)
                qed_scores.append(0)
                sa_scores.append(0)

    return unified_scores, connectivity_scores, qed_scores, sa_scores

# def reward_function_new(mols):
#     rewards = []
#     for mol in mols:
#         if mol is not None:
#             qed_value = QED.qed(mol)
#             sa_raw_score = sascorer.calculateScore(mol)
#             connectivity = 1 if len(Chem.GetMolFrags(mol, asMols=True)) == 1 else 0
#             sa_score_normalized = (10 - sa_raw_score) / 9
#             unified_score = (qed_value + sa_score_normalized) / 2 + connectivity 
#             rewards.append({
#                 "qed": qed_value,
#                 "sa_score": sa_raw_score,
#                 "connectivity": connectivity,
#                 "unified_score": unified_score
#             })
#         else:
#             rewards.append({"qed": 0, "sa_score": 0, "connectivity": 0, "unified_score": 0})  # default scores for invalid mols
#     return rewards
#################################

def ids_to_torch(ids):
    # allocate torch tesnor of shape (len(ids),10)
    max_len = max(len(id) for id in ids)
    ids_torch = torch.zeros(len(ids), max_len) #need to increase for crossdocked..
    for i, id in enumerate(ids):
        for j, char in enumerate(id):
            ids_torch[i, j] = ord(char)

    return ids_torch


########### RESHAPE CODE

from functools import reduce 
from operator import mul

def reshape(lst, shape):
    if len(shape) == 1:
        return lst
    n = reduce(mul, shape[1:])
    return [reshape(lst[i*n:(i+1)*n], shape[1:]) for i in range(len(lst)//n)]