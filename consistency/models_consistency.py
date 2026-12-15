from dataclasses import dataclass
import math
from typing import Any, Callable, Iterable, Optional, Union

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from tqdm import tqdm

from diffusion_hopping.compat.lazy_openbabel import openbabel
from diffusion_hopping.model import util as util

def timesteps_schedule(
    current_training_step: int,
    total_training_steps: int,
    initial_timesteps: int = 2,
    final_timesteps: int = 150,
    exponential: bool = False,
) -> int:
    """Implements the proposed timestep discretization schedule.

    Parameters
    ----------
    current_training_step : int
        Current step in the training loop.
    total_training_steps : int
        Total number of steps the model will be trained for.
    initial_timesteps : int, default=2
        Timesteps at the start of training.
    final_timesteps : int, default=150
        Timesteps at the end of training.

    Returns
    -------
    int
        Number of timesteps at the current point in training.
    """
    if exponential:
        # iCT (Song & Dhariwal 2023, Eq 9) exponential doubling curriculum:
        # N(k) = min(s0 * 2^floor(k/K'), s1) + 1,  K' = floor(K / (log2(s1/s0) + 1))
        s0, s1 = initial_timesteps, final_timesteps
        k_prime = max(1, math.floor(total_training_steps / (math.log2(s1 / s0) + 1)))
        return min(s0 * (2 ** math.floor(current_training_step / k_prime)), s1) + 1

    # original CT (Song et al. 2023) sqrt curriculum
    num_timesteps = (final_timesteps + 1) ** 2 - initial_timesteps**2

    num_timesteps = current_training_step * num_timesteps / total_training_steps

    num_timesteps = math.ceil(math.sqrt(num_timesteps + initial_timesteps**2) - 1)


    return num_timesteps + 1

def karras_schedule(
    num_timesteps: int,
    sigma_min: float = 0.002,
    sigma_max: float = 80.0,
    rho: float = 7.0,
    device: torch.device = None,
) -> Tensor:
    """Implements the karras schedule that controls the standard deviation of
    noise added.

    Parameters
    ----------
    num_timesteps : int
        Number of timesteps at the current point in training.
    sigma_min : float, default=0.002
        Minimum standard deviation.
    sigma_max : float, default=80.0
        Maximum standard deviation
    rho : float, default=7.0
        Schedule hyper-parameter.
    device : torch.device, default=None
        Device to generate the schedule/sigmas/boundaries/ts on.

    Returns
    -------
    Tensor
        Generated schedule/sigmas/boundaries/ts.
    """
    rho_inv = 1.0 / rho
    # Clamp steps to 1 so that we don't get nans
    steps = torch.arange(num_timesteps, device=device) / max(num_timesteps - 1, 1)
    sigmas = sigma_min**rho_inv + steps * (
        sigma_max**rho_inv - sigma_min**rho_inv
    )
    sigmas = sigmas**rho

    return sigmas


def warp_sigma_bond(
    sigma: Tensor,
    beta: float = 1.0,
    sigma_min: float = 0.002,
    sigma_max: float = 80.0,
    rho: float = 7.0,
) -> Tensor:
    """Monotone power warp of a Karras noise level (`beta=1.0` is the identity)."""
    if beta == 1.0:
        return sigma
    rho_inv = 1.0 / rho
    smin, smax = sigma_min ** rho_inv, sigma_max ** rho_inv
    u = ((sigma ** rho_inv - smin) / (smax - smin)).clamp(0.0, 1.0)
    u_e = u ** beta
    return (smin + u_e * (smax - smin)) ** rho


def build_bond_onehot_dense(refs, mol_idx: Tensor, num_bond_classes: int) -> Tensor:
    """Build dense [L, L, num_bond_classes] one-hot bond tensor over masked ligand atoms (channel 0 = none)."""
    device = mol_idx.device
    n_mol = len(refs)
    counts = torch.bincount(mol_idx, minlength=n_mol)
    offsets = torch.zeros(n_mol, dtype=torch.long, device=device)
    offsets[1:] = torch.cumsum(counts, 0)[:-1]
    L = mol_idx.shape[0]
    A = torch.zeros(L, L, dtype=torch.long, device=device)  # block-diagonal bond classes
    BT = {Chem.BondType.SINGLE: 1, Chem.BondType.DOUBLE: 2,
          Chem.BondType.TRIPLE: 3, Chem.BondType.AROMATIC: 4}
    off = offsets.tolist()
    for g, m in enumerate(refs):
        if m is None:
            continue
        base = off[g]
        for b in m.GetBonds():
            a, bb = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            c = BT.get(b.GetBondType(), 1)
            A[base + a, base + bb] = c
            A[base + bb, base + a] = c
    return F.one_hot(A, num_bond_classes).float()  # [L, L, B]


def symmetric_bond_noise(L: int, num_bond_classes: int, device) -> Tensor:
    """Symmetric Gaussian noise for the bond tensor: eps[i,j] == eps[j,i], zero diagonal, unit
    variance off-diagonal. Bonds are undirected, so the noised input e_{t,ij} must stay symmetric."""
    e = torch.randn(L, L, num_bond_classes, device=device)
    triu = torch.triu(torch.ones(L, L, dtype=torch.bool, device=device), diagonal=1)
    sym = torch.zeros_like(e)
    sym[triu] = e[triu]
    return sym + sym.transpose(0, 1)


def bonds_to_dense_onehot(bond_out, L: int, num_bond_classes: int) -> Tensor:
    """Convert pairwise bond logits [P, C] and pair indices [2, P] into a symmetrized dense [L, L, C] one-hot tensor."""
    logits, pairs = bond_out
    dense = logits.new_zeros((L, L, num_bond_classes))
    if pairs is None:
        return dense
    oh = F.one_hot(logits.argmax(dim=-1), num_bond_classes).to(dense.dtype)  # [P,C]
    i, j = pairs[0], pairs[1]
    dense[i, j] = oh
    dense[j, i] = oh
    return dense


def skip_scaling(
    sigma: Tensor, sigma_data: float = 0.5, sigma_min: float = 0.002
) -> Tensor:
    """Computes the scaling value for the residual connection.

    Parameters
    ----------
    sigma : Tensor
        Current standard deviation of the noise.
    sigma_data : float, default=0.5
        Standard deviation of the data.
    sigma_min : float, default=0.002
        Minimum standard deviation of the noise from the karras schedule.

    Returns
    -------
    Tensor
        Scaling value for the residual connection.
    """
    return sigma_data**2 / ((sigma - sigma_min) ** 2 + sigma_data**2)


def output_scaling(
    sigma: Tensor, sigma_data: float = 0.5, sigma_min: float = 0.002
) -> Tensor:
    """Computes the scaling value for the model's output.

    Parameters
    ----------
    sigma : Tensor
        Current standard deviation of the noise.
    sigma_data : float, default=0.5
        Standard deviation of the data.
    sigma_min : float, default=0.002
        Minimum standard deviation of the noise from the karras schedule.

    Returns
    -------
    Tensor
        Scaling value for the model's output.
    """
    return (sigma_data * (sigma - sigma_min)) / (sigma_data**2 + sigma**2) ** 0.5


def pad_dims_like(x: Tensor, other: Tensor) -> Tensor:
    """Pad dimensions of tensor `x` to match the shape of tensor `other`.

    Parameters
    ----------
    x : Tensor
        Tensor to be padded.
    other : Tensor
        Tensor whose shape will be used as reference for padding.

    Returns
    -------
    Tensor
        Padded tensor with the same shape as other.
    """
    ndim = other.ndim - x.ndim
    return x.view(*x.shape, *((1,) * ndim))


def disable_obabel_and_rdkit_logging():
    """Silence RDKit and OpenBabel logging (no-op if OpenBabel Python bindings are unavailable)."""
    RDLogger.DisableLog("rdApp.*")
    try:
        openbabel.obErrorLog.SetOutputLevel(0)
        openbabel.obErrorLog.StopLogging()
        message_handler = openbabel.OBMessageHandler()
        message_handler.SetOutputLevel(0)
    except ImportError:
        # No bindings here. Nothing to silence, and nothing that needs them will run.
        pass


def model_forward_wrapper(
    model: nn.Module,
    x: Tensor,
    mask: Tensor,
    sigma: Tensor,
    sigma_data: float = 0.5,
    sigma_min: float = 0.002,
    return_bonds: bool = False,
    **kwargs: Any,
) -> Tensor:
    """Wrapper for the model call to ensure that the residual connection and scaling
    for the residual and output values are applied.

    Parameters
    ----------
    model : nn.Module
        Model to call.
    x : Tensor
        Input to the model, e.g: the noisy samples.
    sigma : Tensor
        Standard deviation of the noise. Normally referred to as t.
    sigma_data : float, default=0.5
        Standard deviation of the data.
    sigma_min : float, default=0.002
        Minimum standard deviation of the noise.
    **kwargs : Any
        Extra arguments to be passed during the model call.

    Returns
    -------
    Tensor
        Scaled output from the model with the residual connection applied.
    """
    c_skip = skip_scaling(sigma, sigma_data, sigma_min)
    c_out = output_scaling(sigma, sigma_data, sigma_min)

    c_skip = pad_dims_like(c_skip, pad_dims_like(sigma, x["ligand"].x[mask].to(dtype=torch.float)))
    c_out = pad_dims_like(c_out, pad_dims_like(sigma, x["ligand"].x[mask].to(dtype=torch.float)))
    
    out = model.consistency_model.estimator(x, sigma, mask)
    # estimator returns (x, pos) normally, or (x, pos, (bond_logits, bond_pairs)) when predict_bonds.
    if len(out) == 3:
        x_final_ligand_ligand_mask, pos_out_ligand_ligand_mask, bond_out = out
    else:
        x_final_ligand_ligand_mask, pos_out_ligand_ligand_mask = out
        bond_out = None
    scaled_x = c_skip * x['ligand'].x[mask] + c_out * x_final_ligand_ligand_mask
    scaled_pos = c_skip * x['ligand'].pos[mask] + c_out * pos_out_ligand_ligand_mask
    # Bond logits are classification outputs -> NOT scaled by c_skip/c_out. Returned raw.
    if return_bonds:
        return scaled_x, scaled_pos, bond_out
    return scaled_x, scaled_pos

@dataclass
class ConsistencyTrainingOutput:
    """Type of the output of the (Improved)ConsistencyTraining.__call__ method.

    Attributes
    ----------
    predicted : Tensor
        Predicted values.
    target : Tensor
        Target values.
    num_timesteps : int
        Number of timesteps at the current point in training from the timestep discretization schedule.
    sigmas : Tensor
        Standard deviations of the noise.
    loss_weights : Optional[Tensor], default=None
        Weighting for the Improved Consistency Training loss.
    """

    predicted: Tensor
    target: Tensor
    num_timesteps: int
    sigmas: Tensor
    loss_weights: Optional[Tensor] = None

class ConsistencyTraining_DiffHopp:
    """Implements the Consistency Training algorithm proposed in the paper.

    Parameters
    ----------
    sigma_min : float, default=0.002
        Minimum standard deviation of the noise.
    sigma_max : float, default=80.0
        Maximum standard deviation of the noise.
    rho : float, default=7.0
        Schedule hyper-parameter.
    sigma_data : float, default=0.5
        Standard deviation of the data.
    initial_timesteps : int, default=2
        Schedule timesteps at the start of training.
    final_timesteps : int, default=150
        Schedule timesteps at the end of training.
    """

    def __init__(
        self,
        sigma_min: float = 0.002,
        sigma_max: float = 80.0,
        rho: float = 7.0,
        sigma_data: float = 0.5,
        initial_timesteps: int = 2,
        final_timesteps: int = 150,
        use_ict: bool = False,
        p_mean: float = -1.1,
        p_std: float = 2.0,
        bond_input: bool = False,
        bond_sigma_beta: float = 1.0,
    ) -> None:
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.rho = rho
        self.sigma_data = sigma_data
        self.initial_timesteps = initial_timesteps
        self.final_timesteps = final_timesteps
        self.bond_input = bond_input
        self.bond_sigma_beta = bond_sigma_beta
        # iCT (Song & Dhariwal 2023): exponential curriculum + lognormal noise sampling +
        # loss weighting. p_mean/p_std parameterise the lognormal noise-level distribution.
        self.use_ict = use_ict
        self.p_mean = p_mean
        self.p_std = p_std

    def __call__(
        self,
        student_model: nn.Module,
        teacher_model: nn.Module,
        x_0: Tensor,
        current_training_step: int,
        total_training_steps: int,
        **kwargs: Any,
    ) -> ConsistencyTrainingOutput:
        """Runs one step of the consistency training algorithm.

        Parameters
        ----------
        student_model : nn.Module
            Model that is being trained.
        teacher_model : nn.Module
            An EMA of the student model.
        x : Tensor
            Clean data.
        current_training_step : int
            Current step in the training loop.
        total_training_steps : int
            Total number of steps in the training loop.
        **kwargs : Any
            Additional keyword arguments to be passed to the models.

        Returns
        -------
        ConsistencyTrainingOutput
            The predicted and target values for computing the loss as well as sigmas (noise levels).
        """
        device = x_0["ligand"].x.device
        num_timesteps = timesteps_schedule(
            current_training_step,
            total_training_steps,
            self.initial_timesteps,
            self.final_timesteps,
            exponential=self.use_ict,
        )
        sigmas = karras_schedule(
            num_timesteps, self.sigma_min, self.sigma_max, self.rho, device
        )

        mask = student_model.consistency_model.get_mask(x_0)
        x_0 = student_model.consistency_model.centered_complex(x_0, mask)
        x_0 = student_model.consistency_model.normalize(x_0)

        if self.use_ict and num_timesteps > 2:
            # iCT lognormal noise-level sampling (Eq 10): emphasise small sigma where the fine
            # geometry lives. Bin prob over adjacent sigma pairs via the erf of the lognormal CDF.
            log_sig = torch.log(sigmas)
            erf_hi = torch.erf((log_sig[1:] - self.p_mean) / (math.sqrt(2.0) * self.p_std))
            erf_lo = torch.erf((log_sig[:-1] - self.p_mean) / (math.sqrt(2.0) * self.p_std))
            probs = (erf_hi - erf_lo).clamp(min=1e-20)  # length num_timesteps-1, indices 0..N-2
            t = torch.multinomial(probs, x_0.num_graphs, replacement=True).to(device)
        else:
            t = torch.randint(0, num_timesteps - 1, (x_0.num_graphs,), device=device)

        x_masked_float = x_0["ligand"].x[mask].to(dtype=torch.float)
        x_eps = torch.randn_like(x_masked_float, device=device)
        pos_eps = util.centered_batch(
            torch.randn_like(x_0["ligand"].pos[mask], device=device),
            x_0["ligand"].batch[mask],
            dim_size=x_0.num_graphs,
        )  # shape: (masked_nodes, 3)

        if isinstance(t, torch.Tensor) and torch.numel(t) > 1:
            t = t[x_0["ligand"].batch[mask]]  # shape: (masked_nodes, 1)
        current_sigmas = sigmas[t]
        next_sigmas = sigmas[t + 1]

        current_sigmas= current_sigmas.unsqueeze(-1)
        next_sigmas = next_sigmas.unsqueeze(-1)

        # iCT loss weighting lambda(sigma_i) = 1/(sigma_{i+1} - sigma_i): up-weights small-sigma
        # (adjacent gaps shrink at low sigma), i.e. the fine bonding geometry. Per-node, shape
        # (masked_nodes, 1). None when not using iCT (uniform weighting downstream).
        loss_weights = 1.0 / (next_sigmas - current_sigmas).clamp(min=1e-8) if self.use_ict else None

        # Optional bond-input conditioning on ligand-ligand edges.
        bond_e_next = bond_e_cur = None
        if self.bond_input:
            assert bool(mask.all()), "bond_input requires condition_on_fg=false (mask all-True)"
            num_bc = student_model.consistency_model.estimator.num_bond_classes
            mol_idx = x_0["ligand"].batch[mask]
            e0 = build_bond_onehot_dense(x_0["ligand"].ref, mol_idx, num_bc)          # [L,L,B]
            eps_e = symmetric_bond_noise(e0.shape[0], num_bc, device)                 # [L,L,B]
            sig_next_e = warp_sigma_bond(next_sigmas.squeeze(-1), self.bond_sigma_beta,
                                         self.sigma_min, self.sigma_max, self.rho)     # [L]
            sig_cur_e = warp_sigma_bond(current_sigmas.squeeze(-1), self.bond_sigma_beta,
                                        self.sigma_min, self.sigma_max, self.rho)      # [L]
            bond_e_next = e0 + sig_next_e[:, None, None] * eps_e
            bond_e_cur = e0 + sig_cur_e[:, None, None] * eps_e

        x_t = x_0.clone()
        # Convert the destination tensor to float if it's not already
        x_t["ligand"].x = x_t["ligand"].x.to(dtype=torch.float)
        x_t["ligand"].pos = x_t["ligand"].pos.to(dtype=torch.float)
        x_t["protein"].x = x_t["protein"].x.to(dtype=torch.float)
        x_t["protein"].pos = x_t["protein"].pos.to(dtype=torch.float)

        # Now perform the operation
        x_t["ligand"].x[mask] = (
            x_t["ligand"].x[mask].to(dtype=torch.float) + 
            pad_dims_like(next_sigmas, x_t["ligand"].x[mask].to(dtype=torch.float)) * x_eps
        )
        # Now perform the operation
        x_t["ligand"].pos[mask] = (
            x_t["ligand"].pos[mask].to(dtype=torch.float) + 
            pad_dims_like(next_sigmas, x_t["ligand"].pos[mask].to(dtype=torch.float)) * pos_eps
        )
        if bond_e_next is not None:
            x_t["ligand"].bond_e_input = bond_e_next
        next_x, next_pos, next_bonds = model_forward_wrapper(student_model, x_t, mask, next_sigmas, self.sigma_data, self.sigma_min, return_bonds=True)

        with torch.no_grad():

            x_t_1 = x_0.clone()
            x_t_1["ligand"].x = x_t_1["ligand"].x.to(dtype=torch.float)
            x_t_1["ligand"].pos = x_t_1["ligand"].pos.to(dtype=torch.float)
            x_t_1["protein"].x = x_t_1["protein"].x.to(dtype=torch.float)
            x_t_1["protein"].pos = x_t_1["protein"].pos.to(dtype=torch.float)
            x_t_1["ligand"].x[mask] = (
                x_t_1["ligand"].x[mask].to(dtype=torch.float) + 
                pad_dims_like(current_sigmas, x_t_1["ligand"].x[mask].to(dtype=torch.float)) * x_eps
            )
            x_t_1["ligand"].pos[mask] = (
                x_t_1["ligand"].pos[mask].to(dtype=torch.float) + 
                pad_dims_like(current_sigmas, x_t_1["ligand"].pos[mask].to(dtype=torch.float)) * pos_eps
            )
            if bond_e_cur is not None:
                x_t_1["ligand"].bond_e_input = bond_e_cur
            current_x, current_pos = model_forward_wrapper(teacher_model, x_t_1, mask, current_sigmas, self.sigma_data, self.sigma_min)

        return ConsistencyTrainingOutput(next_x, current_x, num_timesteps, sigmas, loss_weights), ConsistencyTrainingOutput(next_pos, current_pos, num_timesteps, sigmas, loss_weights), next_bonds

class ConsistencySamplingAndEditing_DiffHopp:
    """Implements the Consistency Sampling and Zero-Shot Editing algorithms.

    Parameters
    ----------
    sigma_min : float, default=0.002
        Minimum standard deviation of the noise.
    sigma_data : float, default=0.5
        Standard deviation of the data.
    """

    def __init__(
        self,
        sigma_min: float = 0.002,
        sigma_max: float = 80.0,
        rho: float = 7.0,
        sigma_data: float = 0.5,
        initial_timesteps: int = 2,
        final_timesteps: int = 150,
    ) -> None:
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.rho = rho
        self.sigma_data = sigma_data
        self.initial_timesteps = initial_timesteps
        self.final_timesteps = final_timesteps
    def __call__(
        self,
        model: nn.Module,
        x_0: Tensor,
        sigmas: Iterable[Union[Tensor, float]],
        mask: Optional[Tensor] = None,
        transform_fn: Callable[[Tensor], Tensor] = lambda x: x,
        inverse_transform_fn: Callable[[Tensor], Tensor] = lambda x: x,
        start_from_y: bool = False,
        add_initial_noise: bool = True,
        clip_denoised: bool = False,
        verbose: bool = False,
        return_bonds: bool = False,
        **kwargs: Any,
    ) -> Tensor:
        """Run the consistency sampling loop over decreasing noise levels `sigmas`.

        Parameters
        ----------
        model : nn.Module
            Consistency model to sample from.
        x_0 : HeteroData
            Reference pocket-ligand complex batch providing pocket context and ligand size.
        sigmas : Iterable[Union[Tensor, float]]
            Decreasing noise levels from `sigma_max` to `sigma_min`.
        return_bonds : bool, default=False
            If True, also return `(bond_logits, bond_pairs)` predicted at `sigmas[-1]`.

        Returns
        -------
        list[HeteroData] or tuple[list[HeteroData], tuple]
            Denormalized, uncentered complexes across steps (and optional final bond predictions).
        """
        device = x_0["ligand"].x.device

        mask = model.consistency_model.get_mask(x_0)
        mean = util.scatter_mean(
            x_0["ligand"].pos[mask],
            x_0["ligand"].batch[mask],
            dim=0,
            dim_size=x_0.num_graphs,
        )
        # 1. center and normalize
        x_0 = model.consistency_model.centered_complex(x_0, mask)
        x_0 = model.consistency_model.normalize(x_0)

        # 2. initialize from Gaussian noise and iterate through decreasing sigmas
        with torch.no_grad():
            x = x_0.clone()
            sigma = sigmas[0]
            sigma = torch.full((x["ligand"].x[mask].shape[0],), sigma, dtype=torch.float, device=device)
            x["protein"].x = x["protein"].x.to(dtype=torch.float)
            x["protein"].pos = x["protein"].pos.to(dtype=torch.float)
            x["ligand"].x[mask] = torch.randn_like(x_0["ligand"].x[mask], device=device)

            # Initialise ligand positions from centered Gaussian noise prior to the sampling loop.
            x["ligand"].pos[mask] = util.centered_batch(
                torch.randn_like(x["ligand"].pos[mask], device=device),
                x["ligand"].batch[mask],
                dim_size=x.num_graphs,
            )
            do_bond_fb = getattr(model.consistency_model.estimator, "bond_input", False)
            num_bc = getattr(model.consistency_model.estimator, "num_bond_classes", 5)
            bond_dense = None

            def _fwd(sig):
                if do_bond_fb:
                    sx, sp, bo = model_forward_wrapper(
                        model, x, mask, sig.unsqueeze(-1), self.sigma_data, self.sigma_min, return_bonds=True
                    )
                    return sx, sp, bonds_to_dense_onehot(bo, x["ligand"].x[mask].shape[0], num_bc)
                sx, sp = model_forward_wrapper(model, x, mask, sig.unsqueeze(-1), self.sigma_data, self.sigma_min)
                return sx, sp, None

            x["ligand"].x[mask], x["ligand"].pos[mask], bond_dense = _fwd(sigma)
            x_list = [model.consistency_model.uncentered_complex(model.consistency_model.denormalize(x.detach()), mean=mean)]

            for stp, sigma in tqdm(enumerate(sigmas[:-1]), desc='Processing', total=len(sigmas) - 1):
                sigma = torch.full((x["ligand"].x[mask].shape[0],), sigma, dtype=torch.float, device=device)

                x_eps = torch.randn_like(x["ligand"].x[mask])
                pos_eps = util.centered_batch(
                    torch.randn_like(x["ligand"].pos[mask]),
                    x["ligand"].batch[mask],
                    dim_size=x.num_graphs,
                )
                x["ligand"].x[mask] = (
                    x["ligand"].x[mask].to(dtype=torch.float)
                    + pad_dims_like((sigma**2 - self.sigma_min**2) ** 0.5, x["ligand"].x[mask].to(dtype=torch.float)) * x_eps
                )
                x["ligand"].pos[mask] = (
                    x["ligand"].pos[mask].to(dtype=torch.float)
                    + pad_dims_like((sigma**2 - self.sigma_min**2) ** 0.5, x["ligand"].pos[mask].to(dtype=torch.float)) * pos_eps
                )

                if do_bond_fb and bond_dense is not None:
                    x["ligand"].bond_e_input = bond_dense
                x["ligand"].x[mask], x["ligand"].pos[mask], bond_dense = _fwd(sigma)

                x["ligand"].pos[mask] = util.centered_batch(
                    x["ligand"].pos[mask],
                    x["ligand"].batch[mask],
                    dim_size=x.num_graphs,
                )
                x_list.append(model.consistency_model.uncentered_complex(model.consistency_model.denormalize(x.detach()), mean=mean))
        # Predict bond classes for the final generated molecule at sigma_min (does not mutate x).
        if return_bonds:
            final_sigma = torch.full(
                (x["ligand"].x[mask].shape[0],), float(sigmas[-1]), dtype=torch.float, device=device
            )
            _, _, bond_out = model_forward_wrapper(
                model, x, mask, final_sigma.unsqueeze(-1), self.sigma_data, self.sigma_min, return_bonds=True
            )
            return x_list, bond_out
        return x_list


def get_grad_norm(
    optimizer: torch.optim.Optimizer, norm_type: float = 2.0
) -> torch.Tensor:
    """
    Adapted from: https://pytorch.org/docs/stable/_modules/torch/nn/utils/clip_grad.html#clip_grad_norm_
    """
    parameters = [p for g in optimizer.param_groups for p in g["params"]]
    if isinstance(parameters, torch.Tensor):
        parameters = [parameters]
    parameters = [p for p in parameters if p.grad is not None]

    norm_type = float(norm_type)

    if len(parameters) == 0:
        return torch.tensor(0.0)

    device = parameters[0].grad.device

    total_norm = torch.norm(
        torch.stack(
            [torch.norm(p.grad.detach(), norm_type).to(device) for p in parameters]
        ),
        norm_type,
    )

    return total_norm
