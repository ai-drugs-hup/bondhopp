"""Molecule generation with the EVALUATION sampler, for a pocket batch built by SizePool.

This is the sampler the paper describes: `ConsistencySamplingAndEditing_DiffHopp`
(consistency/models_consistency.py), called exactly as pipelines/consistency/evaluate_pretrain_testset.py calls it:
a decreasing Karras schedule of `horizon` levels, `return_bonds` on when the model has a bond head, and molecules
built from the LAST state with `model.molecule_builder`. One batch of 16 graphs costs horizon + 1 forward passes
(pre-pass at sigma[0], horizon - 1 loop steps, and the final bond read-out when the model has a bond head).

Unlike utils.rl_training_utils.sample_from_cm, the sampler centres and normalises the complex ITSELF and returns
its states already uncentred, so the batch handed in is the RAW SizePool batch (donor ligand in the receptor's
crystal frame) and the molecules come back in that same frame. Centring the batch first, as the legacy rollout
does, would be undone by the sampler and then redone on top of it; the caller must not shift the molecules back.
"""
import logging

import torch

from consistency.models_consistency import ConsistencySamplingAndEditing_DiffHopp

log = logging.getLogger(__name__)

SAMPLER_NAME = "ConsistencySamplingAndEditing_DiffHopp"


def forward_passes(horizon, has_bonds):
    """Network evaluations per batch: pre-pass + (horizon - 1) loop steps + the bond read-out, if any."""
    return 1 + (horizon - 1) + (1 if has_bonds else 0)


def sample_molecules(model, batch, sigmas, mcfg, horizon):
    """One molecule (or None) per graph of `batch`, in the receptor's crystal frame.

    `sigmas` is the decreasing schedule (list), `mcfg` carries sigma_min/sigma_max/rho/sigma_data.
    """
    cm = model.consistency_model
    # The legacy rollout built molecules from NORMALISED states, the evaluation sampler builds them from
    # DENORMALISED ones. They give the same molecule only if positions are not rescaled (pos_norm 1) and the
    # atom-type argmax is unchanged: x_norm may be any positive scale, x_bias must be 0.
    if float(cm.pos_norm) != 1.0 or float(cm.x_bias) != 0.0 or float(cm.x_norm) <= 0.0:
        raise RuntimeError(f"pos_norm={cm.pos_norm}, x_norm={cm.x_norm}, x_bias={cm.x_bias}: legacy and "
                           f"evaluation molecules would not decode to the same atoms and coordinates")
    has_bonds = bool(getattr(cm.estimator, "predict_bonds", False))
    sampler = ConsistencySamplingAndEditing_DiffHopp(
        sigma_min=mcfg.sigma_min, sigma_max=mcfg.sigma_max, rho=mcfg.rho, sigma_data=mcfg.sigma_data,
        final_timesteps=horizon)
    batch["ligand"].x = batch["ligand"].x.float()
    batch["ligand"].pos = batch["ligand"].pos.float()
    model.eval()
    with torch.no_grad():
        out = sampler(model, batch, sigmas, return_bonds=has_bonds)
    states = out[0] if has_bonds else out
    return model.molecule_builder(states[-1])
