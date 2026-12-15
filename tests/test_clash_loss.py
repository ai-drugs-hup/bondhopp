"""The clash term's contract: positive inside the floor, exactly zero outside, differentiable.

These run without a model or a dataset — the penalty is pure geometry, and testing it against a
synthetic pair is the only way to know the sign and the cutoff are right before a training run
spends GPU time discovering otherwise.
"""

import torch

from diffusion_hopping.data.featurization.allatom_pocket import (
    VDW_FALLBACK, VDW_RADII, contains_the_c_alpha_positions, vdw_radius_table)


def clash_penalty(lig_pos, lig_r, prot_pos, prot_r, scale):
    """The same one-sided hinge `LitConsistencyModel._clash_loss` applies, isolated for testing.

    Normalised per LIGAND atom, so the penalty for a given clash does not shrink when the pocket
    crop happens to contain more atoms."""
    diff = lig_pos[:, None, :] - prot_pos[None, :, :]
    d = torch.sqrt((diff ** 2).sum(-1) + 1e-8)
    floor = scale * (lig_r[:, None] + prot_r[None, :])
    return ((floor - d).clamp(min=0.0) ** 2).sum() / lig_pos.shape[0]


def _carbon_pair(separation):
    lig = torch.tensor([[0.0, 0.0, 0.0]], requires_grad=True)
    prot = torch.tensor([[separation, 0.0, 0.0]])
    r = torch.tensor([VDW_RADII[6]])
    return lig, r, prot, r


def test_penalty_is_positive_inside_the_floor():
    # Two carbons at 1.0 A: floor is 0.75 * (1.70 + 1.70) = 2.55 A, so this is deep overlap.
    lig, lig_r, prot, prot_r = _carbon_pair(1.0)
    loss = clash_penalty(lig, lig_r, prot, prot_r, scale=0.75)
    assert loss.item() > 0.0


def test_penalty_is_exactly_zero_beyond_the_floor():
    # 3.0 A exceeds the 2.55 A floor, so a comfortable contact must cost nothing at all.
    lig, lig_r, prot, prot_r = _carbon_pair(3.0)
    loss = clash_penalty(lig, lig_r, prot, prot_r, scale=0.75)
    assert loss.item() == 0.0


def test_penalty_increases_as_atoms_approach():
    losses = [clash_penalty(*_carbon_pair(sep), scale=0.75).item() for sep in (2.5, 2.0, 1.5, 1.0)]
    assert losses == sorted(losses), f"penalty must grow as atoms close: {losses}"


def test_gradient_is_finite_and_pushes_atoms_apart():
    lig, lig_r, prot, prot_r = _carbon_pair(1.0)
    clash_penalty(lig, lig_r, prot, prot_r, scale=0.75).backward()
    g = lig.grad
    assert torch.isfinite(g).all(), "gradient must be finite inside the floor"
    # The protein atom sits at +x, so descending the loss must move the ligand toward -x,
    # i.e. the gradient's x-component is positive.
    assert g[0, 0].item() > 0.0, f"gradient should separate the pair, got {g.tolist()}"


def test_no_gradient_outside_the_floor():
    lig, lig_r, prot, prot_r = _carbon_pair(3.0)
    clash_penalty(lig, lig_r, prot, prot_r, scale=0.75).backward()
    assert torch.allclose(lig.grad, torch.zeros_like(lig.grad))


def test_radius_table_matches_the_dict_and_falls_back_to_carbon():
    table = vdw_radius_table()
    for z, r in VDW_RADII.items():
        assert abs(table[z].item() - r) < 1e-6
    assert abs(table[99].item() - VDW_FALLBACK) < 1e-6  # unlisted element -> carbon


def test_radii_differ_by_element_so_the_floor_is_not_flat():
    # The whole point of scale*(r_i+r_j) over a flat cutoff: iodine must get more room than nitrogen.
    table = vdw_radius_table()
    assert table[53] > table[7]


def test_self_check_accepts_a_contained_subset():
    all_atom = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    c_alpha = torch.tensor([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    ok, worst = contains_the_c_alpha_positions(all_atom, c_alpha)
    assert ok and worst < 1e-6


def test_self_check_rejects_a_shifted_pocket():
    # A crop mismatch or a frame error shows up exactly like this, and must not pass silently.
    all_atom = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    c_alpha = torch.tensor([[0.0, 0.0, 5.0]])
    ok, worst = contains_the_c_alpha_positions(all_atom, c_alpha)
    assert not ok and worst > 1.0
