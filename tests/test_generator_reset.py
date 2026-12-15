"""Building a layer of the network resets torch's random generator, so a seed set before the network is built has no effect.

README.md ("What the benchmark parts compare, and what agreement means") and scripts/run_benchmark.sh say that the sampler of the
evaluator starts from the same noise in every run. That rests on the two constructors tested here. If a change removed the reset,
the released numbers would stop being reproduced molecule by molecule, and those documents would no longer be true.
"""
import torch

from diffusion_hopping.model.gvp.dropout import GVPDropout
from diffusion_hopping.model.gvp.gvp import GVP


def _state_after_build(seed, build):
    torch.manual_seed(seed)
    build()
    return torch.get_rng_state().clone()


def test_building_a_gvp_layer_resets_the_generator():
    def build():
        GVP((8, 4), (8, 4))

    assert torch.equal(_state_after_build(1, build), _state_after_build(2, build))


def test_building_a_dropout_layer_resets_the_generator():
    def build():
        GVPDropout(0.1)

    assert torch.equal(_state_after_build(1, build), _state_after_build(2, build))


def test_a_seed_set_after_the_build_still_works():
    GVP((8, 4), (8, 4))
    torch.manual_seed(3)
    first = torch.rand(4)
    torch.manual_seed(3)
    assert torch.equal(first, torch.rand(4))
