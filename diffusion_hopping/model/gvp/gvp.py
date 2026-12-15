import math
from typing import Tuple, Union

from numpy import float32
import torch
import torch.nn as nn
import torch.nn.functional as F

s_V = Tuple[torch.Tensor, torch.Tensor]


# Relevant papers:
# [1] B. Jing, S. Eismann, P. Suriana, R. J. L. Townshend, and R. O. Dror,
#     "Learning from Protein Structure with Geometric Vector Perceptrons,"
#     in Proc. Int. Conf. Learn. Represent. (ICLR), 2021.
# [2] B. Jing, S. Eismann, P. N. Soni, and R. O. Dror,
#     "Equivariant Graph Neural Networks for 3D Macromolecular Structure,"
#     arXiv preprint arXiv:2106.03843, 2021.
class GVP(nn.Module):
    def __init__(
        self,
        in_dims: Tuple[int, int],
        out_dims: Tuple[int, int],
        activations=(F.relu, torch.sigmoid),
        vector_gate: bool = False,
        eps: float = 1e-4,
    ) -> None:
        super().__init__()

        in_scalar, in_vector = in_dims
        out_scalar, out_vector = out_dims
        self.sigma, self.sigma_plus = activations

        if self.sigma is None:
            self.sigma = nn.Identity()
        if self.sigma_plus is None:
            self.sigma_plus = nn.Identity()

        self.v = in_vector
        self.mu = out_vector
        self.n = in_scalar
        self.m = out_scalar
        self.vector_gate = vector_gate

        self.h = max(in_vector, out_vector) if in_vector > 0 else 0
        self.W_h = None
        self.W_mu = None

        if in_vector > 0:
            self.W_h = nn.Parameter(torch.empty((self.h, in_vector)))
            if out_vector > 0:
                self.W_mu = nn.Parameter(torch.empty((out_vector, self.h)))

        self.W_m = nn.Linear((self.h if in_vector > 0 else 0) + in_scalar, out_scalar)

        if vector_gate and out_vector > 0:
            self.sigma_g = nn.Sigmoid()
            self.W_g = nn.Linear(out_scalar, out_vector)

        self.eps = eps
        self.reset_parameters()

    def reset_parameters(self):
        torch.manual_seed(42)
        if self.W_h is not None:
            torch.nn.init.kaiming_uniform_(self.W_h, a=math.sqrt(5))
            self.W_h = self.W_h.to(torch.float32)
        if self.W_mu is not None:
            torch.nn.init.kaiming_uniform_(self.W_mu, a=math.sqrt(5))
            self.W_mu = self.W_mu.to(torch.float32)

        self.W_m.reset_parameters()
        if self.vector_gate and self.mu > 0:
            self.W_g.reset_parameters()
        torch.cuda.manual_seed_all(42)
    def forward(self, x: Union[torch.Tensor, s_V]) -> Union[torch.Tensor, s_V]:
        """Geometric vector perceptron"""
        if self.v > 0:
            s, V = x
        else:
            s = x[0] if isinstance(x, tuple) else x
            V = torch.empty((s.shape[0], 0, 3), device=s.device, dtype=s.dtype)

        assert (
            s.shape[-1] == self.n
        ), f"{s.shape[-1]} != {self.n} Scalar dimension mismatch"
        assert (
            V.shape[-2] == self.v
        ), f" {V.shape[-2]} != {self.v} Vector dimension mismatch"
        assert V.shape[0] == s.shape[0], "Batch size mismatch"
        if self.v > 0:
            V_h = (self.W_h @ V).to(torch.float32)
            s_h = torch.clip(torch.norm(V_h, dim=-1), min=self.eps)
            s_hn = torch.cat([s, s_h], dim=-1)
            s_m = self.W_m(s_hn).to(torch.float32)
        else:
            V_h = None
            s_m = self.W_m(s).to(torch.float32)
        s_dash = self.sigma(s_m)
        if self.mu > 0:
            if self.v > 0:
                V_mu = (self.W_mu @ V_h).to(torch.float32)
                if self.vector_gate:
                    V_dash = self.sigma_g(self.W_g(self.sigma_plus(s_m)))[..., None] * V_mu
                else:
                    v_mu = torch.clip(torch.norm(V_mu, dim=-1, keepdim=True), min=self.eps)
                    V_dash = self.sigma_plus(v_mu) * V_mu
            else:
                V_dash = torch.zeros(
                    (s_dash.shape[0], self.mu, 3),
                    device=s_dash.device,
                    dtype=s_dash.dtype,
                )
        
        return (s_dash, V_dash) if self.mu > 0 else s_dash
