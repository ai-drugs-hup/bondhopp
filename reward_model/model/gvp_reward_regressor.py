from typing import Tuple

import torch
from torch import nn
from torch_geometric.data import Data
from torch_geometric.nn import global_mean_pool

from diffusion_hopping.model.gvp.gvp_model import GVPNetwork


class GVPRewardRegressor(nn.Module):
    """3D molecular reward regressor backed by TurboHopp's GVP layers."""

    def __init__(
        self,
        num_atom_types: int = 10,
        atom_embed_dim: int = 64,
        hidden_scalar: int = 128,
        hidden_vector: int = 16,
        num_layers: int = 4,
        attention: bool = False,
        dropout: float = 0.1,
        use_ecfp: bool = True,
    ) -> None:
        super().__init__()
        self.num_atom_types = num_atom_types
        # use_ecfp=False -> POSE-ONLY (no-ECFP) model: forces the prediction through the 3D GVP branch so the
        # gradient lives in geometry. use_ecfp=True = the 2D-dominated model.
        self.use_ecfp = use_ecfp
        self.atom_embedding = nn.Embedding(num_atom_types, atom_embed_dim)

        self.gvp = GVPNetwork(
            in_dims=(atom_embed_dim, 1),
            out_dims=(hidden_scalar, 1),
            hidden_dims=(hidden_scalar, hidden_vector),
            num_layers=num_layers,
            attention=attention,
            vector_gate=True,
        )

        if self.use_ecfp:
            self.ecfp_mlp = nn.Sequential(
                nn.Linear(2048, 1024),
                nn.ReLU(),
                nn.Dropout(dropout / 2.0),
                nn.Linear(1024, 512),
                nn.ReLU()
            )

        pool_dim = hidden_scalar * 3 + (512 if self.use_ecfp else 0)
        self.regressor = nn.Sequential(
            nn.Linear(pool_dim, 1024),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(1024, 256),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 64),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

        self.noise_decoder = nn.Sequential(
            nn.Linear(hidden_scalar, 32),
            nn.SiLU(),
            nn.Linear(32, 3)
        )

    def _initial_node_features(self, data: Data) -> Tuple[torch.Tensor, torch.Tensor]:
        scalar = self.atom_embedding(data.z)
        vector = torch.zeros(
            (data.z.size(0), 1, 3),
            device=data.pos.device,
            dtype=data.pos.dtype,
        )
        return scalar, vector

    def forward(self, data: Data, return_noise: bool = False):
        scalar, vector = self._initial_node_features(data)
        scalar_out, _ = self.gvp((scalar, vector), data.pos.float(), data.edge_index.long())
        
        from torch_geometric.nn import global_mean_pool, global_max_pool, global_add_pool
        
        # Pocket-aware: message-pass over ligand+protein, but READ OUT over LIGAND atoms only (the property is the
        # ligand's; protein nodes are interaction context). Ligand-only / ECFP models have no is_ligand mask -> pool all.
        s_out, batch = scalar_out, data.batch
        if hasattr(data, "is_ligand") and data.is_ligand is not None:
            m = data.is_ligand.bool()
            s_out, batch = scalar_out[m], data.batch[m]
        mean_pool = global_mean_pool(s_out, batch)
        max_pool = global_max_pool(s_out, batch)
        add_pool = global_add_pool(s_out, batch)
        
        if self.use_ecfp:
            # Squeeze out the extra sequence dimension PyG sometimes adds to ecfp
            ecfp_flat = data.ecfp.view(mean_pool.size(0), 2048)
            ecfp_dense = self.ecfp_mlp(ecfp_flat)
            graph_repr = torch.cat([mean_pool, max_pool, add_pool, ecfp_dense], dim=1)
        else:                                  # pose-only: prediction must flow through the 3D GVP branch
            graph_repr = torch.cat([mean_pool, max_pool, add_pool], dim=1)
        reward_pred = self.regressor(graph_repr).squeeze(-1)
        
        if return_noise:
            noise_pred = self.noise_decoder(scalar_out)
            return reward_pred, noise_pred
            
        return reward_pred
