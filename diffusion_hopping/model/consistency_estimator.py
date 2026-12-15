import numpy as np
import torch
import torch.nn as nn

from diffusion_hopping.model.egnn import EGNN
from diffusion_hopping.model.enum import Architecture
from diffusion_hopping.model.gvp import GVPNetwork


class ConsistencyEstimatorModel(nn.Module):
    def __init__(
        self,
        ligand_features,
        protein_features,
        architecture: Architecture = Architecture.GVP,
        joint_features=16,
        edge_cutoff=None,
        egnn_velocity_parametrization=True,
        predict_bonds=False,
        num_bond_classes=5,
        bond_input=False,
        **kwargs,
    ):
        super().__init__()
        if edge_cutoff is None or isinstance(edge_cutoff, (int, float)):
            edge_cutoff = (edge_cutoff, edge_cutoff, edge_cutoff)

        (
            self.edge_cutoff_ligand,
            self.edge_cutoff_protein,
            self.edge_cutoff_cross,
        ) = edge_cutoff

        self.egnn_velocity_parametrization = egnn_velocity_parametrization
        self.architecture = architecture

        self.atom_encoder = nn.Sequential(
            nn.Linear(ligand_features, 2 * ligand_features),
            nn.SiLU(),
            nn.Linear(2 * ligand_features, joint_features),
        )

        self.atom_decoder = nn.Sequential(
            nn.Linear(joint_features, 2 * ligand_features),
            nn.SiLU(),
            nn.Linear(2 * ligand_features, ligand_features),
        )

        self.functional_group_encoder = nn.Sequential(
            nn.Linear(ligand_features, 2 * ligand_features),
            nn.SiLU(),
            nn.Linear(2 * ligand_features, joint_features),
        )
        self.residue_encoder = nn.Sequential(
            nn.Linear(protein_features, 2 * protein_features),
            nn.SiLU(),
            nn.Linear(2 * protein_features, joint_features),
        )
        self.sigma_embed = nn.Sequential(
            nn.Linear(1, joint_features * 4),
            nn.SiLU(),
            nn.Linear(joint_features * 4, joint_features),
        )

        # Pairwise bond-class head over {none, single, double, triple, aromatic}.
        self.predict_bonds = predict_bonds
        self.num_bond_classes = num_bond_classes
        # Optional bond-input conditioning on ligand-ligand GVP edges.
        self.bond_input = bond_input
        self.num_bond_features = num_bond_classes if bond_input else 0
        if predict_bonds:
            self.bond_head = nn.Sequential(
                nn.Linear(2 * joint_features, joint_features),
                nn.SiLU(),
                nn.Linear(joint_features, num_bond_classes),
            )
        dynamics_node_nf = joint_features

        if architecture == Architecture.GVP:
            hidden_dims = (
                kwargs["hidden_features"] // 2,
                kwargs["hidden_features"] // 2,
            )
            del kwargs["hidden_features"]
            self.gvp = GVPNetwork(
                in_dims=(dynamics_node_nf, 0),
                out_dims=(joint_features, 1),
                hidden_dims=hidden_dims,
                vector_gate=True,
                num_bond_features=self.num_bond_features,
                **kwargs,
            )

        elif architecture == Architecture.EGNN:
            self.egnn = EGNN(
                in_features=dynamics_node_nf,
                out_features=joint_features,
                edge_features=0,
                **kwargs,
            )
        else:
            raise ValueError("Unknown mode")

    def forward(self, x_t, sigma, ligand_mask):
        batch_ligand = x_t["ligand"].batch
        batch_protein = x_t["protein"].batch

        pos_ligand = x_t["ligand"].pos
        pos_protein = x_t["protein"].pos

        x_ligand = x_t["ligand"].x
        x_protein = x_t["protein"].x

        # embed atom features and residue features in a shared space
        x_ligand = torch.where(
            ligand_mask[:, None],
            self.atom_encoder(x_ligand),
            self.functional_group_encoder(x_ligand),
        )
        x_protein = self.residue_encoder(x_protein)

        # combine the two node types
        pos = torch.cat((pos_ligand, pos_protein), dim=0)
        x = torch.cat((x_ligand, x_protein), dim=0)
        is_protein = torch.cat(
            (
                torch.zeros_like(batch_ligand, dtype=torch.bool),
                torch.ones_like(batch_protein, dtype=torch.bool),
            ),
            dim=0,
        )
        batch = torch.cat([batch_ligand, batch_protein])

        sigma_emb = self.sigma_embed(sigma[batch])
        x = x + sigma_emb

        edge_index = self.get_edges(batch, pos, is_protein)

        if self.architecture == Architecture.EGNN:
            # update_coords_mask is a long tensor, not a bool tensor
            # this is intended, because the EGNN expects a long tensor
            update_coords_mask = torch.cat(
                (ligand_mask, torch.zeros_like(batch_protein))
            )

            x_final, pos_out = self.egnn(x, pos, edge_index, update_coords_mask)

            if self.egnn_velocity_parametrization:
                pos_out = pos_out - pos  # pos_out is now the velocity

            if torch.any(torch.isnan(pos_out)):
                print("Warning: detected nan, resetting EGNN output to zero.")
                pos_out = torch.zeros_like(pos_out)

        elif self.architecture == Architecture.GVP:
            bond_attr = None
            if self.num_bond_features > 0:
                L = len(batch_ligand)
                bond_attr = pos.new_zeros((edge_index.shape[1], self.num_bond_features))
                bond_e = getattr(x_t["ligand"], "bond_e_input", None)
                if bond_e is not None:
                    ll = (edge_index[0] < L) & (edge_index[1] < L)
                    bond_attr[ll] = bond_e[edge_index[0, ll], edge_index[1, ll]]
            x_final, pos_out = self.gvp(
                x,
                pos,
                edge_index,
                bond_attr=bond_attr,
            )
            pos_out = pos_out.reshape(-1, 3)

        else:
            raise ValueError("Unknown mode")

        # decode atom features
        x_final_ligand = self.atom_decoder(x_final[: len(batch_ligand)])
        pos_out_ligand = pos_out[: len(batch_ligand)]

        if self.predict_bonds:
            bond_logits, bond_pairs = self.predict_bonds_from_embeddings(
                x_final[: len(batch_ligand)], ligand_mask, batch_ligand
            )
            return x_final_ligand[ligand_mask], pos_out_ligand[ligand_mask], (bond_logits, bond_pairs)

        return x_final_ligand[ligand_mask], pos_out_ligand[ligand_mask]

    def predict_bonds_from_embeddings(self, emb_ligand_block, ligand_mask, batch_ligand):
        """Predict symmetric bond-class logits for intra-molecule pairs of masked ligand atoms."""
        emb = emb_ligand_block[ligand_mask]          # [M, F]
        bm = batch_ligand[ligand_mask]               # [M] molecule id per masked atom
        same = bm[:, None] == bm[None, :]
        iu = torch.triu(same, diagonal=1)            # intra-molecule i<j pairs
        idx = torch.nonzero(iu, as_tuple=False)      # [P, 2]
        if idx.numel() == 0:
            return None, None
        i, j = idx[:, 0], idx[:, 1]
        logits = 0.5 * (
            self.bond_head(torch.cat([emb[i], emb[j]], dim=-1))
            + self.bond_head(torch.cat([emb[j], emb[i]], dim=-1))
        )                                            # [P, num_bond_classes], symmetric in (i,j)
        pairs = torch.stack([i, j], dim=0)           # [2, P], indices into masked ligand atoms
        return logits, pairs

    def get_edges(self, batch_mask, x, is_protein):
        is_ligand = ~is_protein

        adj_batch = batch_mask[:, None] == batch_mask[None, :]
        protein_adj = is_protein[:, None] & is_protein[None, :]
        ligand_adj = is_ligand[:, None] & is_ligand[None, :]
        cross_adj = (is_protein[:, None] & is_ligand[None, :]) | (
            is_ligand[:, None] & is_protein[None, :]
        )
        if self.edge_cutoff_ligand is not None:
            ligand_adj = ligand_adj & (torch.cdist(x, x) < self.edge_cutoff_ligand)
        if self.edge_cutoff_protein is not None:
            protein_adj = protein_adj & (torch.cdist(x, x) < self.edge_cutoff_protein)
        if self.edge_cutoff_cross is not None:
            cross_adj = cross_adj & (torch.cdist(x, x) < self.edge_cutoff_cross)
        adj = adj_batch & (protein_adj | ligand_adj | cross_adj)
        edges = torch.stack(torch.where(adj), dim=0)
        return edges



class EstimatorModel(nn.Module):
    def __init__(
        self,
        ligand_features,
        protein_features,
        architecture: Architecture = Architecture.GVP,
        joint_features=16,
        edge_cutoff=None,
        egnn_velocity_parametrization=True,
        predict_bonds=False,
        num_bond_classes=5,
        bond_input=False,
        **kwargs,
    ):
        super().__init__()
        if edge_cutoff is None or isinstance(edge_cutoff, (int, float)):
            edge_cutoff = (edge_cutoff, edge_cutoff, edge_cutoff)

        (
            self.edge_cutoff_ligand,
            self.edge_cutoff_protein,
            self.edge_cutoff_cross,
        ) = edge_cutoff

        self.egnn_velocity_parametrization = egnn_velocity_parametrization
        self.architecture = architecture

        self.atom_encoder = nn.Sequential(
            nn.Linear(ligand_features, 2 * ligand_features),
            nn.SiLU(),
            nn.Linear(2 * ligand_features, joint_features),
        )

        self.atom_decoder = nn.Sequential(
            nn.Linear(joint_features, 2 * ligand_features),
            nn.SiLU(),
            nn.Linear(2 * ligand_features, ligand_features),
        )

        self.functional_group_encoder = nn.Sequential(
            nn.Linear(ligand_features, 2 * ligand_features),
            nn.SiLU(),
            nn.Linear(2 * ligand_features, joint_features),
        )
        self.residue_encoder = nn.Sequential(
            nn.Linear(protein_features, 2 * protein_features),
            nn.SiLU(),
            nn.Linear(2 * protein_features, joint_features),
        )

        dynamics_node_nf = joint_features + 1
        if architecture == Architecture.GVP:
            hidden_dims = (
                kwargs["hidden_features"] // 2,
                kwargs["hidden_features"] // 2,
            )
            del kwargs["hidden_features"]
            self.gvp = GVPNetwork(
                in_dims=(dynamics_node_nf, 0),
                out_dims=(joint_features, 1),
                hidden_dims=hidden_dims,
                vector_gate=True,
                **kwargs,
            )

        elif architecture == Architecture.EGNN:
            self.egnn = EGNN(
                in_features=dynamics_node_nf,
                out_features=joint_features,
                edge_features=0,
                **kwargs,
            )
        else:
            raise ValueError("Unknown mode")

    def forward(self, x_t, t, ligand_mask):
        batch_ligand = x_t["ligand"].batch
        batch_protein = x_t["protein"].batch

        pos_ligand = x_t["ligand"].pos
        pos_protein = x_t["protein"].pos

        x_ligand = x_t["ligand"].x
        x_protein = x_t["protein"].x

        # embed atom features and residue features in a shared space
        x_ligand = torch.where(
            ligand_mask[:, None],
            self.atom_encoder(x_ligand),
            self.functional_group_encoder(x_ligand),
        )
        x_protein = self.residue_encoder(x_protein)

        # combine the two node types
        pos = torch.cat((pos_ligand, pos_protein), dim=0)
        x = torch.cat((x_ligand, x_protein), dim=0)
        is_protein = torch.cat(
            (
                torch.zeros_like(batch_ligand, dtype=torch.bool),
                torch.ones_like(batch_protein, dtype=torch.bool),
            ),
            dim=0,
        )
        batch = torch.cat([batch_ligand, batch_protein])

        if np.prod(t.size()) == 1:
            # t is the same for all elements in batch.
            x_time = torch.empty_like(x[:, 0:1]).fill_(t.item())
        else:
            # t is different over the batch dimension.
            x_time = t[batch]

        x = torch.cat([x, x_time], dim=1)

        edge_index = self.get_edges(batch, pos, is_protein)

        if self.architecture == Architecture.EGNN:
            # update_coords_mask is a long tensor, not a bool tensor
            # this is intended, because the EGNN expects a long tensor
            update_coords_mask = torch.cat(
                (ligand_mask, torch.zeros_like(batch_protein))
            )

            x_final, pos_out = self.egnn(x, pos, edge_index, update_coords_mask)

            if self.egnn_velocity_parametrization:
                pos_out = pos_out - pos  # pos_out is now the velocity

            if torch.any(torch.isnan(pos_out)):
                print("Warning: detected nan, resetting EGNN output to zero.")
                pos_out = torch.zeros_like(pos_out)

        elif self.architecture == Architecture.GVP:
            x_final, pos_out = self.gvp(
                x,
                pos,
                edge_index,
            )
            # pos_out has shape [N, 1, 3]
            pos_out = pos_out.reshape(-1, 3)
        else:
            raise ValueError("Unknown mode")

        # decode atom features
        x_final_ligand = self.atom_decoder(x_final[: len(batch_ligand)])
        pos_out_ligand = pos_out[: len(batch_ligand)]

        return x_final_ligand[ligand_mask], pos_out_ligand[ligand_mask]

    def get_edges(self, batch_mask, x, is_protein):
        is_ligand = ~is_protein

        adj_batch = batch_mask[:, None] == batch_mask[None, :]
        protein_adj = is_protein[:, None] & is_protein[None, :]
        ligand_adj = is_ligand[:, None] & is_ligand[None, :]
        cross_adj = (is_protein[:, None] & is_ligand[None, :]) | (
            is_ligand[:, None] & is_protein[None, :]
        )
        if self.edge_cutoff_ligand is not None:
            ligand_adj = ligand_adj & (torch.cdist(x, x) < self.edge_cutoff_ligand)
        if self.edge_cutoff_protein is not None:
            protein_adj = protein_adj & (torch.cdist(x, x) < self.edge_cutoff_protein)
        if self.edge_cutoff_cross is not None:
            cross_adj = cross_adj & (torch.cdist(x, x) < self.edge_cutoff_cross)
        adj = adj_batch & (protein_adj | ligand_adj | cross_adj)
        edges = torch.stack(torch.where(adj), dim=0)
        return edges
