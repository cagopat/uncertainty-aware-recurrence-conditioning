"""Verbatim GraphMixerEncoder class extracted from the pinned TGM example.

Only this import header is local. Deferred annotations avoid importing the
whole CLI/data pipeline. PADDED_NODE_ID=-1 is the pinned TGM sentinel.
"""
from __future__ import annotations
import torch
import torch.nn as nn
from tgm.nn import MLPMixer, Time2Vec
PADDED_NODE_ID = -1


class GraphMixerEncoder(nn.Module):
    def __init__(
        self,
        time_dim: int,
        embed_dim: int,
        num_tokens: int,
        node_dim: int,
        edge_dim: int,
        num_layers: int = 2,
        token_dim_expansion: float = 0.5,
        channel_dim_expansion: float = 4.0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.requires = {
            'edge_src',
            'edge_dst',
            'nbr_edge_x',
            'seed_times',
            'nbr_edge_time',
            'nbr_nids',
            'time_gap_nbrs',
            'neg',
        }

        # GraphMixer edge_time encoding function is not trainable
        self.time_encoder = Time2Vec(time_dim=time_dim)
        for param in self.time_encoder.parameters():
            param.requires_grad = False

        self.projection_layer = nn.Linear(edge_dim + time_dim, edge_dim)
        self.mlp_mixers = nn.ModuleList(
            [
                MLPMixer(
                    num_tokens=num_tokens,
                    num_channels=edge_dim,
                    token_dim_expansion_factor=token_dim_expansion,
                    channel_dim_expansion_factor=channel_dim_expansion,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.output_layer = nn.Linear(
            in_features=edge_dim + node_dim, out_features=embed_dim
        )

    def forward(self, batch: DGBatch, node_feat: torch.Tensor) -> torch.Tensor:
        # Link Encoder
        edge_feat = batch.nbr_edge_x[0]
        nbr_time_feat = self.time_encoder(
            batch.seed_times[0][:, None] - batch.nbr_edge_time[0]
        )
        z_link = self.projection_layer(torch.cat([edge_feat, nbr_time_feat], dim=-1))
        for mixer in self.mlp_mixers:
            z_link = mixer(z_link)

        valid_nbrs_mask = batch.nbr_nids[0] != PADDED_NODE_ID
        z_link = z_link * valid_nbrs_mask.unsqueeze(-1)
        z_link = z_link.sum(dim=1) / valid_nbrs_mask.sum(dim=1, keepdim=True).clamp(
            min=1
        )

        # Node Encoder
        num_nodes, feat_dim = len(batch.time_gap_nbrs), node_feat.shape[1]
        time_gap_feat = torch.zeros((num_nodes, feat_dim), device=node_feat.device)
        for i in range(num_nodes):
            if batch.time_gap_nbrs[i]:
                time_gap_feat[i] = node_feat[batch.time_gap_nbrs[i]].mean(dim=0)

        z_node = (
            time_gap_feat
            + node_feat[torch.cat([batch.edge_src, batch.edge_dst, batch.neg])]
        )
        z = self.output_layer(torch.cat([z_link, z_node], dim=1))
        return z
