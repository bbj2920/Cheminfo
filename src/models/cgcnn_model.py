"""
Crystal Graph Convolutional Neural Network (CGCNN) adapted for organometallic molecules.

Reference: Xie & Grossman, PRL 2018.

Node features  : atom type embedding + hand-crafted features (from featurize.py)
Edge features  : Gaussian basis expansion of interatomic distance
Convolution    : PyG CGConv (gated update)
Readout        : global mean pooling → MLP head
"""

from __future__ import annotations
import torch
import torch.nn as nn
from torch_geometric.nn.conv import CGConv


def _global_mean_pool(x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
    size = int(batch.max().item() + 1)
    count = x.new_zeros(size).scatter_add_(0, batch, torch.ones(batch.size(0), dtype=x.dtype, device=x.device))
    out = x.new_zeros(size, x.size(-1)).scatter_add_(0, batch.unsqueeze(-1).expand_as(x), x)
    return out / count.clamp(min=1).unsqueeze(-1)

from src.data.featurize import ATOM_FEAT_DIM


class CGCNNRegressor(nn.Module):
    """CGCNN for molecular property regression.

    Parameters
    ----------
    n_targets    : number of output properties
    atom_embed   : size of learnable atom-type embedding (stacked with hand-crafted features)
    edge_feat_dim: dimensionality of edge features (n_gaussians from featurize.py)
    hidden       : hidden dimension inside CGConv layers
    n_layers     : number of CGConv blocks
    dropout      : dropout rate
    """

    def __init__(
        self,
        n_targets: int = 1,
        atom_embed: int = 64,
        edge_feat_dim: int = 64,
        hidden: int = 128,
        n_layers: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        in_dim = atom_embed + ATOM_FEAT_DIM  # learned embedding + hand-crafted

        # Learnable atom-type embedding (covers Z = 0..118)
        self.atom_embedding = nn.Embedding(119, atom_embed)

        # Project concatenated features to hidden dim
        self.input_proj = nn.Linear(in_dim, hidden)

        # CGConv layers (batch_norm helps with small datasets)
        self.convs = nn.ModuleList(
            [CGConv(hidden, edge_feat_dim, batch_norm=True) for _ in range(n_layers)]
        )
        self.acts = nn.ModuleList([nn.SiLU() for _ in range(n_layers)])
        self.drops = nn.ModuleList([nn.Dropout(dropout) for _ in range(n_layers)])

        # Readout MLP
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, n_targets),
        )

    def forward(self, data) -> torch.Tensor:
        """Return [batch_size, n_targets]."""
        # Combine learned embedding with hand-crafted features
        emb = self.atom_embedding(data.z)          # [N, atom_embed]
        x = torch.cat([emb, data.x], dim=-1)       # [N, in_dim]
        x = self.input_proj(x)                     # [N, hidden]

        for conv, act, drop in zip(self.convs, self.acts, self.drops):
            x = drop(act(conv(x, data.edge_index, data.edge_attr)))

        x = _global_mean_pool(x, data.batch)        # [B, hidden]
        return self.head(x)
