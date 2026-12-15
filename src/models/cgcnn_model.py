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


def _global_add_pool(x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
    size = int(batch.max().item() + 1)
    out = x.new_zeros(size, x.size(-1))
    return out.scatter_add_(0, batch.unsqueeze(-1).expand_as(x), x)


def _global_mean_pool(x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
    size = int(batch.max().item() + 1)
    count = x.new_zeros(size).scatter_add_(0, batch, torch.ones(batch.size(0), dtype=x.dtype, device=x.device))
    out = x.new_zeros(size, x.size(-1)).scatter_add_(0, batch.unsqueeze(-1).expand_as(x), x)
    return out / count.clamp(min=1).unsqueeze(-1)


def _get_pool(name: str):
    if name == "add":
        return _global_add_pool
    if name == "mean":
        return _global_mean_pool
    raise ValueError(f"Unknown pool: {name!r}. Choose 'add' or 'mean'.")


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
    pool         : graph readout — "mean" (default, size-independent) or "add"
                   (extensive properties like Mw/Mn)
    """

    def __init__(
        self,
        n_targets: int = 1,
        atom_embed: int = 64,
        edge_feat_dim: int = 64,
        hidden: int = 128,
        n_layers: int = 4,
        dropout: float = 0.1,
        pool: str = "mean",
        n_global_feat: int = 0,
    ):
        super().__init__()
        self.n_global_feat = n_global_feat
        self.pool_fn = _get_pool(pool)
        in_dim = atom_embed + ATOM_FEAT_DIM

        self.atom_embedding = nn.Embedding(119, atom_embed)
        self.input_proj = nn.Linear(in_dim, hidden)
        self.convs = nn.ModuleList(
            [CGConv(hidden, edge_feat_dim, batch_norm=True) for _ in range(n_layers)]
        )
        self.acts = nn.ModuleList([nn.SiLU() for _ in range(n_layers)])
        self.drops = nn.ModuleList([nn.Dropout(dropout) for _ in range(n_layers)])
        self.head = nn.Sequential(
            nn.Linear(hidden + n_global_feat, hidden // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, n_targets),
        )

    def encode(self, data) -> torch.Tensor:
        """Return graph-level embedding [B, hidden] before the output head."""
        emb = self.atom_embedding(data.z)
        x = torch.cat([emb, data.x], dim=-1)
        x = self.input_proj(x)
        for conv, act, drop in zip(self.convs, self.acts, self.drops):
            x = drop(act(conv(x, data.edge_index, data.edge_attr)))
        return self.pool_fn(x, data.batch)

    def forward(self, data) -> torch.Tensor:
        emb = self.encode(data)                                 # [B, hidden]
        if self.n_global_feat > 0:
            emb = torch.cat([emb, data.global_feat], dim=-1)   # [B, hidden + k]
        return self.head(emb)
