"""
Directed Message Passing Neural Network (D-MPNN) for molecular property prediction.

Based on Chemprop (Yang et al., JCIM 2019), adapted to work directly from
3D xyz coordinates instead of SMILES.

Key idea: messages flow along directed edges.  For edge (i→j), we aggregate
from all edges (k→i) EXCEPT the reverse edge (j→i), preventing symmetric
double-counting and preserving directionality in coordination chemistry.
"""

from __future__ import annotations
import torch
import torch.nn as nn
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


def _scatter_sum(src: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    """Sum-aggregate src[i] into output[index[i]] without torch_scatter."""
    out = torch.zeros(dim_size, src.size(1), dtype=src.dtype, device=src.device)
    return out.scatter_add_(0, index.unsqueeze(1).expand_as(src), src)


class DMPNNRegressor(nn.Module):
    """Directed MPNN regression model.

    Parameters
    ----------
    n_targets    : number of output properties
    atom_embed   : learnable atom-type embedding size
    edge_feat_dim: edge feature size (n_gaussians)
    hidden       : hidden dimension
    n_steps      : number of message-passing steps
    dropout      : dropout rate
    pool         : graph readout — "mean" (default, size-independent) or "add"
                   (extensive properties like Mw/Mn)
    """

    def __init__(
        self,
        n_targets: int = 1,
        atom_embed: int = 64,
        edge_feat_dim: int = 64,
        hidden: int = 256,
        n_steps: int = 3,
        dropout: float = 0.1,
        pool: str = "mean",
        n_global_feat: int = 0,
    ):
        super().__init__()
        self.n_steps = n_steps
        self.n_global_feat = n_global_feat
        self.pool_fn = _get_pool(pool)
        atom_in = atom_embed + ATOM_FEAT_DIM

        self.atom_embedding = nn.Embedding(119, atom_embed)
        self.W_i  = nn.Linear(atom_in + edge_feat_dim, hidden, bias=False)
        self.W_h  = nn.Linear(hidden, hidden, bias=False)
        self.act  = nn.SiLU()
        self.drop = nn.Dropout(dropout)
        self.W_o  = nn.Linear(atom_in + hidden, hidden)

        if n_global_feat > 0:
            self.head = nn.Sequential(
                nn.Linear(hidden + n_global_feat, hidden // 2),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden // 2, n_targets),
            )
        else:
            self.head = nn.Sequential(
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, hidden // 2),
                nn.SiLU(),
                nn.Linear(hidden // 2, n_targets),
            )

    def encode(self, data) -> torch.Tensor:
        """Return graph-level embedding [B, hidden] before the output head."""
        emb = self.atom_embedding(data.z)
        a   = torch.cat([emb, data.x], dim=-1)
        src, dst = data.edge_index
        rev = data.rev_idx
        h = self.act(self.W_i(torch.cat([a[src], data.edge_attr], dim=-1)))
        for _ in range(self.n_steps):
            agg = _scatter_sum(h, dst, data.num_nodes)
            m   = agg[src] - h[rev]
            h   = self.drop(self.act(
                self.W_i(torch.cat([a[src], data.edge_attr], dim=-1)) + self.W_h(m)
            ))
        node_msg  = _scatter_sum(h, dst, data.num_nodes)
        atom_repr = self.act(self.W_o(torch.cat([a, node_msg], dim=-1)))
        return self.pool_fn(atom_repr, data.batch)

    def forward(self, data) -> torch.Tensor:
        g = self.encode(data)                                   # [B, hidden]
        if self.n_global_feat > 0:
            g = torch.cat([g, data.global_feat], dim=-1)       # [B, hidden + k]
        return self.head(g)
