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
def _global_mean_pool(x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
    size = int(batch.max().item() + 1)
    count = x.new_zeros(size).scatter_add_(0, batch, torch.ones(batch.size(0), dtype=x.dtype, device=x.device))
    out = x.new_zeros(size, x.size(-1)).scatter_add_(0, batch.unsqueeze(-1).expand_as(x), x)
    return out / count.clamp(min=1).unsqueeze(-1)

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
    """

    def __init__(
        self,
        n_targets: int = 1,
        atom_embed: int = 64,
        edge_feat_dim: int = 64,
        hidden: int = 256,
        n_steps: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.n_steps = n_steps
        atom_in = atom_embed + ATOM_FEAT_DIM

        self.atom_embedding = nn.Embedding(119, atom_embed)

        # Initial edge hidden state: atom features of source + edge features
        self.W_i = nn.Linear(atom_in + edge_feat_dim, hidden, bias=False)

        # Message update GRU-style (keeps hidden dim fixed)
        self.W_h = nn.Linear(hidden, hidden, bias=False)
        self.act = nn.SiLU()
        self.drop = nn.Dropout(dropout)

        # Atom-level update after aggregation
        self.W_o = nn.Linear(atom_in + hidden, hidden)

        # Readout
        self.head = nn.Sequential(
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, n_targets),
        )

    def forward(self, data) -> torch.Tensor:
        """Return [batch_size, n_targets]."""
        emb = self.atom_embedding(data.z)       # [N, atom_embed]
        a = torch.cat([emb, data.x], dim=-1)    # [N, atom_in]

        src, dst = data.edge_index              # each shape [E]
        rev = data.rev_idx                      # [E] reverse edge indices

        # Initialise edge hidden states from source atom + edge features
        h = self.act(self.W_i(torch.cat([a[src], data.edge_attr], dim=-1)))  # [E, hidden]

        for _ in range(self.n_steps):
            # Aggregate incoming messages for each node (sum over neighbours)
            agg = _scatter_sum(h, dst, data.num_nodes)  # [N, hidden]
            # For each directed edge (i→j): subtract the message from reverse edge (j→i)
            m = agg[src] - h[rev]               # [E, hidden]
            # Update edge hidden state
            h = self.drop(self.act(self.W_i(torch.cat([a[src], data.edge_attr], dim=-1))
                                   + self.W_h(m)))

        # Aggregate to atom level
        node_msg = _scatter_sum(h, dst, data.num_nodes)  # [N, hidden]
        atom_repr = self.act(self.W_o(torch.cat([a, node_msg], dim=-1)))          # [N, hidden]

        # Global readout
        g = _global_mean_pool(atom_repr, data.batch)  # [B, hidden]
        return self.head(g)
