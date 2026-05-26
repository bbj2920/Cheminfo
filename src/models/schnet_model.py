"""
SchNet and DimeNet++ regression models for multi-task catalyst property prediction.

SchNetRegressor   — custom implementation that uses our pre-built graphs from
                    CatalystGraphDataset (no torch-cluster required).
DimeNetPPRegressor— thin wrapper around PyG's DimeNetPlusPlus. Requires the
                    full PyG stack including torch-cluster.

Reference: Schütt et al., NeurIPS 2017.
"""

from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing, global_add_pool


# ---------------------------------------------------------------------------
# Shared utilities
# ---------------------------------------------------------------------------

class ShiftedSoftplus(nn.Module):
    """Activation used in SchNet: log(0.5 * exp(x) + 0.5)."""
    _log2 = float(np.log(2))

    def forward(self, x):
        return F.softplus(x) - self._log2


# ---------------------------------------------------------------------------
# Custom SchNet (no torch-cluster dependency)
# ---------------------------------------------------------------------------

class _SchNetFilter(nn.Module):
    """Continuous filter W(r): Gaussian-basis edge features → [E, n_filters]."""

    def __init__(self, n_gaussians: int, n_filters: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_gaussians, n_filters),
            ShiftedSoftplus(),
            nn.Linear(n_filters, n_filters),
        )

    def forward(self, edge_attr: torch.Tensor) -> torch.Tensor:
        return self.net(edge_attr)


class _SchNetInteraction(MessagePassing):
    """One SchNet interaction block using pre-built edge_index."""

    def __init__(self, hidden: int, n_filters: int, n_gaussians: int):
        super().__init__(aggr="add")
        self.filter_net = _SchNetFilter(n_gaussians, n_filters)
        self.lin1 = nn.Linear(hidden, n_filters)
        self.lin2 = nn.Linear(n_filters, hidden)
        self.act = ShiftedSoftplus()

    def forward(
        self,
        h: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        W = self.filter_net(edge_attr)      # [E, n_filters]
        delta = self.propagate(edge_index, h=h, W=W)
        return h + delta

    def message(self, h_j: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
        return self.lin1(h_j) * W          # element-wise filter application

    def update(self, aggr_out: torch.Tensor) -> torch.Tensor:
        return self.act(self.lin2(aggr_out))


class SchNetRegressor(nn.Module):
    """Custom SchNet that reads pre-built graphs from CatalystGraphDataset.

    Does NOT require torch-cluster — uses edge_index / edge_attr from the dataset.

    Parameters
    ----------
    n_targets        : number of output properties
    hidden_channels  : atom embedding / hidden width
    num_filters      : continuous-filter network width
    num_interactions : number of interaction blocks
    num_gaussians    : must match n_gaussians in the dataset config
    cutoff           : informational only (graph already built at this cutoff)
    max_num_neighbors: ignored (kept for API compatibility with configs)
    """

    def __init__(
        self,
        n_targets: int = 1,
        hidden_channels: int = 128,
        num_filters: int = 128,
        num_interactions: int = 6,
        num_gaussians: int = 64,
        cutoff: float = 6.0,          # not used at runtime
        max_num_neighbors: int = 32,  # not used at runtime
    ):
        super().__init__()
        self.embedding = nn.Embedding(119, hidden_channels)
        self.interactions = nn.ModuleList([
            _SchNetInteraction(hidden_channels, num_filters, num_gaussians)
            for _ in range(num_interactions)
        ])
        self.head = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels // 2),
            ShiftedSoftplus(),
            nn.Dropout(0.1),
            nn.Linear(hidden_channels // 2, n_targets),
        )

    def forward(self, data) -> torch.Tensor:
        h = self.embedding(data.z)                              # [N, hidden]
        for interaction in self.interactions:
            h = interaction(h, data.edge_index, data.edge_attr) # [N, hidden]
        h = global_add_pool(h, data.batch)                      # [B, hidden]
        return self.head(h)                                     # [B, n_targets]


# ---------------------------------------------------------------------------
# DimeNet++ wrapper (requires full PyG: torch-cluster, torch-scatter, ...)
# ---------------------------------------------------------------------------

class DimeNetPPRegressor(nn.Module):
    """DimeNet++ backbone + multi-task head.

    Requires the full PyG installation including torch-cluster.
    Install with:
        pip install torch-cluster -f https://data.pyg.org/whl/torch-<ver>+<cuda>.html

    DimeNet++ uses three-body angular interactions and is more expressive
    than SchNet for capturing coordination geometry around the metal centre.
    """

    def __init__(
        self,
        n_targets: int = 1,
        hidden_channels: int = 128,
        out_channels: int = 64,
        num_blocks: int = 4,
        int_emb_size: int = 64,
        basis_emb_size: int = 8,
        out_emb_channels: int = 256,
        num_spherical: int = 7,
        num_radial: int = 6,
        cutoff: float = 5.0,
        max_num_neighbors: int = 32,
        envelope_exponent: int = 5,
    ):
        super().__init__()
        try:
            from torch_geometric.nn.models import DimeNetPlusPlus
        except ImportError:
            raise ImportError(
                "DimeNet++ requires the full PyG stack.\n"
                "Install: pip install torch-cluster torch-scatter torch-sparse "
                "-f https://data.pyg.org/whl/torch-<version>+<cuda>.html"
            )
        self.backbone = DimeNetPlusPlus(
            hidden_channels=hidden_channels,
            out_channels=out_channels,
            num_blocks=num_blocks,
            int_emb_size=int_emb_size,
            basis_emb_size=basis_emb_size,
            out_emb_channels=out_emb_channels,
            num_spherical=num_spherical,
            num_radial=num_radial,
            cutoff=cutoff,
            max_num_neighbors=max_num_neighbors,
            envelope_exponent=envelope_exponent,
        )
        self.head = nn.Sequential(
            nn.Linear(out_channels, out_channels),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(out_channels, n_targets),
        )

    def forward(self, data) -> torch.Tensor:
        h = self.backbone(data.z, data.pos, data.batch)
        return self.head(h)
