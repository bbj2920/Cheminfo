"""
Custom DimeNet++ for catalyst property prediction — no torch-cluster required.

Reads pre-built graphs (edge_index, edge_len, edge_vec, idx_kj, idx_ji)
produced by featurize.xyz_to_data() and cached by CatalystGraphDataset.

Architecture:
  Klicpera et al., "Fast and Uncertainty-Aware Directional Message Passing
  for Non-Equilibrium Molecules", NeurIPS-W 2020 (DimeNet++).

Key differences from the PyG wrapper:
  - No radius_graph call → no torch-cluster dependency
  - Triplet indices (idx_kj, idx_ji) pre-computed in featurize.py
  - Aggregation uses scatter_add_ (no torch_scatter)
  - Bessel RBF + Legendre polynomial angle basis in pure PyTorch
"""

from __future__ import annotations
import math

import torch
import torch.nn as nn


def _global_add_pool(x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
    """Sum node features per graph. Pure PyTorch, no torch_geometric.nn needed."""
    size = int(batch.max().item() + 1)
    out = x.new_zeros(size, x.size(-1))
    return out.scatter_add_(0, batch.unsqueeze(-1).expand_as(x), x)


def _global_mean_pool(x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
    """Mean node features per graph (intensive readout)."""
    size = int(batch.max().item() + 1)
    out = x.new_zeros(size, x.size(-1)).scatter_add_(0, batch.unsqueeze(-1).expand_as(x), x)
    count = x.new_zeros(size).scatter_add_(0, batch, torch.ones_like(batch, dtype=x.dtype))
    return out / count.clamp(min=1).unsqueeze(-1)


def _get_pool(pool: str):
    if pool == "mean":
        return _global_mean_pool
    if pool == "add":
        return _global_add_pool
    raise ValueError(f"pool must be 'add' or 'mean'; got {pool!r}")


# ---------------------------------------------------------------------------
# Basis functions
# ---------------------------------------------------------------------------

class _Envelope(nn.Module):
    """Smooth polynomial envelope: u(d/c) → 1 at d=0, → 0 at d=c."""

    def __init__(self, exponent: int = 5):
        super().__init__()
        p = exponent
        self.p = p
        self.a = -(p + 1) * (p + 2) / 2
        self.b = p * (p + 2)
        self.c = -p * (p + 1) / 2

    def forward(self, d_norm: torch.Tensor) -> torch.Tensor:
        d = d_norm.clamp(max=1.0 - 1e-7)
        return (1.0
                + self.a * d.pow(self.p)
                + self.b * d.pow(self.p + 1)
                + self.c * d.pow(self.p + 2))


class _BesselBasis(nn.Module):
    """Spherical Bessel RBF (l=0): norm * sin(n*π*d/c) / d * envelope(d/c)."""

    def __init__(self, cutoff: float, n_radial: int, envelope_exp: int = 5):
        super().__init__()
        self.cutoff = cutoff
        self.envelope = _Envelope(envelope_exp)
        freq = torch.arange(1, n_radial + 1, dtype=torch.float) * math.pi / cutoff
        self.register_buffer("freq", freq)
        self.norm = math.sqrt(2.0 / cutoff)

    def forward(self, dist: torch.Tensor) -> torch.Tensor:
        # dist: [E]
        env = self.envelope(dist / self.cutoff)               # [E]
        d_safe = dist.clamp(min=1e-8)
        rbf = self.norm * torch.sin(self.freq * dist.unsqueeze(-1)) / d_safe.unsqueeze(-1)
        return rbf * env.unsqueeze(-1)                        # [E, n_radial]


def _legendre(x: torch.Tensor, max_l: int) -> torch.Tensor:
    """Legendre polynomials P_0 … P_{max_l-1} evaluated at x. Returns [*, max_l]."""
    polys = [torch.ones_like(x), x.clone()]
    for ell in range(2, max_l):
        p = ((2 * ell - 1) * x * polys[-1] - (ell - 1) * polys[-2]) / ell
        polys.append(p)
    return torch.stack(polys[:max_l], dim=-1)


class _SphericalBasis(nn.Module):
    """
    SBF for triplet (k, i, j): RBF(d_ki) ⊗ Legendre(cos θ_kij).
    Output shape: [T, n_radial * n_spherical].
    """

    def __init__(self, cutoff: float, n_radial: int, n_spherical: int, envelope_exp: int = 5):
        super().__init__()
        self.rbf = _BesselBasis(cutoff, n_radial, envelope_exp)
        self.n_spherical = n_spherical

    def forward(self, dist_ki: torch.Tensor, cos_angle: torch.Tensor) -> torch.Tensor:
        # dist_ki: [T], cos_angle: [T]
        rbf = self.rbf(dist_ki)                                     # [T, n_radial]
        leg = _legendre(cos_angle, self.n_spherical)                 # [T, n_spherical]
        return (rbf.unsqueeze(2) * leg.unsqueeze(1)).reshape(rbf.size(0), -1)  # [T, n_r*n_s]


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

class _ResidualLayer(nn.Module):
    def __init__(self, hidden: int, dropout: float = 0.0):
        super().__init__()
        self.lin1 = nn.Linear(hidden, hidden)
        self.lin2 = nn.Linear(hidden, hidden)
        self.act = nn.SiLU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.drop(self.lin2(self.act(self.lin1(self.act(x)))))


class _EmbeddingBlock(nn.Module):
    """Initial edge embedding from atom types of src/dst and RBF of distance."""

    def __init__(self, hidden: int, n_radial: int):
        super().__init__()
        self.atom_emb = nn.Embedding(119, hidden)
        self.rbf_proj = nn.Linear(n_radial, hidden)
        self.lin = nn.Linear(3 * hidden, hidden)
        self.act = nn.SiLU()

    def forward(
        self,
        z: torch.Tensor,
        rbf: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
    ) -> torch.Tensor:
        h_s = self.atom_emb(z[src])            # [E, hidden]
        h_d = self.atom_emb(z[dst])            # [E, hidden]
        rbf_h = self.act(self.rbf_proj(rbf))   # [E, hidden]
        return self.act(self.lin(torch.cat([h_s, h_d, rbf_h], dim=-1)))  # [E, hidden]


class _InteractionBlock(nn.Module):
    """
    For each edge i→j, aggregate angle-weighted messages from all incoming
    edges k→i, then update the edge embedding with both the angular aggregate
    and a direct RBF gate.
    """

    def __init__(
        self,
        hidden: int,
        int_emb: int,
        basis_emb: int,
        n_radial: int,
        n_spherical: int,
        n_res_before: int = 1,
        n_res_after: int = 2,
        dropout: float = 0.0,
    ):
        super().__init__()
        sbf_dim = n_radial * n_spherical

        # Low-rank projections of basis features
        self.lin_sbf1 = nn.Linear(sbf_dim, basis_emb, bias=False)
        self.lin_sbf2 = nn.Linear(basis_emb, int_emb, bias=False)
        self.lin_rbf1 = nn.Linear(n_radial, basis_emb, bias=False)
        self.lin_rbf2 = nn.Linear(basis_emb, hidden, bias=False)

        self.lin_kj = nn.Linear(hidden, int_emb)
        self.lin_ji = nn.Linear(int_emb, hidden)
        self.lin_up = nn.Linear(hidden, hidden)

        self.res_before = nn.ModuleList([_ResidualLayer(hidden, dropout) for _ in range(n_res_before)])
        self.res_after  = nn.ModuleList([_ResidualLayer(hidden, dropout) for _ in range(n_res_after)])
        self.act = nn.SiLU()

    def forward(
        self,
        e: torch.Tensor,       # [E, hidden]  current edge embeddings
        rbf: torch.Tensor,     # [E, n_radial]
        sbf: torch.Tensor,     # [T, sbf_dim]
        idx_kj: torch.Tensor,  # [T]  k→i edge indices
        idx_ji: torch.Tensor,  # [T]  i→j edge indices
    ) -> torch.Tensor:
        for res in self.res_before:
            e = res(e)

        # Angular messages from k→i edges
        x_kj = self.act(self.lin_kj(e[idx_kj]))               # [T, int_emb]
        x_kj = x_kj * self.lin_sbf2(self.lin_sbf1(sbf))       # [T, int_emb]

        # Aggregate per i→j edge (sum over all contributing k→i)
        agg = e.new_zeros(e.size(0), x_kj.size(-1))
        agg.scatter_add_(0, idx_ji.unsqueeze(-1).expand_as(x_kj), x_kj)  # [E, int_emb]

        # Update: angular aggregate gated by RBF
        e_new = self.lin_ji(agg) * self.lin_rbf2(self.lin_rbf1(rbf))     # [E, hidden]
        e = self.act(self.lin_up(e)) + e_new

        for res in self.res_after:
            e = res(e)
        return e


class _OutputBlock(nn.Module):
    """Edge embeddings → per-atom contributions → global property (one output block per layer)."""

    def __init__(self, hidden: int, out_emb: int, n_targets: int, n_radial: int,
                 n_residual: int = 3, dropout: float = 0.0, pool=_global_add_pool):
        super().__init__()
        self.lin_rbf = nn.Linear(n_radial, hidden, bias=False)
        self.lin_up  = nn.Linear(hidden, out_emb, bias=False)
        self.residuals = nn.ModuleList([_ResidualLayer(out_emb, dropout) for _ in range(n_residual)])
        self.lin_out = nn.Linear(out_emb, n_targets, bias=False)
        self.act = nn.SiLU()
        self.pool = pool

    def _node_emb(self, e, rbf, dst, n_atoms):
        e_gated = e * self.lin_rbf(rbf)
        node_h  = e.new_zeros(n_atoms, e_gated.size(-1))
        node_h.scatter_add_(0, dst.unsqueeze(-1).expand_as(e_gated), e_gated)
        x = self.lin_up(node_h)
        for res in self.residuals:
            x = res(x)
        return x                                                        # [N, out_emb]

    def forward(self, e, rbf, dst, n_atoms, batch) -> torch.Tensor:
        x = self.act(self._node_emb(e, rbf, dst, n_atoms))             # [N, out_emb]
        return self.pool(self.lin_out(x), batch)                        # [B, n_targets]

    def forward_emb(self, e, rbf, dst, n_atoms, batch) -> torch.Tensor:
        """Return pooled graph embedding [B, out_emb] before lin_out."""
        x = self.act(self._node_emb(e, rbf, dst, n_atoms))             # [N, out_emb]
        return self.pool(x, batch)                                      # [B, out_emb]


# ---------------------------------------------------------------------------
# Top-level model
# ---------------------------------------------------------------------------

class DimeNetPPRegressor(nn.Module):
    """
    DimeNet++ regression model. No torch-cluster required.

    Graph must be pre-built by featurize.xyz_to_data() which provides:
      edge_len  [E]     Euclidean distances
      edge_vec  [E, 3]  unit displacement vectors src→dst
      idx_kj   [T]     edge indices of k→i edges (angle triplets)
      idx_ji   [T]     edge indices of i→j edges (angle triplets)

    Parameters
    ----------
    n_targets        : number of regression targets
    hidden_channels  : edge embedding width throughout the network
    out_channels     : (unused; kept for config file compatibility)
    num_blocks       : number of interaction blocks
    int_emb_size     : intermediate embedding size in interaction block
    basis_emb_size   : low-rank basis projection size
    out_emb_channels : per-atom output embedding width
    num_spherical    : number of Legendre polynomial orders (angle basis)
    num_radial       : number of Bessel radial basis functions
    cutoff           : must match the cutoff used when building the graph
    envelope_exponent: exponent of the smooth cutoff envelope
    max_num_neighbors: ignored (graph pre-built); kept for config compatibility
    dropout          : dropout prob applied inside residual layers (interaction +
                       output blocks); 0.0 disables. Active at inference under
                       MC-dropout uncertainty.
    pool             : graph readout — 'add' (extensive, default; matches the
                       original DimeNet++ energy decomposition) or 'mean'
                       (intensive, size-independent properties).
    """

    def __init__(
        self,
        n_targets: int = 1,
        hidden_channels: int = 128,
        out_channels: int = 64,        # unused, kept for API compat
        num_blocks: int = 4,
        int_emb_size: int = 64,
        basis_emb_size: int = 8,
        out_emb_channels: int = 256,
        num_spherical: int = 7,
        num_radial: int = 6,
        cutoff: float = 5.0,
        envelope_exponent: int = 5,
        max_num_neighbors: int = 32,   # unused, kept for API compat
        dropout: float = 0.0,
        pool: str = "add",
        n_global_feat: int = 0,
    ):
        super().__init__()
        self.n_global_feat = n_global_feat
        pool_fn = _get_pool(pool)
        self.rbf = _BesselBasis(cutoff, num_radial, envelope_exponent)
        self.sbf = _SphericalBasis(cutoff, num_radial, num_spherical, envelope_exponent)
        self.emb = _EmbeddingBlock(hidden_channels, num_radial)

        self.interactions = nn.ModuleList([
            _InteractionBlock(
                hidden=hidden_channels,
                int_emb=int_emb_size,
                basis_emb=basis_emb_size,
                n_radial=num_radial,
                n_spherical=num_spherical,
                dropout=dropout,
            )
            for _ in range(num_blocks)
        ])
        self.output_blocks = nn.ModuleList([
            _OutputBlock(hidden_channels, out_emb_channels, n_targets, num_radial,
                         dropout=dropout, pool=pool_fn)
            for _ in range(num_blocks + 1)
        ])
        if n_global_feat > 0:
            self.final_out = nn.Linear(out_emb_channels + n_global_feat, n_targets, bias=False)

    def _run_backbone(self, data):
        """Shared forward pass up to the output blocks. Returns (e, rbf, dst)."""
        src    = data.edge_index[0]
        dst    = data.edge_index[1]
        dist   = data.edge_len
        idx_kj = data.idx_kj
        idx_ji = data.idx_ji
        cos_angle = -(data.edge_vec[idx_kj] * data.edge_vec[idx_ji]).sum(-1).clamp(-1.0, 1.0)
        rbf = self.rbf(dist)
        sbf = self.sbf(dist[idx_kj], cos_angle)
        e   = self.emb(data.z, rbf, src, dst)
        interactions = list(zip(self.interactions, self.output_blocks[1:]))
        return e, rbf, sbf, dst, idx_kj, idx_ji, interactions

    def encode(self, data) -> torch.Tensor:
        """Return graph-level embedding [B, out_emb_channels] before the output head.

        Sums the out_emb-dimensional vectors from every output block, identical
        to the intermediate representation used by forward() when n_global_feat > 0.
        """
        e, rbf, sbf, dst, idx_kj, idx_ji, interactions = self._run_backbone(data)
        emb = self.output_blocks[0].forward_emb(e, rbf, dst, data.num_nodes, data.batch)
        for interact, out_block in interactions:
            e   = interact(e, rbf, sbf, idx_kj, idx_ji)
            emb = emb + out_block.forward_emb(e, rbf, dst, data.num_nodes, data.batch)
        return emb                                                       # [B, out_emb_channels]

    def forward(self, data) -> torch.Tensor:
        e, rbf, sbf, dst, idx_kj, idx_ji, interactions = self._run_backbone(data)

        if self.n_global_feat > 0:
            emb = self.output_blocks[0].forward_emb(e, rbf, dst, data.num_nodes, data.batch)
            for interact, out_block in interactions:
                e   = interact(e, rbf, sbf, idx_kj, idx_ji)
                emb = emb + out_block.forward_emb(e, rbf, dst, data.num_nodes, data.batch)
            return self.final_out(torch.cat([emb, data.global_feat], dim=-1))
        else:
            out = self.output_blocks[0](e, rbf, dst, data.num_nodes, data.batch)
            for interact, out_block in interactions:
                e   = interact(e, rbf, sbf, idx_kj, idx_ji)
                out = out + out_block(e, rbf, dst, data.num_nodes, data.batch)
            return out
