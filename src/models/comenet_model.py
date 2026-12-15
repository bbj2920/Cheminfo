"""
Custom CoMENet for catalyst property prediction — no torch-cluster required.

Reads pre-built graphs from featurize.xyz_to_data() (FEATURIZE_VERSION >= 4):
  edge_len   [E]    distances
  edge_vec   [E, 3] unit displacement vectors src→dst
  idx_kj    [T]    k→i edge indices for triplets
  idx_ji    [T]    i→j edge indices for triplets
  idx_ref_kj [T]   canonical reference triplet per outgoing edge (CoMENet-specific)

Architecture:
  Wang et al., "ComENet: Towards Complete and Efficient Message Passing for
  3D Molecular Graphs", NeurIPS 2022.

Key differences from SphereNet:
  - Torsion information is captured PER TRIPLET (not per explicit quad), making
    it O(T) rather than O(Q) — more efficient for dense coordination spheres.
  - The "twist angle" ψ_t is the signed azimuthal angle between the projection
    of k and the canonical reference k_ref onto the plane perpendicular to i→j.
  - Fourier basis for ψ uses both sin and cos (ψ ∈ [-π, π], signed).
  - No new index structures beyond idx_ref_kj (no quad enumeration).
"""

from __future__ import annotations
import math

import torch
import torch.nn as nn


def _global_add_pool(x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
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
# Basis functions (mirrors dimenet_model.py / spherenet_model.py)
# ---------------------------------------------------------------------------

class _Envelope(nn.Module):
    def __init__(self, exponent: int = 5):
        super().__init__()
        p = exponent
        self.p = p
        self.a = -(p + 1) * (p + 2) / 2
        self.b =  p * (p + 2)
        self.c = -p * (p + 1) / 2

    def forward(self, d_norm: torch.Tensor) -> torch.Tensor:
        d = d_norm.clamp(max=1.0 - 1e-7)
        return (1.0
                + self.a * d.pow(self.p)
                + self.b * d.pow(self.p + 1)
                + self.c * d.pow(self.p + 2))


class _BesselBasis(nn.Module):
    def __init__(self, cutoff: float, n_radial: int, envelope_exp: int = 5):
        super().__init__()
        self.cutoff   = cutoff
        self.envelope = _Envelope(envelope_exp)
        freq = torch.arange(1, n_radial + 1, dtype=torch.float) * math.pi / cutoff
        self.register_buffer("freq", freq)
        self.norm = math.sqrt(2.0 / cutoff)

    def forward(self, dist: torch.Tensor) -> torch.Tensor:
        env    = self.envelope(dist / self.cutoff)
        d_safe = dist.clamp(min=1e-8)
        rbf    = self.norm * torch.sin(self.freq * dist.unsqueeze(-1)) / d_safe.unsqueeze(-1)
        return rbf * env.unsqueeze(-1)


def _legendre(x: torch.Tensor, max_l: int) -> torch.Tensor:
    polys = [torch.ones_like(x), x.clone()]
    for ell in range(2, max_l):
        p = ((2 * ell - 1) * x * polys[-1] - (ell - 1) * polys[-2]) / ell
        polys.append(p)
    return torch.stack(polys[:max_l], dim=-1)


class _SphericalBasis(nn.Module):
    """SBF: RBF(d) ⊗ Legendre(cos θ). Shape: [T, n_radial * n_spherical]."""

    def __init__(self, cutoff: float, n_radial: int, n_spherical: int, envelope_exp: int = 5):
        super().__init__()
        self.rbf         = _BesselBasis(cutoff, n_radial, envelope_exp)
        self.n_spherical = n_spherical

    def forward(self, dist_ki: torch.Tensor, cos_angle: torch.Tensor) -> torch.Tensor:
        rbf = self.rbf(dist_ki)
        leg = _legendre(cos_angle, self.n_spherical)
        return (rbf.unsqueeze(2) * leg.unsqueeze(1)).reshape(rbf.size(0), -1)


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

class _ResidualLayer(nn.Module):
    def __init__(self, hidden: int, dropout: float = 0.0):
        super().__init__()
        self.lin1 = nn.Linear(hidden, hidden)
        self.lin2 = nn.Linear(hidden, hidden)
        self.act  = nn.SiLU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.drop(self.lin2(self.act(self.lin1(self.act(x)))))


class _EmbeddingBlock(nn.Module):
    def __init__(self, hidden: int, n_radial: int):
        super().__init__()
        self.atom_emb = nn.Embedding(119, hidden)
        self.rbf_proj = nn.Linear(n_radial, hidden)
        self.lin      = nn.Linear(3 * hidden, hidden)
        self.act      = nn.SiLU()

    def forward(self, z, rbf, src, dst):
        h_s   = self.atom_emb(z[src])
        h_d   = self.atom_emb(z[dst])
        rbf_h = self.act(self.rbf_proj(rbf))
        return self.act(self.lin(torch.cat([h_s, h_d, rbf_h], dim=-1)))


class _InteractionBlock(nn.Module):
    """
    CoMENet interaction block.

    Updates each edge i→j using triplet messages gated by:
      - SBF(d_ki, θ_kij): same as DimeNet++
      - Fourier(ψ_kij): twist angle of k relative to canonical k_ref in the
        plane perpendicular to i→j  (CoMENet-specific, computed per triplet)
    """

    def __init__(
        self,
        hidden:       int,
        int_emb:      int,
        basis_emb:    int,
        n_radial:     int,
        n_spherical:  int,
        n_torsional:  int,
        n_res_before: int = 1,
        n_res_after:  int = 2,
        dropout:      float = 0.0,
    ):
        super().__init__()
        sbf_dim = n_radial * n_spherical

        self.lin_sbf1 = nn.Linear(sbf_dim,    basis_emb, bias=False)
        self.lin_sbf2 = nn.Linear(basis_emb,  int_emb,   bias=False)
        self.lin_rbf1 = nn.Linear(n_radial,   basis_emb, bias=False)
        self.lin_rbf2 = nn.Linear(basis_emb,  hidden,    bias=False)
        self.lin_kj   = nn.Linear(hidden, int_emb)
        self.lin_ji   = nn.Linear(int_emb, hidden)
        self.lin_up   = nn.Linear(hidden, hidden)

        # Twist-angle Fourier gate (applied per triplet, on top of SBF)
        self.lin_t1 = nn.Linear(n_torsional, basis_emb, bias=False)
        self.lin_t2 = nn.Linear(basis_emb,   int_emb,   bias=False)

        self.res_before = nn.ModuleList([_ResidualLayer(hidden, dropout) for _ in range(n_res_before)])
        self.res_after  = nn.ModuleList([_ResidualLayer(hidden, dropout) for _ in range(n_res_after)])
        self.act = nn.SiLU()

    def forward(
        self,
        e:       torch.Tensor,   # [E, hidden]
        rbf:     torch.Tensor,   # [E, n_radial]
        sbf:     torch.Tensor,   # [T, sbf_dim]
        fourier: torch.Tensor,   # [T, n_torsional]  twist-angle Fourier per triplet
        idx_kj:  torch.Tensor,   # [T]
        idx_ji:  torch.Tensor,   # [T]
    ) -> torch.Tensor:
        for res in self.res_before:
            e = res(e)

        x_kj = self.act(self.lin_kj(e[idx_kj]))               # [T, int_emb]
        x_kj = x_kj * self.lin_sbf2(self.lin_sbf1(sbf))       # [T, int_emb]  angle gate
        x_kj = x_kj * self.lin_t2(self.lin_t1(fourier))        # [T, int_emb]  twist gate

        agg = e.new_zeros(e.size(0), x_kj.size(-1))
        agg.scatter_add_(0, idx_ji.unsqueeze(-1).expand_as(x_kj), x_kj)

        e_new = self.lin_ji(agg) * self.lin_rbf2(self.lin_rbf1(rbf))
        e     = self.act(self.lin_up(e)) + e_new

        for res in self.res_after:
            e = res(e)
        return e


class _OutputBlock(nn.Module):
    def __init__(self, hidden: int, out_emb: int, n_targets: int, n_radial: int,
                 n_residual: int = 3, dropout: float = 0.0, pool=_global_add_pool):
        super().__init__()
        self.lin_rbf  = nn.Linear(n_radial, hidden,  bias=False)
        self.lin_up   = nn.Linear(hidden,   out_emb, bias=False)
        self.residuals = nn.ModuleList([_ResidualLayer(out_emb, dropout) for _ in range(n_residual)])
        self.lin_out  = nn.Linear(out_emb, n_targets, bias=False)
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
        x = self.act(self._node_emb(e, rbf, dst, n_atoms))
        return self.pool(self.lin_out(x), batch)                        # [B, n_targets]

    def forward_emb(self, e, rbf, dst, n_atoms, batch) -> torch.Tensor:
        """Return pooled graph embedding [B, out_emb] before lin_out."""
        x = self.act(self._node_emb(e, rbf, dst, n_atoms))
        return self.pool(x, batch)                                      # [B, out_emb]


# ---------------------------------------------------------------------------
# Top-level model
# ---------------------------------------------------------------------------

class CoMENetRegressor(nn.Module):
    """
    CoMENet regression model. No torch-cluster required.

    Graph must be built by featurize.xyz_to_data() (FEATURIZE_VERSION >= 4),
    which pre-computes idx_ref_kj: for each triplet t, the canonical reference
    triplet sharing the same outgoing edge (used for twist-angle ψ).

    Twist angle ψ_t ∈ [-π, π]: signed azimuthal angle of k relative to k_ref,
    projected onto the plane perpendicular to the i→j bond. Fourier basis uses
    both sin and cos terms to distinguish left/right rotations.

    Parameters
    ----------
    n_targets        : number of regression targets
    hidden_channels  : edge embedding width
    num_blocks       : interaction blocks
    int_emb_size     : intermediate aggregation width
    basis_emb_size   : low-rank basis projection size
    out_emb_channels : per-atom output embedding width
    num_spherical    : Legendre polynomial orders (angle basis)
    num_radial       : Bessel RBF functions
    num_torsional    : Fourier terms for twist angle (must be even; uses n/2 cos + n/2 sin)
    cutoff           : must match the data cutoff
    envelope_exponent: smooth envelope polynomial order
    dropout          : dropout prob applied inside residual layers (interaction +
                       output blocks); 0.0 disables. Active at inference under
                       MC-dropout uncertainty.
    pool             : graph readout — 'add' (extensive, default) or 'mean'
                       (intensive, size-independent properties).
    """

    def __init__(
        self,
        n_targets:         int   = 1,
        hidden_channels:   int   = 128,
        num_blocks:        int   = 4,
        int_emb_size:      int   = 64,
        basis_emb_size:    int   = 8,
        out_emb_channels:  int   = 256,
        num_spherical:     int   = 7,
        num_radial:        int   = 6,
        num_torsional:     int   = 4,
        cutoff:            float = 5.0,
        envelope_exponent: int   = 5,
        dropout:           float = 0.0,
        pool:              str   = "add",
        n_global_feat:     int   = 0,
    ):
        super().__init__()
        self.num_torsional = num_torsional
        self.n_global_feat = n_global_feat
        pool_fn = _get_pool(pool)

        self.rbf = _BesselBasis(cutoff, num_radial, envelope_exponent)
        self.sbf = _SphericalBasis(cutoff, num_radial, num_spherical, envelope_exponent)
        self.emb = _EmbeddingBlock(hidden_channels, num_radial)
        half = num_torsional // 2
        self.register_buffer("_k_torsion",
                             torch.arange(1, half + 1, dtype=torch.float))

        self.interactions = nn.ModuleList([
            _InteractionBlock(
                hidden      = hidden_channels,
                int_emb     = int_emb_size,
                basis_emb   = basis_emb_size,
                n_radial    = num_radial,
                n_spherical = num_spherical,
                n_torsional = num_torsional,
                dropout     = dropout,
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

    def _twist_fourier(
        self,
        edge_vec:    torch.Tensor,   # [E, 3]
        idx_kj:      torch.Tensor,   # [T]
        idx_ji:      torch.Tensor,   # [T]
        idx_ref_kj:  torch.Tensor,   # [T]
    ) -> torch.Tensor:
        """
        Compute Fourier twist-angle basis [T, num_torsional].

        For each triplet t:
          v_j   = unit i→j direction = edge_vec[idx_ji[t]]
          v_k   = unit i→k direction = -edge_vec[idx_kj[t]]
          v_ref = unit i→k_ref direction = -edge_vec[idx_kj[idx_ref_kj[t]]]

          Project v_k and v_ref onto the plane perpendicular to v_j:
            p_k   = v_k   − (v_k   · v_j) v_j
            p_ref = v_ref − (v_ref · v_j) v_j

          ψ = atan2( (p_ref × p_k) · v_j,  p_ref · p_k )   [in (−π, π)]

          Fourier: [1, cos(ψ), sin(ψ), cos(2ψ), sin(2ψ), ...][:num_torsional]
        """
        if idx_kj.numel() == 0:
            return edge_vec.new_zeros(0, self.num_torsional)

        v_j   =  edge_vec[idx_ji]                       # [T, 3]  i→j
        v_k   = -edge_vec[idx_kj]                       # [T, 3]  i→k
        v_ref = -edge_vec[idx_kj[idx_ref_kj]]           # [T, 3]  i→k_ref

        # Projections onto plane perpendicular to v_j
        p_k   = v_k   - (v_k   * v_j).sum(-1, keepdim=True) * v_j   # [T, 3]
        p_ref = v_ref - (v_ref * v_j).sum(-1, keepdim=True) * v_j   # [T, 3]

        p_k   = p_k   / (p_k.norm(dim=-1, keepdim=True)   + 1e-8)
        p_ref = p_ref / (p_ref.norm(dim=-1, keepdim=True) + 1e-8)

        cos_psi = (p_ref * p_k).sum(-1).clamp(-1.0, 1.0)             # [T]
        sin_psi = torch.linalg.cross(p_ref, p_k, dim=-1)             # [T, 3]
        sin_psi = (sin_psi * v_j).sum(-1)                            # [T]  signed

        psi = torch.atan2(sin_psi, cos_psi)                          # [T] ∈ (-π, π)

        n = self.num_torsional
        # [1, cos(ψ), sin(ψ), cos(2ψ), sin(2ψ), ...] — sign-sensitive basis
        cos_t = torch.cos(self._k_torsion * psi.unsqueeze(-1))       # [T, half]
        sin_t = torch.sin(self._k_torsion * psi.unsqueeze(-1))       # [T, half]
        ones  = psi.new_ones(psi.size(0), 1)
        return torch.cat([ones, cos_t, sin_t], dim=-1)[:, :n]        # [T, n]

    def _pre_head_emb(self, data) -> torch.Tensor:
        """Shared backbone → pooled embedding [B, out_emb_channels] before output head."""
        z, src, dst    = data.z, data.edge_index[0], data.edge_index[1]
        idx_kj, idx_ji = data.idx_kj, data.idx_ji
        cos_angle = -(data.edge_vec[idx_kj] * data.edge_vec[idx_ji]).sum(-1).clamp(-1.0, 1.0)
        rbf     = self.rbf(data.edge_len)
        sbf     = self.sbf(data.edge_len[idx_kj], cos_angle)
        fourier = self._twist_fourier(data.edge_vec, idx_kj, idx_ji, data.idx_ref_kj)
        e   = self.emb(z, rbf, src, dst)
        emb = self.output_blocks[0].forward_emb(e, rbf, dst, data.num_nodes, data.batch)
        for interact, out_block in zip(self.interactions, self.output_blocks[1:]):
            e   = interact(e, rbf, sbf, fourier, idx_kj, idx_ji)
            emb = emb + out_block.forward_emb(e, rbf, dst, data.num_nodes, data.batch)
        return emb

    def encode(self, data) -> torch.Tensor:
        """Return pooled graph embedding [B, out_emb_channels] before the output head."""
        emb = self._pre_head_emb(data)
        return torch.cat([emb, data.global_feat], dim=-1) if self.n_global_feat > 0 else emb

    def forward(self, data) -> torch.Tensor:
        if self.n_global_feat > 0:
            return self.final_out(self.encode(data))
        z, src, dst    = data.z, data.edge_index[0], data.edge_index[1]
        idx_kj, idx_ji = data.idx_kj, data.idx_ji
        cos_angle = -(data.edge_vec[idx_kj] * data.edge_vec[idx_ji]).sum(-1).clamp(-1.0, 1.0)
        rbf     = self.rbf(data.edge_len)
        sbf     = self.sbf(data.edge_len[idx_kj], cos_angle)
        fourier = self._twist_fourier(data.edge_vec, idx_kj, idx_ji, data.idx_ref_kj)
        e   = self.emb(z, rbf, src, dst)
        out = self.output_blocks[0](e, rbf, dst, data.num_nodes, data.batch)
        for interact, out_block in zip(self.interactions, self.output_blocks[1:]):
            e   = interact(e, rbf, sbf, fourier, idx_kj, idx_ji)
            out = out + out_block(e, rbf, dst, data.num_nodes, data.batch)
        return out
