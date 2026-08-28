"""
Custom SphereNet for catalyst property prediction — no torch-cluster required.

Reads pre-built graphs produced by featurize.xyz_to_data() which provides:
  edge_len  [E]     Euclidean distances
  edge_vec  [E, 3]  unit displacement vectors src→dst
  idx_kj   [T]     k→i edge indices for angle triplets
  idx_ji   [T]     i→j edge indices for angle triplets
  idx_t_kj [Q]     triplet index for each torsion quad
  idx_t_mk [Q]     m→k edge index for each torsion quad

Architecture:
  Liu et al., "Spherical Message Passing for 3D Molecular Graphs", ICLR 2022.

Key differences from the PyG wrapper:
  - No radius_graph call → no torch-cluster dependency
  - Triplet / quad indices pre-computed in featurize.py
  - Aggregation uses scatter_add_ (no torch_scatter)
  - Torsion angle computed on-the-fly from pre-stored unit vectors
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
    size = int(batch.max().item() + 1)
    count = x.new_zeros(size).scatter_add_(
        0, batch, torch.ones(batch.size(0), dtype=x.dtype, device=x.device))
    out = x.new_zeros(size, x.size(-1))
    out.scatter_add_(0, batch.unsqueeze(-1).expand_as(x), x)
    return out / count.clamp(min=1).unsqueeze(-1)


def _get_pool(name: str):
    if name == "add":
        return _global_add_pool
    if name == "mean":
        return _global_mean_pool
    raise ValueError(f"Unknown pool: {name!r}. Choose 'add' or 'mean'.")


# ---------------------------------------------------------------------------
# Shared basis functions (mirrors dimenet_model.py)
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
        self.cutoff = cutoff
        self.envelope = _Envelope(envelope_exp)
        freq = torch.arange(1, n_radial + 1, dtype=torch.float) * math.pi / cutoff
        self.register_buffer("freq", freq)
        self.norm = math.sqrt(2.0 / cutoff)

    def forward(self, dist: torch.Tensor) -> torch.Tensor:
        env    = self.envelope(dist / self.cutoff)
        d_safe = dist.clamp(min=1e-8)
        rbf    = self.norm * torch.sin(self.freq * dist.unsqueeze(-1)) / d_safe.unsqueeze(-1)
        return rbf * env.unsqueeze(-1)   # [*, n_radial]


def _legendre(x: torch.Tensor, max_l: int) -> torch.Tensor:
    polys = [torch.ones_like(x), x.clone()]
    for ell in range(2, max_l):
        p = ((2 * ell - 1) * x * polys[-1] - (ell - 1) * polys[-2]) / ell
        polys.append(p)
    return torch.stack(polys[:max_l], dim=-1)


class _SphericalBasis(nn.Module):
    """SBF: RBF(d_ki) ⊗ Legendre(cos θ_kij). Shape: [T, n_radial * n_spherical]."""

    def __init__(self, cutoff: float, n_radial: int, n_spherical: int, envelope_exp: int = 5):
        super().__init__()
        self.rbf        = _BesselBasis(cutoff, n_radial, envelope_exp)
        self.n_spherical = n_spherical

    def forward(self, dist_ki: torch.Tensor, cos_angle: torch.Tensor) -> torch.Tensor:
        rbf = self.rbf(dist_ki)                       # [T, n_radial]
        leg = _legendre(cos_angle, self.n_spherical)  # [T, n_spherical]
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
    SphereNet interaction block.

    Updates each edge i→j using:
      - Angle messages  : e[k→i] * SBF(d_ki, θ_kij)        summed over triplets
      - Torsion messages: e[m→k] * SBF(d_ki, θ_kij) * Fourier(φ_mkij)  summed over quads
      - RBF gate on the output
    """

    def __init__(
        self,
        hidden: int,
        int_emb: int,
        basis_emb: int,
        n_radial: int,
        n_spherical: int,
        n_torsional: int,
        n_res_before: int = 1,
        n_res_after:  int = 2,
        dropout:      float = 0.0,
    ):
        super().__init__()
        sbf_dim = n_radial * n_spherical

        # Angle term (same structure as DimeNet++)
        self.lin_sbf1 = nn.Linear(sbf_dim, basis_emb, bias=False)
        self.lin_sbf2 = nn.Linear(basis_emb, int_emb,  bias=False)
        self.lin_rbf1 = nn.Linear(n_radial,  basis_emb, bias=False)
        self.lin_rbf2 = nn.Linear(basis_emb, hidden,    bias=False)
        self.lin_kj   = nn.Linear(hidden, int_emb)
        self.lin_ji   = nn.Linear(int_emb, hidden)
        self.lin_up   = nn.Linear(hidden, hidden)

        # Torsion term (extra Fourier modulation on top of SBF)
        self.lin_t1   = nn.Linear(n_torsional, basis_emb, bias=False)
        self.lin_t2   = nn.Linear(basis_emb,   int_emb,   bias=False)
        self.lin_kj_t = nn.Linear(hidden, int_emb)   # separate projection for m→k messages

        self.res_before = nn.ModuleList([_ResidualLayer(hidden, dropout) for _ in range(n_res_before)])
        self.res_after  = nn.ModuleList([_ResidualLayer(hidden, dropout) for _ in range(n_res_after)])
        self.act = nn.SiLU()

    def forward(
        self,
        e:         torch.Tensor,   # [E, hidden]
        rbf:       torch.Tensor,   # [E, n_radial]
        sbf:       torch.Tensor,   # [T, sbf_dim]
        fourier:   torch.Tensor,   # [Q, n_torsional]
        idx_kj:    torch.Tensor,   # [T]
        idx_ji:    torch.Tensor,   # [T]
        idx_t_kj:  torch.Tensor,   # [Q] triplet index per quad
        idx_t_mk:  torch.Tensor,   # [Q] m→k edge index per quad
    ) -> torch.Tensor:
        for res in self.res_before:
            e = res(e)

        # --- Angle (triplet) messages ---
        x_kj = self.act(self.lin_kj(e[idx_kj]))               # [T, int_emb]
        x_kj = x_kj * self.lin_sbf2(self.lin_sbf1(sbf))       # [T, int_emb]

        agg = e.new_zeros(e.size(0), x_kj.size(-1))
        agg.scatter_add_(0, idx_ji.unsqueeze(-1).expand_as(x_kj), x_kj)

        # --- Torsion (quad) messages ---
        if idx_t_kj.numel() > 0:
            x_mk = self.act(self.lin_kj_t(e[idx_t_mk]))                       # [Q, int_emb]
            x_mk = x_mk * self.lin_sbf2(self.lin_sbf1(sbf[idx_t_kj]))        # [Q, int_emb]
            x_mk = x_mk * self.lin_t2(self.lin_t1(fourier))                   # [Q, int_emb]
            target_e = idx_ji[idx_t_kj]                                        # [Q]
            agg.scatter_add_(0, target_e.unsqueeze(-1).expand_as(x_mk), x_mk)

        # --- RBF gate + residual update ---
        e_new = self.lin_ji(agg) * self.lin_rbf2(self.lin_rbf1(rbf))
        e     = self.act(self.lin_up(e)) + e_new

        for res in self.res_after:
            e = res(e)
        return e


class _OutputBlock(nn.Module):
    """Edge embeddings → per-atom contributions → graph-level pool (same as DimeNet++)."""

    def __init__(self, hidden: int, out_emb: int, n_targets: int, n_radial: int,
                 n_residual: int = 3, dropout: float = 0.0, pool=_global_add_pool):
        super().__init__()
        self.pool     = pool
        self.lin_rbf  = nn.Linear(n_radial, hidden, bias=False)
        self.lin_up   = nn.Linear(hidden,   out_emb, bias=False)
        self.residuals = nn.ModuleList([_ResidualLayer(out_emb, dropout) for _ in range(n_residual)])
        self.lin_out  = nn.Linear(out_emb, n_targets, bias=False)
        self.act = nn.SiLU()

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

class SphereNetRegressor(nn.Module):
    """
    SphereNet regression model. No torch-cluster required.

    Graph must be pre-built by featurize.xyz_to_data() (FEATURIZE_VERSION >= 3) which
    provides idx_t_kj and idx_t_mk for torsion quads in addition to the triplet indices
    used by DimeNet++.

    Parameters
    ----------
    n_targets        : number of regression targets
    hidden_channels  : edge embedding width
    num_blocks       : number of interaction blocks
    int_emb_size     : intermediate aggregation width inside interaction block
    basis_emb_size   : low-rank basis projection size
    out_emb_channels : per-atom output embedding width
    num_spherical    : Legendre polynomial orders (angle basis)
    num_radial       : Bessel radial basis functions
    num_torsional    : Fourier cosine terms for torsion basis (φ = 0…π)
    cutoff           : must match the cutoff used when building the graph
    envelope_exponent: exponent of the smooth cutoff envelope
    dropout          : dropout prob applied inside residual layers (interaction +
                       output blocks); 0.0 disables. Active at inference under
                       MC-dropout uncertainty.
    pool             : graph readout — "add" (extensive, e.g. Mw/Mn) or "mean"
                       (intensive, size-independent properties).
    """

    def __init__(
        self,
        n_targets:        int   = 1,
        hidden_channels:  int   = 128,
        num_blocks:       int   = 4,
        int_emb_size:     int   = 64,
        basis_emb_size:   int   = 8,
        out_emb_channels: int   = 256,
        num_spherical:    int   = 7,
        num_radial:       int   = 6,
        num_torsional:    int   = 4,
        cutoff:           float = 5.0,
        envelope_exponent: int  = 5,
        dropout:          float = 0.0,
        pool:             str   = "add",
        n_global_feat:    int   = 0,
    ):
        super().__init__()
        self.num_torsional = num_torsional
        self.n_global_feat = n_global_feat
        pool_fn = _get_pool(pool)

        self.rbf = _BesselBasis(cutoff, num_radial, envelope_exponent)
        self.sbf = _SphericalBasis(cutoff, num_radial, num_spherical, envelope_exponent)
        self.emb = _EmbeddingBlock(hidden_channels, num_radial)
        self.register_buffer("_k_torsion",
                             torch.arange(num_torsional, dtype=torch.float))

        self.interactions = nn.ModuleList([
            _InteractionBlock(
                hidden       = hidden_channels,
                int_emb      = int_emb_size,
                basis_emb    = basis_emb_size,
                n_radial     = num_radial,
                n_spherical  = num_spherical,
                n_torsional  = num_torsional,
                dropout      = dropout,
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

    def _torsion_fourier(
        self,
        edge_vec:  torch.Tensor,   # [E, 3]
        idx_kj:    torch.Tensor,   # [T]
        idx_ji:    torch.Tensor,   # [T]
        idx_t_kj:  torch.Tensor,   # [Q]
        idx_t_mk:  torch.Tensor,   # [Q]
    ) -> torch.Tensor:
        """Compute Fourier torsion basis [Q, num_torsional] from unit edge vectors."""
        if idx_t_kj.numel() == 0:
            return edge_vec.new_zeros(0, self.num_torsional)

        v_mk = edge_vec[idx_t_mk]                  # [Q, 3]  m→k
        v_ki = edge_vec[idx_kj[idx_t_kj]]          # [Q, 3]  k→i
        v_ij = edge_vec[idx_ji[idx_t_kj]]          # [Q, 3]  i→j

        # Normals to planes (m,k,i) and (k,i,j)
        n1 = torch.linalg.cross(v_mk, v_ki, dim=-1)     # [Q, 3]
        n2 = torch.linalg.cross(v_ki, v_ij, dim=-1)     # [Q, 3]
        n1 = n1 / (n1.norm(dim=-1, keepdim=True) + 1e-8)
        n2 = n2 / (n2.norm(dim=-1, keepdim=True) + 1e-8)

        cos_phi = (n1 * n2).sum(-1).clamp(-1.0, 1.0)    # [Q]
        phi     = cos_phi.acos()                          # [Q]  in [0, π]

        return torch.cos(self._k_torsion * phi.unsqueeze(-1))   # [Q, num_torsional]

    def _pre_head_emb(self, data) -> torch.Tensor:
        """Shared backbone → pooled embedding [B, out_emb_channels] before output head."""
        z, src, dst = data.z, data.edge_index[0], data.edge_index[1]
        idx_kj, idx_ji = data.idx_kj, data.idx_ji
        idx_t_kj, idx_t_mk = data.idx_t_kj, data.idx_t_mk
        cos_angle = -(data.edge_vec[idx_kj] * data.edge_vec[idx_ji]).sum(-1).clamp(-1.0, 1.0)
        rbf     = self.rbf(data.edge_len)
        sbf     = self.sbf(data.edge_len[idx_kj], cos_angle)
        fourier = self._torsion_fourier(data.edge_vec, idx_kj, idx_ji, idx_t_kj, idx_t_mk)
        e   = self.emb(z, rbf, src, dst)
        emb = self.output_blocks[0].forward_emb(e, rbf, dst, data.num_nodes, data.batch)
        for interact, out_block in zip(self.interactions, self.output_blocks[1:]):
            e   = interact(e, rbf, sbf, fourier, idx_kj, idx_ji, idx_t_kj, idx_t_mk)
            emb = emb + out_block.forward_emb(e, rbf, dst, data.num_nodes, data.batch)
        return emb

    def encode(self, data) -> torch.Tensor:
        """Return pooled graph embedding [B, out_emb_channels] before the output head."""
        emb = self._pre_head_emb(data)
        return torch.cat([emb, data.global_feat], dim=-1) if self.n_global_feat > 0 else emb

    def forward(self, data) -> torch.Tensor:
        if self.n_global_feat > 0:
            return self.final_out(self.encode(data))
        z, src, dst = data.z, data.edge_index[0], data.edge_index[1]
        idx_kj, idx_ji = data.idx_kj, data.idx_ji
        idx_t_kj, idx_t_mk = data.idx_t_kj, data.idx_t_mk
        cos_angle = -(data.edge_vec[idx_kj] * data.edge_vec[idx_ji]).sum(-1).clamp(-1.0, 1.0)
        rbf     = self.rbf(data.edge_len)
        sbf     = self.sbf(data.edge_len[idx_kj], cos_angle)
        fourier = self._torsion_fourier(data.edge_vec, idx_kj, idx_ji, idx_t_kj, idx_t_mk)
        e   = self.emb(z, rbf, src, dst)
        out = self.output_blocks[0](e, rbf, dst, data.num_nodes, data.batch)
        for interact, out_block in zip(self.interactions, self.output_blocks[1:]):
            e   = interact(e, rbf, sbf, fourier, idx_kj, idx_ji, idx_t_kj, idx_t_mk)
            out = out + out_block(e, rbf, dst, data.num_nodes, data.batch)
        return out
