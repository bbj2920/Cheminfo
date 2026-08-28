"""
Graph Variational Autoencoder (GraphVAE) for catalyst inverse design.

Architecture:
  Encoder  : GNN (CGConv-based) → latent mean + log-variance (mu, logvar)
  Decoder  : MLP (latent z → padded atom-type logits + adjacency logits)
  Predictor: MLP (latent z → target properties)

Training loss:
  L = recon_loss + beta * KL_loss + lambda_prop * prop_loss

Inverse design workflow (see scripts/inverse_design.py):
  1. Encode all known catalysts → latent vectors {z_i}
  2. Fit a Gaussian Process on {z_i} → property surface
  3. Bayesian Optimisation in latent space → z*
  4. Decode z* → suggested atom types + connectivity
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn.conv import CGConv


def _global_mean_pool(x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
    size = int(batch.max().item() + 1)
    count = x.new_zeros(size).scatter_add_(0, batch, torch.ones(batch.size(0), dtype=x.dtype, device=x.device))
    out = x.new_zeros(size, x.size(-1)).scatter_add_(0, batch.unsqueeze(-1).expand_as(x), x)
    return out / count.clamp(min=1).unsqueeze(-1)

from src.data.featurize import ATOM_FEAT_DIM

MAX_Z = 86   # maximum atomic number in decoder vocabulary
MAX_NODES = 200  # padded graph size for decoder


class _GNNEncoder(nn.Module):
    def __init__(self, atom_embed: int, edge_feat_dim: int, hidden: int, n_layers: int, latent_dim: int):
        super().__init__()
        self.atom_embedding = nn.Embedding(119, atom_embed)
        in_dim = atom_embed + ATOM_FEAT_DIM
        self.input_proj = nn.Linear(in_dim, hidden)
        self.convs = nn.ModuleList([CGConv(hidden, edge_feat_dim, batch_norm=True) for _ in range(n_layers)])
        self.acts = nn.ModuleList([nn.SiLU() for _ in range(n_layers)])
        self.mu_layer = nn.Linear(hidden, latent_dim)
        self.logvar_layer = nn.Linear(hidden, latent_dim)

    def forward(self, data):
        emb = self.atom_embedding(data.z)
        x = self.input_proj(torch.cat([emb, data.x], dim=-1))
        for conv, act in zip(self.convs, self.acts):
            x = act(conv(x, data.edge_index, data.edge_attr))
        g = _global_mean_pool(x, data.batch)  # [B, hidden]
        return self.mu_layer(g), self.logvar_layer(g)


class _MLPDecoder(nn.Module):
    """Decodes a latent vector into a fixed-size padded graph representation."""

    def __init__(self, latent_dim: int, hidden: int, max_nodes: int):
        super().__init__()
        self.max_nodes = max_nodes
        # Atom-type logits for each padded node position
        self.node_decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, max_nodes * (MAX_Z + 1)),  # +1 for "no atom" token
        )
        # Symmetric adjacency logits (upper triangle only)
        n_pairs = max_nodes * (max_nodes - 1) // 2
        self.edge_decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, n_pairs),
        )

    def forward(self, z: torch.Tensor):
        """z: [B, latent_dim] → node_logits [B, max_nodes, MAX_Z+1], adj_logits [B, n_pairs]"""
        B = z.size(0)
        node_logits = self.node_decoder(z).view(B, self.max_nodes, MAX_Z + 1)
        adj_logits = self.edge_decoder(z)
        return node_logits, adj_logits


class GraphVAE(nn.Module):
    """Graph VAE with property predictor.

    Parameters
    ----------
    n_targets   : number of property targets
    latent_dim  : dimension of latent space
    hidden      : hidden size for encoder/decoder
    atom_embed  : atom-type embedding size
    edge_feat   : edge feature size (n_gaussians)
    n_enc_layers: encoder GNN depth
    beta        : KL weight (β-VAE; start low e.g. 0.01 and anneal)
    lambda_prop : weight for property prediction loss
    max_nodes   : max graph size for decoder
    """

    def __init__(
        self,
        n_targets: int = 3,
        latent_dim: int = 32,
        hidden: int = 128,
        atom_embed: int = 64,
        edge_feat: int = 64,
        n_enc_layers: int = 3,
        beta: float = 0.1,
        lambda_prop: float = 1.0,
        max_nodes: int = MAX_NODES,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.beta = beta
        self.lambda_prop = lambda_prop

        self.encoder = _GNNEncoder(atom_embed, edge_feat, hidden, n_enc_layers, latent_dim)
        self.decoder = _MLPDecoder(latent_dim, hidden, max_nodes)

        self.prop_predictor = nn.Sequential(
            nn.Linear(latent_dim, hidden // 2),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden // 2, n_targets),
        )

    # ------------------------------------------------------------------
    # VAE primitives
    # ------------------------------------------------------------------

    def encode(self, data) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (mu, logvar) of shape [B, latent_dim]."""
        return self.encoder(data)

    def reparameterise(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        if self.training:
            std = (0.5 * logvar).exp()
            return mu + std * torch.randn_like(std)
        return mu

    def decode(self, z: torch.Tensor):
        """Return (node_logits, adj_logits)."""
        return self.decoder(z)

    def predict_properties(self, z: torch.Tensor) -> torch.Tensor:
        """Return [B, n_targets] property predictions from a latent vector."""
        return self.prop_predictor(z)

    # ------------------------------------------------------------------
    # Loss
    # ------------------------------------------------------------------

    def forward(self, data) -> dict[str, torch.Tensor]:
        """Return loss dict: total_loss, recon_loss, kl_loss, prop_loss."""
        mu, logvar = self.encode(data)
        z = self.reparameterise(mu, logvar)

        node_logits, adj_logits = self.decode(z)

        # ---- Reconstruction loss (atom types for real atoms in the batch) ----
        # We use a simplified reconstruction: predict atom types for each real atom
        # grouped by batch. Loss is cross-entropy over real atom types.
        recon_loss = torch.tensor(0.0, device=z.device)
        batch_size = mu.size(0)
        for b in range(batch_size):
            mask = data.batch == b
            real_z = data.z[mask]  # [n_atoms_b]
            n = real_z.size(0)
            if n > node_logits.size(1):
                n = node_logits.size(1)
            pred_logits = node_logits[b, :n, :]  # [n, MAX_Z+1]
            recon_loss = recon_loss + F.cross_entropy(pred_logits, real_z[:n].clamp(max=MAX_Z))
        recon_loss = recon_loss / batch_size

        # ---- KL divergence ----
        kl_loss = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(dim=-1).mean()

        # ---- Property prediction loss (ignore NaN targets) ----
        prop_pred = self.predict_properties(z)
        if hasattr(data, "y") and data.y is not None:
            y = data.y.view(batch_size, -1)
            mask = ~torch.isnan(y)
            if mask.any():
                prop_loss = F.mse_loss(prop_pred[mask], y[mask])
            else:
                prop_loss = torch.tensor(0.0, device=z.device)
        else:
            prop_loss = torch.tensor(0.0, device=z.device)

        total = recon_loss + self.beta * kl_loss + self.lambda_prop * prop_loss

        return {
            "total_loss": total,
            "recon_loss": recon_loss.detach(),
            "kl_loss": kl_loss.detach(),
            "prop_loss": prop_loss.detach(),
        }

    # ------------------------------------------------------------------
    # Latent encoding for inverse design
    # ------------------------------------------------------------------

    @torch.no_grad()
    def embed_dataset(self, dataset, device="cpu") -> tuple[torch.Tensor, list[str]]:
        """Encode all catalysts in a dataset.

        Returns
        -------
        latent : [N, latent_dim]
        ids    : catalyst ID strings
        """
        from torch_geometric.loader import DataLoader

        self.eval()
        self.to(device)
        loader = DataLoader(dataset, batch_size=32, shuffle=False)
        mus = []
        for batch in loader:
            batch = batch.to(device)
            mu, _ = self.encode(batch)
            mus.append(mu.cpu())
        return torch.cat(mus, dim=0), dataset.catalyst_ids

    def decode_to_atoms(self, z: torch.Tensor, threshold: float = 0.5,
                        allowed_z: list[int] | None = None) -> list[list[int]]:
        """Decode latent vectors to lists of atomic numbers.

        Returns a list of lists (one per sample in the batch).
        Atoms with predicted type 0 ("no atom") are excluded.

        Parameters
        ----------
        allowed_z : optional iterable of allowed atomic numbers. When given, the
            decoder may only emit these elements (the "no atom" class 0 is always
            allowed); logits for every other atom type are masked to -inf before
            the argmax. Use this to keep generated compositions within a known
            element set (e.g. the elements present in the training data) rather
            than letting out-of-distribution latent vectors hallucinate elements.
        """
        self.eval()
        node_logits, adj_logits = self.decode(z)
        if allowed_z is not None:
            mask = torch.full((node_logits.size(-1),), float("-inf"),
                              device=node_logits.device, dtype=node_logits.dtype)
            mask[0] = 0.0  # always allow the "no atom" class
            for zi in allowed_z:
                if 0 <= int(zi) < mask.size(0):
                    mask[int(zi)] = 0.0
            node_logits = node_logits + mask
        atom_types = node_logits.argmax(dim=-1)  # [B, max_nodes]
        result = []
        for b in range(z.size(0)):
            types = atom_types[b].tolist()
            real = [t for t in types if t > 0]  # exclude "no atom" (class 0)
            result.append(real)
        return result
