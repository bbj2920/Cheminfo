"""
Train the Graph VAE for catalyst inverse design.

Usage:
    python scripts/train_vae.py --config configs/vae.yaml
    python scripts/train_vae.py --scaffold-col scaffold --scaffold A  # train per scaffold family
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
import copy
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.optim import Adam
from torch_geometric.loader import DataLoader
from tqdm import tqdm

from src.data.dataset import CatalystDataset
from src.models.vae import GraphVAE
from src.utils.viz import training_curve, latent_umap


def beta_schedule(epoch: int, warmup: int = 50, beta_max: float = 0.1) -> float:
    """Linear β annealing from 0 → beta_max over warmup epochs."""
    return min(beta_max, beta_max * epoch / max(warmup, 1))


def train_vae(model, loader, optimizer, device, beta: float) -> dict:
    model.train()
    model.beta = beta
    totals = {"total_loss": 0, "recon_loss": 0, "kl_loss": 0, "prop_loss": 0}
    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        loss_dict = model(batch)
        loss_dict["total_loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        for k in totals:
            totals[k] += loss_dict[k].item() * batch.num_graphs
    n = len(loader.dataset)
    return {k: v / n for k, v in totals.items()}


@torch.no_grad()
def eval_vae(model, loader, device) -> dict:
    model.eval()
    totals = {"total_loss": 0, "recon_loss": 0, "kl_loss": 0, "prop_loss": 0}
    for batch in loader:
        batch = batch.to(device)
        loss_dict = model(batch)
        for k in totals:
            totals[k] += loss_dict[k].item() * batch.num_graphs
    n = len(loader.dataset)
    return {k: v / n for k, v in totals.items()}


def main():
    parser = argparse.ArgumentParser(description="Train Graph VAE for inverse design")
    parser.add_argument("--config", default="configs/vae.yaml")
    parser.add_argument("--xyz-dir", default="data/xyz")
    parser.add_argument("--properties", default="data/properties.csv")
    parser.add_argument("--targets", nargs="+", default=None,
                        help="Target columns; overrides data.targets in the config")
    parser.add_argument("--scaffold-col", default=None,
                        help="CSV column for scaffold labels")
    parser.add_argument("--scaffold", default=None,
                        help="Train on a single scaffold family only (value to match scaffold-col)")
    parser.add_argument("--output-dir", default="results/vae")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    cfg = {}
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    data_cfg = cfg.get("data", {})
    train_cfg = cfg.get("training", {})
    model_cfg = cfg.get("model", {})

    # CLI --targets overrides config data.targets; fall back to legacy default
    targets = args.targets or data_cfg.get("targets") or ["Mw", "Mn", "comonomer_affinity"]

    dataset = CatalystDataset(
        xyz_dir=args.xyz_dir,
        csv_path=args.properties,
        targets=targets,
        cutoff=data_cfg.get("cutoff", 6.0),
        n_gaussians=data_cfg.get("n_gaussians", 64),
        scaffold_col=args.scaffold_col,
    )

    # Optionally filter to a single scaffold family
    if args.scaffold and args.scaffold_col:
        import pandas as pd
        df = pd.read_csv(args.properties)
        keep = df[args.scaffold_col].astype(str) == args.scaffold
        indices = keep[keep].index.tolist()
        dataset_filtered = [dataset[i] for i in indices]
        print(f"Scaffold filter '{args.scaffold}': {len(dataset_filtered)} catalysts")
    else:
        dataset_filtered = [dataset[i] for i in range(len(dataset))]

    val_n = max(1, int(0.1 * len(dataset_filtered)))
    train_data = dataset_filtered[val_n:]
    val_data = dataset_filtered[:val_n]

    bs = train_cfg.get("batch_size", 16)
    train_loader = DataLoader(train_data, batch_size=bs, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=bs, shuffle=False)

    model = GraphVAE(
        n_targets=len(targets),
        latent_dim=model_cfg.get("latent_dim", 32),
        hidden=model_cfg.get("hidden", 128),
        atom_embed=model_cfg.get("atom_embed", 64),
        edge_feat=data_cfg.get("n_gaussians", 64),
        n_enc_layers=model_cfg.get("n_enc_layers", 3),
        beta=model_cfg.get("beta", 0.1),
        lambda_prop=model_cfg.get("lambda_prop", 1.0),
    ).to(args.device)

    optimizer = Adam(model.parameters(), lr=train_cfg.get("lr", 1e-3))
    epochs = train_cfg.get("epochs", 300)
    beta_max = model_cfg.get("beta", 0.1)
    warmup = train_cfg.get("beta_warmup", 50)
    patience = train_cfg.get("patience", 50)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Record the element set present in training so inverse design can restrict
    # decoded compositions to known elements (avoids hallucinated atom types).
    elem_set = set()
    for d in dataset_filtered:
        elem_set.update(int(z) for z in d.z.tolist())
    allowed_elements = sorted(elem_set)
    with open(out / "allowed_elements.json", "w") as f:
        json.dump(allowed_elements, f)
    print(f"Training elements (Z): {allowed_elements}")

    best_val = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    train_hist, val_hist = [], []

    for epoch in tqdm(range(epochs), desc="VAE training"):
        beta = beta_schedule(epoch, warmup, beta_max)
        train_losses = train_vae(model, train_loader, optimizer, args.device, beta)
        val_losses = eval_vae(model, val_loader, args.device)

        train_hist.append(train_losses["total_loss"])
        val_hist.append(val_losses["total_loss"])

        if val_losses["total_loss"] < best_val:
            best_val = val_losses["total_loss"]
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
        if no_improve >= patience:
            print(f"Early stop at epoch {epoch}")
            break

    model.load_state_dict(best_state)
    torch.save(best_state, out / "vae_checkpoint.pt")
    print(f"VAE checkpoint saved to {out}/vae_checkpoint.pt")

    training_curve(train_hist, val_hist, title="VAE training curve",
                   save_path=str(out / "training_curve.png"))

    # Embed all catalysts for visualisation
    latent, ids = model.embed_dataset(dataset, device=args.device)
    np.save(out / "latent_vectors.npy", latent.numpy())
    with open(out / "catalyst_ids.json", "w") as f:
        json.dump(ids, f)

    # UMAP visualisation of latent space
    import pandas as pd
    df = pd.read_csv(args.properties)
    props = {t: df.set_index("catalyst_id").reindex(ids)[t].values for t in targets}
    latent_umap(latent.numpy(), props, ids, save_dir=str(out / "umap"))

    print("VAE training complete.")


if __name__ == "__main__":
    main()
