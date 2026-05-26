"""
Training loop and cross-validation runner shared by all GNN models.
"""

from __future__ import annotations
import copy
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch_geometric.loader import DataLoader
from tqdm import tqdm

from src.utils.metrics import compute_metrics, parity_plot


def masked_mse(pred: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """MSE loss that ignores NaN target values."""
    mask = ~torch.isnan(y)
    if not mask.any():
        return pred.sum() * 0.0
    return nn.functional.mse_loss(pred[mask], y[mask])


def train_one_epoch(model, loader, optimizer, device) -> float:
    model.train()
    total_loss = 0.0
    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        pred = model(batch)
        y = batch.y.view(pred.shape)
        loss = masked_mse(pred, y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        total_loss += loss.item() * batch.num_graphs
    return total_loss / max(len(loader.dataset), 1)


@torch.no_grad()
def evaluate(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    """Return (y_true [N, T], y_pred [N, T]) numpy arrays."""
    model.eval()
    all_true, all_pred = [], []
    for batch in loader:
        batch = batch.to(device)
        pred = model(batch)
        y = batch.y.view(pred.shape)
        all_true.append(y.cpu().numpy())
        all_pred.append(pred.cpu().numpy())
    return np.concatenate(all_true, axis=0), np.concatenate(all_pred, axis=0)


def train_gnn_cv(
    model_fn,                   # callable() → nn.Module
    dataset,                    # CatalystDataset
    splits,                     # list of (train_idx, val_idx)
    targets: list[str],
    cfg: dict,
    output_dir: str,
    device: str = "cpu",
    model_name: str = "model",
) -> dict:
    """Run cross-validation for a GNN model.

    Parameters
    ----------
    model_fn   : zero-argument factory that creates a fresh model for each fold
    dataset    : CatalystDataset
    splits     : list of (train_idx, val_idx) from split.py
    targets    : target column names
    cfg        : training hyperparameters from YAML config
    output_dir : where to save results
    device     : 'cpu' or 'cuda'

    Returns
    -------
    dict of per-target metrics (mean ± std across folds)
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    batch_size = cfg.get("batch_size", 16)
    epochs = cfg.get("epochs", 500)
    lr = cfg.get("lr", 1e-3)
    patience = cfg.get("patience", 50)
    wd = cfg.get("weight_decay", 0.0)

    all_true = []
    all_pred = []

    for fold_i, (train_idx, val_idx) in enumerate(tqdm(splits, desc=f"{model_name} folds")):
        train_data = [dataset[i] for i in train_idx]
        val_data = [dataset[i] for i in val_idx]

        train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False)

        model = model_fn().to(device)
        optimizer = Adam(model.parameters(), lr=lr, weight_decay=wd)
        scheduler = ReduceLROnPlateau(optimizer, patience=patience // 3, factor=0.5)

        best_val_loss = float("inf")
        best_state = copy.deepcopy(model.state_dict())
        no_improve = 0

        for epoch in range(epochs):
            train_loss = train_one_epoch(model, train_loader, optimizer, device)
            y_true_v, y_pred_v = evaluate(model, val_loader, device)
            mask = ~np.isnan(y_true_v)
            if mask.any():
                val_loss = float(np.mean((y_true_v[mask] - y_pred_v[mask]) ** 2))
            else:
                val_loss = float("inf")
            scheduler.step(val_loss)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = copy.deepcopy(model.state_dict())
                no_improve = 0
            else:
                no_improve += 1
            if no_improve >= patience:
                break

        model.load_state_dict(best_state)
        y_true_v, y_pred_v = evaluate(model, val_loader, device)
        all_true.append(y_true_v)
        all_pred.append(y_pred_v)

        # Save checkpoint for this fold
        torch.save(best_state, out / f"fold{fold_i}_checkpoint.pt")

    y_true_all = np.concatenate(all_true, axis=0)
    y_pred_all = np.concatenate(all_pred, axis=0)

    metrics = compute_metrics(y_true_all, y_pred_all, target_names=targets)

    # Save parity plots
    for i, t in enumerate(targets):
        parity_plot(
            y_true_all[:, i], y_pred_all[:, i],
            target_name=t, model_name=model_name,
            save_path=str(out / f"parity_{t}.png"),
        )

    # Save raw predictions
    np.save(out / "y_true.npy", y_true_all)
    np.save(out / "y_pred.npy", y_pred_all)

    return metrics
