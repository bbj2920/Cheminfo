"""
Training loop and cross-validation runner shared by all GNN models.
"""

from __future__ import annotations
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch_geometric.loader import DataLoader
from tqdm import tqdm

from src.utils.metrics import compute_metrics, parity_plot, parity_plot_splits, plot_loss_curves
from src.training.scaler import TargetScaler, save_global_feat_scalers


def masked_mse(pred: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """MSE loss that ignores NaN target values."""
    mask = ~torch.isnan(y)
    if not mask.any():
        return pred.sum() * 0.0
    return nn.functional.mse_loss(pred[mask], y[mask])


def _scaler_tensors(scaler: TargetScaler, device):
    """Return (mean, scale) tensors on device, or (None, None) for method='none'."""
    if scaler.method in ("log", "log-standard"):
        # This trainer applies scaling as a linear (y - mean) / scale tensor op,
        # which cannot express the log transform — it would train on wrong targets.
        raise ValueError(
            f"scaling method {scaler.method!r} is not supported by train.py's "
            "trainer; use scripts/run.py for log-scaled targets"
        )
    if scaler.mean_ is None:
        return None, None
    mean_t  = torch.as_tensor(scaler.mean_,  dtype=torch.float, device=device)
    scale_t = torch.as_tensor(scaler.scale_, dtype=torch.float, device=device)
    return mean_t, scale_t


def train_one_epoch(model, loader, optimizer, device, mean_t, scale_t) -> float:
    model.train()
    total_loss = 0.0
    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        pred = model(batch)
        y = batch.y.view(pred.shape)
        if mean_t is not None:                      # train in normalised target space
            y = (y - mean_t) / scale_t
        loss = masked_mse(pred, y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        total_loss += loss.item() * batch.num_graphs
    return total_loss / max(len(loader.dataset), 1)


@torch.no_grad()
def _val_loss_scaled(model, loader, device, mean_t, scale_t) -> float:
    """MSE in NORMALISED target space — used every epoch for scheduler + early stopping.

    Keeping loss in scaled space (~0-2 range) ensures ReduceLROnPlateau fires at
    sensible thresholds regardless of the raw target magnitude (e.g. Mw ~10^5).
    Cheap: single forward pass, no numpy allocation.
    """
    model.eval()
    total, n = 0.0, 0
    for batch in loader:
        batch = batch.to(device)
        pred = model(batch)
        y = batch.y.view(pred.shape)
        if mean_t is not None:
            y = (y - mean_t) / scale_t        # same normalisation as training
        mask = ~torch.isnan(y)
        if mask.any():
            total += ((pred[mask] - y[mask]) ** 2).sum().item()
            n += int(mask.sum())
    return total / max(n, 1)


@torch.no_grad()
def evaluate(model, loader, device, mean_t, scale_t) -> tuple[np.ndarray, np.ndarray]:
    """Return (y_true [N, T], y_pred [N, T]) numpy arrays in ORIGINAL target units.

    Called ONCE per fold (after early stopping) to compute final CV metrics.
    Not used inside the per-epoch loop — use _val_loss_scaled() there instead.
    """
    model.eval()
    all_true, all_pred = [], []
    for batch in loader:
        batch = batch.to(device)
        pred = model(batch)
        if mean_t is not None:                      # un-scale predictions to raw units
            pred = pred * scale_t + mean_t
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
    scale_method: str = "standard",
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
    fold_train_losses: list[list[float]] = []
    fold_val_losses:   list[list[float]] = []
    fold_best_epochs:  list[int]         = []
    fold_gscalers:     list              = []   # per-fold GlobalFeatScaler (None if no features)

    for fold_i, (train_idx, val_idx) in enumerate(tqdm(splits, desc=f"{model_name} folds")):
        # Input-side scaler: fit on TRAIN rows only, and set it before the loaders
        # are materialised — __getitem__ applies whatever scaler is set at that point.
        if hasattr(dataset, "fit_global_scaler"):
            gscaler = dataset.fit_global_scaler(train_idx)
            dataset.set_global_scaler(gscaler)
            fold_gscalers.append(gscaler)

        train_data = [dataset[i] for i in train_idx]
        val_data = [dataset[i] for i in val_idx]

        train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False)

        # Fit target scaler on TRAIN targets only (no leakage); train in scaled space.
        y_train_raw = np.stack([dataset[i].y.numpy() for i in train_idx])
        scaler = TargetScaler(scale_method).fit(y_train_raw)
        mean_t, scale_t = _scaler_tensors(scaler, device)

        model = model_fn().to(device)
        optimizer = Adam(model.parameters(), lr=lr, weight_decay=wd)
        scheduler = ReduceLROnPlateau(optimizer, patience=patience // 3, factor=0.5)

        best_val_loss = float("inf")
        # Store on CPU so the checkpoint never occupies GPU memory.
        best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        no_improve = 0
        epoch_train: list[float] = []
        epoch_val:   list[float] = []
        best_epoch = 0

        for epoch in range(epochs):
            tr_loss = train_one_epoch(model, train_loader, optimizer, device, mean_t, scale_t)
            # Cheap per-epoch loss in scaled space — correct scale for scheduler/early-stop.
            val_loss = _val_loss_scaled(model, val_loader, device, mean_t, scale_t)
            epoch_train.append(tr_loss)
            epoch_val.append(val_loss)
            scheduler.step(val_loss)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                best_epoch = epoch
                no_improve = 0
            else:
                no_improve += 1
            if no_improve >= patience:
                break

        fold_train_losses.append(epoch_train)
        fold_val_losses.append(epoch_val)
        fold_best_epochs.append(best_epoch)

        # Restore best checkpoint, then run evaluate() ONCE to get original-unit metrics.
        model.load_state_dict(best_state)
        y_true_v, y_pred_v = evaluate(model, val_loader, device, mean_t, scale_t)
        all_true.append(y_true_v)
        all_pred.append(y_pred_v)

        # Save checkpoint for this fold
        torch.save(best_state, out / f"fold{fold_i}_checkpoint.pt")

        # Explicitly free GPU memory before the next fold starts.
        del model, optimizer, scheduler, best_state, train_loader, val_loader
        if device != "cpu":
            torch.cuda.empty_cache()

    y_true_all = np.concatenate(all_true, axis=0)
    y_pred_all = np.concatenate(all_pred, axis=0)

    # Persist a full-data scaler so predict.py can un-scale at inference time.
    y_all = np.stack([dataset[i].y.numpy() for i in range(len(dataset))])
    sc = TargetScaler(scale_method).fit(y_all)
    scaler_obj = {
        "method": scale_method,
        "targets": list(targets),
        "mean":  None if sc.mean_  is None else np.asarray(sc.mean_).tolist(),
        "scale": None if sc.scale_ is None else np.asarray(sc.scale_).tolist(),
    }
    with open(out / "scaler.json", "w") as f:
        json.dump(scaler_obj, f, indent=2)

    # Input-side statistics, one entry per fold{i}_checkpoint.pt, so inference
    # (GNNScorer / predict.py) reproduces each fold's exact featurisation.
    if any(g is not None for g in fold_gscalers):
        save_global_feat_scalers(out / "global_feat_scaler.json",
                                 dataset.feature_cols, fold_gscalers)

    # Save loss curves (JSON for programmatic access, PNG for quick visual check).
    with open(out / "loss_curves.json", "w") as f:
        json.dump({
            "model": model_name,
            "folds": [
                {"train": tr, "val": vl, "best_epoch": be}
                for tr, vl, be in zip(fold_train_losses, fold_val_losses, fold_best_epochs)
            ],
        }, f)
    plot_loss_curves(
        fold_train_losses, fold_val_losses,
        best_epochs=fold_best_epochs,
        model_name=model_name,
        save_path=str(out / "loss_curves.png"),
    )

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


def train_gnn_holdout(
    model_fn,
    dataset,
    val_frac: float,
    test_frac: float,
    targets: list[str],
    cfg: dict,
    output_dir: str,
    device: str = "cpu",
    model_name: str = "model",
    scale_method: str = "standard",
    seed: int = 42,
) -> dict:
    """Train a GNN with a fixed train/val/test split; save a single best checkpoint.

    The best checkpoint is the model state with the lowest validation loss
    (in normalised target space) across all epochs.  It is saved as
    ``best_checkpoint.pt`` and is the file used by ``predict.py`` for inference.

    Split indices are saved to ``train/val/test_idx.npy`` so the held-out test
    set can be reconstructed exactly for later analysis.

    Parameters
    ----------
    val_frac  : fraction of N reserved for early-stopping validation (e.g. 0.1)
    test_frac : fraction of N reserved for final evaluation (e.g. 0.1)
    seed      : controls the random permutation used to assign indices to splits
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    batch_size = cfg.get("batch_size", 16)
    epochs     = cfg.get("epochs", 500)
    lr         = cfg.get("lr", 1e-3)
    patience   = cfg.get("patience", 50)
    wd         = cfg.get("weight_decay", 0.0)

    N   = len(dataset)
    rng = np.random.RandomState(seed)
    idx = rng.permutation(N)

    n_test  = max(1, int(N * test_frac))
    n_val   = max(1, int(N * val_frac))
    n_train = N - n_val - n_test

    if n_train < 2:
        raise ValueError(
            f"Too few training samples ({n_train}) with N={N}, "
            f"val_frac={val_frac}, test_frac={test_frac}.  Reduce the fractions."
        )

    test_idx  = idx[:n_test]
    val_idx   = idx[n_test : n_test + n_val]
    train_idx = idx[n_test + n_val :]

    # Input-side scaler: fit on the TRAIN split only — never on val/test — and set
    # it before the loaders are materialised.
    holdout_gscaler = None
    if hasattr(dataset, "fit_global_scaler"):
        holdout_gscaler = dataset.fit_global_scaler(train_idx)
        dataset.set_global_scaler(holdout_gscaler)

    train_loader = DataLoader([dataset[i] for i in train_idx], batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader([dataset[i] for i in val_idx],   batch_size=batch_size, shuffle=False)
    test_loader  = DataLoader([dataset[i] for i in test_idx],  batch_size=batch_size, shuffle=False)

    y_train_raw = np.stack([dataset[i].y.numpy() for i in train_idx])
    scaler      = TargetScaler(scale_method).fit(y_train_raw)
    mean_t, scale_t = _scaler_tensors(scaler, device)

    model     = model_fn().to(device)
    optimizer = Adam(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = ReduceLROnPlateau(optimizer, patience=patience // 3, factor=0.5)

    best_val_loss = float("inf")
    best_state    = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    no_improve    = 0
    best_epoch    = 0
    train_losses: list[float] = []
    val_losses:   list[float] = []

    for epoch in tqdm(range(epochs), desc=f"{model_name} holdout"):
        tr_loss  = train_one_epoch(model, train_loader, optimizer, device, mean_t, scale_t)
        val_loss = _val_loss_scaled(model, val_loader, device, mean_t, scale_t)
        train_losses.append(tr_loss)
        val_losses.append(val_loss)
        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state    = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_epoch    = epoch
            no_improve    = 0
        else:
            no_improve += 1
        if no_improve >= patience:
            break

    torch.save(best_state, out / "best_checkpoint.pt")
    np.save(out / "train_idx.npy", train_idx)
    np.save(out / "val_idx.npy",   val_idx)
    np.save(out / "test_idx.npy",  test_idx)

    # Input-side statistics (single entry, matching best_checkpoint.pt) so
    # inference reproduces the training featurisation.
    if holdout_gscaler is not None:
        save_global_feat_scalers(out / "global_feat_scaler.json",
                                 dataset.feature_cols, [holdout_gscaler])

    model.load_state_dict(best_state)
    y_true_test,  y_pred_test  = evaluate(model, test_loader,  device, mean_t, scale_t)
    y_true_val,   y_pred_val   = evaluate(model, val_loader,   device, mean_t, scale_t)
    y_true_train, y_pred_train = evaluate(model, train_loader, device, mean_t, scale_t)

    scaler_obj = {
        "method":  scale_method,
        "targets": list(targets),
        "mean":    None if scaler.mean_  is None else np.asarray(scaler.mean_).tolist(),
        "scale":   None if scaler.scale_ is None else np.asarray(scaler.scale_).tolist(),
    }
    with open(out / "scaler.json", "w") as f:
        json.dump(scaler_obj, f, indent=2)

    with open(out / "loss_curves.json", "w") as f:
        json.dump({
            "model": model_name, "holdout": True,
            "best_epoch": best_epoch,
            "n_train": int(n_train), "n_val": int(n_val), "n_test": int(n_test),
            "train": train_losses, "val": val_losses,
        }, f)
    plot_loss_curves(
        [train_losses], [val_losses],
        best_epochs=[best_epoch],
        model_name=model_name,
        save_path=str(out / "loss_curves.png"),
    )

    metrics = compute_metrics(y_true_test, y_pred_test, target_names=targets)

    for i, t in enumerate(targets):
        parity_plot_splits(
            {
                "train": (y_true_train[:, i], y_pred_train[:, i]),
                "val":   (y_true_val[:, i],   y_pred_val[:, i]),
                "test":  (y_true_test[:, i],  y_pred_test[:, i]),
            },
            target_name=t, model_name=model_name,
            metric_split="test",
            save_path=str(out / f"parity_{t}.png"),
        )

    # y_true/pred.npy keep the test split (used by downstream tooling); the full
    # split predictions are saved separately for re-plotting.
    np.save(out / "y_true.npy", y_true_test)
    np.save(out / "y_pred.npy", y_pred_test)
    np.savez(
        out / "predictions_splits.npz",
        y_true_train=y_true_train, y_pred_train=y_pred_train,
        y_true_val=y_true_val,     y_pred_val=y_pred_val,
        y_true_test=y_true_test,   y_pred_test=y_pred_test,
    )

    del model, optimizer, scheduler, best_state
    if device != "cpu":
        torch.cuda.empty_cache()

    print(f"\nHoldout split: train={n_train}  val={n_val}  test={n_test}")
    print(f"Best epoch   : {best_epoch}  (val_loss={best_val_loss:.4f})")

    return metrics
