"""
All-in-one model runner driven entirely by a YAML config file.

    python scripts/run.py configs/my_run.yaml

Every setting — model, data paths, splitting, target scaling, training,
uncertainty method, and output — is specified in the YAML.
See configs/run_template.yaml for the full list of options.

Output (written to a timestamped run dir: <output.dir>/<YYYY-MM-DD_HHMMSS>/):
    config.yaml                snapshot of the exact config used for this run
    run_meta.json              timestamp, model, FEATURIZE_VERSION, source config
    parity_{target}.png        train + val parity with uncertainty error bars
    calibration_{target}.png   coverage curve + miscalibration bar chart
    metrics.json               CV metrics (R², RMSE, MAE) + calibration metrics
    y_true.npy                 out-of-fold true values [N, T]
    y_pred.npy                 out-of-fold val predictions [N, T]
    y_std.npy                  per-sample predictive std  [N, T] (0 if method=none)
    fold{i}_checkpoint.pt      best model state per CV fold (GNN, if save_checkpoints)
"""

from __future__ import annotations
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import yaml
from tqdm import tqdm

from src.data.split import get_splits
from src.training.scaler import TargetScaler, save_global_feat_scalers
from src.utils.metrics import (
    compute_metrics, bootstrap_metrics, parity_plot_full, calibration_plot,
    plot_loss_curves,
)
from src.utils.uncertainty import calibration_metrics

BASELINE_MODELS = ("rf", "xgboost", "gpr", "tabpfn")


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _resolve_device(cfg: dict) -> str:
    d = cfg.get("training", {}).get("device", "auto")
    if d == "auto":
        try:
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"
    return d


def _build_gnn(cfg: dict, n_targets: int, n_gaussians: int, n_global_feat: int = 0):
    m = cfg["model"]
    name = m["name"]
    cutoff = cfg.get("data", {}).get("cutoff", 6.0)
    if name == "schnet":
        from src.models.schnet_model import SchNetRegressor
        return SchNetRegressor(
            n_targets=n_targets,
            hidden_channels=m.get("hidden_channels", 128),
            num_filters=m.get("num_filters", 128),
            num_interactions=m.get("num_interactions", 6),
            num_gaussians=n_gaussians,
            cutoff=cutoff,
            dropout=m.get("dropout", 0.1),
            pool=m.get("pool", "add"),
            n_global_feat=n_global_feat,
        )
    if name == "dimenet":
        from src.models.dimenet_model import DimeNetPPRegressor
        return DimeNetPPRegressor(
            n_targets=n_targets,
            hidden_channels=m.get("hidden_channels", 128),
            out_channels=m.get("out_channels", 64),
            num_blocks=m.get("num_blocks", 4),
            int_emb_size=m.get("int_emb_size", 64),
            basis_emb_size=m.get("basis_emb_size", 8),
            out_emb_channels=m.get("out_emb_channels", 256),
            num_spherical=m.get("num_spherical", 7),
            num_radial=m.get("num_radial", 6),
            cutoff=cutoff,
            envelope_exponent=m.get("envelope_exponent", 5),
            dropout=m.get("dropout", 0.0),
            pool=m.get("pool", "add"),
            n_global_feat=n_global_feat,
        )
    if name == "cgcnn":
        from src.models.cgcnn_model import CGCNNRegressor
        return CGCNNRegressor(
            n_targets=n_targets,
            atom_embed=m.get("atom_embed", 64),
            edge_feat_dim=n_gaussians,
            hidden=m.get("hidden", 128),
            n_layers=m.get("n_layers", 4),
            dropout=m.get("dropout", 0.1),
            pool=m.get("pool", "mean"),
            n_global_feat=n_global_feat,
        )
    if name == "mpnn":
        from src.models.mpnn_model import DMPNNRegressor
        return DMPNNRegressor(
            n_targets=n_targets,
            atom_embed=m.get("atom_embed", 64),
            edge_feat_dim=n_gaussians,
            hidden=m.get("hidden", 256),
            n_steps=m.get("n_steps", 3),
            dropout=m.get("dropout", 0.1),
            pool=m.get("pool", "mean"),
            n_global_feat=n_global_feat,
        )
    if name == "comenet":
        from src.models.comenet_model import CoMENetRegressor
        return CoMENetRegressor(
            n_targets=n_targets,
            hidden_channels=m.get("hidden_channels", 128),
            num_blocks=m.get("num_blocks", 4),
            int_emb_size=m.get("int_emb_size", 64),
            basis_emb_size=m.get("basis_emb_size", 8),
            out_emb_channels=m.get("out_emb_channels", 256),
            num_spherical=m.get("num_spherical", 7),
            num_radial=m.get("num_radial", 6),
            num_torsional=m.get("num_torsional", 4),
            cutoff=cutoff,
            envelope_exponent=m.get("envelope_exponent", 5),
            dropout=m.get("dropout", 0.0),
            pool=m.get("pool", "add"),
            n_global_feat=n_global_feat,
        )
    if name == "spherenet":
        from src.models.spherenet_model import SphereNetRegressor
        return SphereNetRegressor(
            n_targets=n_targets,
            hidden_channels=m.get("hidden_channels", 128),
            num_blocks=m.get("num_blocks", 4),
            int_emb_size=m.get("int_emb_size", 64),
            basis_emb_size=m.get("basis_emb_size", 8),
            out_emb_channels=m.get("out_emb_channels", 256),
            num_spherical=m.get("num_spherical", 7),
            num_radial=m.get("num_radial", 6),
            num_torsional=m.get("num_torsional", 4),
            cutoff=cutoff,
            envelope_exponent=m.get("envelope_exponent", 5),
            dropout=m.get("dropout", 0.0),
            pool=m.get("pool", "add"),
            n_global_feat=n_global_feat,
        )
    raise ValueError(f"Unknown GNN model: {name!r}")


def _split_params(split_cfg: dict) -> tuple[str, int, int]:
    """Return (mode, k, n_repeats). n_repeats is 1 unless mode='repeated_kfold'."""
    mode = split_cfg.get("mode", "kfold")
    k = split_cfg.get("k", 5)
    n_repeats = split_cfg.get("n_repeats", 5) if mode == "repeated_kfold" else 1
    return mode, k, n_repeats


def _evaluate_oof(
    val_true: np.ndarray,     # [R, N, T] out-of-fold truths (identical across R)
    val_pred: np.ndarray,     # [R, N, T] out-of-fold predictions
    dummy_pred: np.ndarray,   # [R, N, T] train-fold-mean predictions
    targets: list[str],
    seed: int = 42,
) -> tuple[dict, dict, np.ndarray, np.ndarray]:
    """Pool out-of-fold predictions across CV repeats and score them honestly:
    point metrics + bootstrap 95% CIs + per-repeat R² spread + a dummy
    (train-mean predictor) reference. A model that does not clearly beat the
    dummy — CI and all — has learned nothing at this N.

    Returns (metrics, dummy_metrics, pooled_true [N,T], pooled_pred [N,T]).
    """
    n_repeats = val_pred.shape[0]
    y_true = val_true[0]
    y_pred = np.nanmean(val_pred, axis=0)
    y_dummy = np.nanmean(dummy_pred, axis=0)

    metrics = compute_metrics(y_true, y_pred, target_names=targets)
    boot = bootstrap_metrics(y_true, y_pred, target_names=targets, seed=seed)
    for t in targets:
        metrics[t].update(boot[t])

    if n_repeats > 1:
        for i, t in enumerate(targets):
            r2s = [compute_metrics(val_true[r][:, [i]], val_pred[r][:, [i]],
                                   target_names=[t])[t]["R2"]
                   for r in range(n_repeats)]
            r2s = [r for r in r2s if not np.isnan(r)]
            if r2s:
                metrics[t]["R2_repeats_mean"] = float(np.mean(r2s))
                metrics[t]["R2_repeats_std"]  = float(np.std(r2s))

    dummy_metrics = compute_metrics(y_true, y_dummy, target_names=targets)
    return metrics, dummy_metrics, y_true, y_pred


def _print_final_metrics(metrics: dict, dummy_metrics: dict) -> None:
    print("CV metrics (out-of-fold, pooled across repeats):")
    for t, m in metrics.items():
        n = m.get("n", 0)
        ci = m.get("R2_CI95")
        ci_s = f"  95% CI [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else ""
        rep = ""
        if "R2_repeats_mean" in m:
            rep = f"  (per-repeat R²={m['R2_repeats_mean']:.3f}±{m['R2_repeats_std']:.3f})"
        print(f"  {t:30s}  R²={m['R2']:.3f}{ci_s}{rep}"
              f"  RMSE={m['RMSE']:.3f}  MAE={m['MAE']:.3f}  n={n}")
        d = dummy_metrics.get(t, {})
        if d:
            print(f"  {'':30s}  dummy (train-mean) R²={d['R2']:.3f}  RMSE={d['RMSE']:.3f}"
                  f"  → model must beat this to have learned anything")
        if n and n < 30:
            print(f"  {'':30s}  ⚠ only {n} out-of-fold points — the point estimate is "
                  "noisy, judge by the CI")


def _save_scaler(output_dir: Path, method: str, y_all: np.ndarray, targets: list[str]) -> None:
    """Persist a target scaler fit on the FULL training targets to scaler.json.

    Inference (predict.py / GNNScorer) loads this instead of re-fitting from a CSV,
    so un-scaling at inference exactly matches training. y_all is [N, T] over the
    same catalysts the model was trained on (the csv∩xyz intersection).
    """
    sc = TargetScaler(method).fit(y_all)
    obj = {
        "method": method,
        "targets": list(targets),
        "mean": None if sc.mean_ is None else np.asarray(sc.mean_).tolist(),
        "scale": None if sc.scale_ is None else np.asarray(sc.scale_).tolist(),
    }
    with open(output_dir / "scaler.json", "w") as f:
        json.dump(obj, f, indent=2)


def _report_overfit(metrics: dict, targets: list[str], output_dir: Path, epochs: int) -> None:
    """Print + save an overfit sanity-check verdict from train-on-all metrics."""
    with open(output_dir / "overfit_check.json", "w") as f:
        json.dump({"note": "trained on ALL data, no early stopping, predicted the same data",
                   "epochs": epochs, "metrics": metrics}, f, indent=2)
    print("\nOverfit sanity check (train on all data, no early stopping → predict same data):")
    for t in targets:
        m = metrics[t]
        print(f"  {t:30s}  train R²={m['R2']:.3f}  RMSE={m['RMSE']:.3f}  MAE={m['MAE']:.3f}")
    worst = min(metrics[t]["R2"] for t in targets)
    if worst >= 0.9:
        print("  → Model CAN fit the data. A much lower CV R² then means a "
              "generalization gap (overfitting) — needs more data / regularization, not capacity.")
    elif worst >= 0.5:
        print("  → Model only partially fits the training data — borderline capacity/training. "
              "Try more epochs, more capacity, or check the features.")
    else:
        print("  → Model CANNOT fit the training data (underfitting). A low CV score is then "
              "expected — increase epochs/capacity, check featurisation, or use another model.")


def _overfit_check_gnn(cfg, dataset, targets, scale_meth, n_gauss, n_global, device,
                       batch_size, lr, wd, epochs, output_dir) -> dict:
    """Train one GNN on ALL data with no early stopping, predict that same data,
    and report the train-set fit (see _report_overfit for interpretation)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.optim import Adam
    from torch_geometric.loader import DataLoader

    N = len(dataset)
    all_y  = np.stack([dataset[i].y.numpy() for i in range(N)])
    scaler = TargetScaler(scale_meth).fit(all_y)
    loader = DataLoader(list(dataset), batch_size=batch_size, shuffle=True)

    model = _build_gnn(cfg, len(targets), n_gauss, n_global_feat=n_global).to(device)
    opt = Adam(model.parameters(), lr=lr, weight_decay=wd)
    model.train()
    for _ in range(epochs):
        for batch in loader:
            batch = batch.to(device)
            opt.zero_grad()
            pred  = model(batch)
            y_raw = batch.y.view(pred.shape).cpu().numpy()
            y_sc  = torch.tensor(scaler.transform(y_raw), dtype=torch.float, device=device)
            mask  = ~torch.isnan(y_sc)
            if mask.any():
                loss = F.mse_loss(pred[mask], y_sc[mask])
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()

    eval_loader = DataLoader(list(dataset), batch_size=batch_size, shuffle=False)
    pred = scaler.inverse_transform(_predict(model, eval_loader, device))
    metrics = compute_metrics(all_y, pred, target_names=targets)
    _report_overfit(metrics, targets, output_dir, epochs)
    del model, opt
    if device != "cpu":
        torch.cuda.empty_cache()
    return metrics


def _predict(model, loader, device: str) -> np.ndarray:
    """Single deterministic forward pass. Returns [N, T] in model output space."""
    import torch
    model.eval()
    out = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            out.append(model(batch).cpu().numpy())
    return np.concatenate(out, axis=0)


# ─── GNN CV runner ────────────────────────────────────────────────────────────

def run_gnn(cfg: dict, output_dir: Path) -> tuple[dict, dict, dict]:
    import torch
    import torch.nn.functional as F
    import torch.nn as nn
    from torch.optim import Adam
    from torch.optim.lr_scheduler import ReduceLROnPlateau
    from torch_geometric.loader import DataLoader

    from src.data.dataset import CatalystDataset
    from src.utils.uncertainty import mc_dropout_predict, ensemble_predict_with_scalers

    data_cfg   = cfg["data"]
    split_cfg  = cfg.get("split", {})
    train_cfg  = cfg.get("training", {})
    unc_cfg    = cfg.get("uncertainty", {})
    scale_meth = cfg.get("scaling", {}).get("targets", "standard")
    save_ckpt  = cfg.get("output", {}).get("save_checkpoints", True)
    confidence = unc_cfg.get("confidence", 0.95)

    model_name = cfg["model"]["name"]
    targets    = data_cfg["targets"]
    n_targets  = len(targets)
    n_gauss      = data_cfg.get("n_gaussians", 64)
    feature_cols = data_cfg.get("features", []) or []
    n_global     = len(feature_cols)
    device       = _resolve_device(cfg)
    seed       = split_cfg.get("seed", 42)
    split_mode, split_k, n_repeats = _split_params(split_cfg)
    is_loocv   = split_mode == "loocv"

    torch.manual_seed(seed)
    np.random.seed(seed)

    # ── Dataset ───────────────────────────────────────────────────────────────
    dataset = CatalystDataset(
        xyz_dir      = data_cfg["xyz_dir"],
        csv_path     = data_cfg["properties_csv"],
        targets      = targets,
        cutoff       = data_cfg.get("cutoff", 6.0),
        n_gaussians  = n_gauss,
        scaffold_col = data_cfg.get("scaffold_col"),
        feature_cols = feature_cols,
        with_quads   = (model_name == "spherenet"),   # torsion quads: SphereNet only
    )
    N = len(dataset)

    # Persist a full-data target scaler for inference (predict.py loads this).
    _save_scaler(output_dir, scale_meth,
                 np.stack([dataset[i].y.numpy() for i in range(N)]), targets)

    scaffold_labels = dataset.scaffold_labels if split_mode == "scaffold" else None
    splits = get_splits(
        N,
        mode            = split_mode,
        k               = split_k,
        seed            = seed,
        scaffold_labels = scaffold_labels,
        n_repeats       = n_repeats,
    )
    folds_per_repeat = len(splits) // n_repeats
    print(f"CV: {len(splits)} folds ({n_repeats} repeat(s)), N={N}, device={device}")

    batch_size = train_cfg.get("batch_size", 16)
    epochs     = train_cfg.get("epochs", 500)
    lr         = train_cfg.get("lr", 1e-3)
    patience   = train_cfg.get("patience", 60)
    wd         = train_cfg.get("weight_decay", 0.0)
    unc_method = unc_cfg.get("method", "none")
    n_passes   = unc_cfg.get("n_forward_passes", 30)

    # Buffers for out-of-fold results — one [N, T] layer per CV repeat
    val_true_all  = np.full((n_repeats, N, n_targets), np.nan)
    val_pred_all  = np.full((n_repeats, N, n_targets), np.nan)
    val_std_all   = np.zeros((n_repeats, N, n_targets))
    dummy_pred_all = np.full((n_repeats, N, n_targets), np.nan)

    train_true_parts: list[np.ndarray] = []
    train_pred_parts: list[np.ndarray] = []
    fold_state_dicts: list[dict]       = []
    fold_scalers:     list[TargetScaler] = []
    fold_gscalers:    list = []          # per-fold GlobalFeatScaler (None if no features)
    fold_train_losses: list[list[float]] = []
    fold_val_losses:   list[list[float]] = []
    fold_best_epochs:  list[int]         = []

    # Fraction of each training fold reserved for early-stopping validation. The
    # held-out test sample(s) (val_idx) must NEVER be used for model selection,
    # otherwise the CV metric leaks (this was the LOOCV-inflation bug).
    es_frac = train_cfg.get("es_val_frac", 0.15)
    es_rng  = np.random.default_rng(seed)

    # ── CV loop ───────────────────────────────────────────────────────────────
    for fold_i, (train_idx, val_idx) in enumerate(tqdm(splits, desc=f"{model_name}")):
        rep = fold_i // folds_per_repeat   # which CV repeat this fold belongs to

        # Carve an early-stopping subset OUT of the training fold. The model trains
        # on fit_idx, early-stops on es_idx, and is finally evaluated on val_idx —
        # so the test sample never influences which epoch/checkpoint is chosen.
        train_idx = np.asarray(train_idx)
        perm   = es_rng.permutation(len(train_idx))
        n_es   = min(max(1, round(es_frac * len(train_idx))), len(train_idx) - 1)
        es_idx  = train_idx[perm[:n_es]]
        fit_idx = train_idx[perm[n_es:]]

        # Scaler fitted on the model's training samples only (fit_idx)
        train_y_raw = np.stack([dataset[i].y.numpy() for i in fit_idx])
        scaler = TargetScaler(scale_meth).fit(train_y_raw)
        fold_scalers.append(scaler)

        # Input-side scaler, same rule: fit on fit_idx only, never on val_idx.
        # Must be set BEFORE the loaders are built — __getitem__ applies whatever
        # scaler is set at the moment the list is materialised.
        gscaler = dataset.fit_global_scaler(fit_idx)
        dataset.set_global_scaler(gscaler)
        fold_gscalers.append(gscaler)

        train_loader = DataLoader([dataset[i] for i in fit_idx], batch_size=batch_size, shuffle=True)
        es_loader    = DataLoader([dataset[i] for i in es_idx],  batch_size=batch_size, shuffle=False)
        val_loader   = DataLoader([dataset[i] for i in val_idx], batch_size=batch_size, shuffle=False)

        model = _build_gnn(cfg, n_targets, n_gauss, n_global_feat=n_global).to(device)
        opt   = Adam(model.parameters(), lr=lr, weight_decay=wd)
        sched = ReduceLROnPlateau(opt, patience=max(1, patience // 3), factor=0.5)

        best_val  = float("inf")
        # CPU-side checkpoint: never occupies GPU memory.
        best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        no_improv  = 0
        epoch_train_l: list[float] = []
        epoch_val_l:   list[float] = []
        best_ep = 0

        for _ep in range(epochs):
            # Train
            model.train()
            tr_total, tr_n = 0.0, 0
            for batch in train_loader:
                batch = batch.to(device)
                opt.zero_grad()
                pred  = model(batch)
                y_raw = batch.y.view(pred.shape).cpu().numpy()
                y_sc  = torch.tensor(scaler.transform(y_raw), dtype=torch.float, device=device)
                mask  = ~torch.isnan(y_sc)
                if mask.any():
                    loss = F.mse_loss(pred[mask], y_sc[mask])
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    opt.step()
                    tr_total += loss.item() * int(mask.sum())
                    tr_n     += int(mask.sum())
            epoch_train_l.append(tr_total / max(tr_n, 1))

            # Early-stopping validation on es_idx (NOT the test fold val_idx)
            model.eval()
            vloss_list = []
            with torch.no_grad():
                for batch in es_loader:
                    batch = batch.to(device)
                    pred  = model(batch)
                    y_raw = batch.y.view(pred.shape).cpu().numpy()
                    y_sc  = torch.tensor(scaler.transform(y_raw), dtype=torch.float, device=device)
                    mask  = ~torch.isnan(y_sc)
                    if mask.any():
                        vloss_list.append(F.mse_loss(pred[mask], y_sc[mask]).item())
            vl = float(np.mean(vloss_list)) if vloss_list else float("inf")
            epoch_val_l.append(vl)
            sched.step(vl)

            if vl < best_val:
                best_val   = vl
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                best_ep    = _ep
                no_improv  = 0
            else:
                no_improv += 1
            if no_improv >= patience:
                break

        fold_train_losses.append(epoch_train_l)
        fold_val_losses.append(epoch_val_l)
        fold_best_epochs.append(best_ep)

        model.load_state_dict(best_state)
        fold_state_dicts.append(best_state)   # already CPU tensors
        if save_ckpt:
            torch.save(best_state, output_dir / f"fold{fold_i}_checkpoint.pt")

        # ── Val predictions + fold uncertainty ────────────────────────────────
        if unc_method == "mc_dropout":
            val_pred_sc, val_std_sc = mc_dropout_predict(model, val_loader, device, n_passes)
        else:
            val_pred_sc = _predict(model, val_loader, device)
            val_std_sc  = np.zeros_like(val_pred_sc)

        val_y_raw  = np.stack([dataset[i].y.numpy() for i in val_idx])
        val_pred_f = scaler.inverse_transform(val_pred_sc)
        val_true_all[rep, val_idx] = val_y_raw
        val_pred_all[rep, val_idx] = val_pred_f
        val_std_all[rep, val_idx]  = scaler.inverse_transform_std(val_std_sc, y_ref=val_pred_f)
        # Dummy reference: predict the training-fold mean for every val sample
        dummy_pred_all[rep, val_idx] = np.nanmean(train_y_raw, axis=0)

        # ── Train predictions (parity plot; skip for LOOCV) ───────────────────
        if not is_loocv:
            tl_eval = DataLoader([dataset[i] for i in train_idx], batch_size=batch_size, shuffle=False)
            tr_pred_sc = _predict(model, tl_eval, device)
            train_true_parts.append(np.stack([dataset[i].y.numpy() for i in train_idx]))
            train_pred_parts.append(scaler.inverse_transform(tr_pred_sc))

        # Free GPU memory before the next fold.
        del model, opt, sched, train_loader, val_loader
        if device != "cpu":
            torch.cuda.empty_cache()

    # ── Pool out-of-fold results across repeats + score against dummy ─────────
    metrics, dummy_metrics, val_true_pool, val_pred_pool = _evaluate_oof(
        val_true_all, val_pred_all, dummy_pred_all, targets, seed=seed)
    val_std_pool = np.nanmean(val_std_all, axis=0)

    if any(g is not None for g in fold_gscalers):
        save_global_feat_scalers(output_dir / "global_feat_scaler.json",
                                 feature_cols, fold_gscalers)

    # ── Ensemble uncertainty (post-CV) ────────────────────────────────────────
    if unc_method == "ensemble" and len(fold_state_dicts) > 1:
        print("Computing ensemble uncertainty on full dataset …")
        # With global features, each fold model expects its own input scaling.
        # Hand the predictor a lazy per-fold loader factory: one loader exists at
        # a time (eager lists would hold folds×N cloned graphs — O(N²) for LOOCV),
        # and no shared loader is built since it would go unused.
        full_loader = fold_loaders = None
        if n_global:
            def fold_loaders(i):
                dataset.set_global_scaler(fold_gscalers[i])
                return DataLoader(list(dataset), batch_size=batch_size, shuffle=False)
        else:
            full_loader = DataLoader(list(dataset), batch_size=batch_size, shuffle=False)
        fold_models = []
        for sd in fold_state_dicts:
            m = _build_gnn(cfg, n_targets, n_gauss, n_global_feat=n_global).to(device)
            m.load_state_dict(sd)
            fold_models.append(m)
        ens_mean, ens_std = ensemble_predict_with_scalers(
            fold_models, fold_scalers, full_loader, device, loaders=fold_loaders)
        # Replace pooled std with ensemble std for val positions
        val_std_pool = ens_std
        np.save(output_dir / "y_pred_ensemble_mean.npy", ens_mean)
        np.save(output_dir / "y_pred_ensemble_std.npy", ens_std)

    # ── Loss curves ───────────────────────────────────────────────────────────
    with open(output_dir / "loss_curves.json", "w") as f:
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
        save_path=str(output_dir / "loss_curves.png"),
    )

    # ── Save arrays (pooled over repeats; per-repeat kept when n_repeats > 1) ──
    np.save(output_dir / "y_true.npy", val_true_pool)
    np.save(output_dir / "y_pred.npy", val_pred_pool)
    np.save(output_dir / "y_std.npy",  val_std_pool)
    if n_repeats > 1:
        np.save(output_dir / "y_pred_repeats.npy", val_pred_all)

    train_true = np.concatenate(train_true_parts, axis=0) if train_true_parts else None
    train_pred = np.concatenate(train_pred_parts, axis=0) if train_pred_parts else None

    # ── Plots + calibration ───────────────────────────────────────────────────
    cal_results = {}
    has_unc     = unc_method != "none"

    for i, t in enumerate(targets):
        std_i = val_std_pool[:, i] if has_unc else None
        tr    = (train_true[:, i], train_pred[:, i]) if train_true is not None else None

        parity_plot_full(
            y_true_val  = val_true_pool[:, i],
            y_pred_val  = val_pred_pool[:, i],
            y_std_val   = std_i,
            train_data  = tr,
            target_name = t,
            model_name  = model_name,
            confidence  = confidence,
            save_path   = str(output_dir / f"parity_{t}.png"),
        )

        if has_unc:
            mask = ~np.isnan(val_true_pool[:, i])
            cm = calibration_metrics(
                val_true_pool[mask, i], val_pred_pool[mask, i], val_std_pool[mask, i]
            )
            cal_results[t] = cm
            calibration_plot(
                cm, target_name=t, model_name=model_name,
                save_path=str(output_dir / f"calibration_{t}.png"),
            )

    # ── Overfit sanity check (does the model have the capacity to fit at all?) ──
    if train_cfg.get("overfit_check", True):
        # Trains on ALL data by construction, so full-data input scaling is the
        # right choice here — there is no held-out set to leak into.
        dataset.set_global_scaler(dataset.fit_global_scaler(np.arange(N)))
        _overfit_check_gnn(cfg, dataset, targets, scale_meth, n_gauss, n_global, device,
                           batch_size, lr, wd, train_cfg.get("overfit_epochs", epochs),
                           output_dir)

    return metrics, cal_results, dummy_metrics


# ─── Baseline CV runner ───────────────────────────────────────────────────────

def run_baseline(cfg: dict, output_dir: Path) -> tuple[dict, dict, dict]:
    from src.data.dataset import (
        load_soap_arrays, load_pretrained_arrays, load_tabular_arrays,
    )
    from src.models.baseline import BaselineModel

    data_cfg   = cfg["data"]
    split_cfg  = cfg.get("split", {})
    soap_cfg   = cfg.get("soap", {})
    unc_cfg    = cfg.get("uncertainty", {})
    scale_meth = cfg.get("scaling", {}).get("targets", "standard")
    confidence = unc_cfg.get("confidence", 0.95)

    model_name = cfg["model"]["name"]
    targets    = data_cfg["targets"]
    n_targets  = len(targets)
    seed       = split_cfg.get("seed", 42)
    unc_method = unc_cfg.get("method", "none")
    split_mode, split_k, n_repeats = _split_params(split_cfg)
    is_loocv   = split_mode == "loocv"

    # Baseline hyperparams
    bm_kwargs = {k: cfg["model"][k] for k in
                 ("n_estimators", "max_depth", "min_samples_leaf",
                  "learning_rate", "subsample", "colsample_bytree",
                  "dropout", "rate_drop", "skip_drop",   # dropout → XGBoost DART
                  "nu", "noise_level", "n_restarts",     # GPR kernel
                  "device", "softmax_temperature")       # TabPFN
                 if k in cfg.get("model", {})}
    bm_kwargs["seed"] = seed
    pca_components = cfg["model"].get("pca_components")

    # Descriptor matrix: SOAP (default), frozen pretrained MACE embeddings, or
    # 'tabular' — the CSV feature columns alone, with no structures at all.
    # For soap/pretrained, the CSV feature columns are appended to the
    # structural descriptor (reaction conditions, DFT descriptors …).
    descriptor   = data_cfg.get("descriptor", "soap")
    feature_cols = data_cfg.get("features", []) or []
    feature_names: list[str] | None = None
    if descriptor == "tabular":
        print("Using tabulated CSV columns only (no structures) …")
        X, y, ids, feature_names = load_tabular_arrays(
            csv_path     = data_cfg["properties_csv"],
            targets      = targets,
            feature_cols = feature_cols,
        )
    elif descriptor == "pretrained":
        pre_cfg = cfg.get("pretrained", {})
        print("Computing pretrained-encoder embeddings …")
        X, y, ids = load_pretrained_arrays(
            xyz_dir      = data_cfg["xyz_dir"],
            csv_path     = data_cfg["properties_csv"],
            targets      = targets,
            model        = pre_cfg.get("model", "mace_off"),
            pool         = pre_cfg.get("pool", "mean+metal"),
            device       = pre_cfg.get("device", "cpu"),
            feature_cols = feature_cols,
        )
    elif descriptor == "soap":
        print("Computing SOAP descriptors …")
        X, y, ids = load_soap_arrays(
            xyz_dir      = data_cfg["xyz_dir"],
            csv_path     = data_cfg["properties_csv"],
            targets      = targets,
            rcut         = soap_cfg.get("rcut", 6.0),
            nmax         = soap_cfg.get("nmax", 8),
            lmax         = soap_cfg.get("lmax", 6),
            sigma        = soap_cfg.get("sigma", 0.5),
            n_jobs       = soap_cfg.get("n_jobs", -1),
            center       = soap_cfg.get("center", "all"),
            feature_cols = feature_cols,
        )
    else:
        raise ValueError(
            f"data.descriptor must be 'soap', 'pretrained' or 'tabular'; got {descriptor!r}")
    N = len(y)
    if descriptor == "tabular":
        detail = f"{len(feature_cols)} CSV column(s)"
    else:
        detail = descriptor + (f" + {len(feature_cols)} feature col(s)" if feature_cols else "")
    print(f"Descriptor matrix: [{N}, {X.shape[1]}] "
          f"({detail}{', PCA→' + str(pca_components) if pca_components else ''})")
    if feature_names is not None:
        with open(output_dir / "feature_names.json", "w") as f:
            json.dump(feature_names, f, indent=2)

    # Persist a full-data target scaler for inference (predict.py loads this).
    _save_scaler(output_dir, scale_meth, y, targets)

    # For scaffold CV, labels come from the CSV — aligned to the N rows actually
    # loaded (`ids`), NOT the raw CSV order: soap/pretrained drop CSV rows with
    # no matching .xyz, so full-CSV labels would index past X/y.
    scaffold_labels = None
    if split_mode == "scaffold":
        import pandas as pd
        df = pd.read_csv(data_cfg["properties_csv"])
        col = data_cfg.get("scaffold_col")
        if col is None:
            raise ValueError("data.scaffold_col must be set for scaffold CV")
        if "catalyst_id" in df.columns:
            s = df.set_index(df["catalyst_id"].astype(str))[col]
            scaffold_labels = s.loc[ids].astype(str).tolist()
        else:  # tabular path without catalyst_id: every row was kept, in order
            scaffold_labels = df[col].astype(str).tolist()

    splits = get_splits(
        N,
        mode            = split_mode,
        k               = split_k,
        seed            = seed,
        scaffold_labels = scaffold_labels,
        n_repeats       = n_repeats,
    )
    folds_per_repeat = len(splits) // n_repeats
    print(f"CV: {len(splits)} folds ({n_repeats} repeat(s)), N={N}")

    # Uncertainty comes natively from the model for these types
    has_unc = (unc_method != "none") and (model_name in ("rf", "gpr", "tabpfn"))

    val_true_all   = np.full((n_repeats, N, n_targets), np.nan)
    val_pred_all   = np.full((n_repeats, N, n_targets), np.nan)
    val_std_all    = np.zeros((n_repeats, N, n_targets))
    dummy_pred_all = np.full((n_repeats, N, n_targets), np.nan)

    train_true_parts: list[np.ndarray] = []
    train_pred_parts: list[np.ndarray] = []
    last_model = None   # kept for SHAP

    for fold_i, (train_idx, val_idx) in enumerate(tqdm(splits, desc=model_name)):
        rep = fold_i // folds_per_repeat
        # Scaler on train y only
        scaler = TargetScaler(scale_meth).fit(y[train_idx])

        model = BaselineModel(model_name, pca_components=pca_components, **bm_kwargs)
        model.fit(X[train_idx], scaler.transform(y[train_idx]))
        last_model = model

        if has_unc:
            val_pred_sc, std_sc = model.predict_with_std(X[val_idx])
        else:
            val_pred_sc = model.predict(X[val_idx])
            std_sc = None

        val_pred_f = scaler.inverse_transform(val_pred_sc)
        val_true_all[rep, val_idx] = y[val_idx]
        val_pred_all[rep, val_idx] = val_pred_f
        if std_sc is not None:
            val_std_all[rep, val_idx] = scaler.inverse_transform_std(std_sc, y_ref=val_pred_f)
        # Dummy reference: predict the training-fold mean for every val sample
        dummy_pred_all[rep, val_idx] = np.nanmean(y[train_idx], axis=0)

        if not is_loocv:
            tr_pred_sc = model.predict(X[train_idx])
            train_true_parts.append(y[train_idx])
            train_pred_parts.append(scaler.inverse_transform(tr_pred_sc))

    # ── Pool out-of-fold results across repeats + score against dummy ─────────
    metrics, dummy_metrics, val_true_pool, val_pred_pool = _evaluate_oof(
        val_true_all, val_pred_all, dummy_pred_all, targets, seed=seed)
    val_std_pool = np.nanmean(val_std_all, axis=0)

    np.save(output_dir / "y_true.npy", val_true_pool)
    np.save(output_dir / "y_pred.npy", val_pred_pool)
    np.save(output_dir / "y_std.npy",  val_std_pool)
    if n_repeats > 1:
        np.save(output_dir / "y_pred_repeats.npy", val_pred_all)

    train_true = np.concatenate(train_true_parts, axis=0) if train_true_parts else None
    train_pred = np.concatenate(train_pred_parts, axis=0) if train_pred_parts else None

    cal_results = {}

    for i, t in enumerate(targets):
        std_i = val_std_pool[:, i] if has_unc else None
        tr    = (train_true[:, i], train_pred[:, i]) if train_true is not None else None
        parity_plot_full(
            y_true_val  = val_true_pool[:, i],
            y_pred_val  = val_pred_pool[:, i],
            y_std_val   = std_i,
            train_data  = tr,
            target_name = t,
            model_name  = model_name,
            confidence  = confidence,
            save_path   = str(output_dir / f"parity_{t}.png"),
        )
        if has_unc:
            mask = ~np.isnan(val_true_pool[:, i])
            cm = calibration_metrics(
                val_true_pool[mask, i], val_pred_pool[mask, i], val_std_pool[mask, i]
            )
            cal_results[t] = cm
            calibration_plot(
                cm, target_name=t, model_name=model_name,
                save_path=str(output_dir / f"calibration_{t}.png"),
            )

    # SHAP feature importance (RF / XGBoost, last fold model)
    if last_model is not None and model_name in ("rf", "xgboost"):
        try:
            import shap
            X_sc = last_model._reduce(last_model.scaler.transform(X), fit=False)
            explainer = shap.TreeExplainer(last_model.models[0])
            shap_vals = explainer.shap_values(X_sc)
            np.save(output_dir / "shap_values.npy", np.abs(shap_vals).mean(axis=0))
            print(f"SHAP values saved → {output_dir}/shap_values.npy")
        except Exception as e:
            print(f"SHAP skipped: {e}")

    # ── Overfit sanity check (fit one model on all data, predict it back) ──────
    if cfg.get("training", {}).get("overfit_check", True):
        full_scaler = TargetScaler(scale_meth).fit(y)
        bm = BaselineModel(model_name, pca_components=pca_components, **bm_kwargs)
        bm.fit(X, full_scaler.transform(y))
        of_pred = full_scaler.inverse_transform(bm.predict(X))
        of_metrics = compute_metrics(y, of_pred, target_names=targets)
        _report_overfit(of_metrics, targets, output_dir, epochs=0)

    return metrics, cal_results, dummy_metrics


# ─── Entry point ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Run a model from a YAML config")
    parser.add_argument("config", help="Path to YAML config (see configs/run_template.yaml)")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    model_name = cfg["model"]["name"]
    targets    = cfg["data"]["targets"]

    # Each run is written to a timestamped subfolder so re-runs never overwrite
    # each other: <output.dir>/<YYYY-MM-DD_HHMMSS>/
    base_dir = Path(cfg.get("output", {}).get("dir", f"results/run/{model_name}"))
    run_id = time.strftime("%Y-%m-%d_%H%M%S")
    output_dir = base_dir / run_id
    output_dir.mkdir(parents=True, exist_ok=True)

    # Snapshot the exact config + featurisation version into the run dir, so the
    # run can be reproduced and predict.py can later featurise identically.
    from src.data.featurize import FEATURIZE_VERSION
    with open(output_dir / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    with open(output_dir / "run_meta.json", "w") as f:
        json.dump({
            "timestamp": run_id,
            "model": model_name,
            "featurize_version": FEATURIZE_VERSION,
            "source_config": args.config,
        }, f, indent=2)

    print(f"\n{'='*60}")
    print(f"Config    : {args.config}")
    print(f"Run       : {run_id}")
    print(f"Model     : {model_name}")
    print(f"Targets   : {targets}")
    print(f"Split     : {cfg.get('split', {}).get('mode', 'kfold')}")
    print(f"Scaling   : {cfg.get('scaling', {}).get('targets', 'standard')}")
    print(f"Uncertainty: {cfg.get('uncertainty', {}).get('method', 'none')}")
    feat_cols = cfg.get("data", {}).get("features", []) or []
    if feat_cols:
        print(f"Features  : {feat_cols}")
    print(f"Output    : {output_dir}")
    print(f"{'='*60}\n")

    t0 = time.time()

    is_baseline = model_name in BASELINE_MODELS
    runner = run_baseline if is_baseline else run_gnn
    metrics, cal_results, dummy_metrics = runner(cfg, output_dir)

    elapsed = time.time() - t0
    print(f"\nCompleted in {elapsed:.1f}s\n")

    _print_final_metrics(metrics, dummy_metrics)

    if cal_results:
        print("\nCalibration (val set):")
        for t, cm in cal_results.items():
            print(f"  {t:30s}  PICP@95%={cm.get('PICP_95', float('nan')):.3f}"
                  f"  MPIW={cm.get('MPIW', float('nan')):.3f}"
                  f"  ECE={cm.get('ECE', float('nan')):.3f}")

    result = {
        "config": str(args.config),
        "model": model_name,
        "targets": targets,
        "split": cfg.get("split", {}),
        "scaling": cfg.get("scaling", {}),
        "uncertainty": cfg.get("uncertainty", {}),
        "metrics": metrics,
        "dummy_baseline": dummy_metrics,
        "calibration": cal_results,
        "elapsed_s": elapsed,
    }
    with open(output_dir / "metrics.json", "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nAll results saved to {output_dir}/")


if __name__ == "__main__":
    main()
