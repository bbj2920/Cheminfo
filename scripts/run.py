"""
All-in-one model runner driven entirely by a YAML config file.

    python scripts/run.py configs/my_run.yaml

Every setting — model, data paths, splitting, target scaling, training,
uncertainty method, and output — is specified in the YAML.
See configs/run_template.yaml for the full list of options.

Output (written to output.dir):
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
from src.training.scaler import TargetScaler
from src.utils.metrics import compute_metrics, parity_plot_full, calibration_plot
from src.utils.uncertainty import calibration_metrics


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


def _build_gnn(cfg: dict, n_targets: int, n_gaussians: int):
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
        )
    if name == "dimenet":
        from src.models.schnet_model import DimeNetPPRegressor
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
        )
    raise ValueError(f"Unknown GNN model: {name!r}")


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

def run_gnn(cfg: dict, output_dir: Path) -> tuple[dict, dict]:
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
    n_gauss    = data_cfg.get("n_gaussians", 64)
    device     = _resolve_device(cfg)
    seed       = split_cfg.get("seed", 42)
    is_loocv   = split_cfg.get("mode", "kfold") == "loocv"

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
    )
    N = len(dataset)

    scaffold_labels = dataset.scaffold_labels if split_cfg.get("mode") == "scaffold" else None
    splits = get_splits(
        N,
        mode            = split_cfg.get("mode", "kfold"),
        k               = split_cfg.get("k", 5),
        seed            = seed,
        scaffold_labels = scaffold_labels,
    )
    print(f"CV: {len(splits)} folds, N={N}, device={device}")

    batch_size = train_cfg.get("batch_size", 16)
    epochs     = train_cfg.get("epochs", 500)
    lr         = train_cfg.get("lr", 1e-3)
    patience   = train_cfg.get("patience", 60)
    wd         = train_cfg.get("weight_decay", 0.0)
    unc_method = unc_cfg.get("method", "none")
    n_passes   = unc_cfg.get("n_forward_passes", 30)

    # Buffers for out-of-fold results
    val_true_all = np.full((N, n_targets), np.nan)
    val_pred_all = np.full((N, n_targets), np.nan)
    val_std_all  = np.zeros((N, n_targets))

    train_true_parts: list[np.ndarray] = []
    train_pred_parts: list[np.ndarray] = []
    fold_state_dicts: list[dict]       = []
    fold_scalers:     list[TargetScaler] = []

    # ── CV loop ───────────────────────────────────────────────────────────────
    for fold_i, (train_idx, val_idx) in enumerate(tqdm(splits, desc=f"{model_name}")):

        # Scaler fitted on this fold's training targets only
        train_y_raw = np.stack([dataset[i].y.numpy() for i in train_idx])
        scaler = TargetScaler(scale_meth).fit(train_y_raw)
        fold_scalers.append(scaler)

        train_loader = DataLoader([dataset[i] for i in train_idx], batch_size=batch_size, shuffle=True)
        val_loader   = DataLoader([dataset[i] for i in val_idx],   batch_size=batch_size, shuffle=False)

        model = _build_gnn(cfg, n_targets, n_gauss).to(device)
        opt   = Adam(model.parameters(), lr=lr, weight_decay=wd)
        sched = ReduceLROnPlateau(opt, patience=max(1, patience // 3), factor=0.5)

        best_val  = float("inf")
        best_state = copy.deepcopy(model.state_dict())
        no_improv  = 0

        for _ in range(epochs):
            # Train
            model.train()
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

            # Validation (scaled space for early stopping)
            model.eval()
            vloss_list = []
            with torch.no_grad():
                for batch in val_loader:
                    batch = batch.to(device)
                    pred  = model(batch)
                    y_raw = batch.y.view(pred.shape).cpu().numpy()
                    y_sc  = torch.tensor(scaler.transform(y_raw), dtype=torch.float, device=device)
                    mask  = ~torch.isnan(y_sc)
                    if mask.any():
                        vloss_list.append(F.mse_loss(pred[mask], y_sc[mask]).item())
            vl = float(np.mean(vloss_list)) if vloss_list else float("inf")
            sched.step(vl)

            if vl < best_val:
                best_val   = vl
                best_state = copy.deepcopy(model.state_dict())
                no_improv  = 0
            else:
                no_improv += 1
            if no_improv >= patience:
                break

        model.load_state_dict(best_state)
        fold_state_dicts.append(copy.deepcopy(best_state))
        if save_ckpt:
            torch.save(best_state, output_dir / f"fold{fold_i}_checkpoint.pt")

        # ── Val predictions + fold uncertainty ────────────────────────────────
        if unc_method == "mc_dropout":
            val_pred_sc, val_std_sc = mc_dropout_predict(model, val_loader, device, n_passes)
        else:
            val_pred_sc = _predict(model, val_loader, device)
            val_std_sc  = np.zeros_like(val_pred_sc)

        val_y_raw = np.stack([dataset[i].y.numpy() for i in val_idx])
        val_true_all[val_idx] = val_y_raw
        val_pred_all[val_idx] = scaler.inverse_transform(val_pred_sc)
        val_std_all[val_idx]  = scaler.inverse_transform_std(val_std_sc)

        # ── Train predictions (parity plot; skip for LOOCV) ───────────────────
        if not is_loocv:
            tl_eval = DataLoader([dataset[i] for i in train_idx], batch_size=batch_size, shuffle=False)
            tr_pred_sc = _predict(model, tl_eval, device)
            train_true_parts.append(np.stack([dataset[i].y.numpy() for i in train_idx]))
            train_pred_parts.append(scaler.inverse_transform(tr_pred_sc))

    # ── Ensemble uncertainty (post-CV) ────────────────────────────────────────
    if unc_method == "ensemble" and len(fold_state_dicts) > 1:
        print("Computing ensemble uncertainty on full dataset …")
        full_loader = DataLoader(list(dataset), batch_size=batch_size, shuffle=False)
        fold_models = []
        for sd in fold_state_dicts:
            m = _build_gnn(cfg, n_targets, n_gauss).to(device)
            m.load_state_dict(sd)
            fold_models.append(m)
        ens_mean, ens_std = ensemble_predict_with_scalers(fold_models, fold_scalers, full_loader, device)
        # Replace val_std_all with ensemble std for val positions
        val_std_all = ens_std
        np.save(output_dir / "y_pred_ensemble_mean.npy", ens_mean)
        np.save(output_dir / "y_pred_ensemble_std.npy", ens_std)

    # ── Save arrays ───────────────────────────────────────────────────────────
    np.save(output_dir / "y_true.npy", val_true_all)
    np.save(output_dir / "y_pred.npy", val_pred_all)
    np.save(output_dir / "y_std.npy",  val_std_all)

    train_true = np.concatenate(train_true_parts, axis=0) if train_true_parts else None
    train_pred = np.concatenate(train_pred_parts, axis=0) if train_pred_parts else None

    # ── Metrics + plots ───────────────────────────────────────────────────────
    metrics     = compute_metrics(val_true_all, val_pred_all, target_names=targets)
    cal_results = {}
    has_unc     = unc_method != "none"

    for i, t in enumerate(targets):
        std_i = val_std_all[:, i] if has_unc else None
        tr    = (train_true[:, i], train_pred[:, i]) if train_true is not None else None

        parity_plot_full(
            y_true_val  = val_true_all[:, i],
            y_pred_val  = val_pred_all[:, i],
            y_std_val   = std_i,
            train_data  = tr,
            target_name = t,
            model_name  = model_name,
            confidence  = confidence,
            save_path   = str(output_dir / f"parity_{t}.png"),
        )

        if has_unc:
            mask = ~np.isnan(val_true_all[:, i])
            cm = calibration_metrics(
                val_true_all[mask, i], val_pred_all[mask, i], val_std_all[mask, i]
            )
            cal_results[t] = cm
            calibration_plot(
                cm, target_name=t, model_name=model_name,
                save_path=str(output_dir / f"calibration_{t}.png"),
            )

    return metrics, cal_results


# ─── Baseline CV runner ───────────────────────────────────────────────────────

def run_baseline(cfg: dict, output_dir: Path) -> tuple[dict, dict]:
    from src.data.dataset import load_soap_arrays
    from src.models.baseline import BaselineModel
    from src.utils.uncertainty import rf_predict_with_uncertainty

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
    is_loocv   = split_cfg.get("mode", "kfold") == "loocv"

    # Baseline hyperparams
    bm_kwargs = {k: cfg["model"][k] for k in
                 ("n_estimators", "max_depth", "min_samples_leaf",
                  "learning_rate", "subsample", "colsample_bytree")
                 if k in cfg.get("model", {})}
    bm_kwargs["seed"] = seed

    print("Computing SOAP descriptors …")
    X, y, ids = load_soap_arrays(
        xyz_dir  = data_cfg["xyz_dir"],
        csv_path = data_cfg["properties_csv"],
        targets  = targets,
        rcut     = soap_cfg.get("rcut", 6.0),
        nmax     = soap_cfg.get("nmax", 8),
        lmax     = soap_cfg.get("lmax", 6),
        sigma    = soap_cfg.get("sigma", 0.5),
        n_jobs   = soap_cfg.get("n_jobs", -1),
    )
    N = len(y)

    # For scaffold CV, labels come from the CSV directly
    scaffold_labels = None
    if split_cfg.get("mode") == "scaffold":
        import pandas as pd
        df = pd.read_csv(data_cfg["properties_csv"])
        col = data_cfg.get("scaffold_col")
        if col is None:
            raise ValueError("data.scaffold_col must be set for scaffold CV")
        scaffold_labels = df[col].astype(str).tolist()

    splits = get_splits(
        N,
        mode            = split_cfg.get("mode", "kfold"),
        k               = split_cfg.get("k", 5),
        seed            = seed,
        scaffold_labels = scaffold_labels,
    )
    print(f"CV: {len(splits)} folds, N={N}")

    val_true_all = np.full((N, n_targets), np.nan)
    val_pred_all = np.full((N, n_targets), np.nan)
    val_std_all  = np.zeros((N, n_targets))

    train_true_parts: list[np.ndarray] = []
    train_pred_parts: list[np.ndarray] = []
    last_model = None   # kept for SHAP

    for fold_i, (train_idx, val_idx) in enumerate(tqdm(splits, desc=model_name)):
        # Scaler on train y only
        scaler = TargetScaler(scale_meth).fit(y[train_idx])

        model = BaselineModel(model_name, **bm_kwargs)
        model.fit(X[train_idx], scaler.transform(y[train_idx]))
        last_model = model

        val_pred_sc = model.predict(X[val_idx])
        val_true_all[val_idx] = y[val_idx]
        val_pred_all[val_idx] = scaler.inverse_transform(val_pred_sc)

        if unc_method != "none" and model_name == "rf":
            _, std_sc = rf_predict_with_uncertainty(model, X[val_idx])
            val_std_all[val_idx] = scaler.inverse_transform_std(std_sc)

        if not is_loocv:
            tr_pred_sc = model.predict(X[train_idx])
            train_true_parts.append(y[train_idx])
            train_pred_parts.append(scaler.inverse_transform(tr_pred_sc))

    np.save(output_dir / "y_true.npy", val_true_all)
    np.save(output_dir / "y_pred.npy", val_pred_all)
    np.save(output_dir / "y_std.npy",  val_std_all)

    train_true = np.concatenate(train_true_parts, axis=0) if train_true_parts else None
    train_pred = np.concatenate(train_pred_parts, axis=0) if train_pred_parts else None

    metrics     = compute_metrics(val_true_all, val_pred_all, target_names=targets)
    cal_results = {}
    has_unc     = (unc_method != "none") and (model_name == "rf")

    for i, t in enumerate(targets):
        std_i = val_std_all[:, i] if has_unc else None
        tr    = (train_true[:, i], train_pred[:, i]) if train_true is not None else None
        parity_plot_full(
            y_true_val  = val_true_all[:, i],
            y_pred_val  = val_pred_all[:, i],
            y_std_val   = std_i,
            train_data  = tr,
            target_name = t,
            model_name  = model_name,
            confidence  = confidence,
            save_path   = str(output_dir / f"parity_{t}.png"),
        )
        if has_unc:
            mask = ~np.isnan(val_true_all[:, i])
            cm = calibration_metrics(
                val_true_all[mask, i], val_pred_all[mask, i], val_std_all[mask, i]
            )
            cal_results[t] = cm
            calibration_plot(
                cm, target_name=t, model_name=model_name,
                save_path=str(output_dir / f"calibration_{t}.png"),
            )

    # SHAP feature importance (RF / XGBoost, last fold model)
    if last_model is not None:
        try:
            import shap
            from sklearn.preprocessing import StandardScaler as SKScaler
            X_sc = last_model.scaler.transform(X)
            explainer = shap.TreeExplainer(last_model.models[0])
            shap_vals = explainer.shap_values(X_sc)
            np.save(output_dir / "shap_values.npy", np.abs(shap_vals).mean(axis=0))
            print(f"SHAP values saved → {output_dir}/shap_values.npy")
        except Exception as e:
            print(f"SHAP skipped: {e}")

    return metrics, cal_results


# ─── Entry point ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Run a model from a YAML config")
    parser.add_argument("config", help="Path to YAML config (see configs/run_template.yaml)")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    model_name = cfg["model"]["name"]
    targets    = cfg["data"]["targets"]
    output_dir = Path(cfg.get("output", {}).get("dir", f"results/run/{model_name}"))
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"Config    : {args.config}")
    print(f"Model     : {model_name}")
    print(f"Targets   : {targets}")
    print(f"Split     : {cfg.get('split', {}).get('mode', 'kfold')}")
    print(f"Scaling   : {cfg.get('scaling', {}).get('targets', 'standard')}")
    print(f"Uncertainty: {cfg.get('uncertainty', {}).get('method', 'none')}")
    print(f"Output    : {output_dir}")
    print(f"{'='*60}\n")

    t0 = time.time()

    is_baseline = model_name in ("rf", "xgboost")
    runner = run_baseline if is_baseline else run_gnn
    metrics, cal_results = runner(cfg, output_dir)

    elapsed = time.time() - t0
    print(f"\nCompleted in {elapsed:.1f}s\n")

    print("CV metrics (out-of-fold):")
    for t, m in metrics.items():
        print(f"  {t:30s}  R²={m['R2']:.3f}  RMSE={m['RMSE']:.3f}  MAE={m['MAE']:.3f}")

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
        "calibration": cal_results,
        "elapsed_s": elapsed,
    }
    with open(output_dir / "metrics.json", "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nAll results saved to {output_dir}/")


if __name__ == "__main__":
    main()
