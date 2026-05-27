"""
Train a single model on the catalyst dataset with cross-validation.

Usage:
    python scripts/train.py --model schnet --target Mw Mn --config configs/schnet.yaml
    python scripts/train.py --model rf     --target Mw    --config configs/baseline.yaml
    python scripts/train.py --model cgcnn  --target Mw Mn comonomer_affinity --cv scaffold --scaffold-col scaffold
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
import time
from pathlib import Path

import yaml
import numpy as np

from src.data.dataset import CatalystDataset, load_soap_arrays
from src.data.split import get_splits
from src.utils.metrics import compute_metrics, parity_plot


def build_gnn_model(model_name: str, cfg: dict, n_targets: int, n_gaussians: int, cutoff: float = 6.0):
    """Instantiate a GNN model.

    n_gaussians is taken from the data config (not the model config) because
    the edge features are built by the dataset — the model filter size must match.
    """
    m = cfg.get("model", {})
    if model_name == "schnet":
        from src.models.schnet_model import SchNetRegressor
        return SchNetRegressor(
            n_targets=n_targets,
            hidden_channels=m.get("hidden_channels", 128),
            num_filters=m.get("num_filters", 128),
            num_interactions=m.get("num_interactions", 6),
            num_gaussians=n_gaussians,          # must match dataset
            cutoff=m.get("cutoff", 10.0),
            max_num_neighbors=m.get("max_num_neighbors", 32),
        )
    elif model_name == "dimenet":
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
            cutoff=cutoff,          # must match the data cutoff used to build the graph
            envelope_exponent=m.get("envelope_exponent", 5),
        )
    elif model_name == "cgcnn":
        from src.models.cgcnn_model import CGCNNRegressor
        return CGCNNRegressor(
            n_targets=n_targets,
            atom_embed=m.get("atom_embed", 64),
            edge_feat_dim=n_gaussians,          # must match dataset
            hidden=m.get("hidden", 128),
            n_layers=m.get("n_layers", 4),
            dropout=m.get("dropout", 0.1),
        )
    elif model_name == "mpnn":
        from src.models.mpnn_model import DMPNNRegressor
        return DMPNNRegressor(
            n_targets=n_targets,
            atom_embed=m.get("atom_embed", 64),
            edge_feat_dim=n_gaussians,          # must match dataset
            hidden=m.get("hidden", 256),
            n_steps=m.get("n_steps", 3),
            dropout=m.get("dropout", 0.1),
        )
    else:
        raise ValueError(f"Unknown GNN model: {model_name}")


def run_baseline(model_name, xyz_dir, csv_path, splits, targets, cfg, output_dir):
    """Train RF / XGBoost on SOAP descriptors with cross-validation."""
    from src.models.baseline import BaselineModel

    print("Computing SOAP descriptors ...")
    sc = cfg.get("soap", {})
    X, y, ids = load_soap_arrays(
        xyz_dir=xyz_dir,
        csv_path=csv_path,
        targets=targets,
        rcut=sc.get("rcut", 6.0),
        nmax=sc.get("nmax", 8),
        lmax=sc.get("lmax", 6),
        sigma=sc.get("sigma", 0.5),
        n_jobs=sc.get("n_jobs", -1),
    )

    m = cfg.get("model", {})
    all_true, all_pred = [], []

    for fold_i, (train_idx, val_idx) in enumerate(splits):
        model = BaselineModel(model_name, **m)
        model.fit(X[train_idx], y[train_idx])
        pred = model.predict(X[val_idx])
        all_true.append(y[val_idx])
        all_pred.append(pred)

    y_true_all = np.concatenate(all_true, axis=0)
    y_pred_all = np.concatenate(all_pred, axis=0)
    metrics = compute_metrics(y_true_all, y_pred_all, target_names=targets)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for i, t in enumerate(targets):
        parity_plot(
            y_true_all[:, i], y_pred_all[:, i],
            target_name=t, model_name=model_name,
            save_path=str(out / f"parity_{t}.png"),
        )
    np.save(out / "y_true.npy", y_true_all)
    np.save(out / "y_pred.npy", y_pred_all)

    # SHAP feature importance for the last fold model (first target)
    try:
        import shap
        explainer = shap.TreeExplainer(model.models[0])
        from sklearn.preprocessing import StandardScaler
        X_scaled = model.scaler.transform(X)
        shap_vals = explainer.shap_values(X_scaled)
        np.save(out / "shap_values.npy", np.abs(shap_vals).mean(axis=0))
        print(f"SHAP values saved to {out}/shap_values.npy")
    except Exception as e:
        print(f"SHAP computation skipped: {e}")

    return metrics


def main():
    parser = argparse.ArgumentParser(description="Train a catalyst property prediction model")
    parser.add_argument("--model", required=True,
                        choices=["schnet", "dimenet", "cgcnn", "mpnn", "rf", "xgboost"],
                        help="Model architecture")
    parser.add_argument("--target", nargs="+", default=["Mw"],
                        help="Target property column(s) from the CSV")
    parser.add_argument("--config", default=None, help="Path to YAML config file")
    parser.add_argument("--xyz-dir", default="data/xyz", help="Directory of xyz files")
    parser.add_argument("--properties", default="data/properties.csv")
    parser.add_argument("--cv", choices=["loocv", "kfold", "scaffold"], default="loocv")
    parser.add_argument("--k", type=int, default=5, help="Number of folds (kfold / scaffold mode)")
    parser.add_argument("--scaffold-col", default=None,
                        help="CSV column for scaffold labels (required when --cv scaffold)")
    parser.add_argument("--cutoff", type=float, default=None, help="Override cutoff from config")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    np.random.seed(args.seed)

    # Lazy torch import so RF/XGBoost work without PyTorch installed
    if args.model not in ("rf", "xgboost"):
        import torch
        torch.manual_seed(args.seed)
        if args.device == "cpu" and torch.cuda.is_available():
            args.device = "cuda"

    # Load config
    cfg = {}
    if args.config:
        with open(args.config) as f:
            cfg = yaml.safe_load(f)

    data_cfg = cfg.get("data", {})
    cutoff = args.cutoff or data_cfg.get("cutoff", 6.0)
    n_gaussians = data_cfg.get("n_gaussians", 64)

    output_dir = args.output_dir or f"results/{args.model}/{'_'.join(args.target)}"

    print(f"\n{'='*60}")
    print(f"Model    : {args.model}")
    print(f"Targets  : {args.target}")
    print(f"CV mode  : {args.cv}")
    print(f"Device   : {args.device}")
    print(f"Output   : {output_dir}")
    print(f"{'='*60}\n")

    import pandas as pd
    df_meta = pd.read_csv(args.properties)
    n = len(df_meta)
    print(f"Dataset size: {n} catalysts, {len(args.target)} target(s)")

    scaffold_labels = None
    if args.cv == "scaffold":
        if args.scaffold_col is None:
            raise ValueError("--scaffold-col is required when --cv scaffold")
        scaffold_labels = df_meta[args.scaffold_col].astype(str).tolist()

    splits = get_splits(n, mode=args.cv, k=args.k, seed=args.seed, scaffold_labels=scaffold_labels)
    print(f"CV splits   : {len(splits)}")

    t0 = time.time()

    if args.model in ("rf", "xgboost"):
        metrics = run_baseline(args.model, args.xyz_dir, args.properties,
                               splits, args.target, cfg, output_dir)
    else:
        from src.training.trainer import train_gnn_cv
        dataset = CatalystDataset(
            xyz_dir=args.xyz_dir,
            csv_path=args.properties,
            targets=args.target,
            cutoff=cutoff,
            n_gaussians=n_gaussians,
            scaffold_col=args.scaffold_col,
        )
        n_targets = len(args.target)
        model_fn = lambda: build_gnn_model(args.model, cfg, n_targets, n_gaussians, cutoff)
        metrics = train_gnn_cv(
            model_fn=model_fn,
            dataset=dataset,
            splits=splits,
            targets=args.target,
            cfg=cfg.get("training", {}),
            output_dir=output_dir,
            device=args.device,
            model_name=args.model,
        )

    elapsed = time.time() - t0
    print(f"\nCompleted in {elapsed:.1f}s\n")
    print("Results:")
    for target, m in metrics.items():
        print(f"  {target:30s}  R²={m['R2']:.3f}  RMSE={m['RMSE']:.3f}  MAE={m['MAE']:.3f}")

    # Save metrics JSON
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "metrics.json", "w") as f:
        json.dump({"model": args.model, "targets": args.target, "cv": args.cv,
                   "metrics": metrics, "elapsed_s": elapsed}, f, indent=2)
    print(f"\nMetrics saved to {out}/metrics.json")


if __name__ == "__main__":
    main()
