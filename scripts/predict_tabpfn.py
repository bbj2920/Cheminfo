"""
Inference on new structures using a trained GNN+TabPFN checkpoint.

Works with checkpoints from EITHER:
  - scripts/train.py          --split holdout  (standard MSE head → gnn_tabpfn pipeline)
  - scripts/train_gnn_tabpfn.py                (end-to-end meta-learning)

Workflow
--------
1. Load GNN encoder from best_checkpoint.pt
2. Embed ALL original training structures  → TabPFN context
3. Embed NEW query structures (your new .xyz files)
4. Per target: TabPFN.fit(train_emb, y_train) → predict(new_emb)
5. Save predictions.csv

Usage
-----
    # Predict on new .xyz files (no known labels)
    python scripts/predict_tabpfn.py \\
        --config      configs/schnet.yaml \\
        --results-dir results/test50_e2e \\
        --new-xyz-dir data/new_xyz

    # Also supply labels for evaluation (R², RMSE)
    python scripts/predict_tabpfn.py \\
        --config      configs/schnet.yaml \\
        --results-dir results/test50_e2e \\
        --new-xyz-dir data/new_xyz \\
        --new-labels  data/new_properties.csv

    # Include val set in the TabPFN context (more context = usually better)
    python scripts/predict_tabpfn.py \\
        --config      configs/schnet.yaml \\
        --results-dir results/test50_e2e \\
        --new-xyz-dir data/new_xyz \\
        --include-val

Notes
-----
- --new-xyz-dir can point to a directory of .xyz files.
  Each file's stem (filename without .xyz) is used as the catalyst_id.
- The original training dataset (xyz_dir + properties_csv from the config)
  must still be accessible — it provides the TabPFN context.
- train_idx.npy in --results-dir selects which original structures form the
  context. If --include-val is set, val_idx.npy is also included.
"""

from __future__ import annotations
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch_geometric.loader import DataLoader

from src.data.dataset import CatalystDataset
from src.training.scaler import TargetScaler
from src.utils.metrics import compute_metrics, parity_plot


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

@torch.no_grad()
def _embed(model, items, batch_size=32, device="cpu") -> np.ndarray:
    """Run model.encode() over a list of PyG Data objects → float32 [N, H]."""
    if not items:
        return np.empty((0, 0), dtype=np.float32)
    model.eval()
    loader = DataLoader(items, batch_size=batch_size, shuffle=False)
    parts  = [model.encode(b.to(device)).cpu().float().numpy() for b in loader]
    return np.concatenate(parts, axis=0).astype(np.float32)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="TabPFN inference on new structures using a trained GNN checkpoint",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--config",       required=True,
                        help="YAML config used for training (supplies architecture + data paths)")
    parser.add_argument("--results-dir",  required=True,
                        help="Directory with best_checkpoint.pt and train_idx.npy "
                             "(output of train.py --split holdout or train_gnn_tabpfn.py)")
    parser.add_argument("--new-xyz-dir",  required=True,
                        help="Directory of new .xyz files to predict on")
    parser.add_argument("--new-labels",   default=None,
                        help="Optional CSV (catalyst_id + target columns) of known labels "
                             "for the new structures — enables R²/RMSE evaluation")
    parser.add_argument("--xyz-dir",      default=None,
                        help="Override data.xyz_dir from config (original training structures)")
    parser.add_argument("--properties",   default=None,
                        help="Override data.properties_csv from config")
    parser.add_argument("--include-val",  action="store_true",
                        help="Include val-set samples in TabPFN context (slightly more context)")
    parser.add_argument("--output-dir",   default="results/predict_tabpfn")
    parser.add_argument("--device",       default="cpu")
    parser.add_argument("--batch-size",   type=int, default=32)
    parser.add_argument("--n-estimators", type=int, default=8,
                        help="TabPFN ensemble size (default 8; use 1 for speed)")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    out         = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # ── config ────────────────────────────────────────────────────────────────
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    data_cfg    = cfg["data"]
    model_name  = cfg["model"]["name"]
    xyz_dir     = args.xyz_dir    or data_cfg["xyz_dir"]
    csv_path    = args.properties or data_cfg["properties_csv"]
    cutoff      = data_cfg.get("cutoff",      6.0)
    n_gaussians = data_cfg.get("n_gaussians", 64)

    # Targets: prefer scaler.json in results_dir (records the actual targets
    # used at train time, which may differ from the config via --target CLI).
    scaler_json = results_dir / "scaler.json"
    if scaler_json.exists():
        with open(scaler_json) as f:
            scaler_data = json.load(f)
        targets = scaler_data["targets"]
        print(f"Targets  : {targets}  (from scaler.json)")
    else:
        targets = data_cfg["targets"]
        print(f"Targets  : {targets}  (from config)")

    # ── verify artefacts ──────────────────────────────────────────────────────
    ckpt = results_dir / "best_checkpoint.pt"
    if not ckpt.exists():
        raise FileNotFoundError(
            f"best_checkpoint.pt not found in {results_dir}.\n"
            "Train first with train.py --split holdout or train_gnn_tabpfn.py."
        )
    for fname in ("train_idx.npy",):
        if not (results_dir / fname).exists():
            raise FileNotFoundError(f"{fname} missing from {results_dir}")

    train_idx = np.load(results_dir / "train_idx.npy")
    ctx_idx   = train_idx
    if args.include_val:
        val_idx_path = results_dir / "val_idx.npy"
        if val_idx_path.exists():
            ctx_idx = np.concatenate([train_idx, np.load(val_idx_path)])

    # ── build + load GNN ─────────────────────────────────────────────────────
    from scripts.train import build_gnn_model
    model = build_gnn_model(model_name, cfg, len(targets), n_gaussians, cutoff)
    model.load_state_dict(torch.load(ckpt, map_location=args.device))
    model = model.to(args.device)
    model.eval()

    if not hasattr(model, "encode"):
        raise AttributeError(
            f"{type(model).__name__} does not implement encode(). "
            "Supported: SchNet, CGCNN, D-MPNN, DimeNet++."
        )
    print(f"Loaded   : {model_name} from {ckpt}")

    # ── original training dataset (for TabPFN context) ───────────────────────
    train_ds = CatalystDataset(
        xyz_dir=xyz_dir, csv_path=csv_path, targets=targets,
        cutoff=cutoff, n_gaussians=n_gaussians,
    )
    ctx_items   = [train_ds[i] for i in ctx_idx]
    y_ctx       = np.stack([train_ds[i].y.numpy() for i in ctx_idx]).astype(np.float32)
    ctx_ids     = [train_ds.catalyst_ids[i] for i in ctx_idx]

    # ── extra tabular features (optional) ────────────────────────────────────
    X_ctx_extra = None
    X_new_extra = None
    extra_stats_path = results_dir / "extra_feat_stats.json"
    if extra_stats_path.exists():
        with open(extra_stats_path) as f:
            extra_stats = json.load(f)
        extra_cols = extra_stats["features"]
        mu  = np.array(extra_stats["mean"],  dtype=np.float32)
        sig = np.array(extra_stats["std"],   dtype=np.float32)

        df_ctx = pd.read_csv(csv_path).set_index("catalyst_id")
        df_ctx.index = df_ctx.index.astype(str)
        raw_ctx = df_ctx.reindex(ctx_ids)[extra_cols].values.astype(np.float32)
        X_ctx_extra = np.where(np.isnan(raw_ctx), 0.0,
                               (raw_ctx - mu) / sig).astype(np.float32)

        df_new = pd.read_csv(str(tmp_csv)).set_index("catalyst_id") if not new_xyz_files else None
        # new structures have no known extra features → fill with 0 (neutral)
        X_new_extra = np.zeros((len(new_ids), len(extra_cols)), dtype=np.float32)
        print(f"Extra    : {extra_cols}  (z-scored; new structures → 0)")

    print(f"Context  : {len(ctx_idx)} training structures")
    print(f"Embedding context ...", end=" ", flush=True)
    X_ctx = _embed(model, ctx_items, batch_size=args.batch_size, device=args.device)
    if X_ctx_extra is not None:
        X_ctx = np.concatenate([X_ctx, X_ctx_extra], axis=1)
    print(f"done [{X_ctx.shape}]")

    # ── new structures ────────────────────────────────────────────────────────
    new_xyz_dir = Path(args.new_xyz_dir)
    new_xyz_files = sorted(new_xyz_dir.glob("*.xyz"))
    if not new_xyz_files:
        raise FileNotFoundError(f"No .xyz files found in {new_xyz_dir}")

    new_ids = [f.stem for f in new_xyz_files]
    print(f"New      : {len(new_ids)} structures in {new_xyz_dir}")

    # Build a temporary dataset for the new structures.
    # We create a minimal CSV with NaN targets so CatalystDataset can load them.
    tmp_csv = out / "_tmp_new_labels.csv"
    tmp_df  = pd.DataFrame({"catalyst_id": new_ids})
    for t in targets:
        tmp_df[t] = np.nan
    tmp_df.to_csv(tmp_csv, index=False)

    new_ds = CatalystDataset(
        xyz_dir=str(new_xyz_dir), csv_path=str(tmp_csv), targets=targets,
        cutoff=cutoff, n_gaussians=n_gaussians,
    )
    new_items = list(new_ds)

    print(f"Embedding new structures ...", end=" ", flush=True)
    X_new = _embed(model, new_items, batch_size=args.batch_size, device=args.device)
    if X_new_extra is not None:
        X_new = np.concatenate([X_new, X_new_extra], axis=1)
    print(f"done [{X_new.shape}]")

    # ── optional known labels ─────────────────────────────────────────────────
    y_new_true = None
    if args.new_labels:
        ldf = pd.read_csv(args.new_labels).set_index("catalyst_id")
        ldf.index = ldf.index.astype(str)
        cols_present = [t for t in targets if t in ldf.columns]
        if cols_present:
            y_new_true = np.full((len(new_ids), len(targets)), np.nan, dtype=np.float32)
            for ti, t in enumerate(targets):
                if t in cols_present:
                    vals = ldf.reindex(new_ids)[t].values
                    y_new_true[:, ti] = vals.astype(np.float32)
            print(f"Labels   : loaded {cols_present} from {args.new_labels}")

    # ── TabPFN predictions ────────────────────────────────────────────────────
    try:
        from tabpfn import TabPFNRegressor
    except ImportError:
        raise ImportError("Install TabPFN:  pip install 'tabpfn>=2.0.0,<6.0.0'")

    T         = len(targets)
    y_pred    = np.full((len(new_ids), T), np.nan, dtype=np.float32)

    print(f"\nTabPFN   : n_estimators={args.n_estimators}  "
          f"context={len(ctx_idx)}  query={len(new_ids)}")

    for ti, target in enumerate(targets):
        mask_ctx = ~np.isnan(y_ctx[:, ti])
        n_ctx_t  = int(mask_ctx.sum())
        if n_ctx_t < 2:
            print(f"  {target}: SKIP — only {n_ctx_t} labelled context sample(s)")
            continue

        reg = TabPFNRegressor(n_estimators=args.n_estimators, device=args.device)
        reg.fit(X_ctx[mask_ctx], y_ctx[mask_ctx, ti])
        y_pred[:, ti] = reg.predict(X_new).astype(np.float32)
        print(f"  {target}: predicted {len(new_ids)} structures  (context={n_ctx_t})")

    # ── metrics (if labels available) ─────────────────────────────────────────
    if y_new_true is not None:
        metrics = compute_metrics(y_new_true, y_pred, target_names=targets)
        print("\nEvaluation:")
        for t, m in metrics.items():
            print(f"  {t:30s}  R²={m.get('R2', float('nan')):.3f}  "
                  f"RMSE={m.get('RMSE', float('nan')):.3f}  "
                  f"MAE={m.get('MAE', float('nan')):.3f}")

        with open(out / "metrics.json", "w") as f:
            json.dump({"model": f"{model_name}+TabPFN",
                       "n_context": int(len(ctx_idx)),
                       "n_query": len(new_ids),
                       "metrics": metrics}, f, indent=2)

        for i, t in enumerate(targets):
            mask = ~np.isnan(y_new_true[:, i]) & ~np.isnan(y_pred[:, i])
            if mask.sum() >= 2:
                parity_plot(
                    y_new_true[mask, i], y_pred[mask, i],
                    target_name=t, model_name=f"{model_name}+TabPFN",
                    save_path=str(out / f"parity_{t}.png"),
                )

    # ── save predictions ──────────────────────────────────────────────────────
    rows = {"catalyst_id": new_ids}
    for ti, t in enumerate(targets):
        rows[f"{t}_pred"] = y_pred[:, ti].tolist()
        if y_new_true is not None:
            rows[f"{t}_true"] = y_new_true[:, ti].tolist()
    pd.DataFrame(rows).to_csv(out / "predictions.csv", index=False)

    # clean up temp CSV
    tmp_csv.unlink(missing_ok=True)

    print(f"\nSaved → {out}/predictions.csv")
    if y_new_true is not None:
        print(f"       → {out}/metrics.json  parity_*.png")


if __name__ == "__main__":
    main()
