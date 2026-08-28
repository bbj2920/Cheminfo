"""
GNN + TabPFN stacking pipeline (holdout mode, N > 200).

Requires a GNN trained with --split holdout, which produces:
  results/<model>/<target>/
    best_checkpoint.pt   ← trained on 80% of data
    train_idx.npy        ← dataset indices used for training
    val_idx.npy          ← dataset indices used for early stopping
    test_idx.npy         ← held-out test indices (never seen during training)
    scaler.json          ← target scaler fitted on train split

Workflow:
  1. Load best_checkpoint.pt → extract GNN graph embeddings for all N samples.
  2. Optionally concatenate extra tabular feature columns from the CSV.
  3. Fit TabPFNRegressor on (train_embeddings, train_y).
  4. Predict on test_embeddings → compute R², RMSE, MAE.
  5. Save metrics.json, predictions.csv, parity plots, embeddings.npy.

Why this works:
  - encode() returns the pre-head graph embedding — structure information only.
  - TabPFN handles the in-context regression without any additional training.
  - The test set was never seen by the GNN (holdout split) → honest evaluation.
  - Extra tabular features (reaction conditions, DFT descriptors) augment embeddings.

Usage:
    # structure only
    python scripts/gnn_tabpfn.py \\
        --config      configs/schnet.yaml \\
        --results-dir results/schnet/Mw

    # structure + tabular features
    python scripts/gnn_tabpfn.py \\
        --config          configs/schnet.yaml \\
        --results-dir     results/schnet/Mw \\
        --extra-features  temperature_K pressure_bar \\
        --output-dir      results/gnn_tabpfn/Mw

    # include val samples in TabPFN context (slightly more context, minor leakage)
    python scripts/gnn_tabpfn.py \\
        --config      configs/schnet.yaml \\
        --results-dir results/schnet/Mw \\
        --include-val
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

from src.data.dataset import CatalystGraphDataset
from src.training.scaler import TargetScaler
from src.utils.metrics import compute_metrics, parity_plot


# ---------------------------------------------------------------------------
# Embedding extraction
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_embeddings(
    model: torch.nn.Module,
    dataset,
    batch_size: int = 32,
    device: str = "cpu",
) -> np.ndarray:
    """Run model.encode() over the full dataset; return float32 array [N, H].

    encode() returns the pooled graph embedding before the output head.
    For SchNet / CGCNN / D-MPNN / DimeNet++ this excludes global_feat — pass
    reaction conditions via --extra-features to have TabPFN handle them.
    For CoMENet / SphereNet trained with data.features, encode() already
    appends global_feat, so do NOT also list those columns in --extra-features
    (main() raises on the overlap).
    """
    if not hasattr(model, "encode"):
        raise AttributeError(
            f"{type(model).__name__} does not implement encode(). "
            "Supported models: SchNet, CGCNN, D-MPNN, DimeNet++, CoMENet, SphereNet."
        )
    model.eval()
    loader = DataLoader(list(dataset), batch_size=batch_size, shuffle=False)
    parts = []
    for batch in loader:
        batch = batch.to(device)
        emb = model.encode(batch)        # [B, H]
        parts.append(emb.cpu().numpy())
    return np.concatenate(parts, axis=0).astype(np.float32)  # [N, H]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="GNN embedding + TabPFN stacking (holdout split, N > 200)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--config",       required=True,
                        help="YAML config used for GNN training")
    parser.add_argument("--results-dir",  required=True,
                        help="Directory with best_checkpoint.pt and *_idx.npy files")
    parser.add_argument("--xyz-dir",      default=None,
                        help="Override data.xyz_dir from config")
    parser.add_argument("--properties",   default=None,
                        help="Override data.properties_csv from config")
    parser.add_argument("--extra-features", nargs="*", default=None,
                        help="CSV column(s) to concatenate with GNN embeddings "
                             "(z-scored on train split; NaN → 0)")
    parser.add_argument("--include-val",  action="store_true",
                        help="Also include val-set samples in TabPFN context "
                             "(default: train only)")
    parser.add_argument("--output-dir",   default="results/gnn_tabpfn")
    parser.add_argument("--device",       default="cpu")
    parser.add_argument("--batch-size",   type=int, default=32,
                        help="Batch size for embedding extraction")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    out         = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # ── config ────────────────────────────────────────────────────────────────
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    data_cfg    = cfg["data"]
    model_name  = cfg["model"]["name"]
    targets     = data_cfg["targets"]
    xyz_dir     = args.xyz_dir    or data_cfg["xyz_dir"]
    csv_path    = args.properties or data_cfg["properties_csv"]
    cutoff      = data_cfg.get("cutoff", 6.0)
    n_gaussians = data_cfg.get("n_gaussians", 64)
    extra_feat  = args.extra_features or []

    # ── verify holdout artefacts ──────────────────────────────────────────────
    ckpt_path = results_dir / "best_checkpoint.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"best_checkpoint.pt not found in {results_dir}.\n"
            "Train first with:\n"
            f"  python scripts/train.py --model {model_name} --split holdout ..."
        )
    for fname in ("train_idx.npy", "val_idx.npy", "test_idx.npy"):
        if not (results_dir / fname).exists():
            raise FileNotFoundError(
                f"{fname} not found in {results_dir}. "
                "Re-train with --split holdout to regenerate split indices."
            )

    train_idx = np.load(results_dir / "train_idx.npy")
    val_idx   = np.load(results_dir / "val_idx.npy")
    test_idx  = np.load(results_dir / "test_idx.npy")
    ctx_idx   = np.concatenate([train_idx, val_idx]) if args.include_val else train_idx

    # ── build and load GNN ────────────────────────────────────────────────────
    from scripts.run import _build_gnn
    feature_cols = list(data_cfg.get("features") or [])
    n_global     = len(feature_cols)
    state        = torch.load(ckpt_path, map_location=args.device)
    model        = _build_gnn(cfg, len(targets), n_gaussians, n_global_feat=n_global)
    try:
        model.load_state_dict(state)
    except RuntimeError:
        if n_global == 0:
            raise   # not a global-feature mismatch — genuine architecture problem
        # Checkpoint was trained without the global features listed in the config
        # (e.g. by train.py). Rebuild without them; pass the columns to TabPFN
        # via --extra-features instead of the GNN head.
        print(f"WARNING : checkpoint has no global-feature head — the config lists "
              f"data.features={feature_cols} but {ckpt_path.name} was trained without "
              f"them.\n          Rebuilding with n_global_feat=0; append these columns "
              f"with --extra-features to give them to TabPFN.")
        model = _build_gnn(cfg, len(targets), n_gaussians, n_global_feat=0)
        model.load_state_dict(state)
        feature_cols, n_global = [], 0
    model = model.to(args.device)
    model.eval()
    print(f"Loaded  : {model_name}  from {ckpt_path}"
          + (f"  (uses {n_global} global feature(s))" if n_global else ""))

    # Guard against feeding the same column twice. Only CoMENet / SphereNet
    # append global_feat inside encode(); for the other models encode() excludes
    # it, so passing the same columns via --extra-features is fine there.
    if model_name in ("comenet", "spherenet") and n_global > 0:
        dup = set(feature_cols) & set(extra_feat)
        if dup:
            raise ValueError(
                f"Column(s) {sorted(dup)} appear in both data.features and "
                f"--extra-features, and {model_name}.encode() already appends "
                "data.features to the embedding. Remove them from one of the two."
            )

    # ── dataset + embeddings ──────────────────────────────────────────────────
    dataset = CatalystGraphDataset(
        xyz_dir=xyz_dir, csv_path=csv_path, targets=targets,
        cutoff=cutoff, n_gaussians=n_gaussians,
        feature_cols=feature_cols,
        with_quads=(model_name == "spherenet"),
    )
    # The checkpoint was trained with global features z-scored by TRAIN-split
    # statistics. Reuse those exact statistics — re-deriving them from the full
    # dataset would feed the encoder inputs it never saw during training.
    if feature_cols:
        gfs_path = results_dir / "global_feat_scaler.json"
        if gfs_path.exists():
            from src.training.scaler import load_global_feat_scalers
            _, gscalers = load_global_feat_scalers(gfs_path)
            if len(gscalers) != 1:
                raise ValueError(
                    f"{gfs_path} holds {len(gscalers)} per-fold entries, but this script "
                    "uses the single best_checkpoint.pt — the results dir mixes a CV run's "
                    "scaler file with a holdout checkpoint. Re-run training into a clean dir."
                )
            dataset.set_global_scaler(gscalers[0])
        else:
            print(f"WARNING : no global_feat_scaler.json in {results_dir}; falling back to "
                  "full-dataset statistics for global features. Re-run training to persist "
                  "the train-split statistics.")
    N = len(dataset)
    print(f"Dataset : {N} samples")
    print(f"Extracting embeddings ...", end=" ", flush=True)
    embeddings = extract_embeddings(model, dataset, batch_size=args.batch_size, device=args.device)
    H = embeddings.shape[1]
    print(f"done  [{N} × {H}]")

    # ── optional extra tabular features ───────────────────────────────────────
    if extra_feat:
        from src.training.scaler import GlobalFeatScaler
        df    = pd.read_csv(csv_path).set_index("catalyst_id")
        df.index = df.index.astype(str)
        ids   = dataset.catalyst_ids
        raw   = df.reindex(ids)[extra_feat].values.astype(np.float32)   # [N, k]
        # Z-scored with context-row statistics only (test rows never leak in).
        scaled = GlobalFeatScaler().fit(raw[ctx_idx]).transform(raw)
        X     = np.concatenate([embeddings, scaled], axis=1)             # [N, H+k]
        print(f"Features: {H} embedding + {len(extra_feat)} tabular = {X.shape[1]} total")
    else:
        X = embeddings

    # ── targets ───────────────────────────────────────────────────────────────
    y_all  = np.stack([dataset[i].y.numpy() for i in range(N)])  # [N, T]
    X_ctx  = X[ctx_idx]
    X_test = X[test_idx]
    y_ctx  = y_all[ctx_idx]   # [N_ctx, T]  raw units
    y_test = y_all[test_idx]  # [N_test, T] raw units

    print(f"\nTabPFN  : context={len(ctx_idx)}  test={len(test_idx)}  features={X.shape[1]}")
    if args.include_val:
        print("          (val samples included in context)")

    # ── TabPFN stacking ───────────────────────────────────────────────────────
    try:
        from tabpfn import TabPFNRegressor
    except ImportError:
        raise ImportError(
            "TabPFN is not installed.\n"
            "Install with:  pip install tabpfn\n"
            "Documentation: https://github.com/automl/TabPFN"
        )

    all_pred = np.full_like(y_test, np.nan)

    for ti, target in enumerate(targets):
        mask_ctx  = ~np.isnan(y_ctx[:, ti])
        mask_test = ~np.isnan(y_test[:, ti])
        n_ctx_t   = int(mask_ctx.sum())
        n_test_t  = int(mask_test.sum())

        if n_ctx_t < 4:
            print(f"  {target}: SKIP — only {n_ctx_t} labelled context sample(s)")
            continue

        tabpfn = TabPFNRegressor(device=args.device)
        tabpfn.fit(X_ctx[mask_ctx], y_ctx[mask_ctx, ti])
        all_pred[np.where(mask_test)[0], ti] = tabpfn.predict(X_test[mask_test])
        print(f"  {target}: context={n_ctx_t}  test={n_test_t}")

    # ── metrics ───────────────────────────────────────────────────────────────
    metrics     = compute_metrics(y_test, all_pred, target_names=targets)
    model_label = f"{model_name}+TabPFN"

    print("\nResults:")
    for t in targets:
        m = metrics.get(t, {})
        print(f"  {t:30s}  R²={m.get('R2', float('nan')):.3f}  "
              f"RMSE={m.get('RMSE', float('nan')):.4g}  MAE={m.get('MAE', float('nan')):.4g}")

    # ── parity plots ──────────────────────────────────────────────────────────
    for i, t in enumerate(targets):
        mask = ~np.isnan(y_test[:, i]) & ~np.isnan(all_pred[:, i])
        if mask.sum() < 2:
            continue
        parity_plot(
            y_test[mask, i], all_pred[mask, i],
            target_name=t, model_name=model_label,
            save_path=str(out / f"parity_{t}.png"),
        )

    # ── save outputs ──────────────────────────────────────────────────────────
    ids_all  = dataset.catalyst_ids
    ids_test = [ids_all[i] for i in test_idx]
    rows = {"catalyst_id": ids_test}
    for i, t in enumerate(targets):
        rows[f"{t}_true"] = y_test[:, i].tolist()
        rows[f"{t}_pred"] = all_pred[:, i].tolist()
    pd.DataFrame(rows).to_csv(out / "predictions.csv", index=False)

    with open(out / "metrics.json", "w") as f:
        json.dump({
            "model":                  model_label,
            "gnn_checkpoint":         str(ckpt_path),
            "embedding_dim":          int(H),
            "extra_features":         extra_feat,
            "include_val_in_context": args.include_val,
            "n_context":              int(len(ctx_idx)),
            "n_test":                 int(len(test_idx)),
            "targets":                targets,
            "metrics":                metrics,
        }, f, indent=2)

    np.save(out / "embeddings.npy", embeddings)
    np.save(out / "y_true.npy",     y_test)
    np.save(out / "y_pred.npy",     all_pred)

    print(f"\nSaved → {out}/")
    print(f"  metrics.json  predictions.csv  parity_*.png  embeddings.npy")


if __name__ == "__main__":
    main()
