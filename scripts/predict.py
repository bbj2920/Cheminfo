"""Run inference with a trained model on a set of test structures.

`run.py` only does cross-validation; this script applies the saved fold
checkpoints (as an ensemble) to a *separate* set of .xyz structures and writes
predictions. If you also provide measured labels for those structures, it
computes evaluation metrics (R²/RMSE/MAE) and parity plots.

Reuses src/design/scorer.GNNScorer for the actual prediction, so inference is
identical to the forward pass used in training/screening.

Usage:
    # predictions only (unlabeled test structures)
    # --results-dir is the timestamped run dir from run.py (<output.dir>/<timestamp>/).
    # Tip: pass that run's config.yaml snapshot as --model-config for an exact
    # featurisation match. The target scaler is loaded from the run's scaler.json,
    # so --train-properties is not needed for runs produced by the current run.py.
    python scripts/predict.py \\
        --model-config results/schnet/2026-06-17_150958/config.yaml \\
        --results-dir  results/schnet/2026-06-17_150958 \\
        --xyz-dir      data/test_xyz \\
        --output-dir   results/predict

    # with labels → also writes metrics.json + parity plots
    python scripts/predict.py ... --labels data/test_properties.csv
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.design.scorer import GNNScorer
from src.utils.metrics import compute_metrics, parity_plot_full


def main():
    parser = argparse.ArgumentParser(description="Inference on test structures with a trained model")
    parser.add_argument("--model-config", required=True,
                        help="YAML of the trained model (architecture, targets, cutoff, n_gaussians)")
    parser.add_argument("--results-dir", required=True,
                        help="Directory with fold*_checkpoint.pt for the trained model")
    parser.add_argument("--xyz-dir", required=True,
                        help="Directory of test .xyz structures (filename stem = id)")
    parser.add_argument("--train-properties", default=None,
                        help="Fallback training properties CSV for re-fitting the target "
                             "scaler — only used if the run dir has no scaler.json "
                             "(runs from the current run.py write one automatically)")
    parser.add_argument("--labels", default=None,
                        help="Optional CSV (catalyst_id + target columns) of measured test "
                             "values; enables metrics + parity plots")
    parser.add_argument("--features-csv", default=None,
                        help="CSV (catalyst_id + the data.features columns) giving each test "
                             "structure's reaction conditions / descriptors. REQUIRED when the "
                             "model was trained with data.features. Defaults to --labels if "
                             "that CSV already carries the columns.")
    parser.add_argument("--output-dir", default="results/predict")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--no-train-overlay", action="store_true",
                        help="Do not overlay the training-set CV predictions "
                             "(y_true.npy/y_pred.npy from --results-dir) on parity plots")
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # A model trained with data.features needs each test structure's conditions.
    # The labels CSV usually already carries them, so fall back to it.
    features_csv = args.features_csv or args.labels
    scorer = GNNScorer(args.model_config, args.results_dir, args.train_properties,
                       device=args.device, features_csv=features_csv)
    targets = scorer.targets
    model_name = scorer.cfg["model"]["name"]
    if scorer.n_global:
        print(f"Features : {scorer.feature_cols}  from {features_csv}")

    xyz_files = sorted(Path(args.xyz_dir).glob("*.xyz"))
    if not xyz_files:
        raise SystemExit(f"No .xyz files found in {args.xyz_dir}")
    print(f"Model    : {model_name}  targets={targets}  ensemble={scorer.n_models}")
    print(f"Test set : {len(xyz_files)} structure(s) from {args.xyz_dir}")

    rows = []
    for xyz in xyz_files:
        try:
            mean, std = scorer.score_xyz(xyz)
        except Exception as e:  # featurisation / forward failure on one structure
            print(f"  SKIP {xyz.name}: {type(e).__name__}: {str(e).splitlines()[0][:100]}")
            continue
        row = {"id": xyz.stem}
        row.update({t: mean[t] for t in targets})
        row.update({f"{t}_std": std[t] for t in targets})
        rows.append(row)

    if not rows:
        raise SystemExit("No structures were successfully predicted.")

    pred_df = pd.DataFrame(rows)
    pred_csv = out / "predictions.csv"
    pred_df.to_csv(pred_csv, index=False)
    print(f"Predictions → {pred_csv}  ({len(pred_df)} rows)")

    # ── Optional evaluation against measured labels ─────────────────────────────
    if args.labels:
        labels = pd.read_csv(args.labels).set_index("catalyst_id")
        ids = pred_df["id"].tolist()
        present = [i for i in ids if i in labels.index]
        if not present:
            print(f"WARNING: no test ids matched catalyst_id in {args.labels}; skipping metrics.")
            return

        pred_idx = pred_df.set_index("id")
        y_true = labels.reindex(present)[targets].to_numpy(dtype=float)
        y_pred = pred_idx.reindex(present)[targets].to_numpy(dtype=float)
        y_std = pred_idx.reindex(present)[[f"{t}_std" for t in targets]].to_numpy(dtype=float)

        metrics = compute_metrics(y_true, y_pred, target_names=targets)
        with open(out / "metrics.json", "w") as f:
            json.dump({"model": model_name, "n_test": len(present), "metrics": metrics}, f, indent=2)
        print(f"Metrics  → {out}/metrics.json   (evaluated on {len(present)} labelled structure(s))")

        # Optional training-set overlay: the CV out-of-fold predictions saved by
        # run.py/train.py. Same column order as `targets` (same config).
        train_arrays = None
        if not args.no_train_overlay:
            yt_path = Path(args.results_dir) / "y_true.npy"
            yp_path = Path(args.results_dir) / "y_pred.npy"
            if yt_path.exists() and yp_path.exists():
                tr_true, tr_pred = np.load(yt_path), np.load(yp_path)
                if tr_true.ndim == 2 and tr_true.shape[1] == len(targets):
                    train_arrays = (tr_true, tr_pred)
                    print(f"Parity   : overlaying {len(tr_true)} training-set CV points")
                else:
                    print("WARNING: y_true/y_pred shape doesn't match targets; "
                          "skipping training overlay")
            else:
                print("Note: no y_true.npy/y_pred.npy in --results-dir; "
                      "parity plots show held-out points only")

        for t in targets:
            ti = targets.index(t)
            m = metrics.get(t, {})
            print(f"  {t}: R²={m.get('R2', float('nan')):.3f}  "
                  f"RMSE={m.get('RMSE', float('nan')):.4g}  MAE={m.get('MAE', float('nan')):.4g}")
            train_data = (train_arrays[0][:, ti], train_arrays[1][:, ti]) if train_arrays else None
            parity_plot_full(
                y_true[:, ti], y_pred[:, ti],
                y_std[:, ti], train_data, target_name=t,
                model_name=model_name, save_path=str(out / f"parity_{t}.png"),
            )
        print(f"Parity plots → {out}/parity_<target>.png")


if __name__ == "__main__":
    main()
