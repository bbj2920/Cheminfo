"""
Benchmark all models on all targets and produce a comparison table + plots.

Usage:
    python scripts/compare.py --targets Mw Mn comonomer_affinity
    python scripts/compare.py --targets Mw --cv kfold --k 5
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.viz import comparison_table_plot

ALL_MODELS = ["rf", "xgboost", "schnet", "dimenet", "cgcnn", "mpnn"]

MODEL_CONFIGS = {
    "rf":       "configs/rf.yaml",
    "xgboost":  "configs/xgboost.yaml",
    "schnet":   "configs/schnet.yaml",
    "dimenet":  "configs/dimenet.yaml",
    "cgcnn":    "configs/cgcnn.yaml",
    "mpnn":     "configs/mpnn.yaml",
}


def main():
    parser = argparse.ArgumentParser(description="Benchmark all models on all targets")
    parser.add_argument("--targets", nargs="+", default=["Mw", "Mn", "comonomer_affinity"])
    parser.add_argument("--models", nargs="+", default=ALL_MODELS)
    parser.add_argument("--xyz-dir", default="data/xyz")
    parser.add_argument("--properties", default="data/properties.csv")
    parser.add_argument("--cv", choices=["loocv", "kfold", "scaffold"], default="loocv")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--scaffold-col", default=None)
    parser.add_argument("--output-dir", default="results/comparison")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--skip-existing", action="store_true",
                        help="Skip models that already have a metrics.json")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_results = {}  # model → {target → {R2, RMSE, MAE}}

    for model in args.models:
        model_dir = out_dir / model
        metrics_file = model_dir / "metrics.json"

        if args.skip_existing and metrics_file.exists():
            print(f"[SKIP] {model} — using existing {metrics_file}")
            with open(metrics_file) as f:
                data = json.load(f)
            all_results[model] = data["metrics"]
            continue

        print(f"\n{'='*50}")
        print(f"Training: {model}")
        print(f"{'='*50}")

        cmd = [
            sys.executable, "scripts/train.py",
            "--model", model,
            "--target", *args.targets,
            "--config", MODEL_CONFIGS[model],
            "--xyz-dir", args.xyz_dir,
            "--properties", args.properties,
            "--cv", args.cv,
            "--k", str(args.k),
            "--output-dir", str(model_dir),
            "--device", args.device,
        ]
        if args.scaffold_col:
            cmd += ["--scaffold-col", args.scaffold_col]

        result = subprocess.run(cmd, capture_output=False)
        if result.returncode != 0:
            print(f"[ERROR] {model} failed with exit code {result.returncode}")
            continue

        if metrics_file.exists():
            with open(metrics_file) as f:
                data = json.load(f)
            all_results[model] = data["metrics"]

    if not all_results:
        print("No results collected. Did training fail for all models?")
        return

    # Build summary table
    rows = []
    for model, mdict in all_results.items():
        for target, m in mdict.items():
            rows.append({"model": model, "target": target, **m})
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "comparison_table.csv", index=False)
    print(f"\nComparison table saved to {out_dir}/comparison_table.csv")
    print(df.pivot(index="model", columns="target", values="R2").round(3).to_string())

    # Plots for each metric
    for metric in ("R2", "RMSE", "MAE"):
        comparison_table_plot(
            all_results, metric=metric,
            save_path=str(out_dir / f"comparison_{metric}.png"),
        )
    print(f"Comparison plots saved to {out_dir}/")


if __name__ == "__main__":
    main()
