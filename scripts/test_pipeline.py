"""
Quick end-to-end smoke test for all models.
Run this after installing dependencies to verify the full pipeline works.

Usage (with real or dummy data in data/):
    python scripts/test_pipeline.py
    python scripts/test_pipeline.py --models rf xgboost      # baselines only
    python scripts/test_pipeline.py --models schnet cgcnn    # GNNs only
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import subprocess
import argparse
from pathlib import Path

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
    parser = argparse.ArgumentParser(description="Smoke test all models with k=2 CV")
    parser.add_argument("--models", nargs="+", default=ALL_MODELS)
    parser.add_argument("--targets", nargs="+", default=["Mw"])
    parser.add_argument("--xyz-dir", default="data/xyz")
    parser.add_argument("--properties", default="data/properties.csv")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    results = {}
    for model in args.models:
        print(f"\n{'='*50}")
        print(f"Testing: {model}")
        cmd = [
            sys.executable, "scripts/train.py",
            "--model", model,
            "--target", *args.targets,
            "--config", MODEL_CONFIGS[model],
            "--xyz-dir", args.xyz_dir,
            "--properties", args.properties,
            "--cv", "kfold",
            "--k", "2",                     # minimal CV for speed
            "--device", args.device,
            "--output-dir", f"results/smoke_test/{model}",
        ]
        ret = subprocess.run(cmd)
        results[model] = "OK" if ret.returncode == 0 else "FAILED"

    print(f"\n{'='*50}")
    print("Smoke test summary:")
    for m, status in results.items():
        icon = "✓" if status == "OK" else "✗"
        print(f"  {icon} {m:12s} {status}")

    failed = [m for m, s in results.items() if s == "FAILED"]
    if failed:
        print(f"\nFailed models: {failed}")
        sys.exit(1)
    else:
        print("\nAll models passed.")


if __name__ == "__main__":
    main()
