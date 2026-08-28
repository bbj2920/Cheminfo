"""Enumeration-based organometallic inverse design.

Pipeline (Phases 0-3):
  0. enumerate candidates from configs/design_space.yaml      (src/design/space.py)
  1. build each as a 3D structure with molSimplify            (src/design/builder.py)
  2. score each with a trained forward GNN model              (src/design/scorer.py)
  3. rank by distance to the requested target properties, write results

Unlike the VAE inverse-design path, every candidate here is a *valid* organometallic
structure built from real building blocks — there is no decoder hallucination.

Usage:
    python scripts/screen_library.py \\
        --design-space configs/design_space.yaml \\
        --model-config configs/schnet.yaml \\
        --results-dir results/schnet/2026-06-17_150958 \\   # timestamped run dir from run.py
        --properties data/properties.csv \\
        --target Mw=200000 --target comonomer_affinity=0.4 \\
        --top-k 10 \\
        --output-dir results/screen

Tip: use --limit while testing to build only the first N candidates.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from src.design.space import enumerate_specs
from src.design.builder import build_structure, BuilderError
from src.design.scorer import GNNScorer


def parse_targets(pairs: list[str], valid: list[str]) -> dict[str, float]:
    out: dict[str, float] = {}
    for pair in pairs:
        name, sep, val = pair.partition("=")
        if not sep:
            raise SystemExit(f"--target must be NAME=VALUE, got '{pair}'")
        if name not in valid:
            raise SystemExit(f"--target '{name}' is not a model target {valid}")
        out[name] = float(val)
    return out


def objective(pred: dict, targets_dict: dict, prop_std: dict) -> float:
    """Sum of squared normalised deviations from the requested target values.

    Lower is better. Unconstrained targets are ignored. Normalising by the
    training-set std puts all targets on a comparable scale.
    """
    total = 0.0
    for name, want in targets_dict.items():
        sd = prop_std.get(name, 1.0) or 1.0
        total += ((pred[name] - want) / sd) ** 2
    return float(total)


def main():
    parser = argparse.ArgumentParser(description="Enumeration-based organometallic inverse design")
    parser.add_argument("--design-space", default="configs/design_space.yaml")
    parser.add_argument("--model-config", required=True,
                        help="YAML of the trained forward model (e.g. configs/schnet.yaml)")
    parser.add_argument("--results-dir", required=True,
                        help="Directory with fold*_checkpoint.pt for the trained model")
    parser.add_argument("--properties", default="data/properties.csv")
    parser.add_argument("--target", action="append", default=[], metavar="NAME=VALUE",
                        help="Desired value for a target (repeatable). NAME must be a model target.")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--limit", type=int, default=None,
                        help="Only build/score the first N enumerated candidates (for testing)")
    parser.add_argument("--output-dir", default="results/screen")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    out = Path(args.output_dir)
    struct_dir = out / "structures"
    struct_dir.mkdir(parents=True, exist_ok=True)

    # Phase 0 — enumerate
    specs = enumerate_specs(args.design_space)
    if args.limit:
        specs = specs[: args.limit]
    print(f"Design space: {len(specs)} candidate(s) from {args.design_space}")

    # Phase 2 — scorer (load model up front so config errors surface early)
    scorer = GNNScorer(args.model_config, args.results_dir, args.properties, device=args.device)
    targets_dict = parse_targets(args.target, scorer.targets)
    if not targets_dict:
        raise SystemExit(f"No targets given. Use --target NAME=VALUE (NAME in {scorer.targets}).")

    # Per-target training std for normalising the objective.
    df = pd.read_csv(args.properties)
    prop_std = {t: float(np.nanstd(df[t].to_numpy(dtype=float))) or 1.0 for t in scorer.targets}

    print(f"Target properties: {targets_dict}")
    print(f"Ensemble models  : {scorer.n_models}")
    print("-" * 72)

    results = []
    n_built = n_failed = 0
    for i, spec in enumerate(specs, 1):
        xyz_path = struct_dir / f"{spec['id']}.xyz"
        try:
            build_structure(spec, xyz_path)
            n_built += 1
        except BuilderError as e:
            n_failed += 1
            print(f"[{i}/{len(specs)}] BUILD FAIL {spec['id']}: {str(e).splitlines()[0]}")
            continue

        pred, std = scorer.score_xyz(xyz_path)
        obj = objective(pred, targets_dict, prop_std)
        pred_str = "  ".join(f"{k}={pred[k]:.4g}±{std[k]:.2g}" for k in scorer.targets)
        print(f"[{i}/{len(specs)}] {spec['id']:42s} obj={obj:8.3f}  {pred_str}")
        results.append({
            "id": spec["id"],
            "scaffold": spec["scaffold"],
            "metal": spec["metal"],
            "oxstate": spec["oxstate"],
            "spin": spec["spin"],
            "ligands": spec["ligand_labels"],
            "objective": obj,
            "xyz_file": str(xyz_path.relative_to(out)),
            "predicted": pred,
            "uncertainty": std,
        })

    if not results:
        print("\nNo candidates were successfully built+scored. Check molSimplify install / ligand names.")
        return

    results.sort(key=lambda r: r["objective"])

    # Write full ranking + a top-k folder of structures.
    with open(out / "ranking.json", "w") as f:
        json.dump({"targets": targets_dict, "n_built": n_built, "n_failed": n_failed,
                   "candidates": results}, f, indent=2)

    rows = []
    for rank, r in enumerate(results, 1):
        row = {"rank": rank, "id": r["id"], "scaffold": r["scaffold"],
               "objective": r["objective"], "xyz_file": r["xyz_file"]}
        row.update({k: r["predicted"][k] for k in scorer.targets})
        rows.append(row)
    pd.DataFrame(rows).to_csv(out / "ranking.csv", index=False)

    topk_dir = out / "top_k"
    topk_dir.mkdir(exist_ok=True)
    for rank, r in enumerate(results[: args.top_k], 1):
        src = out / r["xyz_file"]
        shutil.copyfile(src, topk_dir / f"rank{rank:02d}_{r['id']}.xyz")

    print("-" * 72)
    print(f"Built {n_built}, failed {n_failed}. Top {min(args.top_k, len(results))} written to {topk_dir}/")
    print(f"Full ranking: {out}/ranking.csv and {out}/ranking.json")
    print("\nNOTE: structures are molSimplify starting geometries — DFT-optimise before use.")


if __name__ == "__main__":
    main()
