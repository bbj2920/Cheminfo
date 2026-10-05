"""
Bayesian hyperparameter optimisation for the GNN + TabPFN end-to-end pipeline.

Unlike scripts/hpo.py (CV, standard MSE head), this tunes the meta-learning
trainer in scripts/train_gnn_tabpfn.py: the GNN encoder is optimised directly
for TabPFN in-context regression via SPSA.  Each trial runs one full holdout
training and is scored by its **best validation loss** (read from the trial's
loss_curves.json) — the test split is never used for tuning.

Search space = GNN architecture + lr/weight_decay (reused from scripts/hpo.py)
plus the TabPFN meta-learning knobs: meta_query_frac, n_spsa, spsa_eps.

Usage:
    python scripts/hpo_gnn_tabpfn.py --model schnet --target Mw --n-trials 30
    python scripts/hpo_gnn_tabpfn.py --model schnet --target Mw Mn \\
        --model-config configs/schnet.yaml --n-trials 40 --hpo-epochs 60

    # Resume (SQLite storage persists across sessions)
    python scripts/hpo_gnn_tabpfn.py --model schnet --target Mw --n-trials 60 \\
        --storage sqlite:///results/schnet_tabpfn_e2e/hpo/study.db

Options:
    --model-config PATH   model YAML (default: configs/<model>.yaml); provides
                          architecture, data paths, scaling, val_frac/test_frac
    --n-trials    N       Optuna trials to run                 (default: 30)
    --hpo-epochs  N       max epochs per trial during HPO      (default: 60)
    --hpo-patience N      early-stopping patience during HPO   (default: 20)
    --n-estimators-train N  TabPFN ensemble size in SPSA loop  (default: 1)
    --extra-features ...  CSV columns to append to embeddings  (default: none)
    --timeout     S       stop optimisation after S seconds    (default: none)
    --storage     URL     Optuna DB URL for resumable studies  (default: in-memory)
    --device      STR     cpu | cuda | auto                    (default: auto)
    --output-dir  DIR     where to save results  (default: results/<model>_tabpfn_e2e/hpo)

After optimisation:
    results/<model>_tabpfn_e2e/hpo/best_params.json
    results/<model>_tabpfn_e2e/hpo/param_importance.png
    results/<model>_tabpfn_e2e/hpo/optimization_history.png
    configs/<model>_tabpfn_best.yaml   — model YAML with the best architecture

Then train the final model with the full epoch budget:
    python scripts/train_gnn_tabpfn.py --model <model> --target ... \\
        --config configs/gnn_tabpfn.yaml   # point model.config at *_tabpfn_best.yaml
"""

from __future__ import annotations
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
import time
from pathlib import Path

import numpy as np
import yaml
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

# Reuse the per-model GNN search space + config helpers + plots from hpo.py
from scripts.hpo import (
    _SUGGEST, _merge_cfg, _apply_best_params, _plot_importance, _plot_history,
)
from scripts.train_gnn_tabpfn import train_gnn_e2e_tabpfn


# ---------------------------------------------------------------------------
# TabPFN meta-learning search space (added on top of the GNN _SUGGEST space)
# ---------------------------------------------------------------------------

def _suggest_tabpfn(trial: optuna.Trial) -> dict:
    return {
        "meta_query_frac": trial.suggest_float("meta_query_frac", 0.15, 0.50),
        "n_spsa":          trial.suggest_int("n_spsa", 4, 16),
        "spsa_eps":        trial.suggest_float("spsa_eps", 1e-3, 5e-2, log=True),
    }


# ---------------------------------------------------------------------------
# Objective
# ---------------------------------------------------------------------------

def _make_objective(model_name, model_cfg, dataset, targets, device,
                    val_frac, test_frac, scale_method, csv_path, extra_features,
                    hpo_epochs, hpo_patience, n_estimators_train, seed,
                    trial_root: Path):
    from scripts.train import build_gnn_model

    data_cfg    = model_cfg.get("data", {})
    n_gaussians = data_cfg.get("n_gaussians", 64)
    cutoff      = data_cfg.get("cutoff",      6.0)
    n_targets   = len(targets)

    def objective(trial: optuna.Trial) -> float:
        # GNN architecture + lr/weight_decay (from hpo.py) merged onto the base
        overrides = _SUGGEST[model_name](trial)
        cfg       = _merge_cfg(model_cfg, overrides)
        train_cfg = dict(cfg.get("training", {}))
        train_cfg["epochs"]   = hpo_epochs
        train_cfg["patience"] = hpo_patience

        # TabPFN meta-learning knobs
        meta = _suggest_tabpfn(trial)

        model_fn = lambda: build_gnn_model(model_name, cfg, n_targets, n_gaussians, cutoff)

        trial_dir = trial_root / f"trial_{trial.number:04d}"
        train_gnn_e2e_tabpfn(
            model_fn=model_fn,
            dataset=dataset,
            val_frac=val_frac,
            test_frac=test_frac,
            targets=targets,
            train_cfg=train_cfg,
            output_dir=str(trial_dir),
            device=device,
            model_name=model_name,
            scale_method=scale_method,
            seed=seed,
            meta_query_frac=meta["meta_query_frac"],
            n_spsa=meta["n_spsa"],
            spsa_eps=meta["spsa_eps"],
            epochs_override=hpo_epochs,
            n_estimators_train=n_estimators_train,
            n_estimators_eval=n_estimators_train,   # cheap: eval only for our val curve
            extra_features=extra_features or None,
            csv_path=csv_path,
        )

        # Objective = best validation loss (test split never used for tuning)
        with open(trial_dir / "loss_curves.json") as f:
            lc = json.load(f)
        val_curve = lc.get("val") or []
        if not val_curve:
            raise optuna.TrialPruned()
        return float(np.min(val_curve))

    return objective


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Optuna HPO for the GNN + TabPFN end-to-end pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--model",        required=True, choices=list(_SUGGEST.keys()))
    parser.add_argument("--target",       nargs="+", required=True)
    parser.add_argument("--model-config", default=None,
                        help="Model YAML (default: configs/<model>.yaml)")
    parser.add_argument("--n-trials",     type=int, default=30)
    parser.add_argument("--hpo-epochs",   type=int, default=60,
                        help="Max epochs per trial during HPO")
    parser.add_argument("--hpo-patience", type=int, default=20)
    parser.add_argument("--n-estimators-train", type=int, default=1,
                        help="TabPFN ensemble size during SPSA (1 = fast)")
    parser.add_argument("--extra-features", nargs="*", default=None,
                        help="CSV column(s) to z-score and append to embeddings")
    parser.add_argument("--val-frac",     type=float, default=None,
                        help="Override model YAML split.val_frac")
    parser.add_argument("--test-frac",    type=float, default=None,
                        help="Override model YAML split.test_frac")
    parser.add_argument("--timeout",      type=int, default=None)
    parser.add_argument("--storage",      default=None,
                        help="Optuna storage URL, e.g. sqlite:///.../study.db")
    parser.add_argument("--device",       default="auto")
    parser.add_argument("--seed",         type=int, default=42)
    parser.add_argument("--output-dir",   default=None)
    args = parser.parse_args()

    # ---- load model config ----
    cfg_path = args.model_config or f"configs/{args.model}.yaml"
    if not Path(cfg_path).exists():
        parser.error(f"Model config not found: {cfg_path}")
    with open(cfg_path) as f:
        model_cfg = yaml.safe_load(f) or {}

    data_cfg  = model_cfg.get("data", {})
    split_cfg = model_cfg.get("split", {}) or {}
    val_frac  = args.val_frac  if args.val_frac  is not None else split_cfg.get("val_frac",  0.10)
    test_frac = args.test_frac if args.test_frac is not None else split_cfg.get("test_frac", 0.10)
    scale_method = model_cfg.get("scaling", {}).get("targets", "standard")
    xyz_dir  = data_cfg.get("xyz_dir",       "data/xyz")
    csv_path = data_cfg.get("properties_csv", "data/properties.csv")
    extra_features = (args.extra_features
                      if args.extra_features is not None
                      else model_cfg.get("tabpfn", {}).get("extra_features") or [])

    # ---- device / seeds ----
    import torch
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device

    # ---- output dir ----
    out_dir = Path(args.output_dir or f"results/{args.model}_tabpfn_e2e/hpo")
    out_dir.mkdir(parents=True, exist_ok=True)
    trial_root = out_dir / "trials"
    trial_root.mkdir(exist_ok=True)

    # ---- dataset (built once, shared across trials) ----
    from src.data.dataset import CatalystDataset
    dataset = CatalystDataset(
        xyz_dir=xyz_dir,
        csv_path=csv_path,
        targets=args.target,
        cutoff=data_cfg.get("cutoff", 6.0),
        n_gaussians=data_cfg.get("n_gaussians", 64),
        with_quads=(args.model == "spherenet"),
    )

    # ---- study ----
    study_name = f"{args.model}_tabpfn_{'_'.join(args.target)}"
    study = optuna.create_study(
        study_name=study_name,
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=args.seed),
        storage=args.storage,
        load_if_exists=True,
    )

    objective = _make_objective(
        args.model, model_cfg, dataset, args.target, device,
        val_frac, test_frac, scale_method, csv_path, extra_features,
        args.hpo_epochs, args.hpo_patience, args.n_estimators_train, args.seed,
        trial_root,
    )

    print(f"\n{'='*60}")
    print(f"Model    : {args.model} + TabPFN (end-to-end)")
    print(f"Targets  : {args.target}")
    print(f"Trials   : {args.n_trials}  |  Epochs/trial: {args.hpo_epochs}  |  Device: {device}")
    print(f"Split    : val={val_frac:.0%}  test={test_frac:.0%}  (test unused for tuning)")
    print(f"Objective: best validation loss")
    print(f"Study    : {study_name}  |  Storage: {args.storage or 'in-memory'}")
    print(f"{'='*60}\n")

    t0 = time.time()
    study.optimize(
        objective,
        n_trials=args.n_trials,
        timeout=args.timeout,
        show_progress_bar=True,
        gc_after_trial=True,
    )
    elapsed = time.time() - t0

    # ---- report ----
    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    best = study.best_trial
    print(f"\nCompleted in {elapsed:.0f}s  ({len(completed)} trials)")
    print(f"\nBest trial #{best.number}:  val_loss = {best.value:.4f}")
    print("Best hyperparameters:")
    for k, v in best.params.items():
        print(f"  {k:25s} = {v}")

    # ---- save JSON ----
    result = {
        "model":       f"{args.model}+TabPFN_e2e",
        "targets":     args.target,
        "objective":   "val_loss",
        "best_value":  best.value,
        "best_params": best.params,
        "n_completed": len(completed),
        "elapsed_s":   elapsed,
    }
    with open(out_dir / "best_params.json", "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nBest params  → {out_dir}/best_params.json")

    # ---- write best model YAML (architecture + lr/wd) ----
    # _apply_best_params re-nests only the GNN params it knows; TabPFN knobs are
    # kept separately in best_params.json (pass them as CLI flags at train time).
    gnn_params = {k: v for k, v in best.params.items()
                  if k not in ("meta_query_frac", "n_spsa", "spsa_eps")}
    best_cfg   = _apply_best_params(model_cfg, args.model, gnn_params)
    # Next to the source model config, independent of the working directory.
    cfg_dir    = Path(cfg_path).parent if Path(cfg_path).exists() else Path("configs")
    cfg_dir.mkdir(parents=True, exist_ok=True)
    yaml_path  = cfg_dir / f"{args.model}_tabpfn_best.yaml"
    with open(yaml_path, "w") as f:
        yaml.dump(best_cfg, f, default_flow_style=False, sort_keys=False)
    print(f"Best config  → {yaml_path}")

    # ---- plots ----
    try:
        imp = optuna.importance.get_param_importances(study)
        _plot_importance(imp, out_dir / "param_importance.png", f"{args.model}+TabPFN")
        print(f"Importance   → {out_dir}/param_importance.png")
    except Exception as e:
        print(f"[warn] importance plot skipped: {e}")
    try:
        _plot_history(study, out_dir / "optimization_history.png")
        print(f"History      → {out_dir}/optimization_history.png")
    except Exception as e:
        print(f"[warn] history plot skipped: {e}")

    m = best.params
    print(f"\nTo train the final model with the full epoch budget:")
    print(f"  python scripts/train_gnn_tabpfn.py --model {args.model} "
          f"--target {' '.join(args.target)} --config configs/gnn_tabpfn.yaml \\")
    print(f"      --meta-query-frac {m.get('meta_query_frac')} "
          f"--n-spsa {m.get('n_spsa')} --spsa-eps {m.get('spsa_eps')}")
    print(f"  (point model.config in gnn_tabpfn.yaml at {yaml_path})\n")


if __name__ == "__main__":
    main()
