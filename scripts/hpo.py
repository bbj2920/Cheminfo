"""
Bayesian hyperparameter optimisation for all models using Optuna.

Optimises mean RMSE across targets using k-fold CV with early stopping.
GNN trials support fold-level pruning (MedianPruner) so bad configs are
cut early without finishing all folds.

Usage:
    python scripts/hpo.py --model schnet  --target Mw --n-trials 50
    python scripts/hpo.py --model dimenet --target delta_delta_G_kcal_mol --n-trials 40
    python scripts/hpo.py --model rf      --target Mw Mn --n-trials 30 --cv-folds 5

    # Resume a previous run (SQLite storage persists across sessions)
    python scripts/hpo.py --model schnet --target Mw --n-trials 100 \\
        --storage sqlite:///results/schnet/hpo/study.db

Options:
    --n-trials    N    Optuna trials to run                   (default: 50)
    --cv-folds    K    k-fold CV used during HPO              (default: 3)
    --hpo-epochs  N    max epochs per fold during HPO         (default: 150)
    --hpo-patience N   early-stopping patience during HPO     (default: 30)
    --timeout     S    stop optimisation after S seconds      (default: none)
    --storage     URL  Optuna DB URL for resumable studies    (default: in-memory)
    --device      STR  cpu | cuda | auto                      (default: auto)
    --output-dir  DIR  where to save JSON + plots + best YAML (default: results/<model>/hpo)

After optimisation:
    results/<model>/hpo/best_params.json   — best trial parameters + RMSE
    results/<model>/hpo/param_importance.png
    results/<model>/hpo/optimization_history.png
    configs/<model>_best.yaml              — drop-in replacement for configs/<model>.yaml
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
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

from src.data.split import get_splits
from src.utils.metrics import compute_metrics


# ---------------------------------------------------------------------------
# Search spaces — one function per model
# ---------------------------------------------------------------------------

def _suggest_schnet(trial: optuna.Trial) -> dict:
    return {
        "model": {
            "hidden_channels":  trial.suggest_categorical("hidden_channels",  [64, 128, 256]),
            "num_filters":      trial.suggest_categorical("num_filters",       [64, 128, 256]),
            "num_interactions": trial.suggest_int("num_interactions", 3, 8),
        },
        "training": {
            "lr":           trial.suggest_float("lr",           1e-4, 5e-3, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
            "batch_size":   trial.suggest_categorical("batch_size", [8, 16, 32]),
        },
    }


def _suggest_dimenet(trial: optuna.Trial) -> dict:
    return {
        "model": {
            "hidden_channels":  trial.suggest_categorical("hidden_channels",  [64, 128, 256]),
            "num_blocks":       trial.suggest_int("num_blocks", 2, 6),
            "int_emb_size":     trial.suggest_categorical("int_emb_size",     [32, 64, 128]),
            "basis_emb_size":   trial.suggest_categorical("basis_emb_size",   [4, 8, 16]),
            "out_emb_channels": trial.suggest_categorical("out_emb_channels", [128, 256, 512]),
            "num_spherical":    trial.suggest_int("num_spherical", 5, 10),
            "num_radial":       trial.suggest_int("num_radial",    4, 8),
        },
        "training": {
            "lr":           trial.suggest_float("lr",           1e-4, 5e-3, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
            "batch_size":   trial.suggest_categorical("batch_size", [4, 8, 16]),
        },
    }


def _suggest_cgcnn(trial: optuna.Trial) -> dict:
    return {
        "model": {
            "atom_embed": trial.suggest_categorical("atom_embed", [32, 64, 128]),
            "hidden":     trial.suggest_categorical("hidden",     [64, 128, 256]),
            "n_layers":   trial.suggest_int("n_layers", 2, 6),
            "dropout":    trial.suggest_float("dropout", 0.0, 0.4),
        },
        "training": {
            "lr":           trial.suggest_float("lr",           1e-4, 5e-3, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
            "batch_size":   trial.suggest_categorical("batch_size", [8, 16, 32]),
        },
    }


def _suggest_mpnn(trial: optuna.Trial) -> dict:
    return {
        "model": {
            "atom_embed": trial.suggest_categorical("atom_embed", [32, 64, 128]),
            "hidden":     trial.suggest_categorical("hidden",     [128, 256, 512]),
            "n_steps":    trial.suggest_int("n_steps", 2, 5),
            "dropout":    trial.suggest_float("dropout", 0.0, 0.4),
        },
        "training": {
            "lr":           trial.suggest_float("lr",           1e-4, 5e-3, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
            "batch_size":   trial.suggest_categorical("batch_size", [8, 16, 32]),
        },
    }


def _suggest_rf(trial: optuna.Trial) -> dict:
    return {
        "model": {
            "n_estimators":     trial.suggest_int("n_estimators", 100, 1000, step=100),
            "max_depth":        trial.suggest_categorical("max_depth", [None, 5, 10, 20, 30]),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
        },
        "soap": {
            "rcut":  trial.suggest_float("soap_rcut", 4.0, 8.0),
            "nmax":  trial.suggest_int("soap_nmax",   4, 12),
            "lmax":  trial.suggest_int("soap_lmax",   4, 9),
        },
    }


def _suggest_xgboost(trial: optuna.Trial) -> dict:
    return {
        "model": {
            "n_estimators":     trial.suggest_int("n_estimators", 100, 1000, step=100),
            "max_depth":        trial.suggest_int("max_depth", 3, 10),
            "learning_rate":    trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample":        trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        },
        "soap": {
            "rcut":  trial.suggest_float("soap_rcut", 4.0, 8.0),
            "nmax":  trial.suggest_int("soap_nmax",   4, 12),
            "lmax":  trial.suggest_int("soap_lmax",   4, 9),
        },
    }


_SUGGEST = {
    "schnet":   _suggest_schnet,
    "dimenet":  _suggest_dimenet,
    "cgcnn":    _suggest_cgcnn,
    "mpnn":     _suggest_mpnn,
    "rf":       _suggest_rf,
    "xgboost":  _suggest_xgboost,
}


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------

def _merge_cfg(base: dict, overrides: dict) -> dict:
    """Recursively merge overrides into a deep copy of base."""
    result = copy.deepcopy(base)
    for section, params in overrides.items():
        if section not in result:
            result[section] = {}
        result[section].update(params)
    return result


def _apply_best_params(base_cfg: dict, model_name: str, best_params: dict) -> dict:
    """Reconstruct a full config by applying best_params onto base_cfg.

    Re-uses the suggest function with a dummy trial so the flat Optuna
    param dict is correctly re-nested into model/training/soap sections.
    """
    class _Dummy:
        def __init__(self, p): self._p = p
        def suggest_categorical(self, n, *a, **kw): return self._p.get(n)
        def suggest_int(self, n, *a, **kw):         return self._p.get(n)
        def suggest_float(self, n, *a, **kw):       return self._p.get(n)

    overrides = _SUGGEST[model_name](_Dummy(best_params))
    return _merge_cfg(base_cfg, overrides)


# ---------------------------------------------------------------------------
# Single-fold GNN trainer (inline, supports pruning)
# ---------------------------------------------------------------------------

def _train_fold(model_fn, train_data, val_data, train_cfg: dict, device: str):
    """Train one CV fold; return (y_true [N,T], y_pred [N,T]) numpy arrays."""
    import torch
    from torch.optim import Adam
    from torch.optim.lr_scheduler import ReduceLROnPlateau
    from torch_geometric.loader import DataLoader
    from src.training.trainer import train_one_epoch, evaluate

    batch_size = train_cfg.get("batch_size", 16)
    epochs     = train_cfg.get("epochs",     150)
    patience   = train_cfg.get("patience",   30)
    lr         = train_cfg.get("lr",         1e-3)
    wd         = train_cfg.get("weight_decay", 0.0)

    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_data,   batch_size=batch_size, shuffle=False)

    model = model_fn().to(device)
    opt   = Adam(model.parameters(), lr=lr, weight_decay=wd)
    sched = ReduceLROnPlateau(opt, patience=max(1, patience // 3), factor=0.5)

    best_loss  = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0

    for _ in range(epochs):
        train_one_epoch(model, train_loader, opt, device)
        y_t, y_p = evaluate(model, val_loader, device)
        mask = ~np.isnan(y_t)
        val_loss = float(np.mean((y_t[mask] - y_p[mask]) ** 2)) if mask.any() else float("inf")
        sched.step(val_loss)
        if val_loss < best_loss:
            best_loss  = val_loss
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
        if no_improve >= patience:
            break

    model.load_state_dict(best_state)
    return evaluate(model, val_loader, device)


# ---------------------------------------------------------------------------
# Objective factories
# ---------------------------------------------------------------------------

def _make_gnn_objective(model_name, base_cfg, dataset, splits, targets, device, hpo_epochs, hpo_patience):
    from scripts.train import build_gnn_model

    n_gaussians = base_cfg.get("data", {}).get("n_gaussians", 64)
    cutoff      = base_cfg.get("data", {}).get("cutoff",      6.0)
    n_targets   = len(targets)

    def objective(trial: optuna.Trial) -> float:
        overrides = _SUGGEST[model_name](trial)
        cfg       = _merge_cfg(base_cfg, overrides)
        train_cfg = dict(cfg.get("training", {}))
        train_cfg["epochs"]   = hpo_epochs
        train_cfg["patience"] = hpo_patience

        model_fn = lambda: build_gnn_model(model_name, cfg, n_targets, n_gaussians, cutoff)

        all_true, all_pred = [], []
        for fold_i, (train_idx, val_idx) in enumerate(splits):
            y_t, y_p = _train_fold(
                model_fn,
                [dataset[i] for i in train_idx],
                [dataset[i] for i in val_idx],
                train_cfg,
                device,
            )
            all_true.append(y_t)
            all_pred.append(y_p)

            # Report running RMSE after each fold for pruning
            yt_so_far = np.concatenate(all_true)
            yp_so_far = np.concatenate(all_pred)
            mask = ~np.isnan(yt_so_far)
            running_rmse = float(np.sqrt(np.mean((yt_so_far[mask] - yp_so_far[mask]) ** 2)))
            trial.report(running_rmse, step=fold_i)
            if trial.should_prune():
                raise optuna.TrialPruned()

        metrics = compute_metrics(
            np.concatenate(all_true), np.concatenate(all_pred), target_names=targets
        )
        return float(np.mean([m["RMSE"] for m in metrics.values()]))

    return objective


def _make_baseline_objective(model_name, base_cfg, xyz_dir, csv_path, splits, targets):
    from src.data.dataset import load_soap_arrays
    from src.models.baseline import BaselineModel

    _soap_cache: dict = {}

    def objective(trial: optuna.Trial) -> float:
        overrides = _SUGGEST[model_name](trial)
        cfg       = _merge_cfg(base_cfg, overrides)

        soap_cfg = cfg.get("soap", {})
        rcut  = soap_cfg.get("rcut",  6.0)
        nmax  = soap_cfg.get("nmax",  8)
        lmax  = soap_cfg.get("lmax",  6)
        sigma = soap_cfg.get("sigma", 0.5)

        key = (round(rcut, 3), nmax, lmax)
        if key not in _soap_cache:
            _soap_cache[key] = load_soap_arrays(
                xyz_dir, csv_path, targets,
                rcut=rcut, nmax=nmax, lmax=lmax, sigma=sigma,
            )
        X, y, _ = _soap_cache[key]

        m_cfg = cfg.get("model", {})
        all_true, all_pred = [], []
        for train_idx, val_idx in splits:
            model = BaselineModel(model_name, **m_cfg)
            model.fit(X[train_idx], y[train_idx])
            all_true.append(y[val_idx])
            all_pred.append(model.predict(X[val_idx]))

        metrics = compute_metrics(
            np.concatenate(all_true), np.concatenate(all_pred), target_names=targets
        )
        return float(np.mean([m["RMSE"] for m in metrics.values()]))

    return objective


# ---------------------------------------------------------------------------
# Result plots
# ---------------------------------------------------------------------------

def _plot_importance(importances: dict, save_path: Path, model_name: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names  = list(importances.keys())
    values = [importances[n] for n in names]
    # Sort by importance descending
    order  = np.argsort(values)[::-1]
    names  = [names[i] for i in order]
    values = [values[i] for i in order]

    fig, ax = plt.subplots(figsize=(8, max(3, len(names) * 0.45)))
    ax.barh(range(len(names))[::-1], values, align="center", color="steelblue")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names[::-1])
    ax.set_xlabel("Importance")
    ax.set_title(f"Hyperparameter importance — {model_name}")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_history(study: optuna.Study, save_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    trials   = [t for t in study.trials if t.value is not None]
    numbers  = [t.number for t in trials]
    values   = [t.value  for t in trials]
    best     = np.minimum.accumulate(values)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.scatter(numbers, values, alpha=0.4, s=20, label="Trial RMSE")
    ax.plot(numbers, best, "r-", lw=2, label="Best so far")
    ax.set_xlabel("Trial")
    ax.set_ylabel("Mean RMSE")
    ax.set_title("Optimisation history")
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Hyperparameter optimisation with Optuna",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--model",      required=True,
                        choices=list(_SUGGEST.keys()))
    parser.add_argument("--target",     nargs="+", required=True)
    parser.add_argument("--config",     default=None,
                        help="Base YAML config (default: configs/<model>.yaml)")
    parser.add_argument("--xyz-dir",    default="data/xyz")
    parser.add_argument("--properties", default="data/properties.csv")
    parser.add_argument("--n-trials",   type=int, default=50)
    parser.add_argument("--cv-folds",   type=int, default=3,
                        help="Folds during HPO (fewer than final eval for speed)")
    parser.add_argument("--hpo-epochs", type=int, default=150,
                        help="Max epochs per fold during HPO")
    parser.add_argument("--hpo-patience", type=int, default=30)
    parser.add_argument("--timeout",    type=int, default=None,
                        help="Stop after this many seconds")
    parser.add_argument("--storage",    default=None,
                        help="Optuna storage URL, e.g. sqlite:///results/schnet/hpo/study.db")
    parser.add_argument("--device",     default="auto")
    parser.add_argument("--seed",       type=int, default=42)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    # ---- load base config ----
    cfg_path = args.config or f"configs/{args.model}.yaml"
    cfg: dict = {}
    if Path(cfg_path).exists():
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f) or {}
    else:
        print(f"[warn] config not found: {cfg_path} — using defaults")

    # ---- device ----
    is_gnn = args.model not in ("rf", "xgboost")
    device = "cpu"
    if is_gnn:
        import torch
        torch.manual_seed(args.seed)
        if args.device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            device = args.device

    np.random.seed(args.seed)

    # ---- output dir ----
    out_dir = Path(args.output_dir or f"results/{args.model}/hpo")
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- CV splits (shared across all trials) ----
    import pandas as pd
    n = len(pd.read_csv(args.properties))
    splits = get_splits(n, mode="kfold", k=args.cv_folds, seed=args.seed)

    # ---- Optuna study ----
    study_name = f"{args.model}_{'_'.join(args.target)}"
    study = optuna.create_study(
        study_name=study_name,
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=args.seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1),
        storage=args.storage,
        load_if_exists=True,
    )

    # ---- build objective ----
    if is_gnn:
        from src.data.dataset import CatalystDataset
        data_cfg = cfg.get("data", {})
        dataset  = CatalystDataset(
            xyz_dir=args.xyz_dir,
            csv_path=args.properties,
            targets=args.target,
            cutoff=data_cfg.get("cutoff", 6.0),
            n_gaussians=data_cfg.get("n_gaussians", 64),
        )
        objective = _make_gnn_objective(
            args.model, cfg, dataset, splits, args.target,
            device, args.hpo_epochs, args.hpo_patience,
        )
    else:
        objective = _make_baseline_objective(
            args.model, cfg, args.xyz_dir, args.properties, splits, args.target,
        )

    # ---- optimise ----
    print(f"\n{'='*60}")
    print(f"Model    : {args.model}")
    print(f"Targets  : {args.target}")
    print(f"Trials   : {args.n_trials}  |  CV folds: {args.cv_folds}")
    if is_gnn:
        print(f"Epochs   : {args.hpo_epochs}  |  Patience: {args.hpo_patience}  |  Device: {device}")
    print(f"Study    : {study_name}")
    print(f"Storage  : {args.storage or 'in-memory'}")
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
    pruned    = [t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]
    best      = study.best_trial

    print(f"\nCompleted in {elapsed:.0f}s")
    print(f"Trials: {len(completed)} completed, {len(pruned)} pruned")
    print(f"\nBest trial #{best.number}:  mean RMSE = {best.value:.4f}")
    print("Best hyperparameters:")
    for k, v in best.params.items():
        print(f"  {k:25s} = {v}")

    # ---- save JSON ----
    result = {
        "model":        args.model,
        "targets":      args.target,
        "best_rmse":    best.value,
        "best_params":  best.params,
        "n_completed":  len(completed),
        "n_pruned":     len(pruned),
        "elapsed_s":    elapsed,
    }
    json_path = out_dir / "best_params.json"
    with open(json_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nBest params  → {json_path}")

    # ---- write best YAML config ----
    best_cfg  = _apply_best_params(cfg, args.model, best.params)
    yaml_path = Path(f"configs/{args.model}_best.yaml")
    with open(yaml_path, "w") as f:
        yaml.dump(best_cfg, f, default_flow_style=False, sort_keys=False)
    print(f"Best config  → {yaml_path}")

    # ---- plots ----
    try:
        imp = optuna.importance.get_param_importances(study)
        _plot_importance(imp, out_dir / "param_importance.png", args.model)
        print(f"Importance   → {out_dir}/param_importance.png")
    except Exception as e:
        print(f"[warn] importance plot skipped: {e}")

    try:
        _plot_history(study, out_dir / "optimization_history.png")
        print(f"History      → {out_dir}/optimization_history.png")
    except Exception as e:
        print(f"[warn] history plot skipped: {e}")

    print(f"\nTo train with best params:")
    print(f"  python scripts/train.py --model {args.model} "
          f"--target {' '.join(args.target)} --config {yaml_path}\n")


if __name__ == "__main__":
    main()
