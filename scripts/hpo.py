"""
Bayesian hyperparameter optimisation for all models using Optuna.

Optimises mean RMSE across targets using k-fold CV with early stopping.
GNN trials support fold-level pruning (MedianPruner) so bad configs are
cut early without finishing all folds.

Models:
    GNNs        schnet | dimenet | cgcnn | mpnn | spherenet | comenet
    descriptor  rf | xgboost | gpr | tabpfn   (→ scripts/run.py)

Usage:
    # The config is the source of truth: model.name and data.targets are read
    # from it, exactly as scripts/run.py does.
    python scripts/hpo.py --config configs/gpr.yaml --n-trials 50
    python scripts/hpo.py --config configs/schnet.yaml --n-trials 50

    # --model alone picks the default config configs/<model>.yaml …
    python scripts/hpo.py --model schnet --n-trials 50

    # … and --model / --target override the config when you want to deviate
    # from it without editing it.
    python scripts/hpo.py --config configs/rf.yaml --target Mw Mn --cv-folds 5

    # Small data (N ≤ 200): tune GPR / TabPFN on the descriptor path. The study
    # tunes the SOAP descriptor jointly with the model, and honours the config's
    # scaling.targets (log-standard included — unlike the GNN path).
    python scripts/hpo.py --config configs/gpr.yaml    --n-trials 50
    python scripts/hpo.py --config configs/tabpfn.yaml --n-trials 30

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

# Do NOT set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True here: under WSL it
# turns an out-of-memory into "CUDA driver error: device not ready" / an allocator
# INTERNAL ASSERT, which _is_cuda_oom() cannot recognise, so the trial crashes the
# study instead of being pruned.

import argparse
import copy
import gc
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
    # Sized for an 8 GB GPU: memory scales with batch_size × triplets × int_emb_size
    # per block, and catalyst graphs carry ~40k triplets each at a 5 Å cutoff.
    return {
        "model": {
            "hidden_channels":  trial.suggest_categorical("hidden_channels",  [64, 128]),
            "num_blocks":       trial.suggest_int("num_blocks", 2, 4),
            "int_emb_size":     trial.suggest_categorical("int_emb_size",     [32, 64]),
            "basis_emb_size":   trial.suggest_categorical("basis_emb_size",   [4, 8, 16]),
            "out_emb_channels": trial.suggest_categorical("out_emb_channels", [128, 256]),
            "num_spherical":    trial.suggest_int("num_spherical", 5, 10),
            "num_radial":       trial.suggest_int("num_radial",    4, 8),
        },
        "training": {
            "lr":           trial.suggest_float("lr",           1e-4, 5e-3, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
            "batch_size":   trial.suggest_categorical("batch_size", [2, 4, 8]),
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


def _suggest_spherenet(trial: optuna.Trial) -> dict:
    return {
        "model": {
            "hidden_channels":  trial.suggest_categorical("hidden_channels",  [64, 128, 256]),
            "num_blocks":       trial.suggest_int("num_blocks", 2, 6),
            "int_emb_size":     trial.suggest_categorical("int_emb_size",     [32, 64, 128]),
            "basis_emb_size":   trial.suggest_categorical("basis_emb_size",   [4, 8, 16]),
            "out_emb_channels": trial.suggest_categorical("out_emb_channels", [128, 256, 512]),
            "num_spherical":    trial.suggest_int("num_spherical", 5, 10),
            "num_radial":       trial.suggest_int("num_radial",    4, 8),
            "num_torsional":    trial.suggest_categorical("num_torsional", [2, 4, 6]),
        },
        "training": {
            "lr":           trial.suggest_float("lr",           1e-4, 5e-3, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
            "batch_size":   trial.suggest_categorical("batch_size", [4, 8, 16]),
        },
    }


def _suggest_comenet(trial: optuna.Trial) -> dict:
    return {
        "model": {
            "hidden_channels":  trial.suggest_categorical("hidden_channels",  [64, 128, 256]),
            "num_blocks":       trial.suggest_int("num_blocks", 2, 6),
            "int_emb_size":     trial.suggest_categorical("int_emb_size",     [32, 64, 128]),
            "basis_emb_size":   trial.suggest_categorical("basis_emb_size",   [4, 8, 16]),
            "out_emb_channels": trial.suggest_categorical("out_emb_channels", [128, 256, 512]),
            "num_spherical":    trial.suggest_int("num_spherical", 5, 10),
            "num_radial":       trial.suggest_int("num_radial",    4, 8),
            "num_torsional":    trial.suggest_categorical("num_torsional", [2, 4, 6]),
        },
        "training": {
            "lr":           trial.suggest_float("lr",           1e-4, 5e-3, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
            "batch_size":   trial.suggest_categorical("batch_size", [4, 8, 16]),
        },
    }


# --- descriptor-model search spaces -----------------------------------------
# These take an extra `descriptor` argument: the SOAP block is only worth
# searching when the descriptor IS SOAP. Under `descriptor: pretrained` (frozen
# MACE) or `descriptor: tabular` (CSV columns only) there are no SOAP knobs, and
# suggesting them would burn TPE's budget on parameters that change nothing.

def _suggest_soap(trial: optuna.Trial) -> dict:
    return {
        "rcut":  trial.suggest_float("soap_rcut", 4.0, 8.0),
        "nmax":  trial.suggest_int("soap_nmax",   4, 12),
        "lmax":  trial.suggest_int("soap_lmax",   4, 9),
    }


def _suggest_rf(trial: optuna.Trial, descriptor: str = "soap") -> dict:
    space = {
        "model": {
            "n_estimators":     trial.suggest_int("n_estimators", 100, 1000, step=100),
            "max_depth":        trial.suggest_categorical("max_depth", [None, 5, 10, 20, 30]),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
        },
    }
    if descriptor == "soap":
        space["soap"] = _suggest_soap(trial)
    return space


def _suggest_xgboost(trial: optuna.Trial, descriptor: str = "soap") -> dict:
    space = {
        "model": {
            "n_estimators":     trial.suggest_int("n_estimators", 100, 1000, step=100),
            "max_depth":        trial.suggest_int("max_depth", 3, 10),
            "learning_rate":    trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample":        trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        },
    }
    if descriptor == "soap":
        space["soap"] = _suggest_soap(trial)
    return space


def _suggest_gpr(trial: optuna.Trial, descriptor: str = "soap") -> dict:
    """Matern-kernel GPR. The kernel's length_scale and constant are fitted by
    sklearn's own marginal-likelihood optimiser, so they are NOT searched here —
    only what that optimiser cannot choose for itself: the Matern smoothness nu
    (a discrete kernel choice), the noise initialisation + restart budget it
    starts from, and the PCA width of the input space it sees."""
    space = {
        "model": {
            "nu":             trial.suggest_categorical("nu", [0.5, 1.5, 2.5]),
            "noise_level":    trial.suggest_float("noise_level", 1e-6, 1e0, log=True),
            "n_restarts":     trial.suggest_int("n_restarts", 0, 6),
            "pca_components": trial.suggest_categorical("pca_components", [None, 8, 16, 32, 64]),
        },
    }
    if descriptor == "soap":
        space["soap"] = _suggest_soap(trial)
    return space


def _suggest_tabpfn(trial: optuna.Trial, descriptor: str = "soap") -> dict:
    """TabPFN is a pretrained in-context model: it has no weights to tune, so its
    real search space is the REPRESENTATION we hand it plus the inference-time
    ensemble.

    On a structural descriptor, pca_components is deliberately never None: TabPFN
    was pretrained on tables of at most ~500 features and rejects wider input unless
    ignore_pretraining_limits is set, and raw SOAP is several thousand dims — so PCA
    stays on to keep us inside the regime the model is actually good at. A `tabular`
    descriptor is already narrow and its columns are individually meaningful, so
    there None is allowed (and is usually the right answer)."""
    pca_choices = [None, 8, 16, 32] if descriptor == "tabular" else [8, 16, 32, 64]
    space = {
        "model": {
            "n_estimators":        trial.suggest_int("n_estimators", 1, 8),
            "softmax_temperature": trial.suggest_float("softmax_temperature", 0.6, 1.4),
            "pca_components":      trial.suggest_categorical("pca_components", pca_choices),
        },
    }
    if descriptor == "soap":
        space["soap"] = _suggest_soap(trial)
    return space


# Models that run on a descriptor matrix (scikit-learn style) rather than graphs.
BASELINE_MODELS = ("rf", "xgboost", "gpr", "tabpfn")

_SUGGEST = {
    "schnet":    _suggest_schnet,
    "dimenet":   _suggest_dimenet,
    "cgcnn":     _suggest_cgcnn,
    "mpnn":      _suggest_mpnn,
    "spherenet": _suggest_spherenet,
    "comenet":   _suggest_comenet,
    "rf":        _suggest_rf,
    "xgboost":   _suggest_xgboost,
    "gpr":       _suggest_gpr,
    "tabpfn":    _suggest_tabpfn,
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


def _apply_best_params(base_cfg: dict, model_name: str, best_params: dict,
                       descriptor: str = "soap") -> dict:
    """Reconstruct a full config by applying best_params onto base_cfg.

    Re-uses the suggest function with a dummy trial so the flat Optuna
    param dict is correctly re-nested into model/training/soap sections.
    `descriptor` must match the one the study ran with, so the replay walks the
    same branch of the search space (see the descriptor-model suggest fns).
    """
    class _Dummy:
        def __init__(self, p): self._p = p
        def suggest_categorical(self, n, *a, **kw): return self._p.get(n)
        def suggest_int(self, n, *a, **kw):         return self._p.get(n)
        def suggest_float(self, n, *a, **kw):       return self._p.get(n)

    fn = _SUGGEST[model_name]
    if model_name in BASELINE_MODELS:
        overrides = fn(_Dummy(best_params), descriptor)
    else:
        overrides = fn(_Dummy(best_params))
    return _merge_cfg(base_cfg, overrides)


# ---------------------------------------------------------------------------
# Single-fold GNN trainer (inline, supports pruning)
# ---------------------------------------------------------------------------

def _train_fold(model_fn, train_data, val_data, train_cfg: dict, device: str,
                scale_method: str = "standard"):
    """Train one CV fold; return (y_true [N,T], y_pred [N,T]) numpy arrays in raw units."""
    import torch
    from torch.optim import Adam
    from torch.optim.lr_scheduler import ReduceLROnPlateau
    from torch_geometric.loader import DataLoader
    from src.training.trainer import (
        train_one_epoch, evaluate, _val_loss_scaled, _scaler_tensors,
    )
    from src.training.scaler import TargetScaler

    batch_size = train_cfg.get("batch_size", 16)
    epochs     = train_cfg.get("epochs",     150)
    patience   = train_cfg.get("patience",   30)
    lr         = train_cfg.get("lr",         1e-3)
    wd         = train_cfg.get("weight_decay", 0.0)

    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_data,   batch_size=batch_size, shuffle=False)

    # Fit target scaler on TRAIN targets only (no leakage); train in scaled space.
    y_train_raw = np.stack([d.y.numpy() for d in train_data])
    scaler = TargetScaler(scale_method).fit(y_train_raw)
    mean_t, scale_t = _scaler_tensors(scaler, device)

    model = model_fn().to(device)
    opt   = Adam(model.parameters(), lr=lr, weight_decay=wd)
    sched = ReduceLROnPlateau(opt, patience=max(1, patience // 3), factor=0.5)

    best_loss  = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0

    for _ in range(epochs):
        train_one_epoch(model, train_loader, opt, device, mean_t, scale_t)
        val_loss = _val_loss_scaled(model, val_loader, device, mean_t, scale_t)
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
    result = evaluate(model, val_loader, device, mean_t, scale_t)

    # Release this fold's GPU memory before the next fold / trial allocates its own.
    del model, opt, sched, best_state
    _free_cuda_memory()
    return result


def _is_cuda_oom(err: BaseException) -> bool:
    """True for a CUDA out-of-memory error, whichever exception type torch raised.

    The caching allocator raises torch.OutOfMemoryError, but an OOM inside a
    kernel launch surfaces as torch.AcceleratorError ("CUDA error: out of memory").
    """
    import torch
    if isinstance(err, torch.OutOfMemoryError):
        return True
    accel_err = getattr(torch, "AcceleratorError", None)
    if accel_err is not None and isinstance(err, accel_err):
        return "out of memory" in str(err)
    return isinstance(err, RuntimeError) and "CUDA out of memory" in str(err)


def _free_cuda_memory():
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Objective factories
# ---------------------------------------------------------------------------

def _make_gnn_objective(model_name, base_cfg, dataset, splits, targets, device, hpo_epochs, hpo_patience):
    from scripts.train import build_gnn_model

    n_gaussians = base_cfg.get("data", {}).get("n_gaussians", 64)
    cutoff      = base_cfg.get("data", {}).get("cutoff",      6.0)
    n_global    = len(base_cfg.get("data", {}).get("features", []) or [])
    n_targets   = len(targets)
    scale_method = base_cfg.get("scaling", {}).get("targets", "standard")

    def objective(trial: optuna.Trial) -> float:
        overrides = _SUGGEST[model_name](trial)
        cfg       = _merge_cfg(base_cfg, overrides)
        train_cfg = dict(cfg.get("training", {}))
        train_cfg["epochs"]   = hpo_epochs
        train_cfg["patience"] = hpo_patience

        model_fn = lambda: build_gnn_model(model_name, cfg, n_targets, n_gaussians, cutoff,
                                           n_global_feat=n_global)

        all_true, all_pred = [], []
        for fold_i, (train_idx, val_idx) in enumerate(splits):
            # Global features are z-scored with TRAIN-fold statistics only.
            if hasattr(dataset, "fit_global_scaler"):
                dataset.set_global_scaler(dataset.fit_global_scaler(train_idx))
            oom_msg = None
            try:
                y_t, y_p = _train_fold(
                    model_fn,
                    [dataset[i] for i in train_idx],
                    [dataset[i] for i in val_idx],
                    train_cfg,
                    device,
                    scale_method,
                )
            except Exception as err:
                if not _is_cuda_oom(err):
                    raise
                oom_msg = str(err).splitlines()[0]
            if oom_msg is not None:
                # Freed only here, outside the except block: until then the
                # exception's traceback keeps the failed fold's tensors alive.
                _free_cuda_memory()
                trial.set_user_attr("cuda_oom", True)
                print(f"\n[trial {trial.number}] CUDA out of memory on fold {fold_i} "
                      f"(batch_size={train_cfg.get('batch_size')}, "
                      f"params={trial.params}) — pruned, continuing.")
                raise optuna.TrialPruned(f"CUDA OOM: {oom_msg}")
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


def _make_baseline_objective(model_name, base_cfg, xyz_dir, csv_path, splits, targets,
                             device: str = "cpu"):
    """Objective for the descriptor models (rf / xgboost / gpr / tabpfn).

    Mirrors run_baseline() in scripts/run.py fold-for-fold, so the config this
    study writes out behaves the same way when it is handed to run.py:
      * the descriptor is whatever `data.descriptor` says (soap | pretrained | tabular);
      * a TargetScaler is fitted on the TRAIN fold only and the model is trained in
        scaled space, with predictions inverted back before scoring — without this,
        `scaling.targets: log-standard` in the config would be silently ignored here
        and the study would optimise a completely different problem to the one run.py
        finally trains.
    """
    from src.data.dataset import (
        load_soap_arrays, load_pretrained_arrays, load_tabular_arrays,
    )
    from src.models.baseline import BaselineModel
    from src.training.scaler import TargetScaler

    data_cfg     = base_cfg.get("data", {})
    feature_cols = data_cfg.get("features", []) or []
    seed         = base_cfg.get("split", {}).get("seed", 42)
    descriptor   = data_cfg.get("descriptor", "soap")
    scale_meth   = base_cfg.get("scaling", {}).get("targets", "standard")
    pre_cfg      = base_cfg.get("pretrained", {})

    # Descriptors are expensive; memoise them. For pretrained/tabular nothing in
    # the search space changes the matrix, so it is computed exactly once.
    _cache: dict = {}

    def _descriptors(cfg: dict):
        if descriptor == "tabular":
            if "tabular" not in _cache:
                X, y, _ids, _names = load_tabular_arrays(
                    csv_path=csv_path, targets=targets, feature_cols=feature_cols,
                )
                _cache["tabular"] = (X, y)
            return _cache["tabular"]

        if descriptor == "pretrained":
            if "pretrained" not in _cache:
                X, y, _ids = load_pretrained_arrays(
                    xyz_dir, csv_path, targets,
                    model=pre_cfg.get("model", "mace_off"),
                    pool=pre_cfg.get("pool", "mean+metal"),
                    device=pre_cfg.get("device", "cpu"),
                    feature_cols=feature_cols,
                )
                _cache["pretrained"] = (X, y)
            return _cache["pretrained"]

        soap_cfg = cfg.get("soap", {})
        rcut   = soap_cfg.get("rcut",  6.0)
        nmax   = soap_cfg.get("nmax",  8)
        lmax   = soap_cfg.get("lmax",  6)
        sigma  = soap_cfg.get("sigma", 0.5)
        center = soap_cfg.get("center", "all")
        key = ("soap", round(rcut, 3), nmax, lmax, round(sigma, 3), center)
        if key not in _cache:
            X, y, _ids = load_soap_arrays(
                xyz_dir, csv_path, targets,
                rcut=rcut, nmax=nmax, lmax=lmax, sigma=sigma,
                n_jobs=soap_cfg.get("n_jobs", -1), center=center,
                feature_cols=feature_cols,
            )
            _cache[key] = (X, y)
        return _cache[key]

    def objective(trial: optuna.Trial) -> float:
        overrides = _SUGGEST[model_name](trial, descriptor)
        cfg       = _merge_cfg(base_cfg, overrides)

        X, y = _descriptors(cfg)

        # 'name' is the config's model selector, not an estimator hyperparameter.
        # pca_components is a BaselineModel argument, not an estimator kwarg, but
        # BaselineModel.__init__ takes it by name so **m_cfg binds it correctly.
        m_cfg = {k: v for k, v in cfg.get("model", {}).items() if k != "name"}
        m_cfg.setdefault("seed", seed)
        if model_name == "tabpfn":
            m_cfg["device"] = device

        all_true, all_pred = [], []
        for fold_i, (train_idx, val_idx) in enumerate(splits):
            # Fit the target scaler on the TRAIN fold only (no leakage), train in
            # scaled space, then invert so the reported RMSE is in original units
            # and therefore comparable across trials and against run.py.
            scaler = TargetScaler(scale_meth).fit(y[train_idx])

            model = BaselineModel(model_name, **m_cfg)
            model.fit(X[train_idx], scaler.transform(y[train_idx]))

            all_true.append(y[val_idx])
            all_pred.append(scaler.inverse_transform(model.predict(X[val_idx])))

            # Report running RMSE after each fold so hopeless trials get pruned.
            yt = np.concatenate(all_true)
            yp = np.concatenate(all_pred)
            mask = ~np.isnan(yt)
            trial.report(float(np.sqrt(np.mean((yt[mask] - yp[mask]) ** 2))), step=fold_i)
            if trial.should_prune():
                raise optuna.TrialPruned()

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
    # --model and --target both default to the config (model.name / data.targets).
    # Pass them only to override the config, or to pick the default config by name
    # (--model schnet with no --config still means configs/schnet.yaml).
    parser.add_argument("--model",      default=None,
                        choices=list(_SUGGEST.keys()),
                        help="Override model.name from the config")
    parser.add_argument("--target",     nargs="+", default=None,
                        help="Override data.targets from the config")
    parser.add_argument("--config",     default=None,
                        help="Base YAML config (default: configs/<model>.yaml)")
    parser.add_argument("--xyz-dir",    default=None,
                        help="Override data.xyz_dir from the config")
    parser.add_argument("--properties", default=None,
                        help="Override data.properties_csv from the config")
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
    # Without --config we still need a name to locate configs/<model>.yaml, so one
    # of the two must be given; everything else is read out of the YAML.
    if not args.config and not args.model:
        parser.error("give --config (model.name and data.targets are read from it) "
                     "or --model (to use configs/<model>.yaml)")

    cfg_path = args.config or f"configs/{args.model}.yaml"
    cfg: dict = {}
    if Path(cfg_path).exists():
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f) or {}
    else:
        print(f"[warn] config not found: {cfg_path} — using defaults")

    # ---- resolve model + targets: CLI wins, else the config ----
    model_name = args.model or cfg.get("model", {}).get("name")
    if not model_name:
        parser.error(f"{cfg_path} has no model.name — set it, or pass --model")
    if model_name not in _SUGGEST:
        parser.error(f"no HPO search space for model {model_name!r}; "
                     f"choose from {', '.join(_SUGGEST)}")

    targets = args.target or cfg.get("data", {}).get("targets")
    if not targets:
        parser.error(f"{cfg_path} has no data.targets — set them, or pass --target")

    # ---- device ----
    # TabPFN is a torch transformer, so it wants a GPU too even though it is not a
    # GNN. rf / xgboost / gpr are scikit-learn and stay on the CPU.
    is_gnn = model_name not in BASELINE_MODELS
    needs_torch = is_gnn or model_name == "tabpfn"
    device = "cpu"
    if needs_torch:
        import torch
        torch.manual_seed(args.seed)
        if args.device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            device = args.device

    np.random.seed(args.seed)

    # ---- output dir ----
    out_dir = Path(args.output_dir or f"results/{model_name}/hpo")
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- data paths (CLI overrides the config) ----
    data_cfg = cfg.get("data", {})
    xyz_dir  = args.xyz_dir    or data_cfg.get("xyz_dir",        "data/xyz")
    csv_path = args.properties or data_cfg.get("properties_csv", "data/properties.csv")

    # ---- CV splits (shared across all trials) ----
    # Size them by the rows that will actually be LOADED. For structure-based
    # descriptors that is the CSV ∩ xyz intersection, not the CSV row count: any
    # CSV entry without a matching .xyz is dropped downstream, so CSV-sized indices
    # would run off the end of the descriptor matrix / dataset. `descriptor: tabular`
    # never opens the xyz directory (it may not even exist), so every CSV row is kept.
    import pandas as pd
    from src.data.dataset import _intersect_ids, _report_intersection

    descriptor = cfg.get("data", {}).get("descriptor", "soap")
    is_tabular = (not is_gnn) and descriptor == "tabular"

    if is_tabular:
        n = len(pd.read_csv(csv_path))
        data_desc = f"{csv_path}  (tabular, no structures)  →  N={n}"
    else:
        csv_ids = pd.read_csv(csv_path)["catalyst_id"].astype(str).tolist()
        common, csv_only, xyz_only = _intersect_ids(Path(xyz_dir), csv_ids)
        _report_intersection(common, csv_only, xyz_only)
        n = len(common)
        data_desc = f"{csv_path}  ∩  {xyz_dir}  →  N={n}"
    splits = get_splits(n, mode="kfold", k=args.cv_folds, seed=args.seed)

    # ---- Optuna study ----
    study_name = f"{model_name}_{'_'.join(targets)}"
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
        dataset  = CatalystDataset(
            xyz_dir=xyz_dir,
            csv_path=csv_path,
            targets=targets,
            cutoff=data_cfg.get("cutoff", 6.0),
            n_gaussians=data_cfg.get("n_gaussians", 64),
            feature_cols=data_cfg.get("features", []) or [],
            with_quads=(model_name == "spherenet"),   # torsion quads: SphereNet only
        )
        if len(dataset) != n:
            raise RuntimeError(
                f"Split size ({n}) does not match dataset size ({len(dataset)}). "
                "The CSV ∩ xyz intersection changed under us — check for duplicate "
                "catalyst_id rows in the CSV."
            )
        objective = _make_gnn_objective(
            model_name, cfg, dataset, splits, targets,
            device, args.hpo_epochs, args.hpo_patience,
        )
    else:
        objective = _make_baseline_objective(
            model_name, cfg, xyz_dir, csv_path, splits, targets, device,
        )

    # ---- optimise ----
    scale_meth = cfg.get("scaling", {}).get("targets", "standard")
    print(f"\n{'='*60}")
    print(f"Model    : {model_name}")
    print(f"Targets  : {targets}")
    print(f"Config   : {cfg_path}")
    print(f"Data     : {data_desc}")
    print(f"Trials   : {args.n_trials}  |  CV folds: {args.cv_folds}")
    if is_gnn:
        print(f"Epochs   : {args.hpo_epochs}  |  Patience: {args.hpo_patience}  |  Device: {device}")
    else:
        print(f"Descriptor: {descriptor}  |  Target scaling: {scale_meth}"
              + (f"  |  Device: {device}" if model_name == "tabpfn" else ""))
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
    n_oom     = sum(1 for t in pruned if t.user_attrs.get("cuda_oom"))
    if not completed:
        raise SystemExit(
            f"No trial completed ({len(pruned)} pruned, {n_oom} of them CUDA OOM). "
            "Shrink the search space / data.cutoff, or rerun with --device cpu."
        )
    best      = study.best_trial

    print(f"\nCompleted in {elapsed:.0f}s")
    print(f"Trials: {len(completed)} completed, {len(pruned)} pruned"
          + (f" ({n_oom} by CUDA out-of-memory)" if n_oom else ""))
    print(f"\nBest trial #{best.number}:  mean RMSE = {best.value:.4f}")
    print("Best hyperparameters:")
    for k, v in best.params.items():
        print(f"  {k:25s} = {v}")

    # ---- save JSON ----
    result = {
        "model":        model_name,
        "targets":      targets,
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
    # Bake the resolved model/targets in, so a config produced by a CLI override
    # (--model / --target) is self-contained and reproduces this study when it is
    # replayed through run.py / train.py.
    best_cfg = _apply_best_params(cfg, model_name, best.params, descriptor)
    best_cfg.setdefault("model", {})["name"]  = model_name
    best_cfg.setdefault("data",  {})["targets"] = list(targets)
    # Write next to the source config so the output location does not depend on
    # the working directory; fall back to ./configs/ when the config was missing.
    cfg_dir = Path(cfg_path).parent if Path(cfg_path).exists() else Path("configs")
    cfg_dir.mkdir(parents=True, exist_ok=True)
    yaml_path = cfg_dir / f"{model_name}_best.yaml"
    with open(yaml_path, "w") as f:
        yaml.dump(best_cfg, f, default_flow_style=False, sort_keys=False)
    print(f"Best config  → {yaml_path}")

    # ---- plots ----
    try:
        imp = optuna.importance.get_param_importances(study)
        _plot_importance(imp, out_dir / "param_importance.png", model_name)
        print(f"Importance   → {out_dir}/param_importance.png")
    except Exception as e:
        print(f"[warn] importance plot skipped: {e}")

    try:
        _plot_history(study, out_dir / "optimization_history.png")
        print(f"History      → {out_dir}/optimization_history.png")
    except Exception as e:
        print(f"[warn] history plot skipped: {e}")

    # gpr / tabpfn only exist on the run.py path — train.py cannot build them.
    print(f"\nTo train with best params:")
    if model_name in ("gpr", "tabpfn"):
        print(f"  python scripts/run.py {yaml_path}\n")
    else:
        print(f"  python scripts/train.py --model {model_name} "
              f"--target {' '.join(targets)} --config {yaml_path}\n")


if __name__ == "__main__":
    main()
