"""
End-to-end GNN + TabPFN training via meta-learning (N > 200, holdout split).

Architecture
------------
    GNN encoder (trainable θ)  ──→  embedding [N, H]
    TabPFN (frozen transformer) ──→  in-context regression
    MSE loss on query set       ──→  SPSA gradient  ──→  update θ

Meta-learning loop (per epoch)
-------------------------------
    1. Randomly split train_idx → ctx (1-q) / query (q), default q=0.30
    2. ctx_emb   = model.encode(ctx)    [detached — no gradient through ctx]
    3. query_emb = model.encode(query)  [gradient kept]
    4. Per target: TabPFN.fit(ctx_emb, y_ctx) → predict(query_emb) → MSE
    5. loss.backward() via SPSA wrapper (2*K predict calls / target / step)
    6. optimizer.step() — updates GNN weights only (TabPFN weights never change)

SPSA gradient estimator
-----------------------
    For grad_output g = ∂MSE/∂y_pred and K random matrices U_k ~ N(0, I):

        ∂L/∂X_query ≈ (1/K) Σ_k  coeff_k · U_k
        coeff_k = g · (predict(X_q + ε·U_k) − predict(X_q − ε·U_k)) / (2ε)

    This is an unbiased estimator requiring only 2K TabPFN predict() calls
    (no re-fitting — context is fixed during backward).

Early stopping
--------------
    After each epoch: val_loss = TabPFN(train_emb, y_train → val_emb) MSE.
    Save best checkpoint on val improvement.

Outputs (drop-in compatible with gnn_tabpfn.py)
-------------------------------------------------
    best_checkpoint.pt    ← GNN encoder weights trained with TabPFN objective
    train/val/test_idx.npy
    scaler.json
    loss_curves.json / .png
    metrics.json
    parity_<target>.png
    y_true.npy  y_pred.npy

Usage
-----
    python scripts/train_gnn_tabpfn.py \\
        --model schnet --target Mw xH --config configs/schnet.yaml

    # larger SPSA budget → less gradient noise, more TabPFN calls per step
    python scripts/train_gnn_tabpfn.py \\
        --model schnet --target Mw --config configs/schnet.yaml \\
        --n-spsa 16 --spsa-eps 0.05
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
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch_geometric.data import Batch
from torch_geometric.loader import DataLoader
from tqdm import tqdm

from src.data.dataset import CatalystDataset
from src.training.scaler import TargetScaler
from src.training.trainer import _scaler_tensors
from src.utils.metrics import compute_metrics, parity_plot_splits, plot_loss_curves


# ---------------------------------------------------------------------------
# SPSA-differentiable TabPFN wrapper
# ---------------------------------------------------------------------------

class _TabPFNSPSA(torch.autograd.Function):
    """
    Single-target TabPFN fit+predict with SPSA gradient estimation.

    forward  : fit tabpfn on context; predict query  (standard, no grad)
    backward : estimate ∂(g·y_pred)/∂X_query with 2K random probes

    The estimator is unbiased when U_k ~ N(0, I):
        ∂L/∂X_q ≈ (1/K) Σ_k [(g·(p+ − p−)/(2ε)] · U_k
    where L = g · y_pred(X_q) and g = grad_output from upstream MSE.
    """

    @staticmethod
    def forward(ctx, X_query, X_ctx_np, y_ctx_np, tabpfn, n_spsa, eps,
                X_query_extra_np, X_ctx_extra_np):
        """
        Parameters (non-tensor args passed as plain Python objects)
        -----------------------------------------------------------
        X_query         : [N_q, H]   float tensor  — GNN query embeddings (requires_grad)
        X_ctx_np        : [N_c, H]   float32 numpy — GNN context embeddings (detached)
        y_ctx_np        : [N_c]      float32 numpy — context targets (scaled)
        tabpfn          : TabPFNRegressor           — will be fit here, reused in backward
        n_spsa          : int                       — number of SPSA random directions K
        eps             : float                     — SPSA perturbation magnitude ε
        X_query_extra_np: [N_q, k] float32 or None — z-scored extra tabular features for query
        X_ctx_extra_np  : [N_c, k] float32 or None — z-scored extra tabular features for ctx

        Returns
        -------
        y_pred : [N_q] float tensor — predicted targets (same scale as y_ctx_np)
        """
        X_q_np = X_query.detach().cpu().float().numpy()   # [N_q, H]

        if X_ctx_extra_np is not None:
            X_c_full = np.concatenate([X_ctx_np,  X_ctx_extra_np],  axis=1)
            X_q_full = np.concatenate([X_q_np,    X_query_extra_np], axis=1)
        else:
            X_c_full, X_q_full = X_ctx_np, X_q_np

        tabpfn.fit(X_c_full, y_ctx_np)
        y_pred_np = tabpfn.predict(X_q_full).astype(np.float32)   # [N_q]

        # Save tensors for backward; store non-tensor state in ctx attributes
        ctx.save_for_backward(X_query)
        ctx.tabpfn          = tabpfn      # already fitted; predict() reused in backward
        ctx.X_q_np          = X_q_np
        ctx.X_query_extra_np = X_query_extra_np
        ctx.n_spsa          = n_spsa
        ctx.eps             = eps

        return torch.tensor(y_pred_np, dtype=X_query.dtype, device=X_query.device)

    @staticmethod
    def backward(ctx, grad_output):
        """
        SPSA estimate of ∂(grad_output · y_pred) / ∂X_query.

        Perturbations are applied only to the GNN embedding dimensions (first H
        columns); extra tabular features are held fixed, so no gradient flows to them.
        """
        (X_query,) = ctx.saved_tensors
        tabpfn       = ctx.tabpfn
        X_q_np       = ctx.X_q_np
        X_q_extra_np = ctx.X_query_extra_np
        K            = ctx.n_spsa
        eps          = ctx.eps

        g = grad_output.detach().cpu().float().numpy()   # [N_q]

        grad_np = np.zeros_like(X_q_np)                 # [N_q, H] — only GNN dims
        for _ in range(K):
            U = np.random.randn(*X_q_np.shape).astype(np.float32)
            if X_q_extra_np is not None:
                X_plus  = np.concatenate([X_q_np + eps * U, X_q_extra_np], axis=1)
                X_minus = np.concatenate([X_q_np - eps * U, X_q_extra_np], axis=1)
            else:
                X_plus  = X_q_np + eps * U
                X_minus = X_q_np - eps * U
            p_plus  = tabpfn.predict(X_plus).astype(np.float32)
            p_minus = tabpfn.predict(X_minus).astype(np.float32)
            coeff    = float(np.dot(g, p_plus - p_minus)) / (2.0 * eps)
            grad_np += coeff * U
        grad_np /= K

        return (
            torch.tensor(grad_np, dtype=X_query.dtype, device=X_query.device),
            None, None, None, None, None, None, None,   # 7 non-tensor args
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_batch(dataset, idx, device):
    """Create a PyG Batch from dataset indices."""
    return Batch.from_data_list([dataset[i] for i in idx]).to(device)


def _y_np(dataset, idx) -> np.ndarray:
    """Stack .y tensors for the given indices → float32 [N, T]."""
    return np.stack([dataset[i].y.numpy() for i in idx]).astype(np.float32)


def _scale_1d(arr_np, mean, scale):
    """Standardise a 1-D float32 array; return float32."""
    if mean is None:
        return arr_np.astype(np.float32)
    return ((arr_np - float(mean)) / float(scale)).astype(np.float32)


# ---------------------------------------------------------------------------
# Meta-training step
# ---------------------------------------------------------------------------

def _meta_train_step(
    model, dataset, train_idx, y_train_np,
    tabpfns, scaler, targets,
    optimizer, n_spsa, spsa_eps, query_frac, rng, device,
    X_extra_np=None,   # [N_all, k] z-scored extra features, or None
):
    """
    One meta-gradient update.

    Splits train into ctx (context, detached) and query (gradient-tracked).
    Each target gets its own differentiable TabPFN call; gradients accumulate
    on the query embeddings and flow back to the GNN encoder.

    Returns float training loss (averaged over active targets).
    """
    model.train()
    optimizer.zero_grad()

    T    = len(targets)
    N_tr = len(train_idx)
    perm    = rng.permutation(N_tr)
    n_query = max(2, int(N_tr * query_frac))
    n_ctx   = N_tr - n_query

    if n_ctx < 2:
        return 0.0   # too few training samples for a meta-step

    q_local = perm[:n_query]    # local positions within train_idx
    c_local = perm[n_query:]

    ctx_idx   = train_idx[c_local]
    query_idx = train_idx[q_local]

    ctx_batch   = _make_batch(dataset, ctx_idx,   device)
    query_batch = _make_batch(dataset, query_idx, device)

    # Context embeddings: detached → no gradient flows through the support branch.
    with torch.no_grad():
        X_ctx = model.encode(ctx_batch).detach().cpu().float().numpy()   # [N_c, H]

    # Query embeddings: retain the computational graph for backprop.
    X_query = model.encode(query_batch)                                  # [N_q, H]

    y_ctx_np   = y_train_np[c_local]                                     # [N_c, T]
    y_query_np = y_train_np[q_local]                                     # [N_q, T]
    y_query_t  = torch.as_tensor(y_query_np, dtype=torch.float, device=device)

    # Scaled means/stds on device (for query-side loss computation)
    if scaler.mean_ is not None:
        mean_t  = torch.as_tensor(scaler.mean_,  dtype=torch.float, device=device)
        scale_t = torch.as_tensor(scaler.scale_, dtype=torch.float, device=device)
    else:
        mean_t = scale_t = None

    total_loss = torch.zeros(1, device=device)
    n_active   = 0

    for ti in range(T):
        mask_c    = ~np.isnan(y_ctx_np[:, ti])
        mask_q_np = ~np.isnan(y_query_np[:, ti])
        mask_q    = torch.as_tensor(mask_q_np, dtype=torch.bool, device=device)

        if int(mask_c.sum()) < 2 or int(mask_q.sum()) < 1:
            continue

        # Scaled context targets (numpy, for TabPFN)
        X_c_np  = X_ctx[mask_c].astype(np.float32)
        y_c_np  = _scale_1d(
            y_ctx_np[mask_c, ti],
            scaler.mean_[ti] if scaler.mean_ is not None else None,
            scaler.scale_[ti] if scaler.scale_ is not None else None,
        )

        # Extra tabular features for ctx / query subsets (None if not used)
        X_c_extra = X_extra_np[ctx_idx][mask_c]      if X_extra_np is not None else None
        X_q_extra = X_extra_np[query_idx][mask_q_np] if X_extra_np is not None else None

        # Query embeddings for this target (keeps autograd graph)
        X_q_sub = X_query[mask_q]                     # [N_q_ti, H]

        # Scaled query targets (tensor, for loss)
        y_q_raw = y_query_t[mask_q, ti]               # [N_q_ti]
        if mean_t is not None:
            y_q_sc = (y_q_raw - mean_t[ti]) / scale_t[ti]
        else:
            y_q_sc = y_q_raw

        # Differentiable TabPFN forward (fits on ctx, predicts query in scaled space)
        y_pred_sc = _TabPFNSPSA.apply(
            X_q_sub, X_c_np, y_c_np, tabpfns[ti], n_spsa, spsa_eps,
            X_q_extra, X_c_extra,
        )   # [N_q_ti] — same scale as y_c_np

        total_loss = total_loss + F.mse_loss(y_pred_sc, y_q_sc)
        n_active  += 1

    if n_active == 0:
        return 0.0

    total_loss = total_loss / n_active
    total_loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 5.0)
    optimizer.step()

    return float(total_loss.item())


# ---------------------------------------------------------------------------
# Val / test evaluation (no gradient)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _eval_tabpfn(
    model, dataset,
    ctx_idx, eval_idx,
    y_ctx_np, y_eval_np,
    tabpfns, scaler, targets, device,
    batch_size: int = 64,
    X_extra_np=None,   # [N_all, k] z-scored extra features, or None
):
    """
    Evaluate using TabPFN with the full ctx_idx as context.

    Returns
    -------
    val_loss_scaled : float           — average MSE across targets in scaled space
    y_pred_raw      : [N_eval, T]     — predictions in original (raw) units
    """
    model.eval()
    T = len(targets)

    def _embed(idx):
        loader = DataLoader(
            [dataset[i] for i in idx], batch_size=batch_size, shuffle=False
        )
        parts = [model.encode(b.to(device)).cpu().float().numpy() for b in loader]
        return np.concatenate(parts, axis=0).astype(np.float32)

    X_ctx_np  = _embed(ctx_idx)
    X_eval_np = _embed(eval_idx)

    if X_extra_np is not None:
        X_ctx_np  = np.concatenate([X_ctx_np,  X_extra_np[ctx_idx]],  axis=1)
        X_eval_np = np.concatenate([X_eval_np, X_extra_np[eval_idx]], axis=1)

    y_pred_raw = np.full(y_eval_np.shape, np.nan, dtype=np.float32)
    total_loss = 0.0
    n_active   = 0

    for ti in range(T):
        mask_c = ~np.isnan(y_ctx_np[:, ti])
        mask_e = ~np.isnan(y_eval_np[:, ti])

        if int(mask_c.sum()) < 2 or int(mask_e.sum()) < 1:
            continue

        X_c = X_ctx_np[mask_c]
        y_c = _scale_1d(
            y_ctx_np[mask_c, ti],
            scaler.mean_[ti] if scaler.mean_ is not None else None,
            scaler.scale_[ti] if scaler.scale_ is not None else None,
        )

        tabpfns[ti].fit(X_c, y_c)
        pred_sc = tabpfns[ti].predict(X_eval_np[mask_e]).astype(np.float32)

        # Unscale to original units
        if scaler.mean_ is not None:
            pred_raw = pred_sc * float(scaler.scale_[ti]) + float(scaler.mean_[ti])
        else:
            pred_raw = pred_sc
        y_pred_raw[np.where(mask_e)[0], ti] = pred_raw

        # Scaled eval loss for scheduler / early-stop
        y_e_sc = _scale_1d(
            y_eval_np[mask_e, ti],
            scaler.mean_[ti] if scaler.mean_ is not None else None,
            scaler.scale_[ti] if scaler.scale_ is not None else None,
        )
        total_loss += float(np.mean((pred_sc - y_e_sc) ** 2))
        n_active   += 1

    val_loss = total_loss / max(n_active, 1)
    return val_loss, y_pred_raw


# ---------------------------------------------------------------------------
# Main training function
# ---------------------------------------------------------------------------

def train_gnn_e2e_tabpfn(
    model_fn,
    dataset,
    val_frac: float,
    test_frac: float,
    targets: list[str],
    train_cfg: dict,
    output_dir: str,
    device: str = "cpu",
    model_name: str = "model",
    scale_method: str = "standard",
    seed: int = 42,
    meta_query_frac: float = 0.30,
    n_spsa: int = 8,
    spsa_eps: float = 0.01,
    epochs_override: int | None = None,
    n_estimators_train: int = 1,
    n_estimators_eval: int = 8,
    extra_features: list[str] | None = None,
    csv_path: str | None = None,
) -> dict:
    """
    Train a GNN end-to-end using TabPFN in-context regression as the loss.

    Parameters
    ----------
    model_fn         : callable() → nn.Module  (same factory as train_gnn_holdout)
    dataset          : CatalystDataset
    val_frac         : fraction held out for early stopping (e.g. 0.1)
    test_frac        : fraction held out for final evaluation (e.g. 0.1)
    targets          : target column names
    train_cfg        : dict from cfg["training"]
    meta_query_frac  : fraction of train used as query each meta-step (0.1 – 0.5)
    n_spsa           : SPSA random directions K (more → lower-variance gradient, 2K TabPFN calls)
    spsa_eps         : SPSA perturbation ε (should be ~1% of typical embedding magnitude)
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    epochs   = epochs_override if epochs_override is not None else train_cfg.get("epochs", 200)
    lr       = train_cfg.get("lr",           1e-3)
    patience = train_cfg.get("patience",      30)
    wd       = train_cfg.get("weight_decay",  0.0)

    # ── holdout split ────────────────────────────────────────────────────────
    N   = len(dataset)
    rng = np.random.RandomState(seed)
    idx = rng.permutation(N)

    n_test  = max(1, int(N * test_frac))
    n_val   = max(1, int(N * val_frac))
    n_train = N - n_val - n_test

    if n_train < 4:
        raise ValueError(
            f"Only {n_train} training samples with N={N}, "
            f"val_frac={val_frac}, test_frac={test_frac}.  Reduce the fractions."
        )

    test_idx  = idx[:n_test]
    val_idx   = idx[n_test : n_test + n_val]
    train_idx = idx[n_test + n_val :]

    print(f"Split   : train={n_train}  val={n_val}  test={n_test}")
    print(f"Meta    : query_frac={meta_query_frac}  "
          f"ctx={n_train - max(2, int(n_train * meta_query_frac))}  "
          f"query≈{max(2, int(n_train * meta_query_frac))}")
    print(f"SPSA    : K={n_spsa}  eps={spsa_eps}  "
          f"→ {2 * n_spsa * len(targets)} TabPFN predict calls / step")

    # ── scaler (fitted on train targets only, no leakage) ────────────────────
    y_train_np = _y_np(dataset, train_idx)   # [N_tr, T]
    y_val_np   = _y_np(dataset, val_idx)     # [N_val, T]
    y_test_np  = _y_np(dataset, test_idx)    # [N_test, T]

    scaler = TargetScaler(scale_method).fit(y_train_np)

    # Same rule on the input side: global features are z-scored with TRAIN-split
    # statistics only. Set before any batch is materialised from the dataset.
    if hasattr(dataset, "fit_global_scaler"):
        dataset.set_global_scaler(dataset.fit_global_scaler(train_idx))

    # ── extra tabular features (optional) ────────────────────────────────────
    X_extra_np = None
    if extra_features:
        import pandas as pd
        from src.training.scaler import GlobalFeatScaler
        df  = pd.read_csv(csv_path).set_index("catalyst_id")
        df.index = df.index.astype(str)
        ids = dataset.catalyst_ids
        raw = df.reindex(ids)[extra_features].values.astype(np.float32)   # [N, k]
        gsc_extra  = GlobalFeatScaler().fit(raw[train_idx])
        X_extra_np = gsc_extra.transform(raw)
        # Schema kept as {"mean","std"}: predict_tabpfn.py reads these keys.
        with open(out / "extra_feat_stats.json", "w") as _f:
            json.dump({"features": extra_features,
                       "mean":     gsc_extra.mean_.tolist(),
                       "std":      gsc_extra.scale_.tolist()}, _f, indent=2)
        print(f"Extra    : {extra_features}  [{len(extra_features)} feature(s), z-scored on train]")

    # ── TabPFN — one instance per target, reused each step ───────────────────
    try:
        from tabpfn import TabPFNRegressor
    except ImportError:
        raise ImportError("TabPFN is not installed.  Run:  pip install tabpfn")

    T = len(targets)
    # n_estimators=1 during meta-training: single forward pass, fast SPSA.
    # More estimators for final val/test evaluation only.
    tabpfns      = [TabPFNRegressor(n_estimators=n_estimators_train, device=device) for _ in range(T)]
    tabpfns_eval = [TabPFNRegressor(n_estimators=n_estimators_eval,  device=device) for _ in range(T)]

    # ── model + optimiser ─────────────────────────────────────────────────────
    model     = model_fn().to(device)
    optimizer = Adam(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = ReduceLROnPlateau(
        optimizer, patience=max(3, patience // 4), factor=0.5,
    )

    if not hasattr(model, "encode"):
        raise AttributeError(
            f"{type(model).__name__} does not implement encode().  "
            "Supported models: SchNet, CGCNN, D-MPNN, DimeNet++."
        )

    best_val_loss = float("inf")
    best_state    = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    no_improve    = 0
    best_epoch    = 0
    train_losses: list[float] = []
    val_losses:   list[float] = []

    # ── training loop ─────────────────────────────────────────────────────────
    for epoch in tqdm(range(epochs), desc=f"{model_name}+TabPFN e2e"):
        tr_loss = _meta_train_step(
            model, dataset, train_idx, y_train_np,
            tabpfns, scaler, targets,
            optimizer, n_spsa, spsa_eps, meta_query_frac, rng, device,
            X_extra_np=X_extra_np,
        )
        # Validation: use n_estimators=1 for speed; early-stopping signal
        # doesn't need high accuracy, just a consistent directional signal.
        val_loss, _ = _eval_tabpfn(
            model, dataset, train_idx, val_idx,
            y_train_np, y_val_np,
            tabpfns, scaler, targets, device,
            X_extra_np=X_extra_np,
        )

        train_losses.append(tr_loss)
        val_losses.append(val_loss)
        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state    = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_epoch    = epoch
            no_improve    = 0
        else:
            no_improve += 1
        if no_improve >= patience:
            break

    # ── save best checkpoint & split indices ─────────────────────────────────
    torch.save(best_state, out / "best_checkpoint.pt")
    np.save(out / "train_idx.npy", train_idx)
    np.save(out / "val_idx.npy",   val_idx)
    np.save(out / "test_idx.npy",  test_idx)

    scaler_obj = {
        "method":  scale_method,
        "targets": list(targets),
        "mean":    None if scaler.mean_  is None else np.asarray(scaler.mean_).tolist(),
        "scale":   None if scaler.scale_ is None else np.asarray(scaler.scale_).tolist(),
    }
    with open(out / "scaler.json", "w") as f:
        json.dump(scaler_obj, f, indent=2)

    # Input-side statistics, so gnn_tabpfn.py / predict.py can reproduce the exact
    # featurisation this encoder was trained on. One entry: best_checkpoint.pt.
    gsc = dataset.global_scaler if hasattr(dataset, "global_scaler") else None
    if gsc is not None:
        from src.training.scaler import save_global_feat_scalers
        save_global_feat_scalers(out / "global_feat_scaler.json",
                                 dataset.feature_cols, [gsc])

    with open(out / "loss_curves.json", "w") as f:
        json.dump({
            "model":           f"{model_name}+TabPFN_e2e",
            "best_epoch":      best_epoch,
            "n_train":         int(n_train),
            "n_val":           int(n_val),
            "n_test":          int(n_test),
            "meta_query_frac": meta_query_frac,
            "n_spsa":          n_spsa,
            "train":           train_losses,
            "val":             val_losses,
        }, f)

    plot_loss_curves(
        [train_losses], [val_losses],
        best_epochs=[best_epoch],
        model_name=f"{model_name}+TabPFN",
        save_path=str(out / "loss_curves.png"),
    )

    # ── final evaluation with best checkpoint ─────────────────────────────────
    # All splits use the training set as TabPFN context (full ensemble for
    # accuracy).  Train predictions are in-sample fit (context == query).
    model.load_state_dict(best_state)
    _, y_pred_test  = _eval_tabpfn(
        model, dataset, train_idx, test_idx,
        y_train_np, y_test_np,
        tabpfns_eval, scaler, targets, device,
        X_extra_np=X_extra_np,
    )
    _, y_pred_val   = _eval_tabpfn(
        model, dataset, train_idx, val_idx,
        y_train_np, y_val_np,
        tabpfns_eval, scaler, targets, device,
        X_extra_np=X_extra_np,
    )
    _, y_pred_train = _eval_tabpfn(
        model, dataset, train_idx, train_idx,
        y_train_np, y_train_np,
        tabpfns_eval, scaler, targets, device,
        X_extra_np=X_extra_np,
    )

    metrics = compute_metrics(y_test_np, y_pred_test, target_names=targets)

    for i, t in enumerate(targets):
        parity_plot_splits(
            {
                "train": (y_train_np[:, i], y_pred_train[:, i]),
                "val":   (y_val_np[:, i],   y_pred_val[:, i]),
                "test":  (y_test_np[:, i],  y_pred_test[:, i]),
            },
            target_name=t, model_name=f"{model_name}+TabPFN",
            metric_split="test",
            save_path=str(out / f"parity_{t}.png"),
        )

    # y_true/pred.npy keep the test split (used by downstream tooling); the full
    # split predictions are saved separately for re-plotting.
    np.save(out / "y_true.npy", y_test_np)
    np.save(out / "y_pred.npy", y_pred_test)
    np.savez(
        out / "predictions_splits.npz",
        y_true_train=y_train_np, y_pred_train=y_pred_train,
        y_true_val=y_val_np,     y_pred_val=y_pred_val,
        y_true_test=y_test_np,   y_pred_test=y_pred_test,
    )

    print(f"\nBest epoch : {best_epoch}  (val_loss={best_val_loss:.4f})")

    del model, optimizer, scheduler, best_state
    if device != "cpu":
        torch.cuda.empty_cache()

    return metrics


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="End-to-end GNN + TabPFN training via meta-learning",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    # Required
    parser.add_argument("--config", required=True, help="YAML config file")
    # Optional — can be set in YAML under model.name
    parser.add_argument("--model", default=None,
                        choices=["schnet", "dimenet", "cgcnn", "mpnn", "comenet", "spherenet"],
                        help="GNN architecture (overrides model.name in config)")
    # Data
    parser.add_argument("--target",     nargs="+",  default=None,
                        help="Target column(s) from properties CSV "
                             "(overrides data.targets in config)")
    parser.add_argument("--xyz-dir",    default=None,
                        help="Override data.xyz_dir from config")
    parser.add_argument("--properties", default=None,
                        help="Override data.properties_csv from config")
    # Split — None means: read from the model YAML's split: section
    parser.add_argument("--val-frac",  type=float, default=None,
                        help="Validation fraction for early stopping "
                             "(default from model YAML split.val_frac: 0.10)")
    parser.add_argument("--test-frac", type=float, default=None,
                        help="Test fraction for final evaluation "
                             "(default from model YAML split.test_frac: 0.10)")
    # Training
    parser.add_argument("--device",     default=None,
                        help="Override tabpfn.device in config (auto|cpu|cuda)")
    parser.add_argument("--seed",       type=int, default=None,
                        help="Override tabpfn.seed in config")
    parser.add_argument("--output-dir", default=None,
                        help="Override tabpfn.output_dir in config")
    # Training overrides
    parser.add_argument("--epochs", type=int, default=None,
                        help="Override training.epochs from config (useful for quick tests)")
    # Meta-learning — None means: read from tabpfn.* in YAML
    parser.add_argument("--meta-query-frac", type=float, default=None,
                        help="Fraction of train used as query each meta-step "
                             "(overrides tabpfn.meta_query_frac in config)")
    parser.add_argument("--n-spsa",   type=int,   default=None,
                        help="SPSA random directions K "
                             "(overrides tabpfn.n_spsa in config)")
    parser.add_argument("--spsa-eps", type=float, default=None,
                        help="SPSA perturbation ε "
                             "(overrides tabpfn.spsa_eps in config)")
    parser.add_argument("--n-estimators-train", type=int, default=None,
                        help="TabPFN ensemble size during meta-training "
                             "(overrides tabpfn.n_estimators_train in config)")
    parser.add_argument("--n-estimators-eval", type=int, default=None,
                        help="TabPFN ensemble size for val/test evaluation "
                             "(overrides tabpfn.n_estimators_eval in config)")
    parser.add_argument("--extra-features", nargs="*", default=None,
                        help="CSV column(s) to z-score and append to GNN embeddings "
                             "before TabPFN (overrides tabpfn.extra_features in config)")
    parser.add_argument("--force", action="store_true",
                        help="Run even when N < 200 (see the small-N warning)")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    tabpfn_cfg = cfg.get("tabpfn", {})

    # Load the model YAML: CLI --model takes precedence, then model.config in YAML,
    # then model.name (legacy) resolved as configs/<name>.yaml.
    model_yaml_path = None
    if args.model is not None:
        # --model given as a name → resolve to configs/<name>.yaml
        model_yaml_path = Path(args.config).parent / f"{args.model}.yaml"
    else:
        model_section = cfg.get("model", {})
        if "config" in model_section:
            model_yaml_path = Path(model_section["config"])
        elif "name" in model_section:
            model_yaml_path = Path(args.config).parent / f"{model_section['name']}.yaml"

    if model_yaml_path is None or not model_yaml_path.exists():
        parser.error(
            f"Model config not found: {model_yaml_path}\n"
            "Set model.config to the path of your model YAML in gnn_tabpfn.yaml."
        )

    with open(model_yaml_path) as f:
        model_cfg = yaml.safe_load(f)

    # Resolve model name from the loaded model config
    if args.model is None:
        args.model = model_cfg.get("model", {}).get("name")
    if args.model is None:
        parser.error(f"model.name not found in {model_yaml_path}")

    data_cfg = model_cfg.get("data", {})

    # Resolve targets
    if args.target is None:
        args.target = data_cfg.get("targets") or ["Mw"]

    # Resolve all tabpfn settings: CLI → YAML tabpfn section → hardcoded defaults
    def _resolve(cli_val, yaml_key, default):
        return cli_val if cli_val is not None else tabpfn_cfg.get(yaml_key, default)

    # val_frac / test_frac come from the model YAML's split: section
    # (CLI overrides win; fall back to holdout defaults).
    split_cfg = model_cfg.get("split", {}) or {}
    val_frac            = (args.val_frac  if args.val_frac  is not None
                           else split_cfg.get("val_frac",  0.10))
    test_frac           = (args.test_frac if args.test_frac is not None
                           else split_cfg.get("test_frac", 0.10))
    meta_query_frac     = _resolve(args.meta_query_frac,     "meta_query_frac",     0.30)
    n_spsa              = _resolve(args.n_spsa,              "n_spsa",              8)
    spsa_eps            = _resolve(args.spsa_eps,            "spsa_eps",            0.01)
    n_estimators_train  = _resolve(args.n_estimators_train,  "n_estimators_train",  1)
    n_estimators_eval   = _resolve(args.n_estimators_eval,   "n_estimators_eval",   8)
    seed                = _resolve(args.seed,                "seed",                42)
    device_cfg          = _resolve(args.device,              "device",              "auto")
    extra_features      = (args.extra_features
                           if args.extra_features is not None
                           else tabpfn_cfg.get("extra_features") or [])

    torch.manual_seed(seed)
    np.random.seed(seed)

    # Resolve device
    if device_cfg in ("auto", "cpu"):
        import torch as _t
        device_cfg = "cuda" if _t.cuda.is_available() else "cpu"

    xyz_dir     = args.xyz_dir    or data_cfg.get("xyz_dir",       "data/xyz")
    csv_path    = args.properties or data_cfg.get("properties_csv", "data/properties.csv")
    cutoff      = data_cfg.get("cutoff",      6.0)
    n_gaussians = data_cfg.get("n_gaussians", 64)

    # Resolve output dir: CLI → YAML → auto
    output_dir = (args.output_dir
                  or tabpfn_cfg.get("output_dir")
                  or f"results/{args.model}_tabpfn_e2e/{'_'.join(args.target)}")

    print(f"\n{'='*60}")
    print(f"Model   : {args.model} + TabPFN  (end-to-end meta-learning)")
    print(f"Targets : {args.target}")
    print(f"Device  : {device_cfg}")
    print(f"Output  : {output_dir}")
    print(f"{'='*60}\n")

    from scripts.train import build_gnn_model

    dataset  = CatalystDataset(
        xyz_dir=xyz_dir,
        csv_path=csv_path,
        targets=args.target,
        cutoff=cutoff,
        n_gaussians=n_gaussians,
        with_quads=(args.model == "spherenet"),
    )
    print(f"Dataset : {len(dataset)} samples\n")

    if len(dataset) < 200 and not args.force:
        sys.exit(
            f"\nABORTING: N = {len(dataset)} < 200.\n"
            "End-to-end SPSA meta-learning trains a GNN encoder from scratch — at\n"
            "this dataset size the encoder cannot learn anything useful and the run\n"
            "will burn hours of TabPFN calls for a meaningless holdout metric\n"
            "(see results/test50_e2e: 13 h → R² = -0.69 on 5 test points).\n\n"
            "For N < 200 use the descriptor path instead, e.g.:\n"
            "    python scripts/run.py configs/gpr.yaml      # GPR on SOAP/DFT features\n"
            "    python scripts/run.py configs/tabpfn.yaml   # TabPFN on descriptors\n"
            "with split.mode: loocv or repeated_kfold.\n\n"
            "Pass --force to run anyway."
        )

    n_targets = len(args.target)
    model_fn  = lambda: build_gnn_model(
        args.model, model_cfg, n_targets, n_gaussians, cutoff
    )

    t0 = time.time()
    metrics = train_gnn_e2e_tabpfn(
        model_fn=model_fn,
        dataset=dataset,
        val_frac=val_frac,
        test_frac=test_frac,
        targets=args.target,
        train_cfg=model_cfg.get("training", {}),
        output_dir=output_dir,
        device=device_cfg,
        model_name=args.model,
        scale_method=model_cfg.get("scaling", {}).get("targets", "standard"),
        seed=seed,
        meta_query_frac=meta_query_frac,
        n_spsa=n_spsa,
        spsa_eps=spsa_eps,
        epochs_override=args.epochs,
        n_estimators_train=n_estimators_train,
        n_estimators_eval=n_estimators_eval,
        extra_features=extra_features or None,
        csv_path=csv_path,
    )
    elapsed = time.time() - t0

    print(f"\nCompleted in {elapsed:.1f}s\n")
    print("Test results:")
    for t, m in metrics.items():
        print(f"  {t:30s}  R²={m.get('R2', float('nan')):.3f}  "
              f"RMSE={m.get('RMSE', float('nan')):.3f}  "
              f"MAE={m.get('MAE', float('nan')):.3f}")

    out = Path(output_dir)
    with open(out / "metrics.json", "w") as f:
        json.dump({
            "model":           f"{args.model}+TabPFN_e2e",
            "targets":         args.target,
            "split":           "holdout",
            "val_frac":        val_frac,
            "test_frac":       test_frac,
            "meta_query_frac": meta_query_frac,
            "n_spsa":          n_spsa,
            "spsa_eps":        spsa_eps,
            "elapsed_s":       elapsed,
            "metrics":         metrics,
        }, f, indent=2)

    print(f"\nSaved → {out}/")
    print("  best_checkpoint.pt  train/val/test_idx.npy  scaler.json")
    print("  loss_curves.png  parity_*.png  metrics.json  y_true/pred.npy")
    print("\nTip: use gnn_tabpfn.py with this checkpoint to re-run TabPFN stacking on new data.")


if __name__ == "__main__":
    main()
