"""Uncertainty estimation for GNN and baseline models.

Three strategies:
  mc_dropout  : N stochastic forward passes with dropout enabled.
  ensemble    : predictions from all CV fold models; each inverse-transformed
                with its own fold scaler before combining.
  rf_trees    : variance across individual trees in a RandomForest.

Calibration:
  calibration_metrics : PICP@95%, MPIW, ECE, and calibration curve arrays.
"""

from __future__ import annotations
import numpy as np


# ─── GNN uncertainty ──────────────────────────────────────────────────────────

def mc_dropout_predict(
    model,
    loader,
    device: str,
    n_passes: int = 30,
) -> tuple[np.ndarray, np.ndarray]:
    """Run n_passes stochastic forward passes with dropout enabled.

    Returns
    -------
    mean : [N, T] — mean prediction in model output space (scaled)
    std  : [N, T] — std across passes (scaled)
    """
    import torch

    model.train()  # activates dropout layers
    all_passes = []
    with torch.no_grad():
        for _ in range(n_passes):
            batch_preds = []
            for batch in loader:
                batch = batch.to(device)
                batch_preds.append(model(batch).cpu().numpy())
            all_passes.append(np.concatenate(batch_preds, axis=0))
    model.eval()

    arr = np.stack(all_passes, axis=0)  # [n_passes, N, T]
    return arr.mean(axis=0), arr.std(axis=0)


def ensemble_predict_with_scalers(
    models: list,
    scalers: list,
    loader,
    device: str,
    loaders: list | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict with each fold model, inverse-transform with its scaler, then aggregate.

    Each fold model was trained in a different normalised space; we convert all
    predictions back to the original scale before computing ensemble statistics.

    `loaders` supplies one loader per model — either a sequence or a callable
    `i -> loader` built lazily per model — for when the models also differ on the
    INPUT side: global features are z-scored with per-fold statistics, so fold i's
    model must see fold i's scaling. The callable form keeps only one materialised
    loader alive at a time. Falls back to the shared `loader` when omitted
    (correct whenever the dataset has no global features).

    Returns
    -------
    mean : [N, T] — ensemble mean in original units
    std  : [N, T] — ensemble std in original units (model-disagreement uncertainty)
    """
    import torch

    assert len(models) == len(scalers), "models and scalers must be paired"
    if loaders is not None and not callable(loaders):
        assert len(loaders) == len(models), "loaders and models must be paired"
    fold_preds = []
    for i, (model, scaler) in enumerate(zip(models, scalers)):
        model.eval()
        if loaders is None:
            model_loader = loader
        elif callable(loaders):
            model_loader = loaders(i)
        else:
            model_loader = loaders[i]
        preds = []
        with torch.no_grad():
            for batch in model_loader:
                batch = batch.to(device)
                preds.append(model(batch).cpu().numpy())
        pred_scaled = np.concatenate(preds, axis=0)
        fold_preds.append(scaler.inverse_transform(pred_scaled))

    arr = np.stack(fold_preds, axis=0)  # [k, N, T]
    return arr.mean(axis=0), arr.std(axis=0)


# ─── Baseline uncertainty ─────────────────────────────────────────────────────

def rf_predict_with_uncertainty(
    baseline_model,
    X: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract per-tree predictions from a fitted BaselineModel(rf).

    Returns
    -------
    mean : [N, T]
    std  : [N, T] — cross-tree std in scaled space of the model
    """
    X_sc = baseline_model.scaler.transform(X)
    means, stds = [], []
    for est in baseline_model.models:  # one per target
        tree_preds = np.stack([t.predict(X_sc) for t in est.estimators_], axis=0)  # [n_trees, N]
        means.append(tree_preds.mean(axis=0))
        stds.append(tree_preds.std(axis=0))
    return np.stack(means, axis=1), np.stack(stds, axis=1)


# ─── Calibration ──────────────────────────────────────────────────────────────

def calibration_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_std: np.ndarray,
    n_bins: int = 20,
) -> dict:
    """Compute calibration metrics for regression uncertainty.

    Assumes Gaussian predictive distribution: P(y | x) ~ N(y_pred, y_std²).

    Returns
    -------
    dict with:
      PICP_95   : fraction of true values inside the 95% prediction interval
      MPIW      : mean width of the 95% PI (in original units)
      ECE       : expected calibration error (mean |expected - empirical| coverage)
      confidence_levels  : list of alpha values used for the calibration curve
      empirical_coverage : list of observed coverage fractions
    """
    from scipy.stats import norm

    mask = ~np.isnan(y_true) & (y_std > 0)
    if mask.sum() < 2:
        return {}

    yt = y_true[mask]
    yp = y_pred[mask]
    ys = y_std[mask]

    # 95% PI
    z95 = norm.ppf(0.975)
    picp_95 = float(np.mean((yt >= yp - z95 * ys) & (yt <= yp + z95 * ys)))
    mpiw    = float(np.mean(2.0 * z95 * ys))

    # Calibration curve at n_bins confidence levels
    alphas = np.linspace(0.05, 0.99, n_bins)
    empirical = []
    for a in alphas:
        z = norm.ppf(0.5 + a / 2.0)
        cov = float(np.mean((yt >= yp - z * ys) & (yt <= yp + z * ys)))
        empirical.append(cov)

    ece = float(np.mean(np.abs(alphas - np.array(empirical))))

    return {
        "PICP_95": picp_95,
        "MPIW": mpiw,
        "ECE": ece,
        "confidence_levels": alphas.tolist(),
        "empirical_coverage": empirical,
    }
