"""
Evaluation metrics and parity plots for catalyst property predictions.
"""

from __future__ import annotations
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_names: list[str] | None = None,
) -> dict:
    """Compute R², RMSE, MAE per target (ignoring NaN rows).

    Parameters
    ----------
    y_true : [N] or [N, T]
    y_pred : [N] or [N, T]

    Returns
    -------
    dict with keys: {target_name: {R2, RMSE, MAE}}
    """
    y_true = np.atleast_2d(y_true).T if y_true.ndim == 1 else y_true
    y_pred = np.atleast_2d(y_pred).T if y_pred.ndim == 1 else y_pred
    n_targets = y_true.shape[1]
    if target_names is None:
        target_names = [f"target_{i}" for i in range(n_targets)]

    results = {}
    for i, name in enumerate(target_names):
        mask = ~np.isnan(y_true[:, i]) & ~np.isnan(y_pred[:, i])
        if mask.sum() < 2:
            results[name] = {"R2": float("nan"), "RMSE": float("nan"), "MAE": float("nan")}
            continue
        yt = y_true[mask, i]
        yp = y_pred[mask, i]
        results[name] = {
            "R2": float(r2_score(yt, yp)),
            "RMSE": float(np.sqrt(mean_squared_error(yt, yp))),
            "MAE": float(mean_absolute_error(yt, yp)),
        }
    return results


def parity_plot_full(
    y_true_val: np.ndarray,
    y_pred_val: np.ndarray,
    y_std_val: np.ndarray | None,
    train_data: "tuple[np.ndarray, np.ndarray] | None",
    target_name: str,
    model_name: str = "",
    save_path: str | None = None,
    units: str = "",
    confidence: float = 0.95,
) -> plt.Figure:
    """Parity plot with separate train/val series and optional uncertainty bars.

    Parameters
    ----------
    y_true_val  : [N_val] actual values for the validation set
    y_pred_val  : [N_val] predicted values for the validation set
    y_std_val   : [N_val] predictive std for val set, or None
    train_data  : (y_true_train, y_pred_train) pair, or None to omit train points
    confidence  : width of the shown prediction interval (e.g. 0.95 → ±1.96σ)
    """
    from scipy.stats import norm

    fig, ax = plt.subplots(figsize=(5, 5))

    # ── Training points ──────────────────────────────────────────────────────
    if train_data is not None:
        yt_tr, yp_tr = train_data
        mask_tr = ~np.isnan(yt_tr) & ~np.isnan(yp_tr)
        ax.scatter(
            yt_tr[mask_tr], yp_tr[mask_tr],
            s=20, alpha=0.35, color="#4c8cbf", edgecolors="none",
            label=f"Train (n={mask_tr.sum()})",
            zorder=2,
        )

    # ── Validation points (with optional error bars) ─────────────────────────
    mask_val = ~np.isnan(y_true_val) & ~np.isnan(y_pred_val)
    yt_v = y_true_val[mask_val]
    yp_v = y_pred_val[mask_val]

    z = norm.ppf(0.5 + confidence / 2.0) if y_std_val is not None else 0.0
    yerr = z * y_std_val[mask_val] if y_std_val is not None else None

    ax.errorbar(
        yt_v, yp_v, yerr=yerr,
        fmt="o", ms=6, alpha=0.85,
        color="#e07b39", ecolor="#e07b39", elinewidth=1.0, capsize=3, capthick=1.0,
        markeredgewidth=0.4, markeredgecolor="k",
        label=f"Val (n={mask_val.sum()})" + (f", {int(confidence*100)}% PI" if yerr is not None else ""),
        zorder=3,
    )

    # ── Parity line ──────────────────────────────────────────────────────────
    all_vals = np.concatenate([yt_v, yp_v])
    if train_data is not None and mask_tr.sum():
        all_vals = np.concatenate([all_vals, yt_tr[mask_tr], yp_tr[mask_tr]])
    lo, hi = all_vals.min(), all_vals.max()
    margin = (hi - lo) * 0.05
    lims = [lo - margin, hi + margin]
    ax.plot(lims, lims, "k--", lw=1, alpha=0.4, zorder=1)
    ax.set_xlim(lims); ax.set_ylim(lims)

    # ── Metrics annotation ───────────────────────────────────────────────────
    r2 = r2_score(yt_v, yp_v) if len(yt_v) >= 2 else float("nan")
    rmse = np.sqrt(mean_squared_error(yt_v, yp_v)) if len(yt_v) >= 2 else float("nan")
    mae  = mean_absolute_error(yt_v, yp_v)         if len(yt_v) >= 2 else float("nan")
    ax.text(
        0.04, 0.96,
        f"R²={r2:.3f}\nRMSE={rmse:.3f}\nMAE={mae:.3f}",
        transform=ax.transAxes, va="top", fontsize=8,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.75),
    )

    label_sfx = f" ({units})" if units else ""
    ax.set_xlabel(f"Actual {target_name}{label_sfx}")
    ax.set_ylabel(f"Predicted {target_name}{label_sfx}")
    ax.set_title(f"{model_name} — {target_name}" if model_name else target_name)
    ax.legend(fontsize=7, loc="lower right")

    fig.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
    return fig


def calibration_plot(
    cal_metrics: dict,
    target_name: str,
    model_name: str = "",
    save_path: str | None = None,
) -> plt.Figure:
    """Two-panel calibration figure.

    Left  — Coverage curve: empirical vs expected coverage at each confidence level.
             A perfectly calibrated model follows the diagonal.
    Right — Sharpness: distribution of predictive std values.

    Parameters
    ----------
    cal_metrics : dict returned by uncertainty.calibration_metrics()
    """
    if not cal_metrics:
        return None

    alphas   = np.array(cal_metrics["confidence_levels"])
    empirical = np.array(cal_metrics["empirical_coverage"])
    picp     = cal_metrics.get("PICP_95", float("nan"))
    mpiw     = cal_metrics.get("MPIW", float("nan"))
    ece      = cal_metrics.get("ECE", float("nan"))

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))

    # ── Left: calibration curve ──────────────────────────────────────────────
    ax = axes[0]
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.4, label="Perfect")
    ax.fill_between(alphas, alphas, empirical,
                    where=empirical >= alphas, alpha=0.15, color="green", label="Over-confident")
    ax.fill_between(alphas, alphas, empirical,
                    where=empirical < alphas, alpha=0.15, color="red", label="Under-confident")
    ax.plot(alphas, empirical, "o-", ms=4, lw=1.5, color="#2563eb")
    ax.set_xlabel("Expected coverage")
    ax.set_ylabel("Empirical coverage")
    ax.set_title("Calibration curve")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.legend(fontsize=7)
    ax.text(
        0.04, 0.96,
        f"PICP@95%={picp:.3f}\nMPIW={mpiw:.3f}\nECE={ece:.3f}",
        transform=ax.transAxes, va="top", fontsize=8,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.75),
    )

    # ── Right: miscalibration area bar chart ─────────────────────────────────
    ax2 = axes[1]
    gap = empirical - alphas
    colors = ["#16a34a" if g >= 0 else "#dc2626" for g in gap]
    ax2.bar(alphas, gap, width=(alphas[1] - alphas[0]) * 0.85, color=colors, alpha=0.75)
    ax2.axhline(0, color="k", lw=0.8)
    ax2.set_xlabel("Confidence level")
    ax2.set_ylabel("Empirical − Expected coverage")
    ax2.set_title("Miscalibration (green = over-covered)")
    ax2.set_xlim(0, 1)

    title = f"{model_name} — {target_name}" if model_name else target_name
    fig.suptitle(title, y=1.01)
    fig.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    return fig


def parity_plot(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_name: str,
    model_name: str = "",
    save_path: str | None = None,
    units: str = "",
) -> plt.Figure:
    """Scatter plot of predicted vs actual values with R² annotation."""
    mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    yt, yp = y_true[mask], y_pred[mask]

    r2 = r2_score(yt, yp) if len(yt) >= 2 else float("nan")
    rmse = np.sqrt(mean_squared_error(yt, yp)) if len(yt) >= 2 else float("nan")

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(yt, yp, alpha=0.7, edgecolors="k", linewidths=0.4, s=50)

    lims = [min(yt.min(), yp.min()), max(yt.max(), yp.max())]
    margin = (lims[1] - lims[0]) * 0.05
    lims = [lims[0] - margin, lims[1] + margin]
    ax.plot(lims, lims, "k--", lw=1, alpha=0.5)
    ax.set_xlim(lims)
    ax.set_ylim(lims)

    xlabel = f"Actual {target_name}" + (f" ({units})" if units else "")
    ylabel = f"Predicted {target_name}" + (f" ({units})" if units else "")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    title = f"{model_name} — {target_name}" if model_name else target_name
    ax.set_title(title)
    ax.text(
        0.05, 0.95,
        f"R² = {r2:.3f}\nRMSE = {rmse:.3f}",
        transform=ax.transAxes,
        va="top",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.7),
    )

    fig.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
    return fig
