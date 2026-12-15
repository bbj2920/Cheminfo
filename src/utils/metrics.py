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


def bootstrap_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_names: list[str] | None = None,
    n_boot: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict:
    """Percentile-bootstrap confidence intervals for R², RMSE, MAE per target.

    Essential for small N: with < ~50 out-of-fold points the point estimate of
    R² is dominated by sampling noise, and the CI width shows how much (or how
    little) the number can be trusted.

    Returns
    -------
    dict {target: {R2_CI95: [lo, hi], RMSE_CI95: [...], MAE_CI95: [...], n: int}}
    """
    y_true = np.atleast_2d(y_true).T if y_true.ndim == 1 else y_true
    y_pred = np.atleast_2d(y_pred).T if y_pred.ndim == 1 else y_pred
    n_targets = y_true.shape[1]
    if target_names is None:
        target_names = [f"target_{i}" for i in range(n_targets)]

    rng = np.random.default_rng(seed)
    lo_q, hi_q = 100 * (1 - confidence) / 2, 100 * (1 + confidence) / 2
    pct = int(round(confidence * 100))

    results = {}
    for i, name in enumerate(target_names):
        mask = ~np.isnan(y_true[:, i]) & ~np.isnan(y_pred[:, i])
        n = int(mask.sum())
        if n < 3:
            results[name] = {f"R2_CI{pct}": [float("nan")] * 2,
                             f"RMSE_CI{pct}": [float("nan")] * 2,
                             f"MAE_CI{pct}": [float("nan")] * 2, "n": n}
            continue
        yt, yp = y_true[mask, i], y_pred[mask, i]
        r2s, rmses, maes = [], [], []
        for _ in range(n_boot):
            idx = rng.integers(0, n, size=n)
            ytb, ypb = yt[idx], yp[idx]
            if np.var(ytb) < 1e-12:      # degenerate resample: R² undefined
                continue
            resid = ytb - ypb
            r2s.append(1.0 - np.mean(resid ** 2) / np.var(ytb))
            rmses.append(float(np.sqrt(np.mean(resid ** 2))))
            maes.append(float(np.mean(np.abs(resid))))
        results[name] = {
            f"R2_CI{pct}":   [float(np.percentile(r2s, lo_q)),   float(np.percentile(r2s, hi_q))],
            f"RMSE_CI{pct}": [float(np.percentile(rmses, lo_q)), float(np.percentile(rmses, hi_q))],
            f"MAE_CI{pct}":  [float(np.percentile(maes, lo_q)),  float(np.percentile(maes, hi_q))],
            "n": n,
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


# Fixed styling per split so train/val/test read consistently across figures.
_SPLIT_STYLE = {
    "train": dict(color="#4c8cbf", marker="o", s=18, alpha=0.30, zorder=2),
    "val":   dict(color="#e07b39", marker="s", s=34, alpha=0.75, zorder=3),
    "test":  dict(color="#2a9d8f", marker="o", s=42, alpha=0.90, zorder=4),
}


def parity_plot_splits(
    splits: "dict[str, tuple[np.ndarray, np.ndarray]]",
    target_name: str,
    model_name: str = "",
    save_path: str | None = None,
    units: str = "",
    metric_split: str = "test",
) -> plt.Figure:
    """Parity plot overlaying several data splits (e.g. train / val / test).

    Parameters
    ----------
    splits       : ordered mapping ``name -> (y_true, y_pred)``.  NaN pairs are
                   dropped per split.  Any of train/val/test may be omitted;
                   unknown names fall back to a neutral style.
    metric_split : which split's R²/RMSE/MAE to show in the annotation box
                   (default ``"test"`` — the honest generalisation number).
                   Each split still reports its own R² in the legend.
    """
    fig, ax = plt.subplots(figsize=(5, 5))

    all_vals = []
    metric_txt = None

    for name, (yt, yp) in splits.items():
        if yt is None or yp is None:
            continue
        yt = np.asarray(yt, dtype=float).ravel()
        yp = np.asarray(yp, dtype=float).ravel()
        mask = ~np.isnan(yt) & ~np.isnan(yp)
        yt, yp = yt[mask], yp[mask]
        if yt.size == 0:
            continue

        r2 = r2_score(yt, yp) if yt.size >= 2 else float("nan")
        style = _SPLIT_STYLE.get(name, dict(color="#888888", marker="o", s=30, alpha=0.7, zorder=3))
        ax.scatter(
            yt, yp,
            edgecolors="k", linewidths=0.3,
            label=f"{name.capitalize()} (n={yt.size}, R²={r2:.2f})",
            **style,
        )
        all_vals.append(yt); all_vals.append(yp)

        if name == metric_split and yt.size >= 2:
            rmse = np.sqrt(mean_squared_error(yt, yp))
            mae  = mean_absolute_error(yt, yp)
            metric_txt = f"{metric_split} R²={r2:.3f}\nRMSE={rmse:.3f}\nMAE={mae:.3f}"

    if not all_vals:
        plt.close(fig)
        return fig

    # ── Parity line spanning every plotted point ─────────────────────────────
    cat = np.concatenate(all_vals)
    lo, hi = cat.min(), cat.max()
    margin = (hi - lo) * 0.05 if hi > lo else 1.0
    lims = [lo - margin, hi + margin]
    ax.plot(lims, lims, "k--", lw=1, alpha=0.4, zorder=1)
    ax.set_xlim(lims); ax.set_ylim(lims)

    if metric_txt is not None:
        ax.text(
            0.04, 0.96, metric_txt,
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


def plot_loss_curves(
    fold_train: list[list[float]],
    fold_val:   list[list[float]],
    best_epochs: list[int] | None = None,
    model_name: str = "",
    save_path: str | None = None,
) -> plt.Figure:
    """Training and validation loss curves for all CV folds.

    Parameters
    ----------
    fold_train  : list of per-epoch train losses, one list per fold
    fold_val    : list of per-epoch val   losses, one list per fold
    best_epochs : epoch index of the best checkpoint per fold (marked with a dot)
    model_name  : used in the plot title
    save_path   : if given, save to this path (PNG)

    Reading the plot
    ----------------
    * Both axes use a log scale — loss curves drop sharply early then plateau;
      log scale shows both phases clearly.
    * Thin coloured lines = individual folds (solid=train, dashed=val).
    * Thick black lines = mean across folds.
    * Filled band = ± 1 std across folds.
    * Coloured dots = best checkpoint epoch per fold (where early stopping saved).

    What to look for
    ----------------
    * Train and val both falling and converging → healthy training.
    * Train falling but val plateau or rising → overfitting; add dropout / weight_decay.
    * Both barely moving → learning rate too high (exploding early) or too low
      (vanishing gradient); also check target scaling.
    * Best-epoch dots clustered near the left → patience fired too early;
      consider raising patience or lowering lr so the model gets more time.
    * Best-epoch dots at the very last epoch → model had not converged; raise epochs.
    """
    n_folds = len(fold_train)
    colors = plt.cm.tab10.colors

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=False)

    # ── Left: all folds overlaid ─────────────────────────────────────────────
    ax = axes[0]
    for fi, (tr, vl) in enumerate(zip(fold_train, fold_val)):
        c = colors[fi % len(colors)]
        ep = list(range(1, len(tr) + 1))
        ax.semilogy(ep, tr, color=c, alpha=0.45, lw=1.0)
        ax.semilogy(ep, vl, color=c, alpha=0.45, lw=1.0, linestyle="--")
        if best_epochs and fi < len(best_epochs):
            be = best_epochs[fi]
            if 0 <= be < len(vl):
                ax.semilogy(be + 1, vl[be], "o", color=c, ms=6, zorder=5)

    # fake legend entries
    from matplotlib.lines import Line2D
    ax.add_line(Line2D([], [], color="gray", lw=1.5,            label="train (per fold)"))
    ax.add_line(Line2D([], [], color="gray", lw=1.5, ls="--",   label="val (per fold)"))
    ax.plot([], [], "o", color="gray", ms=6,                    label="best epoch")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss (normalised MSE, log scale)")
    ax.set_title(f"{model_name} — per-fold curves" if model_name else "Per-fold curves")
    ax.legend(fontsize=7)

    # ── Right: mean ± std across folds ───────────────────────────────────────
    ax2 = axes[1]
    max_ep = max(len(t) for t in fold_train)

    def _pad(curves):
        """Pad shorter curves with their last value so arrays align."""
        out = []
        for c in curves:
            pad = [c[-1]] * (max_ep - len(c))
            out.append(c + pad)
        return np.array(out, dtype=float)

    tr_arr = _pad(fold_train)   # [F, max_ep]
    vl_arr = _pad(fold_val)
    ep_ax  = np.arange(1, max_ep + 1)

    tr_mean, tr_std = tr_arr.mean(0), tr_arr.std(0)
    vl_mean, vl_std = vl_arr.mean(0), vl_arr.std(0)

    ax2.semilogy(ep_ax, tr_mean, color="#2563eb", lw=2, label="train mean")
    ax2.fill_between(ep_ax,
                     np.maximum(tr_mean - tr_std, 1e-9),
                     tr_mean + tr_std,
                     color="#2563eb", alpha=0.15)
    ax2.semilogy(ep_ax, vl_mean, color="#e07b39", lw=2, ls="--", label="val mean")
    ax2.fill_between(ep_ax,
                     np.maximum(vl_mean - vl_std, 1e-9),
                     vl_mean + vl_std,
                     color="#e07b39", alpha=0.15)

    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss (normalised MSE, log scale)")
    ax2.set_title(f"{model_name} — mean ± std ({n_folds} folds)" if model_name
                  else f"Mean ± std ({n_folds} folds)")
    ax2.legend(fontsize=8)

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
