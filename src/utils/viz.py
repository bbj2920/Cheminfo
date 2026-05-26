"""
Visualisation utilities: latent space UMAP, feature importance, training curves.
"""

from __future__ import annotations
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path


def latent_umap(
    latent: np.ndarray,
    properties: dict[str, np.ndarray],
    catalyst_ids: list[str],
    save_dir: str,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
) -> None:
    """Reduce latent vectors to 2D with UMAP, colour by each property.

    Parameters
    ----------
    latent       : [N, latent_dim]
    properties   : {target_name: [N] array of values}
    catalyst_ids : list of N IDs (for hover tooltip in static plot = text labels)
    save_dir     : directory to save PNG files
    """
    try:
        from umap import UMAP
    except ImportError:
        print("umap-learn not installed. Skipping latent UMAP. pip install umap-learn")
        return

    Path(save_dir).mkdir(parents=True, exist_ok=True)
    reducer = UMAP(n_neighbors=n_neighbors, min_dist=min_dist, random_state=42)
    emb = reducer.fit_transform(latent)  # [N, 2]

    for prop_name, values in properties.items():
        mask = ~np.isnan(values)
        fig, ax = plt.subplots(figsize=(7, 6))
        sc = ax.scatter(
            emb[mask, 0], emb[mask, 1],
            c=values[mask], cmap="viridis", s=60, alpha=0.8, edgecolors="k", linewidths=0.3
        )
        plt.colorbar(sc, ax=ax, label=prop_name)

        # Annotate a few extreme points
        top5 = np.argsort(values[mask])[-5:]
        for idx in top5:
            real_idx = np.where(mask)[0][idx]
            ax.annotate(
                catalyst_ids[real_idx], (emb[real_idx, 0], emb[real_idx, 1]),
                fontsize=6, alpha=0.7
            )

        ax.set_xlabel("UMAP-1")
        ax.set_ylabel("UMAP-2")
        ax.set_title(f"Latent space — coloured by {prop_name}")
        fig.tight_layout()
        fig.savefig(Path(save_dir) / f"umap_{prop_name}.png", dpi=150)
        plt.close(fig)

    print(f"UMAP plots saved to {save_dir}")


def feature_importance_plot(
    importances: np.ndarray,
    top_k: int = 30,
    title: str = "SOAP Feature Importance",
    save_path: str | None = None,
) -> plt.Figure:
    """Bar chart of top-k SOAP feature importances (RF / XGBoost)."""
    idx = np.argsort(importances)[-top_k:][::-1]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(range(top_k), importances[idx], color="steelblue")
    ax.set_xticks(range(top_k))
    ax.set_xticklabels([f"feat_{i}" for i in idx], rotation=90, fontsize=7)
    ax.set_ylabel("Importance")
    ax.set_title(title)
    fig.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
    return fig


def training_curve(
    train_losses: list[float],
    val_losses: list[float],
    title: str = "Training curve",
    save_path: str | None = None,
) -> plt.Figure:
    """Plot train vs validation loss over epochs."""
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(train_losses, label="Train")
    ax.plot(val_losses, label="Val", linestyle="--")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
    return fig


def comparison_table_plot(
    results: dict,
    metric: str = "R2",
    save_path: str | None = None,
) -> plt.Figure:
    """Grouped bar chart comparing models across targets.

    Parameters
    ----------
    results : {model_name: {target_name: {metric: value}}}
    metric  : 'R2', 'RMSE', or 'MAE'
    """
    models = list(results.keys())
    targets = list(next(iter(results.values())).keys())
    x = np.arange(len(targets))
    width = 0.8 / len(models)

    fig, ax = plt.subplots(figsize=(max(8, len(targets) * 2), 5))
    for i, model in enumerate(models):
        vals = [results[model].get(t, {}).get(metric, float("nan")) for t in targets]
        ax.bar(x + i * width - 0.4 + width / 2, vals, width * 0.9, label=model)

    ax.set_xticks(x)
    ax.set_xticklabels(targets, rotation=20, ha="right")
    ax.set_ylabel(metric)
    ax.set_title(f"Model comparison — {metric}")
    ax.legend()
    if metric == "R2":
        ax.axhline(0, color="gray", linestyle="--", lw=0.7)
        ax.set_ylim(bottom=min(0, ax.get_ylim()[0]))
    fig.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
    return fig
