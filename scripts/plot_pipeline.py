"""
Generate the pipeline overview figure for the manual / docs page.

Usage:
    python scripts/plot_pipeline.py                 # saves to docs/pipeline_overview.png
    python scripts/plot_pipeline.py --out my.png    # custom output path
"""
import argparse
import os
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch

# ── colour palette ─────────────────────────────────────────────────────────
C = {
    "bg":        "#f0f4f8",
    "input":     "#2980b9",
    "feat":      "#27ae60",
    "model":     "#7d3c98",
    "pred":      "#c0392b",
    "vae":       "#5b2c6f",
    "candidate": "#1a5276",
    "arrow":     "#7f8c8d",
    "note":      "#808b96",
    "white":     "#ffffff",
    "dark":      "#1c2833",
}


def box(ax, cx, cy, w, h, text, color, fs=9.5, bold=False):
    rect = FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle="round,pad=0.13",
        facecolor=color, edgecolor=C["white"], linewidth=2,
        zorder=2,
    )
    ax.add_patch(rect)
    ax.text(
        cx, cy, text, ha="center", va="center",
        fontsize=fs, color=C["white"],
        fontweight="bold" if bold else "normal",
        multialignment="center", zorder=3,
        linespacing=1.45,
    )


def arrow(ax, x1, y1, x2, y2, dashed=False, label=""):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle="->", color=C["arrow"], lw=1.8,
            linestyle="dashed" if dashed else "solid",
            connectionstyle="arc3,rad=0.0",
        ),
        zorder=1,
    )
    if label:
        mx, my = (x1 + x2) / 2 + 0.18, (y1 + y2) / 2
        ax.text(mx, my, label, fontsize=7.5, color=C["arrow"],
                style="italic", va="center")


def main(out_path: str):
    fig, ax = plt.subplots(figsize=(9, 11))
    ax.set_xlim(0, 9)
    ax.set_ylim(0.8, 11.2)
    ax.axis("off")
    fig.patch.set_facecolor(C["bg"])
    ax.set_facecolor(C["bg"])

    # ── title ───────────────────────────────────────────────────────────────
    ax.text(4.5, 10.85,
            "Cheminfo: Catalyst Structure–Property ML Pipeline",
            ha="center", va="center", fontsize=13.5,
            fontweight="bold", color=C["dark"])

    # ── INPUT ───────────────────────────────────────────────────────────────
    box(ax, 4.5, 10.1, 7.6, 0.72,
        "Input:  DFT  xyz  files   +   properties.csv",
        C["input"], fs=10.5, bold=True)

    # ── split arrows ────────────────────────────────────────────────────────
    arrow(ax, 4.5, 9.74, 2.2, 9.07)   # → featurise
    arrow(ax, 4.5, 9.74, 6.8, 9.07)   # → SOAP

    # ── FEATURISE (left) ────────────────────────────────────────────────────
    box(ax, 2.2, 8.68, 3.3, 0.68,
        "featurize.py  →  PyG graph\nz · pos · x · edge_attr · rev_idx",
        C["feat"], fs=8.5)

    # ── SOAP (right) ────────────────────────────────────────────────────────
    box(ax, 6.8, 8.68, 3.3, 0.68,
        "soap_features.py  →  SOAP\ndescriptor matrix",
        C["feat"], fs=8.5)

    # ── arrows → models ─────────────────────────────────────────────────────
    arrow(ax, 2.2, 8.34, 2.2, 7.72)
    arrow(ax, 6.8, 8.34, 6.8, 7.72)

    # ── GNN MODELS (left) ───────────────────────────────────────────────────
    box(ax, 2.2, 7.07, 3.3, 1.2,
        "GNN  Models\nSchNet  ·  DimeNet++\nCGCNN  ·  D-MPNN",
        C["model"], fs=9.5)

    # ── BASELINES (right) ───────────────────────────────────────────────────
    box(ax, 6.8, 7.07, 3.3, 1.2,
        "Baselines\nRandom Forest\nXGBoost",
        C["model"], fs=9.5)

    # ── arrows → predictions ─────────────────────────────────────────────────
    arrow(ax, 2.2, 6.47, 3.6, 5.82)
    arrow(ax, 6.8, 6.47, 5.4, 5.82)

    # ── PREDICTIONS ─────────────────────────────────────────────────────────
    box(ax, 4.5, 5.38, 5.6, 0.85,
        "Predictions  ±  Uncertainty\nMw   ·   Mn   ·   comonomer affinity",
        C["pred"], fs=10.5, bold=True)

    # ── dashed arrow → VAE ──────────────────────────────────────────────────
    arrow(ax, 4.5, 4.95, 4.5, 4.25, dashed=True, label="inverse design")

    # ── GRAPH VAE ───────────────────────────────────────────────────────────
    box(ax, 4.5, 3.85, 5.6, 0.72,
        "Graph VAE  ·  Bayesian Optimisation\nEncoder  →  latent  z*  →  Decoder",
        C["vae"], fs=9)

    # ── arrow → candidates ──────────────────────────────────────────────────
    arrow(ax, 4.5, 3.49, 4.5, 2.90)

    # ── CANDIDATES ──────────────────────────────────────────────────────────
    box(ax, 4.5, 2.57, 5.6, 0.62,
        "New Catalyst Candidates  (xyz)",
        C["candidate"], fs=10, bold=True)

    # ── CV note ─────────────────────────────────────────────────────────────
    ax.text(4.5, 1.95,
            "Cross-validation:  LOOCV  ·  k-fold  ·  scaffold-stratified",
            ha="center", va="center", fontsize=8.2,
            color=C["note"], style="italic")

    # ── legend ──────────────────────────────────────────────────────────────
    legend_handles = [
        mpatches.Patch(facecolor=C["input"],     label="Input data",       edgecolor=C["white"]),
        mpatches.Patch(facecolor=C["feat"],      label="Featurisation",    edgecolor=C["white"]),
        mpatches.Patch(facecolor=C["model"],     label="Models",           edgecolor=C["white"]),
        mpatches.Patch(facecolor=C["pred"],      label="Predictions",      edgecolor=C["white"]),
        mpatches.Patch(facecolor=C["vae"],       label="Inverse design",   edgecolor=C["white"]),
        mpatches.Patch(facecolor=C["candidate"], label="New candidates",   edgecolor=C["white"]),
    ]
    ax.legend(handles=legend_handles, loc="lower right",
              fontsize=8, framealpha=0.92, edgecolor="#ccc",
              bbox_to_anchor=(0.995, 0.01))

    os.makedirs(os.path.dirname(out_path) if os.path.dirname(out_path) else ".", exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=C["bg"])
    print(f"Saved → {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="doc/pipeline_overview.png")
    args = parser.parse_args()
    main(args.out)
