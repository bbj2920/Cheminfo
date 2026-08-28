"""Why can't the model fit its own training data?

    python scripts/diagnose_descriptor.py configs/xgboost.yaml

Rebuilds the exact descriptor matrix the run used and reports, at each stage of
the BaselineModel pipeline (raw -> StandardScaler -> PCA), whether the rows are
still distinguishable. An in-sample R^2 near 0 means they are not.
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def row_separability(X: np.ndarray, tag: str) -> None:
    """How distinguishable are the N rows of X?"""
    n = len(X)
    D = np.linalg.norm(X[:, None] - X[None], axis=-1)
    iu = np.triu_indices(n, 1)
    d = D[iu]
    rel = d.std() / max(abs(d.mean()), 1e-30)
    print(f"\n[{tag}]  shape {X.shape}")
    print(f"  |value|      : median {np.median(np.abs(X)):.3e}  max {np.abs(X).max():.3e}")
    print(f"  non-finite   : {int((~np.isfinite(X)).sum())}")
    print(f"  col std      : min {X.std(0).min():.3e}  median {np.median(X.std(0)):.3e}  "
          f"max {X.std(0).max():.3e}")
    print(f"  cols std<1e-8: {int((X.std(0) < 1e-8).sum())} of {X.shape[1]}")
    print(f"  pairwise dist: mean {d.mean():.4e}  std {d.std():.4e}  min {d.min():.4e}")
    print(f"  rel. spread  : {rel:.4f}   "
          + ("<-- ROWS EFFECTIVELY IDENTICAL" if rel < 0.05 else "ok"))
    dup = int((d < 1e-6 * max(d.mean(), 1e-30)).sum())
    if dup:
        print(f"  near-duplicate pairs: {dup}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config", type=Path)
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    dcfg, scfg = cfg["data"], cfg.get("soap", {})

    from src.data.dataset import load_soap_arrays
    X, y, ids = load_soap_arrays(
        xyz_dir      = dcfg["xyz_dir"],
        csv_path     = dcfg["properties_csv"],
        targets      = dcfg["targets"],
        rcut         = scfg.get("rcut", 6.0),
        nmax         = scfg.get("nmax", 8),
        lmax         = scfg.get("lmax", 6),
        sigma        = scfg.get("sigma", 0.5),
        n_jobs       = scfg.get("n_jobs", -1),
        center       = scfg.get("center", "all"),
        feature_cols = dcfg.get("features", []) or [],
    )
    X = np.asarray(X, dtype=np.float64)
    print(f"N={len(X)}  D={X.shape[1]}  targets={dcfg['targets']}")

    # Stage 1: raw descriptor, as computed
    row_separability(X, "raw SOAP (+ feature cols)")

    # Stage 2: after StandardScaler -- the amplification step
    Xs = StandardScaler().fit_transform(X)
    row_separability(Xs, "after StandardScaler")
    amp = np.abs(Xs).max(0)
    n_blown = int((amp > 1e4).sum())
    if n_blown:
        print(f"\n  !! {n_blown} column(s) exceed |z| > 1e4 after scaling.")
        print("     Near-constant SOAP channels divided by a ~0 std. These will")
        print("     dominate PCA and drown the real chemical variation.")

    # Stage 3: after PCA -- what XGBoost actually sees
    k = cfg["model"].get("pca_components")
    if k:
        p = PCA(n_components=int(min(k, *Xs.shape)), random_state=42)
        Xp = p.fit_transform(Xs)
        row_separability(Xp, f"after PCA->{Xp.shape[1]} (model input)")
        print(f"  explained variance (top 5): "
              f"{np.round(p.explained_variance_ratio_[:5], 4).tolist()}")
        print(f"  cumulative: {p.explained_variance_ratio_.sum():.4f}")

    # Stage 4: control -- PCA WITHOUT the scaler, plus variance filtering
    print("\n" + "=" * 60)
    print("CONTROL: drop near-constant columns before scaling")
    keep = X.std(0) > 1e-6 * max(X.std(0).max(), 1e-30)
    print(f"  keeping {int(keep.sum())} of {X.shape[1]} columns")
    if keep.sum() > 1:
        Xf = StandardScaler().fit_transform(X[:, keep])
        row_separability(Xf, "filtered + StandardScaler")
        if k:
            p2 = PCA(n_components=int(min(k, *Xf.shape)), random_state=42)
            row_separability(p2.fit_transform(Xf), f"filtered + PCA->{min(k, *Xf.shape)}")
            print(f"  explained variance (top 5): "
                  f"{np.round(p2.explained_variance_ratio_[:5], 4).tolist()}")


if __name__ == "__main__":
    main()
