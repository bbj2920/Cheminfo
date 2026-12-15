"""Complete diagnosis for a mean-collapsed (flat parity line) regression run.

    python scripts/diagnose_flat.py configs/xgboost.yaml --target xH

Rebuilds the exact descriptor matrix a run used and tests, in order, every
hypothesis that produces R^2 ~= 0 with a flat parity plot. Prints a verdict.

H1  X rows collide (duplicate structures, conflicting y)  -> in-sample ceiling
H2  the BaselineModel pipeline destroys a fittable signal -> raw vs piped fit
H3  tabular features are diluted among ~10^4 SOAP columns -> ablation
H4  there is no signal in X at all                        -> shuffle null test
H5  target pathology (NaN / constant / outliers)          -> target audit
"""
from __future__ import annotations
import argparse, sys, warnings
from pathlib import Path
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

from sklearn.decomposition import PCA
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

RULE = "=" * 72
findings: list[str] = []


def head(n: int, title: str) -> None:
    print(f"\n{RULE}\n  H{n}. {title}\n{RULE}")


def r2(a: np.ndarray, b: np.ndarray) -> float:
    m = ~(np.isnan(a) | np.isnan(b))
    a, b = a[m], b[m]
    ss = float(np.sum((a - a.mean()) ** 2))
    return float("nan") if ss == 0 else 1.0 - float(np.sum((a - b) ** 2)) / ss


def load_matrix(cfg: dict):
    """Rebuild X, y, ids exactly as scripts/run.py:run_baseline does."""
    from src.data.dataset import (
        load_soap_arrays, load_pretrained_arrays, load_tabular_arrays,
    )
    d = cfg["data"]
    feats = d.get("features", []) or []
    desc = d.get("descriptor", "soap")
    if desc == "tabular":
        X, y, ids, names = load_tabular_arrays(
            csv_path=d["properties_csv"], targets=d["targets"], feature_cols=feats)
    elif desc == "pretrained":
        p = cfg.get("pretrained", {})
        X, y, ids = load_pretrained_arrays(
            xyz_dir=d["xyz_dir"], csv_path=d["properties_csv"], targets=d["targets"],
            model=p.get("model", "mace_off"), pool=p.get("pool", "mean+metal"),
            device=p.get("device", "cpu"), feature_cols=feats)
        names = None
    else:
        s = cfg.get("soap", {})
        X, y, ids = load_soap_arrays(
            xyz_dir=d["xyz_dir"], csv_path=d["properties_csv"], targets=d["targets"],
            rcut=s.get("rcut", 6.0), nmax=s.get("nmax", 8), lmax=s.get("lmax", 6),
            sigma=s.get("sigma", 0.5), n_jobs=s.get("n_jobs", -1),
            center=s.get("center", "all"), feature_cols=feats)
        names = None
    return np.asarray(X, float), np.asarray(y, float), ids, feats, names


def make_xgb(cfg: dict, **over):
    from xgboost import XGBRegressor
    m = cfg.get("model", {})
    p = dict(n_estimators=m.get("n_estimators", 500),
             max_depth=m.get("max_depth", 6),
             learning_rate=m.get("learning_rate", 0.05),
             subsample=m.get("subsample", 0.8),
             colsample_bytree=m.get("colsample_bytree", 0.8),
             n_jobs=-1, random_state=cfg.get("split", {}).get("seed", 42))
    p.update(over)
    return XGBRegressor(**p)


def cv_r2(cfg, X, yv, k=5, seed=42) -> float:
    """Honest out-of-fold R^2 with a fresh model per fold."""
    oof = np.full(len(yv), np.nan)
    for tr, te in KFold(k, shuffle=True, random_state=seed).split(X):
        oof[te] = make_xgb(cfg).fit(X[tr], yv[tr]).predict(X[te])
    return r2(yv, oof)


# -- H5: target audit ---------------------------------------------------------
def audit_target(yv: np.ndarray, name: str) -> None:
    head(5, f"TARGET AUDIT - {name}")
    n_nan = int(np.isnan(yv).sum())
    print(f"  n = {len(yv)}   NaN = {n_nan}   finite = {len(yv) - n_nan}")
    v = yv[~np.isnan(yv)]
    print(f"  min {v.min():.4g}  max {v.max():.4g}  mean {v.mean():.4g}  "
          f"median {np.median(v):.4g}  std {v.std():.4g}")
    print(f"  unique values: {len(np.unique(v))}")
    print(f"  <= 0 : {int((v <= 0).sum())}  (breaks any log-based target scaling)")
    q1, q3 = np.percentile(v, [25, 75])
    out = int(((v < q1 - 3 * (q3 - q1)) | (v > q3 + 3 * (q3 - q1))).sum())
    print(f"  extreme outliers (3*IQR): {out}")
    if len(np.unique(v)) < 5:
        findings.append("H5: target is near-constant - nothing to regress.")
    if out:
        findings.append(f"H5: {out} extreme target outlier(s) dominate the MSE.")
    if n_nan:
        findings.append(f"H5: {n_nan} NaN target(s) silently dropped from training.")


# -- H1: row collisions -------------------------------------------------------
def collisions(X: np.ndarray, yv: np.ndarray) -> None:
    head(1, "ROW COLLISIONS - can X even tell the samples apart?")
    n = len(X)
    D = np.linalg.norm(X[:, None] - X[None], axis=-1)
    iu = np.triu_indices(n, 1)
    d = D[iu]
    scale = max(d.mean(), 1e-30)
    print(f"  pairwise distance: mean {d.mean():.4e}  std {d.std():.4e}  "
          f"min {d.min():.4e}")
    print(f"  relative spread  : {d.std() / scale:.4f}")
    print("  NOTE: relative spread stays high even with heavy duplication -")
    print("        it is the MIN and the group count below that matter.\n")

    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    Z = linkage(squareform(D, checks=False), method="single")
    print(f"  {'tol (x mean dist)':>18} | {'groups':>6} | {'in-sample R2 ceiling':>20}")
    print("  " + "-" * 52)
    hit = None
    for tol in (1e-9, 1e-6, 1e-3, 1e-2, 5e-2):
        lab = fcluster(Z, t=tol * scale, criterion="distance")
        g = len(np.unique(lab))
        # Best possible in-sample fit: predict each group's mean.
        pred = np.array([yv[lab == L].mean() for L in lab])
        ceil = r2(yv, pred)
        print(f"  {tol:>18.0e} | {g:>6d} | {ceil:>20.4f}")
        if g < n and hit is None:
            hit = (tol, g, ceil)
    if hit:
        tol, g, ceil = hit
        print(f"\n  --> {n} samples collapse to {g} distinct X groups at tol={tol:.0e}")
        print(f"      No model can exceed in-sample R2 = {ceil:.4f} on this X.")
        findings.append(
            f"H1 CONFIRMED: {n} rows -> {g} distinct X groups; "
            f"in-sample R2 is capped at {ceil:.3f}.")
    else:
        print("\n  --> all rows distinct at every tolerance; H1 ruled out.")


# -- H2: pipeline vs raw ------------------------------------------------------
def pipeline_vs_raw(cfg, X, yv) -> None:
    head(2, "PIPELINE - does BaselineModel destroy a fittable signal?")
    from src.models.baseline import BaselineModel
    from src.training.scaler import TargetScaler

    raw = r2(yv, make_xgb(cfg).fit(X, yv).predict(X))
    print(f"  in-sample R2, raw X + raw y (no scaler, no PCA) : {raw:+.4f}")

    Xs = StandardScaler().fit_transform(X)
    sc = r2(yv, make_xgb(cfg).fit(Xs, yv).predict(Xs))
    print(f"  in-sample R2, + StandardScaler(X)               : {sc:+.4f}")

    k = cfg.get("model", {}).get("pca_components")
    if k:
        Xp = PCA(n_components=int(min(k, *Xs.shape)), random_state=42).fit_transform(Xs)
        pc = r2(yv, make_xgb(cfg).fit(Xp, yv).predict(Xp))
        print(f"  in-sample R2, + PCA->{Xp.shape[1]:<3d}                       : {pc:+.4f}")
    else:
        print("  (model.pca_components not set -> XGBoost sees all "
              f"{X.shape[1]} columns)")

    meth = cfg.get("scaling", {}).get("targets", "standard")
    ts = TargetScaler(meth).fit(yv.reshape(-1, 1))
    keys = ("n_estimators", "max_depth", "learning_rate",
            "subsample", "colsample_bytree")
    bm = BaselineModel("xgboost",
                       pca_components=cfg.get("model", {}).get("pca_components"),
                       **{kk: cfg["model"][kk] for kk in keys if kk in cfg["model"]})
    bm.fit(X, ts.transform(yv.reshape(-1, 1)))
    piped = r2(yv, ts.inverse_transform(bm.predict(X))[:, 0])
    print(f"  in-sample R2, FULL pipeline (scaling={meth!r})     : {piped:+.4f}")

    if raw > 0.8 and piped < 0.3:
        findings.append(
            "H2 CONFIRMED: raw XGBoost fits the data but the full pipeline "
            "does not - the defect is in BaselineModel/TargetScaler.")
    elif raw < 0.3:
        findings.append(
            f"H2 ruled out: even raw XGBoost cannot fit its own training data "
            f"(R2={raw:.3f}). The data, not the pipeline, is the problem.")


# -- H3: feature dilution -----------------------------------------------------
def dilution(cfg, X, yv, feats) -> None:
    head(3, "FEATURE DILUTION - are the tabular columns reachable?")
    nf = len(feats)
    if not nf or cfg["data"].get("descriptor") == "tabular":
        print("  no appended feature columns; skipped.")
        return
    Xs, Xf = X[:, :-nf], X[:, -nf:]
    print(f"  structural block {Xs.shape}   feature block {Xf.shape} {feats}")
    print(f"  the {nf} feature column(s) are {100 * nf / X.shape[1]:.3f}% of the "
          f"input; with colsample_bytree="
          f"{cfg['model'].get('colsample_bytree', 1.0)} most trees never see them.\n")

    for j, nm in enumerate(feats):
        c = np.corrcoef(Xf[:, j], yv)[0, 1]
        print(f"    corr({nm}, target) = {c:+.3f}")

    print(f"\n  {'input':<28} | {'in-sample R2':>12} | {'5-fold CV R2':>12}")
    print("  " + "-" * 58)
    for nm, M in (("structural only", Xs), (f"features only {feats}", Xf),
                  ("both (as run)", X)):
        ins = r2(yv, make_xgb(cfg).fit(M, yv).predict(M))
        cv = cv_r2(cfg, M, yv)
        print(f"  {nm:<28} | {ins:>12.4f} | {cv:>12.4f}")
    cv_f, cv_b = cv_r2(cfg, Xf, yv), cv_r2(cfg, X, yv)
    if cv_f > cv_b + 0.05:
        findings.append(
            f"H3 CONFIRMED: features alone (CV R2={cv_f:.3f}) beat the full "
            f"matrix (CV R2={cv_b:.3f}) - the structural block is drowning them.")


# -- H4: shuffle null ---------------------------------------------------------
def shuffle_null(cfg, X, yv, n_shuffle=10, seed=42) -> None:
    head(4, "NULL TEST - is the real signal better than shuffled labels?")
    real = cv_r2(cfg, X, yv)
    rng = np.random.default_rng(seed)
    null = [cv_r2(cfg, X, rng.permutation(yv)) for _ in range(n_shuffle)]
    dummy = r2(yv, np.full(len(yv), yv.mean()))
    print(f"  CV R2, real labels     : {real:+.4f}")
    print(f"  CV R2, shuffled labels : {np.mean(null):+.4f} +/- {np.std(null):.4f}"
          f"   ({n_shuffle} permutations)")
    print(f"  CV R2, constant (mean) : {dummy:+.4f}")
    z = (real - np.mean(null)) / max(np.std(null), 1e-9)
    print(f"  z-score of real vs null: {z:+.2f}")
    if z < 2:
        findings.append(
            f"H4 CONFIRMED: real labels score no better than random ones "
            f"(z={z:+.2f}) - X carries no information about this target.")
    else:
        print("  --> real labels DO beat the null; signal exists but is not "
              "being exploited.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config", type=Path)
    ap.add_argument("--target", help="target name (default: all in the config)")
    ap.add_argument("--skip-null", action="store_true",
                    help="skip H4 (the slowest section)")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    X, y, ids, feats, names = load_matrix(cfg)
    targets = cfg["data"]["targets"]
    print(f"config     : {args.config}")
    print(f"descriptor : {cfg['data'].get('descriptor', 'soap')}"
          f"  X={X.shape}  N={len(X)}")
    print(f"pca        : {cfg['model'].get('pca_components')}")
    print(f"scaling    : {cfg.get('scaling', {}).get('targets', 'standard')}")
    print(f"model      : max_depth={cfg['model'].get('max_depth')} "
          f"n_estimators={cfg['model'].get('n_estimators')} "
          f"colsample={cfg['model'].get('colsample_bytree')}")

    for i, t in enumerate(targets):
        if args.target and t != args.target:
            continue
        findings.clear()
        print(f"\n\n{'#' * 72}\n#  TARGET: {t}\n{'#' * 72}")
        m = ~np.isnan(y[:, i])
        Xi, yi = X[m], y[m, i]
        audit_target(y[:, i], t)
        collisions(Xi, yi)
        pipeline_vs_raw(cfg, Xi, yi)
        dilution(cfg, Xi, yi, feats)
        if not args.skip_null:
            shuffle_null(cfg, Xi, yi)

        print(f"\n{RULE}\n  VERDICT - {t}\n{RULE}")
        if findings:
            for f in findings:
                print(f"  * {f}")
        else:
            print("  * No hypothesis confirmed. The descriptor separates the rows,")
            print("    the pipeline preserves the fit, and labels beat the null -")
            print("    the model is simply under-regularised for N this small.")
            print("    Try: max_depth 2-3, GPR, or descriptor: tabular.")


if __name__ == "__main__":
    main()
