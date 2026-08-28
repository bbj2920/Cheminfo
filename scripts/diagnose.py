"""
scripts/diagnose.py — Pre-flight data & results diagnostics for the catalyst models.

WHY THIS EXISTS
---------------
When a model (especially the angular ones, DimeNet++ / SphereNet / CoMENet) returns
a low CV R2, the cause is almost always one of four things, and they need DIFFERENT
fixes:

    1. The data has no learnable signal          -> no model will help
    2. The model overfits (memorizes train)      -> regularize / get more data
    3. The angular models are "triplet-starved"  -> raise data.cutoff
    4. The target is heavy-tailed / has outliers  -> predict log10(target)

This script measures the inputs to that decision WITHOUT training anything, so it
runs in seconds on any machine that can build the dataset. It prints both the raw
numbers and a plain-language reading of each one. The final VERDICT section ties
them together.

WHAT IT CHECKS
--------------
  A. Graph / triplet statistics  (needs torch + torch_geometric)
       - neighbours per atom, edges, triplets, torsions
       - how many molecules have ZERO triplets (fatal for angular models)
  B. Target distribution         (needs only pandas + numpy)
       - range, spread, skew, dynamic range in orders of magnitude
       - missing (NaN) counts
       - whether a log transform is advisable
  C. Train-vs-CV gap             (optional; reads existing results dirs)
       - reads metrics.json (out-of-fold CV) and overfit_check.json (train-on-all)
       - a large gap == overfitting; both low == underfitting / data ceiling

USAGE
-----
  # Data-only diagnosis from a config (recommended):
  python scripts/diagnose.py --config configs/dimenet.yaml

  # Override the cutoff to see how triplet counts change before committing:
  python scripts/diagnose.py --config configs/dimenet.yaml --cutoff 6.0

  # Add results dirs to also see the train-vs-CV gap (one or more, space-separated).
  # Compare an angular model against the RF/XGBoost baseline in one shot:
  python scripts/diagnose.py --config configs/dimenet.yaml \
      --results-dir results/dimenet/2026-06-18_101500 \
                    results/comenet/2026-06-18_102200 \
                    results/xgboost/2026-06-18_103000

  # No config? Point at the data directly:
  python scripts/diagnose.py --xyz-dir data/xyz --properties data/properties.csv \
      --targets Mw Mn --cutoff 5.0

NOTE ON CUTOFF + CACHE
----------------------
Building the dataset honours the graph cache in data/processed_graphs/, which is
keyed on (cutoff, n_gaussians, targets). If you pass a different --cutoff here than
your last training run, this script rebuilds the cache for that cutoff — that is
expected and harmless. But remember: changing data.cutoff in a YAML and then NOT
deleting data/processed_graphs/ means training silently reuses the OLD graphs.
"""

from __future__ import annotations
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
from pathlib import Path

import numpy as np


# ── small stats helpers (no scipy dependency, so this stays portable) ───────────

def _skewness(x: np.ndarray) -> float:
    """Fisher-Pearson skewness. >0 = long right tail, <0 = long left tail."""
    x = x[~np.isnan(x)]
    if len(x) < 3:
        return float("nan")
    m, s = x.mean(), x.std()
    if s == 0:
        return 0.0
    return float(((x - m) ** 3).mean() / s ** 3)


def _pct(x: np.ndarray, q: float) -> float:
    x = x[~np.isnan(x)]
    return float(np.percentile(x, q)) if len(x) else float("nan")


def _orders_of_magnitude(x: np.ndarray) -> float:
    """log10(max/min) over strictly-positive values; how many decades the data spans."""
    x = x[~np.isnan(x)]
    x = x[x > 0]
    if len(x) < 2 or x.min() == 0:
        return float("nan")
    return float(np.log10(x.max() / x.min()))


def _hline(char: str = "-") -> str:
    return char * 78


# ── config / data loading ───────────────────────────────────────────────────────

def _load_config(path: str | None) -> dict:
    if not path:
        return {}
    import yaml
    with open(path) as f:
        return yaml.safe_load(f) or {}


def _resolve_paths(cfg: dict, args) -> tuple[str, str, list[str], float, int]:
    """CLI flags win; otherwise fall back to the config's data section."""
    data = cfg.get("data", {})
    xyz_dir = args.xyz_dir or data.get("xyz_dir")
    csv = args.properties or data.get("properties_csv") or data.get("properties")
    targets = args.targets or data.get("targets") or ["Mw"]
    cutoff = args.cutoff if args.cutoff is not None else data.get("cutoff", 6.0)
    n_gaussians = data.get("n_gaussians", 64)
    if not xyz_dir or not csv:
        sys.exit("ERROR: need an xyz dir and properties csv. Pass --config or "
                 "--xyz-dir/--properties.")
    return xyz_dir, csv, list(targets), float(cutoff), int(n_gaussians)


# ── A. graph / triplet diagnostics ──────────────────────────────────────────────

def diagnose_graphs(xyz_dir, csv, targets, cutoff, n_gaussians) -> None:
    print(_hline("="))
    print(f"A. GRAPH / TRIPLET STATISTICS   (cutoff={cutoff} A, n_gaussians={n_gaussians})")
    print(_hline("="))

    try:
        from src.data.dataset import CatalystDataset
    except Exception as e:  # torch / torch_geometric not installed
        print(f"  [skipped] could not import the graph dataset: {e}")
        print("  (Triplet stats need torch + torch_geometric. Target stats below still run.)")
        return

    ds = CatalystDataset(
        xyz_dir=xyz_dir, csv_path=csv, targets=targets,
        cutoff=cutoff, n_gaussians=n_gaussians, scaffold_col=None,
    )
    N = len(ds)
    print(f"  Molecules in dataset (csv ∩ xyz): {N}\n")

    n_atoms, n_edges, n_trip = [], [], []
    n_tors, has_refs = [], False
    zero_trip_ids = []
    for i in range(N):
        d = ds[i]
        na = int(getattr(d, "num_nodes", d.z.numel()))
        ne = int(d.edge_index.size(1))
        nt = int(d.idx_kj.numel()) if hasattr(d, "idx_kj") else 0
        n_atoms.append(na)
        n_edges.append(ne)
        n_trip.append(nt)
        if nt == 0:
            zero_trip_ids.append(i)
        if hasattr(d, "idx_t_kj"):                       # SphereNet torsion quads
            n_tors.append(int(d.idx_t_kj.numel()))
        if hasattr(d, "idx_ref_kj"):                     # CoMENet reference triplets
            has_refs = True

    n_atoms = np.array(n_atoms); n_edges = np.array(n_edges); n_trip = np.array(n_trip)
    deg = n_edges / np.maximum(n_atoms, 1)               # directed edges per atom
    tpa = n_trip / np.maximum(n_atoms, 1)                # triplets per atom

    def _row(name, arr):
        print(f"    {name:24s} min={arr.min():8.1f}  median={np.median(arr):8.1f}"
              f"  mean={arr.mean():8.1f}  max={arr.max():8.1f}")

    print("  Per-molecule counts:")
    _row("atoms", n_atoms)
    _row("directed edges", n_edges)
    _row("avg neighbours/atom", deg)
    _row("triplets (k->i->j)", n_trip)
    _row("triplets/atom", tpa)
    if n_tors:
        _row("torsion quads (SphereNet)", np.array(n_tors))
    if has_refs:
        print("    (CoMENet reference-triplet indices present: idx_ref_kj OK)")

    n_zero = len(zero_trip_ids)
    print(f"\n  Molecules with ZERO triplets: {n_zero} / {N}"
          + (f"   e.g. indices {zero_trip_ids[:8]}" if n_zero else ""))

    # ---- interpretation -------------------------------------------------------
    print("\n  HOW TO READ THIS:")
    print("   * SchNet/CGCNN use only edges; DimeNet++/SphereNet/CoMENet need TRIPLETS.")
    print("     If 'triplets/atom' is tiny or many molecules have ZERO triplets, the")
    print("     angular models have almost nothing to learn from and will trail the")
    print("     distance-only models no matter how long you train.")
    med_tpa = float(np.median(tpa))
    if n_zero > 0:
        print(f"   -> FLAG: {n_zero} molecule(s) have NO triplets. Angular models cannot")
        print("            describe these at all. RAISE data.cutoff (e.g. 5.0 -> 6.0) and")
        print("            DELETE data/processed_graphs/ before retraining.")
    elif med_tpa < 5:
        print(f"   -> FLAG: median triplets/atom = {med_tpa:.1f} is low (rule of thumb: want")
        print("            >~10 for the angular models to shine). Try a larger cutoff.")
    else:
        print(f"   -> OK: median triplets/atom = {med_tpa:.1f}. The angular models have enough")
        print("          geometric context; a low R2 is probably NOT triplet starvation.")
    if float(np.median(deg)) < 2:
        print("   -> FLAG: median neighbours/atom < 2 — the graph is nearly disconnected.")
        print("            Even SchNet/CGCNN will struggle. Raise the cutoff.")
    print()


# ── B. target distribution diagnostics ──────────────────────────────────────────

def diagnose_targets(csv, targets) -> None:
    print(_hline("="))
    print("B. TARGET DISTRIBUTION")
    print(_hline("="))

    import pandas as pd
    df = pd.read_csv(csv)

    for t in targets:
        if t not in df.columns:
            print(f"  [{t}] NOT FOUND in {csv} — check the column name.\n")
            continue
        y = pd.to_numeric(df[t], errors="coerce").to_numpy(dtype=float)
        n_total = len(y)
        n_nan = int(np.isnan(y).sum())
        v = y[~np.isnan(y)]
        if len(v) == 0:
            print(f"  [{t}] all values missing.\n")
            continue

        skew = _skewness(y)
        odm = _orders_of_magnitude(y)
        all_pos = bool((v > 0).all())

        print(f"  [{t}]")
        print(f"    valid / total      : {len(v)} / {n_total}   (missing/NaN: {n_nan})")
        print(f"    min / median / max : {v.min():.4g}  /  {np.median(v):.4g}  /  {v.max():.4g}")
        print(f"    mean +/- std       : {v.mean():.4g} +/- {v.std():.4g}")
        print(f"    p5 / p95           : {_pct(y,5):.4g}  /  {_pct(y,95):.4g}")
        print(f"    skewness           : {skew:+.2f}")
        print(f"    dynamic range      : {odm:.2f} orders of magnitude"
              if not np.isnan(odm) else "    dynamic range      : n/a (non-positive values)")

        # interpretation per target
        notes = []
        if n_nan / n_total > 0.3:
            notes.append(f"{100*n_nan/n_total:.0f}% missing — multi-task masking helps, "
                         "but this target alone is data-poor.")
        if abs(skew) > 1.0 and all_pos:
            notes.append("HIGH skew + all-positive -> predict log10(target). MSE/R2 are "
                         "dominated by the few largest values otherwise.")
        elif not np.isnan(odm) and odm > 2.0 and all_pos:
            notes.append(f"spans {odm:.1f} decades -> a log10 transform usually lifts R2 a lot "
                         "(typical for Mw/Mn).")
        if not all_pos:
            notes.append("contains zero/negative values -> log transform not directly usable.")
        if notes:
            print("    NOTE:")
            for ninfo in notes:
                print(f"      - {ninfo}")
        print()

    print("  HOW TO READ THIS:")
    print("   * R2 is brutal toward outliers: one badly-predicted extreme point can drag")
    print("     R2 far below what the bulk of the data deserves. If skew is high or the")
    print("     dynamic range is >2 decades (classic for molecular weights), train on")
    print("     log10(target) and back-transform for reporting. This is often the single")
    print("     biggest lever and is independent of which model you use.")
    print()


# ── C. train-vs-CV gap (optional) ────────────────────────────────────────────────

def _read_r2(path: Path) -> dict:
    """Pull {target: R2} out of a metrics.json or overfit_check.json."""
    if not path.exists():
        return {}
    with open(path) as f:
        obj = json.load(f)
    m = obj.get("metrics", obj)
    return {t: v.get("R2") for t, v in m.items() if isinstance(v, dict) and "R2" in v}


def diagnose_results(results_dirs: list[str]) -> None:
    print(_hline("="))
    print("C. TRAIN-vs-CV GAP   (overfit_check.json = train-on-all,  metrics.json = CV)")
    print(_hline("="))

    if not results_dirs:
        print("  [skipped] no --results-dir given. Re-run with one or more results dirs to")
        print("  see whether a low CV R2 is overfitting (big gap) or underfitting (both low).")
        print()
        return

    print(f"  {'model / dir':38s} {'target':12s} {'train R2':>9s} {'CV R2':>8s} {'gap':>7s}")
    print(f"  {_hline('-')[:74]}")
    for rd in results_dirs:
        d = Path(rd)
        cv = _read_r2(d / "metrics.json")
        tr = _read_r2(d / "overfit_check.json")
        label = d.name
        # try to read the model name for a friendlier label
        mj = d / "metrics.json"
        if mj.exists():
            try:
                label = json.load(open(mj)).get("model", d.name)
            except Exception:
                pass
        if not cv:
            print(f"  {label:38s} (no metrics.json found at {rd})")
            continue
        for t, cv_r2 in cv.items():
            tr_r2 = tr.get(t)
            gap = (tr_r2 - cv_r2) if (tr_r2 is not None and cv_r2 is not None) else None
            tr_s = f"{tr_r2:9.3f}" if tr_r2 is not None else f"{'n/a':>9s}"
            gp_s = f"{gap:7.3f}" if gap is not None else f"{'n/a':>7s}"
            print(f"  {label:38s} {t:12s} {tr_s} {cv_r2:8.3f} {gp_s}")
    print()
    print("  HOW TO READ THIS:")
    print("   * train R2 HIGH (>=0.9) and CV R2 LOW  -> OVERFITTING (generalization gap).")
    print("       The model CAN fit but can't generalize. The angular models (most")
    print("       capacity) hit this first on small N. Fix: more dropout / weight_decay,")
    print("       fewer blocks/hidden, or more data — NOT more capacity.")
    print("   * train R2 LOW and CV R2 LOW           -> UNDERFITTING / can't learn.")
    print("       Suspect optimization (lower lr to 5e-4, more epochs) or featurization")
    print("       (triplet starvation in section A), or the target needs a log transform.")
    print("   * If the RF/XGBoost baseline is ALSO low, the structure->property signal is")
    print("       weak in the data itself — that is a data ceiling, not a model bug.")
    print()


# ── entry point ──────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(
        description="Diagnose low-R2 causes without training (data + optional results).")
    p.add_argument("--config", default=None, help="YAML config (reads its data: section)")
    p.add_argument("--xyz-dir", default=None, help="Override xyz directory")
    p.add_argument("--properties", default=None, help="Override properties CSV")
    p.add_argument("--targets", nargs="+", default=None, help="Override target columns")
    p.add_argument("--cutoff", type=float, default=None,
                   help="Override cutoff (A) to test triplet counts at a different radius")
    p.add_argument("--results-dir", nargs="+", default=[],
                   help="One or more finished run dirs to read train-vs-CV gap from")
    p.add_argument("--skip-graphs", action="store_true",
                   help="Skip section A (don't build the graph dataset)")
    args = p.parse_args()

    cfg = _load_config(args.config)
    xyz_dir, csv, targets, cutoff, n_gaussians = _resolve_paths(cfg, args)

    print()
    print(_hline("="))
    print("CATALYST MODEL DIAGNOSTICS")
    print(_hline("="))
    print(f"  config     : {args.config or '(none — using CLI/defaults)'}")
    print(f"  xyz dir    : {xyz_dir}")
    print(f"  properties : {csv}")
    print(f"  targets    : {targets}")
    print(f"  cutoff     : {cutoff} A")
    print()

    if not args.skip_graphs:
        diagnose_graphs(xyz_dir, csv, targets, cutoff, n_gaussians)
    diagnose_targets(csv, targets)
    diagnose_results(args.results_dir)

    print(_hline("="))
    print("VERDICT — decision tree")
    print(_hline("="))
    print("  1. Section A flagged zero/few triplets?      -> raise data.cutoff, wipe the")
    print("     cache (data/processed_graphs/), retrain. This is the #1 angular-model bug.")
    print("  2. Section B flagged high skew / wide range? -> predict log10(target).")
    print("  3. Section C shows high train R2 but low CV?  -> overfitting: regularize / less")
    print("     capacity / more data.   Both low? -> underfit: lower lr, more epochs.")
    print("  4. Baseline (RF/XGBoost) also low in C?      -> data ceiling; no model fixes it.")
    print("  If A and B are clean and the baseline is reasonable, the angular models are")
    print("  most likely overfitting (item 3) — that is the expected failure mode for the")
    print("  highest-capacity models on a small dataset.")
    print()


if __name__ == "__main__":
    main()
